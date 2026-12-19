# pip install fastapi uvicorn openai python-dotenv jinja2 python-multipart prometheus-client opentelemetry-api opentelemetry-sdk
# Run with: uvicorn main_2:app --reload

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.templating import Jinja2Templates
from openai import OpenAI
from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    CONTENT_TYPE_LATEST,
    generate_latest,
)

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter


# -----------------------------------------------------------
# 1) Load environment variables
# -----------------------------------------------------------
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENAI_API_BASE")

if not api_key:
    raise ValueError("OPENAI_API_KEY is missing in .env")

client = OpenAI(
    api_key=api_key,
    base_url=base_url if base_url else None
)


# -----------------------------------------------------------
# 2) Logging setup
# -----------------------------------------------------------
logger = logging.getLogger("ticket-agent")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s trace_id=%(trace_id)s span_id=%(span_id)s %(message)s",
)


class TraceContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        span = trace.get_current_span()
        ctx = span.get_span_context()
        if ctx and ctx.is_valid:
            record.trace_id = f"{ctx.trace_id:032x}"
            record.span_id = f"{ctx.span_id:016x}"
        else:
            record.trace_id = "-"
            record.span_id = "-"
        return True


logger.addFilter(TraceContextFilter())


# -----------------------------------------------------------
# 3) Tracing setup (OpenTelemetry)
# -----------------------------------------------------------
resource = Resource.create({"service.name": "dynamic-ticket-analysis-app"})
provider = TracerProvider(resource=resource)
provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
trace.set_tracer_provider(provider)
tracer = trace.get_tracer(__name__)


# -----------------------------------------------------------
# 4) Prometheus metrics
# -----------------------------------------------------------
registry = CollectorRegistry()

REQUEST_COUNT = Counter(
    "ticket_app_requests_total",
    "Total number of HTTP requests",
    ["endpoint", "method", "status"],
    registry=registry,
)

REQUEST_LATENCY = Histogram(
    "ticket_app_request_latency_seconds",
    "HTTP request latency in seconds",
    ["endpoint", "method"],
    registry=registry,
)

ACTIVE_REQUESTS = Gauge(
    "ticket_app_active_requests",
    "Number of active requests",
    registry=registry,
)

LLM_CALLS = Counter(
    "ticket_app_llm_calls_total",
    "Total number of LLM calls",
    registry=registry,
)

LLM_FAILURES = Counter(
    "ticket_app_llm_failures_total",
    "Total number of LLM failures",
    registry=registry,
)

TICKET_ANALYSES = Counter(
    "ticket_app_ticket_analyses_total",
    "Total number of analyzed tickets",
    ["customer_tier", "product_area"],
    registry=registry,
)

OPENAI_TOKENS = Counter(
    "ticket_app_openai_tokens_total",
    "Total OpenAI token usage",
    ["type"],  # prompt / completion / total
    registry=registry,
)


# -----------------------------------------------------------
# 5) FastAPI app setup
# -----------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("starting application")
    yield
    logger.info("stopping application")


app = FastAPI(title="Dynamic Ticket Analysis App", lifespan=lifespan)
templates = Jinja2Templates(directory="templates")


# -----------------------------------------------------------
# 6) Middleware for request observability
# -----------------------------------------------------------
@app.middleware("http")
async def observe_requests(request: Request, call_next):
    endpoint = request.url.path
    method = request.method
    request_id = request.headers.get("x-request-id", str(uuid.uuid4()))

    ACTIVE_REQUESTS.inc()
    start_time = time.perf_counter()

    with tracer.start_as_current_span("http_request") as span:
        span.set_attribute("http.method", method)
        span.set_attribute("http.route", endpoint)
        span.set_attribute("request.id", request_id)

        logger.info(f"request started method={method} path={endpoint}")

        try:
            response = await call_next(request)
            status_code = response.status_code

            REQUEST_COUNT.labels(
                endpoint=endpoint,
                method=method,
                status=str(status_code)
            ).inc()

            span.set_attribute("http.status_code", status_code)

            logger.info(f"request completed method={method} path={endpoint} status={status_code}")
            return response

        except Exception as exc:
            REQUEST_COUNT.labels(
                endpoint=endpoint,
                method=method,
                status="500"
            ).inc()

            span.record_exception(exc)
            span.set_attribute("error", True)

            logger.exception(f"request failed method={method} path={endpoint}")
            raise

        finally:
            duration = time.perf_counter() - start_time
            REQUEST_LATENCY.labels(endpoint=endpoint, method=method).observe(duration)
            ACTIVE_REQUESTS.dec()


# -----------------------------------------------------------
# 7) Routing Rules
# -----------------------------------------------------------
ROUTING_RULES = """
1. If CUSTOMER_TIER = "Enterprise" AND SENTIMENT_SCORE < 0.3:
    Priority = "URGENT"
    Route to = "Senior Support"
    SLA_TARGET = "1 hour"
    ESCALATION_CRITERIA = "If not acknowledged in 30 minutes"

2. If PRODUCT_AREA = "Billing" AND EXTRACTED_KEYWORDS contain any of ["refund", "charge", "payment"]:
    Route to = "Billing Team"
    SLA_TARGET = "4 hours"
    TEMPLATE_ID = "Billing_Issue_Response"

3. If EXTRACTED_KEYWORDS contain any of ["bug", "error", "broken"] AND CUSTOMER_TIER = "Premium":
    Priority = "HIGH"
    Route to = "Technical Team"
    SLA_TARGET = "2 hours"
    TEMPLATE_ID = "Tech_Error_Response"

4. Default rule:
    Priority = "MEDIUM"
    Route to = "General Support"
    SLA_TARGET = "6 hours"
    TEMPLATE_ID = "Generic_Response"
"""


# -----------------------------------------------------------
# 8) LLM function with tracing + logging + metrics
# -----------------------------------------------------------
def analyze_ticket_with_llm(
    customer_tier: str,
    product_area: str,
    sentiment_score: float,
    extracted_keywords: list[str],
):
    with tracer.start_as_current_span("ticket.analysis") as span:
        span.set_attribute("ticket.customer_tier", customer_tier)
        span.set_attribute("ticket.product_area", product_area)
        span.set_attribute("ticket.sentiment_score", sentiment_score)
        span.set_attribute("ticket.keywords.count", len(extracted_keywords))

        logger.info(
            f"ticket analysis started tier={customer_tier} area={product_area} keywords={extracted_keywords}"
        )

        prompt = f"""
You are an AI assistant for a Customer Support Ticket Analysis System.
Analyze the ticket details and return valid JSON only.

[INPUTS]
Customer Tier: {customer_tier}
Product Area: {product_area}
Sentiment Score: {sentiment_score}
Extracted Keywords: {extracted_keywords}

[ROUTING RULES]
{ROUTING_RULES}

Return JSON in exactly this format:
{{
  "priority": "...",
  "route_to": "...",
  "suggested_response_time": "...",
  "initial_response_template": "...",
  "escalation_trigger": "..."
}}
""".strip()

        try:
            with tracer.start_as_current_span("openai.chat_completion") as llm_span:
                llm_span.set_attribute("openai.model", "gpt-4o-mini")
                LLM_CALLS.inc()

                logger.info("calling openai model=gpt-4o-mini")

                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {
                            "role": "system",
                            "content": "You are a reasoning-based ticket routing assistant."
                        },
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    temperature=0.1
                )

                usage = getattr(response, "usage", None)
                if usage:
                    prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
                    completion_tokens = getattr(usage, "completion_tokens", 0) or 0
                    total_tokens = getattr(usage, "total_tokens", 0) or 0

                    OPENAI_TOKENS.labels(type="prompt").inc(prompt_tokens)
                    OPENAI_TOKENS.labels(type="completion").inc(completion_tokens)
                    OPENAI_TOKENS.labels(type="total").inc(total_tokens)

                    llm_span.set_attribute("openai.prompt_tokens", prompt_tokens)
                    llm_span.set_attribute("openai.completion_tokens", completion_tokens)
                    llm_span.set_attribute("openai.total_tokens", total_tokens)

                result = response.choices[0].message.content.strip()

                logger.info("openai response received")

            TICKET_ANALYSES.labels(
                customer_tier=customer_tier,
                product_area=product_area
            ).inc()

            try:
                parsed = json.loads(result)
                logger.info("ticket analysis parsed successfully")
                return parsed
            except json.JSONDecodeError:
                logger.warning("llm returned non-json output, using fallback")
                return {
                    "priority": "MEDIUM",
                    "route_to": "General Support",
                    "suggested_response_time": "6 hours",
                    "initial_response_template": "Generic_Response",
                    "escalation_trigger": "Manual review required",
                    "raw_output": result
                }

        except Exception as exc:
            LLM_FAILURES.inc()
            span.record_exception(exc)
            span.set_attribute("error", True)
            logger.exception("ticket analysis failed")
            raise


# -----------------------------------------------------------
# 9) Routes
# -----------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request, "result": None})


@app.post("/analyze", response_class=HTMLResponse)
def analyze_form(
    request: Request,
    customer_tier: str = Form(...),
    product_area: str = Form(...),
    sentiment_score: float = Form(...),
    extracted_keywords: str = Form(...),
):
    try:
        keywords_list = [k.strip() for k in extracted_keywords.split(",") if k.strip()]
        result = analyze_ticket_with_llm(
            customer_tier=customer_tier,
            product_area=product_area,
            sentiment_score=sentiment_score,
            extracted_keywords=keywords_list,
        )
        return templates.TemplateResponse("index.html", {"request": request, "result": result})

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/analyze")
def analyze_api(request_data: dict):
    try:
        customer_tier = request_data.get("customer_tier", "")
        product_area = request_data.get("product_area", "")
        sentiment_score = float(request_data.get("sentiment_score", 0))
        extracted_keywords = request_data.get("extracted_keywords", [])

        if isinstance(extracted_keywords, str):
            extracted_keywords = [k.strip() for k in extracted_keywords.split(",") if k.strip()]

        result = analyze_ticket_with_llm(
            customer_tier=customer_tier,
            product_area=product_area,
            sentiment_score=sentiment_score,
            extracted_keywords=extracted_keywords,
        )
        return JSONResponse(content=result)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    data = generate_latest(registry)
    return PlainTextResponse(data.decode("utf-8"), media_type=CONTENT_TYPE_LATEST)