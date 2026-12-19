#pip install fastapi uvicorn openai python-dotenv jinja2 python-multipart
# Run with: uvicorn main:app --reload

from fastapi import FastAPI, Request, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from openai import OpenAI
from dotenv import load_dotenv
import os
import json

# -----------------------------------------------------------
# Load environment variables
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

app = FastAPI(title="Dynamic Ticket Analysis App")
templates = Jinja2Templates(directory="templates")

# -----------------------------------------------------------
# Routing Rules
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
# LLM function
# -----------------------------------------------------------
def analyze_ticket_with_llm(customer_tier: str, product_area: str, sentiment_score: float, extracted_keywords: list[str]):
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

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a reasoning-based ticket routing assistant."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.1
    )

    result = response.choices[0].message.content.strip()

    try:
        return json.loads(result)
    except json.JSONDecodeError:
        return {
            "priority": "MEDIUM",
            "route_to": "General Support",
            "suggested_response_time": "6 hours",
            "initial_response_template": "Generic_Response",
            "escalation_trigger": "Manual review required",
            "raw_output": result
        }

# -----------------------------------------------------------
# Routes
# -----------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(request, "index.html", {"result": None})

@app.post("/analyze", response_class=HTMLResponse)
def analyze_form(
    request: Request,
    customer_tier: str = Form(...),
    product_area: str = Form(...),
    sentiment_score: float = Form(...),
    extracted_keywords: str = Form(...)
):
    try:
        keywords_list = [k.strip() for k in extracted_keywords.split(",") if k.strip()]
        result = analyze_ticket_with_llm(
            customer_tier=customer_tier,
            product_area=product_area,
            sentiment_score=sentiment_score,
            extracted_keywords=keywords_list
        )
        return templates.TemplateResponse(request, "index.html", {"result": result})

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
            extracted_keywords=extracted_keywords
        )
        return JSONResponse(content=result)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))