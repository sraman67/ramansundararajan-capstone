import os
import asyncio
import time
from typing import Literal

import streamlit as st
from dotenv import load_dotenv
from openai import AsyncOpenAI
from openai import APIConnectionError, APITimeoutError, RateLimitError, APIStatusError
from pydantic import BaseModel, Field, ValidationError, field_validator


# ============================================================
# 1. Configuration
# ============================================================
load_dotenv()

MODEL = "gpt-4o-mini"
API_KEY = os.getenv("OPENAI_API_KEY")

st.set_page_config(
    page_title="Advanced Async Streaming Lab",
    page_icon="⚡",
    layout="wide",
)

st.title("⚡ Advanced GenAI Streaming Lab")
st.caption(
    "Parallel async analysis → streamed synthesis → live performance metrics"
)

if not API_KEY:
    st.error("OPENAI_API_KEY is missing. Add it to your .env file.")
    st.stop()

client = AsyncOpenAI(
    api_key=API_KEY,
    timeout=45.0,
    max_retries=0,  # Retries are implemented explicitly below.
)


# ============================================================
# 2. Pydantic request model
# ============================================================
class AnalysisRequest(BaseModel):
    scenario: Literal[
        "Production incident",
        "Data quality issue",
        "Security alert",
        "Custom"
    ]
    system_name: str = Field(min_length=2, max_length=100)
    incident_description: str = Field(min_length=15, max_length=5000)
    business_impact: Literal["Low", "Medium", "High", "Critical"]
    audience: Literal["Technical team", "Business leaders", "Mixed"]
    response_style: Literal["Concise", "Detailed"]
    max_output_tokens: int = Field(default=700, ge=100, le=1800)

    @field_validator("system_name", "incident_description")
    @classmethod
    def strip_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("This field cannot be blank.")
        return value


# ============================================================
# 3. Sample scenarios
# ============================================================
SAMPLES = {
    "Production incident": {
        "system_name": "Customer Orders API",
        "incident_description": (
            "The order API response time increased from 300 ms to 8 seconds. "
            "Some requests are timing out. The issue started after the latest "
            "deployment. Database CPU is around 90 percent and connection pool "
            "usage is high. The team has not confirmed the root cause."
        ),
        "business_impact": "Critical",
        "audience": "Mixed",
    },
    "Data quality issue": {
        "system_name": "Daily Sales Pipeline",
        "incident_description": (
            "Today's sales dashboard shows a 22 percent drop compared with "
            "the source system. The ingestion job completed successfully, but "
            "the target table contains duplicate order IDs and some null "
            "customer keys. Finance uses this dashboard for daily reporting."
        ),
        "business_impact": "High",
        "audience": "Mixed",
    },
    "Security alert": {
        "system_name": "Employee Analytics Platform",
        "incident_description": (
            "Monitoring detected an unusual increase in failed login attempts "
            "from several IP addresses. No confirmed data access has been "
            "identified. The security team is reviewing authentication logs "
            "and access policies."
        ),
        "business_impact": "High",
        "audience": "Technical team",
    },
}


# ============================================================
# 4. Retry helper for transient API errors
# ============================================================
async def create_with_retry(**kwargs):
    """
    Retry transient failures with exponential backoff.
    Do not retry validation errors or arbitrary exceptions.
    """
    max_attempts = 3

    for attempt in range(max_attempts):
        try:
            return await client.chat.completions.create(**kwargs)

        except (RateLimitError, APIConnectionError, APITimeoutError):
            if attempt == max_attempts - 1:
                raise
            await asyncio.sleep(2 ** attempt)

        except APIStatusError as exc:
            # Retry server-side 5xx errors only.
            if exc.status_code < 500 or attempt == max_attempts - 1:
                raise
            await asyncio.sleep(2 ** attempt)


# ============================================================
# 5. Parallel async analysis tasks
# ============================================================
async def run_analysis_task(task_name: str, task_instruction: str,
                            request: AnalysisRequest):
    """
    Each task makes an independent async API call.
    asyncio.gather() runs the tasks concurrently.
    """
    prompt = f"""
System: {request.system_name}
Scenario: {request.scenario}
Impact: {request.business_impact}

Incident details:
{request.incident_description}

Task:
{task_instruction}

Do not invent facts. Separate confirmed observations from hypotheses.
"""

    start = time.perf_counter()

    response = await create_with_retry(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are an experienced enterprise incident analyst."
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=350,
    )

    elapsed = time.perf_counter() - start
    usage = response.usage

    return {
        "task": task_name,
        "content": response.choices[0].message.content or "",
        "elapsed": elapsed,
        "input_tokens": usage.prompt_tokens if usage else 0,
        "output_tokens": usage.completion_tokens if usage else 0,
    }


async def run_parallel_analysis(request: AnalysisRequest):
    """
    Start independent work at the same time.
    return_exceptions=True lets us inspect individual task failures.
    """
    tasks = [
        run_analysis_task(
            "Technical assessment",
            "Identify likely technical causes, evidence gaps, and "
            "diagnostic checks the team should perform.",
            request,
        ),
        run_analysis_task(
            "Business impact",
            "Explain the potential business impact, affected stakeholders, "
            "and what is not yet known.",
            request,
        ),
        run_analysis_task(
            "Immediate actions",
            "Suggest safe immediate triage actions and escalation steps. "
            "Do not claim that any action has already been performed.",
            request,
        ),
    ]

    results = await asyncio.gather(*tasks, return_exceptions=True)

    successful = []
    failures = []

    for task_name, result in zip(
        ["Technical assessment", "Business impact", "Immediate actions"],
        results
    ):
        if isinstance(result, Exception):
            failures.append(f"{task_name}: {type(result).__name__}: {result}")
        else:
            successful.append(result)

    if not successful:
        raise RuntimeError(
            "All parallel analysis tasks failed. " + "; ".join(failures)
        )

    return successful, failures


# ============================================================
# 6. Stream final synthesis and capture performance metrics
# ============================================================
async def stream_final_report(
    request: AnalysisRequest,
    analysis_results: list,
    output_placeholder,
    status_placeholder,
):
    evidence = "\n\n".join(
        f"### {item['task']}\n{item['content']}"
        for item in analysis_results
    )

    system_prompt = """
You are an enterprise incident communication assistant.
Create a clear incident assessment using only the supplied analysis.
Distinguish confirmed facts, hypotheses, and recommended actions.
Do not state that a root cause is confirmed unless the evidence confirms it.
"""

    user_prompt = f"""
System: {request.system_name}
Audience: {request.audience}
Business impact: {request.business_impact}
Preferred style: {request.response_style}

Parallel analysis results:
{evidence}

Create a final report with:
1. Situation summary
2. Confirmed observations versus hypotheses
3. Potential business impact
4. Prioritized next steps
5. Information needed to confirm root cause

Tailor the language to the selected audience.
"""

    started = time.perf_counter()
    first_token_time = None
    chunk_count = 0
    full_text = ""
    usage = None

    stream = await create_with_retry(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=request.max_output_tokens,
        stream=True,
        stream_options={"include_usage": True},
    )

    async for chunk in stream:
        if getattr(chunk, "usage", None) is not None:
            usage = chunk.usage

        if not chunk.choices:
            continue

        delta = chunk.choices[0].delta
        fragment = delta.content or ""

        if fragment:
            if first_token_time is None:
                first_token_time = time.perf_counter() - started

            chunk_count += 1
            full_text += fragment
            output_placeholder.markdown(full_text + " ▌")

            # Small UI status update showing that chunks are arriving.
            status_placeholder.caption(
                f"Receiving streamed chunks: {chunk_count}"
            )

    total_time = time.perf_counter() - started
    output_placeholder.markdown(full_text)

    return {
        "text": full_text,
        "usage": usage,
        "first_token_seconds": first_token_time,
        "generation_seconds": total_time,
        "chunk_count": chunk_count,
    }


# ============================================================
# 7. Complete async workflow
# ============================================================
async def execute_workflow(
    request: AnalysisRequest,
    progress_placeholder,
    answer_placeholder,
    status_placeholder,
):
    workflow_start = time.perf_counter()

    progress_placeholder.info(
        "Stage 1/2: Running three analysis tasks concurrently..."
    )

    analysis_results, failures = await run_parallel_analysis(request)

    progress_placeholder.success(
        f"Parallel analysis completed: {len(analysis_results)} successful task(s)."
    )

    progress_placeholder.info(
        "Stage 2/2: Streaming the consolidated incident report..."
    )

    final_result = await stream_final_report(
        request,
        analysis_results,
        answer_placeholder,
        status_placeholder,
    )

    workflow_seconds = time.perf_counter() - workflow_start

    return {
        "analysis": analysis_results,
        "failures": failures,
        "final": final_result,
        "workflow_seconds": workflow_seconds,
    }


# ============================================================
# 8. Streamlit input UI
# ============================================================
st.subheader("1. Select an incident scenario")

scenario_options = ["Custom"] + list(SAMPLES.keys())
selected_scenario = st.selectbox("Sample input", scenario_options)
sample = SAMPLES.get(selected_scenario, {})

with st.form("incident_form"):
    left, right = st.columns(2)

    with left:
        system_name = st.text_input(
            "System / application name",
            value=sample.get("system_name", ""),
        )

        scenario_value = st.selectbox(
            "Scenario type",
            ["Production incident", "Data quality issue", "Security alert", "Custom"],
            index=(
                ["Production incident", "Data quality issue", "Security alert", "Custom"]
                .index(selected_scenario)
                if selected_scenario in [
                    "Production incident", "Data quality issue", "Security alert"
                ] else 3
            ),
        )

        impact_options = ["Low", "Medium", "High", "Critical"]
        business_impact = st.selectbox(
            "Business impact",
            impact_options,
            index=(
                impact_options.index(sample["business_impact"])
                if sample.get("business_impact") else 1
            ),
        )

    with right:
        audience_options = ["Technical team", "Business leaders", "Mixed"]
        audience = st.selectbox(
            "Report audience",
            audience_options,
            index=(
                audience_options.index(sample["audience"])
                if sample.get("audience") else 0
            ),
        )

        response_style = st.selectbox(
            "Response style",
            ["Concise", "Detailed"],
        )

        max_output_tokens = st.slider(
            "Final report output token limit",
            min_value=100,
            max_value=1800,
            value=700,
            step=100,
        )

    incident_description = st.text_area(
        "Incident description",
        value=sample.get("incident_description", ""),
        height=160,
        placeholder="Describe the incident, observations and known facts...",
    )

    submitted = st.form_submit_button(
        "Run parallel analysis + stream final report",
        type="primary",
    )


# ============================================================
# 9. Validate and execute
# ============================================================
if submitted:
    try:
        request = AnalysisRequest(
            scenario=scenario_value,
            system_name=system_name,
            incident_description=incident_description,
            business_impact=business_impact,
            audience=audience,
            response_style=response_style,
            max_output_tokens=max_output_tokens,
        )

        st.success("Pydantic validation passed.")
        with st.expander("Inspect validated request"):
            st.json(request.model_dump())

        st.subheader("2. Workflow execution")

        progress_placeholder = st.empty()
        status_placeholder = st.empty()
        answer_placeholder = st.empty()

        with st.spinner("Executing async workflow..."):
            result = asyncio.run(
                execute_workflow(
                    request,
                    progress_placeholder,
                    answer_placeholder,
                    status_placeholder,
                )
            )

        progress_placeholder.success("Workflow completed.")
        status_placeholder.success("Final streamed report received.")

        # -----------------------------------------------
        # Show parallel task outputs
        # -----------------------------------------------
        st.subheader("3. Parallel task results")

        for item in result["analysis"]:
            with st.expander(
                f"{item['task']} · {item['elapsed']:.2f} seconds"
            ):
                st.write(item["content"])
                st.caption(
                    f"Input: {item['input_tokens']} tokens | "
                    f"Output: {item['output_tokens']} tokens"
                )

        if result["failures"]:
            st.warning(
                "Some parallel tasks failed:\n\n"
                + "\n".join(result["failures"])
            )

        # -----------------------------------------------
        # Performance metrics
        # -----------------------------------------------
        st.subheader("4. Streaming performance metrics")

        final = result["final"]
        usage = final["usage"]

        m1, m2, m3, m4 = st.columns(4)

        m1.metric(
            "Time to first token",
            (
                f"{final['first_token_seconds']:.2f}s"
                if final["first_token_seconds"] is not None else "N/A"
            ),
        )

        m2.metric(
            "Final generation time",
            f"{final['generation_seconds']:.2f}s",
        )

        m3.metric(
            "Stream chunks",
            f"{final['chunk_count']:,}",
        )

        m4.metric(
            "Total workflow time",
            f"{result['workflow_seconds']:.2f}s",
        )

        st.subheader("5. Token usage")

        analysis_input = sum(x["input_tokens"] for x in result["analysis"])
        analysis_output = sum(x["output_tokens"] for x in result["analysis"])

        final_input = usage.prompt_tokens if usage else 0
        final_output = usage.completion_tokens if usage else 0

        total_input = analysis_input + final_input
        total_output = analysis_output + final_output
        total_tokens = total_input + total_output

        t1, t2, t3 = st.columns(3)
        t1.metric("Input tokens across calls", f"{total_input:,}")
        t2.metric("Output tokens across calls", f"{total_output:,}")
        t3.metric("Total tokens across calls", f"{total_tokens:,}")

        st.caption(
            "Token totals include the parallel analysis calls and the final "
            "synthesis call. If a stream ends before its usage chunk, final "
            "synthesis usage may be incomplete."
        )

        st.download_button(
            "Download final incident report",
            data=final["text"],
            file_name="incident_assessment.txt",
            mime="text/plain",
        )

    except ValidationError as exc:
        st.error("Input validation failed.")
        for error in exc.errors():
            field = " → ".join(str(part) for part in error["loc"])
            st.write(f"**{field}:** {error['msg']}")

    except Exception as exc:
        st.error(f"Workflow failed: {type(exc).__name__}: {exc}")


# ============================================================
# 10. Teaching guide
# ============================================================
with st.expander("Teaching guide: advanced concepts in this application"):
    st.markdown(
        """
        ### A. Async concurrency
        Three independent analysis calls are started together with
        `asyncio.gather()`. This can reduce wall-clock waiting time compared
        with making the same calls sequentially. It does not reduce the
        number of API calls or necessarily reduce cost.

        ### B. Streaming
        The final synthesis call uses `stream=True`. An `async for` loop
        consumes response chunks and updates the Streamlit placeholder.
        Learners can observe text arriving before the complete answer exists.

        ### C. Time to first token (TTFT)
        TTFT is measured from the start of the final streaming request to
        the first non-empty text fragment. It is an application-side
        measurement, not a provider-only latency measurement.

        ### D. Chunk count
        The count records received non-empty text fragments. A chunk is not
        necessarily one token; one chunk can contain multiple tokens.

        ### E. Resilience
        The retry helper retries rate-limit, connection, timeout and
        server-side errors with exponential backoff. For production systems,
        also consider retry budgets, jitter, request IDs and idempotency.

        ### F. Pydantic
        The input model validates the request before any LLM calls are made.
        This keeps malformed inputs from consuming API resources.

        ### G. Cost and latency trade-off
        Parallel calls can improve elapsed time but use multiple model
        requests. Streaming improves perceived responsiveness, but does not
        automatically make generation faster or cheaper.
        """
    )

st.divider()
st.caption(
    "Advanced teaching demo | Streamlit · AsyncOpenAI · asyncio.gather · "
    "Pydantic · Streaming · Retry handling"
)
