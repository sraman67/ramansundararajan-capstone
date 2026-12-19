
"""
TTFT vs Total Response Time
Streamlit + AsyncOpenAI + Pydantic

Install:
pip install streamlit openai python-dotenv pydantic

.env:
OPENAI_API_KEY=your_api_key

Run:
streamlit run ttft_vs_total_time.py
"""

import os
import time
import asyncio

import streamlit as st
from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel, Field, ValidationError

load_dotenv()

st.set_page_config(
    page_title="TTFT vs Total Response Time",
    page_icon="⏱️",
    layout="wide"
)

# -------------------------------
# 1. Pydantic request validation
# -------------------------------

class LLMRequest(BaseModel):
    prompt: str = Field(min_length=5, max_length=8000)
    model: str = "gpt-4o-mini"
    max_tokens: int = Field(default=300, ge=50, le=1500)


# -------------------------------
# 2. Sample prompts
# -------------------------------

SAMPLES = {
    "Explain RAG": (
        "Explain Retrieval Augmented Generation (RAG) "
        "to a business leader with a practical example."
    ),
    "Production incident": (
        "A production data pipeline failed because of a "
        "source schema change. Explain the business impact "
        "and recommend immediate actions."
    ),
    "Cost optimization": (
        "Explain five practical ways to reduce LLM API costs "
        "without compromising response quality."
    ),
    "Agentic AI": (
        "Explain how an AI agent works, including planning, "
        "tool usage, execution and reflection."
    )
}


# -------------------------------
# 3. Streaming API call
# -------------------------------

async def streaming_call(client, request):

    start_time = time.perf_counter()

    first_text_time = None
    response_text = ""
    usage = None

    stream = await client.chat.completions.create(
        model=request.model,
        messages=[
            {"role": "user", "content": request.prompt}
        ],
        max_tokens=request.max_tokens,
        temperature=0.2,
        stream=True,
        stream_options={"include_usage": True}
    )

    # Receive response incrementally
    async for chunk in stream:

        if chunk.usage is not None:
            usage = chunk.usage

        if not chunk.choices:
            continue

        content = chunk.choices[0].delta.content

        if content:

            # Capture first visible text arrival
            if first_text_time is None:
                first_text_time = (
                    time.perf_counter() - start_time
                )

            response_text += content

    total_time = time.perf_counter() - start_time

    return {
        "response": response_text,
        "ttft": first_text_time,
        "total_time": total_time,
        "usage": usage
    }


# -------------------------------
# 4. Non-streaming API call
# -------------------------------

async def non_streaming_call(client, request):

    start_time = time.perf_counter()

    response = await client.chat.completions.create(
        model=request.model,
        messages=[
            {"role": "user", "content": request.prompt}
        ],
        max_tokens=request.max_tokens,
        temperature=0.2,
        stream=False
    )

    total_time = time.perf_counter() - start_time

    return {
        "response": response.choices[0].message.content or "",
        "total_time": total_time,
        "usage": response.usage
    }


# -------------------------------
# 5. Streamlit UI
# -------------------------------

st.title("⏱️ TTFT vs Total Response Time")

st.markdown("""
Understand why streaming improves the user experience
in Generative AI applications.
""")

with st.sidebar:

    st.header("Model configuration")

    model = st.text_input(
        "Model",
        value="gpt-4o-mini"
    )

    max_tokens = st.slider(
        "Maximum output tokens",
        50, 1500, 300, 50
    )

    st.caption("Configure the same model for both experiments.")


sample = st.selectbox(
    "Choose a sample scenario",
    ["Custom prompt"] + list(SAMPLES.keys())
)

if sample == "Custom prompt":
    default_prompt = (
        "Explain why streaming makes an LLM application "
        "feel faster to users. Give a practical example."
    )
else:
    default_prompt = SAMPLES[sample]

prompt = st.text_area(
    "Enter your prompt",
    value=default_prompt,
    height=130
)

st.info("""
**TTFT:** Time from starting a streaming request until
the first non-empty text chunk arrives.

**Total response time:** Time from starting the request
until the complete response is received.
""")


# -------------------------------
# 6. Execute experiment
# -------------------------------

if st.button(
    "Run comparison",
    type="primary",
    use_container_width=True
):

    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        st.error("OPENAI_API_KEY not found in .env")
        st.stop()

    try:
        request = LLMRequest(
            prompt=prompt.strip(),
            model=model.strip(),
            max_tokens=max_tokens
        )

    except ValidationError as error:
        st.error(str(error))
        st.stop()

    client = AsyncOpenAI(
        api_key=api_key,
        max_retries=1
    )

    with st.spinner("Running streaming and non-streaming requests..."):

        async def run_experiment():

            # Execute sequentially for easier comparison
            streaming_result = await streaming_call(
                client, request
            )

            non_streaming_result = await non_streaming_call(
                client, request
            )

            return streaming_result, non_streaming_result

        try:
            streaming_result, normal_result = asyncio.run(
                run_experiment()
            )

        except Exception as error:
            st.error(
                f"API request failed: {type(error).__name__}: {error}"
            )
            st.stop()

    # -------------------------------
    # 7. Display timing metrics
    # -------------------------------

    st.subheader("Performance comparison")

    col1, col2, col3 = st.columns(3)

    ttft = streaming_result["ttft"]
    stream_total = streaming_result["total_time"]
    normal_total = normal_result["total_time"]

    col1.metric(
        "Streaming TTFT",
        f"{ttft:.2f} sec" if ttft is not None else "N/A"
    )

    col2.metric(
        "Streaming total time",
        f"{stream_total:.2f} sec"
    )

    col3.metric(
        "Non-streaming total time",
        f"{normal_total:.2f} sec"
    )

    if ttft is not None:

        remaining_time = max(stream_total - ttft, 0)

        st.success(
            f"First text appeared after {ttft:.2f} seconds. "
            f"The complete streamed response took "
            f"{stream_total:.2f} seconds."
        )

        st.write(
            f"Time between first visible text and completion: "
            f"**{remaining_time:.2f} seconds**"
        )

    # -------------------------------
    # 8. Visual comparison
    # -------------------------------

    st.subheader("Response timeline")

    max_time = max(
        stream_total,
        normal_total,
        0.01
    )

    if ttft is not None:
        st.write(f"Streaming: first text at {ttft:.2f}s")
        st.progress(min(ttft / max_time, 1.0))

    st.write(f"Streaming: complete at {stream_total:.2f}s")
    st.progress(min(stream_total / max_time, 1.0))

    st.write(f"Non-streaming: complete at {normal_total:.2f}s")
    st.progress(min(normal_total / max_time, 1.0))

    # -------------------------------
    # 9. Compare generated responses
    # -------------------------------

    left, right = st.columns(2)

    with left:

        st.subheader("Streaming response")

        st.write(streaming_result["response"])

        usage = streaming_result["usage"]

        if usage:
            st.caption(
                f"Input: {usage.prompt_tokens} | "
                f"Output: {usage.completion_tokens} | "
                f"Total: {usage.total_tokens} tokens"
            )

    with right:

        st.subheader("Non-streaming response")

        st.write(normal_result["response"])

        usage = normal_result["usage"]

        if usage:
            st.caption(
                f"Input: {usage.prompt_tokens} | "
                f"Output: {usage.completion_tokens} | "
                f"Total: {usage.total_tokens} tokens"
            )

    # -------------------------------
    # 10. Learning observations
    # -------------------------------

    st.divider()

    st.subheader("What should you observe?")

    st.markdown("""
    1. TTFT is not the same as total response time.
    2. Streaming displays partial output before generation completes.
    3. Non-streaming waits for the complete response.
    4. Streaming improves perceived responsiveness.
    5. Streaming does not automatically reduce token consumption
       or total generation time.
    """)

    st.warning(
        "The application makes two separate billable API calls. "
        "The generated answers may differ in wording and length, "
        "so this is an illustrative latency experiment, not a "
        "controlled model benchmark."
    )

st.divider()

st.caption(
    "TTFT in this demo measures time to the first non-empty "
    "text chunk received by the application, not necessarily "
    "the arrival of exactly one model token. Timings include "
    "network and API overhead."
)
