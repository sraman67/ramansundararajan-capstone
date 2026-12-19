import os
import asyncio
from typing import Literal

import streamlit as st
from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel, Field, ValidationError, field_validator


# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------
load_dotenv()

MODEL = "gpt-4o-mini"
API_KEY = os.getenv("OPENAI_API_KEY")

st.set_page_config(
    page_title="Async LLM Streaming Lab",
    page_icon="🌊",
    layout="wide",
)

st.title("🌊 GenAI Streaming + Async + Pydantic")
st.write(
    "A customer-support response assistant that validates requests, "
    "calls an LLM asynchronously, and displays the answer token by token."
)

if not API_KEY:
    st.error("OPENAI_API_KEY is missing. Add it to your .env file.")
    st.stop()

client = AsyncOpenAI(api_key=API_KEY)


# ------------------------------------------------------------
# 2. Pydantic input schema
# ------------------------------------------------------------
class SupportRequest(BaseModel):
    customer_name: str = Field(min_length=1, max_length=80)
    issue_category: Literal[
        "Order Status", "Refund", "Product Issue", "Account Access", "Other"
    ]
    customer_message: str = Field(min_length=5, max_length=3000)
    order_id: str | None = Field(default=None, max_length=40)
    tone: Literal["Professional", "Friendly", "Empathetic"] = "Professional"
    max_output_tokens: int = Field(default=350, ge=50, le=1200)

    @field_validator("customer_name", "customer_message")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("This field cannot be blank.")
        return value


# ------------------------------------------------------------
# 3. Sample scenarios
# ------------------------------------------------------------
SAMPLES = {
    "Delayed order": {
        "customer_name": "Aarav",
        "issue_category": "Order Status",
        "customer_message": (
            "My package was supposed to arrive yesterday, but tracking "
            "still says it is in transit. Can you check what is happening?"
        ),
        "order_id": "ORD-1048",
        "tone": "Empathetic",
    },
    "Refund request": {
        "customer_name": "Meera",
        "issue_category": "Refund",
        "customer_message": (
            "I returned my headphones five days ago. I have not received "
            "the refund yet. Please explain the next steps."
        ),
        "order_id": "ORD-2091",
        "tone": "Professional",
    },
    "Damaged product": {
        "customer_name": "Kabir",
        "issue_category": "Product Issue",
        "customer_message": (
            "The coffee machine arrived with a cracked water container. "
            "I would like a replacement. What should I do?"
        ),
        "order_id": "ORD-3310",
        "tone": "Friendly",
    },
}


# ------------------------------------------------------------
# 4. Async LLM streaming function
# ------------------------------------------------------------
async def stream_support_answer(request: SupportRequest, output_placeholder):
    """
    Async generator consumption:
    - The API request is asynchronous.
    - stream=True returns incremental chunks.
    - Each text delta is appended and rendered immediately.
    """
    system_prompt = (
        "You are a customer-support assistant. Be accurate, helpful, "
        "and concise. Do not invent order status, refund status, policies, "
        "or actions that have not been supplied. If information is missing, "
        "say what needs to be checked. Do not claim that you performed an action."
    )

    user_prompt = f"""
Prepare a customer-support response using the details below.

Customer name: {request.customer_name}
Issue category: {request.issue_category}
Order ID: {request.order_id or "Not provided"}
Customer message: {request.customer_message}
Requested tone: {request.tone}

Write a response directly to the customer. Include a brief acknowledgement,
a useful next step, and a clear closing. Do not make up operational facts.
"""

    collected_text = ""

    stream = await client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,
        max_tokens=request.max_output_tokens,
        stream=True,
        stream_options={"include_usage": True},
    )

    usage = None

    async for chunk in stream:
        # Usage is generally provided in the final chunk when requested.
        if getattr(chunk, "usage", None) is not None:
            usage = chunk.usage

        if not chunk.choices:
            continue

        delta = chunk.choices[0].delta
        token_text = delta.content or ""

        if token_text:
            collected_text += token_text
            output_placeholder.markdown(collected_text + " ▌")

    output_placeholder.markdown(collected_text)

    return collected_text, usage


# ------------------------------------------------------------
# 5. Async orchestration
# ------------------------------------------------------------
async def run_pipeline(request: SupportRequest, output_placeholder):
    """Validate first, then invoke the async streaming LLM call."""
    return await stream_support_answer(request, output_placeholder)


# ------------------------------------------------------------
# 6. UI: scenario selection and user input
# ------------------------------------------------------------
st.subheader("1. Choose a scenario or create your own")

scenario = st.selectbox(
    "Sample input",
    ["Custom input"] + list(SAMPLES.keys()),
)

sample = SAMPLES.get(scenario, {})

with st.form("support_request_form"):
    col1, col2 = st.columns(2)

    with col1:
        customer_name = st.text_input(
            "Customer name",
            value=sample.get("customer_name", ""),
        )
        issue_category = st.selectbox(
            "Issue category",
            ["Order Status", "Refund", "Product Issue", "Account Access", "Other"],
            index=(
                ["Order Status", "Refund", "Product Issue", "Account Access", "Other"]
                .index(sample["issue_category"])
                if sample.get("issue_category") else 0
            ),
        )
        order_id = st.text_input(
            "Order ID (optional)",
            value=sample.get("order_id", ""),
        )

    with col2:
        tone_options = ["Professional", "Friendly", "Empathetic"]
        tone = st.selectbox(
            "Response tone",
            tone_options,
            index=(
                tone_options.index(sample["tone"])
                if sample.get("tone") else 0
            ),
        )
        max_output_tokens = st.slider(
            "Maximum output tokens",
            min_value=50,
            max_value=1200,
            value=350,
            step=50,
        )

    customer_message = st.text_area(
        "Customer message",
        value=sample.get("customer_message", ""),
        height=130,
        placeholder="Describe the customer's issue...",
    )

    submitted = st.form_submit_button(
        "Validate and stream response",
        type="primary",
    )


# ------------------------------------------------------------
# 7. Validate with Pydantic, then stream
# ------------------------------------------------------------
if submitted:
    try:
        # Pydantic validates types, required fields, lengths and allowed values.
        request_data = SupportRequest(
            customer_name=customer_name,
            issue_category=issue_category,
            customer_message=customer_message,
            order_id=order_id.strip() or None,
            tone=tone,
            max_output_tokens=max_output_tokens,
        )

        st.success("Pydantic validation passed.")
        with st.expander("Validated request object"):
            st.json(request_data.model_dump())

        st.subheader("2. Live streaming response")
        st.caption(
            "Text appears as the model generates it. "
            "This is streaming, not a single response shown after completion."
        )

        answer_placeholder = st.empty()
        status_placeholder = st.empty()

        with st.spinner("Connecting to the model..."):
            answer, usage = asyncio.run(
                run_pipeline(request_data, answer_placeholder)
            )

        status_placeholder.success("Generation completed.")

        st.subheader("3. Request metrics")
        col1, col2, col3 = st.columns(3)

        if usage:
            col1.metric("Input tokens", f"{usage.prompt_tokens:,}")
            col2.metric("Output tokens", f"{usage.completion_tokens:,}")
            col3.metric("Total tokens", f"{usage.total_tokens:,}")
        else:
            col1.metric("Input tokens", "Not returned")
            col2.metric("Output tokens", "Not returned")
            col3.metric("Total tokens", "Not returned")

        st.caption(
            "Streaming usage is available when the API returns the final "
            "usage chunk. Token metrics may be unavailable if the stream "
            "ends before that chunk."
        )

        st.download_button(
            "Download generated response",
            data=answer,
            file_name="support_response.txt",
            mime="text/plain",
        )

    except ValidationError as exc:
        st.error("Pydantic validation failed. Correct the fields below.")
        for error in exc.errors():
            field = " → ".join(str(part) for part in error["loc"])
            st.write(f"**{field}:** {error['msg']}")

    except Exception as exc:
        st.error(f"Request failed: {exc}")


# ------------------------------------------------------------
# 8. Teaching notes
# ------------------------------------------------------------
with st.expander("Notes: what is happening behind the UI?"):
    st.markdown(
        """
        **Pydantic**
        - Defines the expected shape of the request.
        - Checks required fields, string lengths, allowed categories and limits.
        - Rejects invalid input before spending money on an LLM call.

        **Async**
        - `AsyncOpenAI` provides a non-blocking API client.
        - `async def` defines coroutine functions.
        - `await` waits for asynchronous operations without blocking the
          event loop in the usual async application model.

        **Streaming**
        - `stream=True` asks the API to return incremental response chunks.
        - `async for` consumes those chunks as they arrive.
        - `delta.content` contains the newly generated text fragment.
        - The UI placeholder is updated repeatedly to reveal the answer live.

        **Important distinction**
        - Async and streaming are related but different.
        - Async describes how the application waits for I/O.
        - Streaming describes how the response is delivered incrementally.
        """
    )

st.divider()
st.caption(
    "Demo application | OpenAI API | AsyncOpenAI | Pydantic | Streamlit"
)
