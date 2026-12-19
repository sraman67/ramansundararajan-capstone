
import os
import streamlit as st
import tiktoken
from dotenv import load_dotenv
from openai import OpenAI

# --------------------------------------------------
# 1. Load environment variables
# --------------------------------------------------
load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = "gpt-4o-mini"

if not API_KEY:
    st.error("OPENAI_API_KEY not found. Please configure your .env file.")
    st.stop()

client = OpenAI(api_key=API_KEY)

# --------------------------------------------------
# 2. Model pricing (USD per 1 million tokens)
# --------------------------------------------------
INPUT_PRICE = 0.15
OUTPUT_PRICE = 0.60

# --------------------------------------------------
# 3. Tokenizer
# --------------------------------------------------
@st.cache_resource
def get_tokenizer():
    return tiktoken.encoding_for_model(MODEL)

encoding = get_tokenizer()


def count_tokens(text):
    """Count tokens in a text string."""
    return len(encoding.encode(text))


def calculate_cost(tokens, price_per_million):
    """Calculate token cost in USD."""
    return (tokens / 1_000_000) * price_per_million


# --------------------------------------------------
# 4. Streamlit UI
# --------------------------------------------------
st.set_page_config(
    page_title="LLM Token & Cost Monitor",
    page_icon="💰",
    layout="wide"
)

st.title("💰 LLM Token & Cost Monitor")

st.markdown(
    "Ask a question and monitor how many tokens the LLM "
    "consumes and how much each API call costs."
)

st.caption(
    f"Model: {MODEL} | Input: ${INPUT_PRICE}/1M tokens "
    f"| Output: ${OUTPUT_PRICE}/1M tokens"
)

# --------------------------------------------------
# 5. Initialize session state
# --------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "total_input_tokens" not in st.session_state:
    st.session_state.total_input_tokens = 0

if "total_output_tokens" not in st.session_state:
    st.session_state.total_output_tokens = 0

if "total_input_cost" not in st.session_state:
    st.session_state.total_input_cost = 0.0

if "total_output_cost" not in st.session_state:
    st.session_state.total_output_cost = 0.0

# --------------------------------------------------
# 6. Display previous chat messages
# --------------------------------------------------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --------------------------------------------------
# 7. Reset conversation
# --------------------------------------------------
if st.sidebar.button("Clear Conversation"):
    st.session_state.messages = []
    st.session_state.total_input_tokens = 0
    st.session_state.total_output_tokens = 0
    st.session_state.total_input_cost = 0.0
    st.session_state.total_output_cost = 0.0
    st.rerun()

# --------------------------------------------------
# 8. User input
# --------------------------------------------------
user_question = st.chat_input("Ask your question here...")

if user_question:

    # Display user question
    with st.chat_message("user"):
        st.markdown(user_question)

    # Add user question to conversation
    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    # --------------------------------------------------
    # 9. Estimate input tokens before API call
    # --------------------------------------------------
    input_text = " ".join(
        message["content"]
        for message in st.session_state.messages
    )

    estimated_input_tokens = count_tokens(input_text)

    st.info(
        f"Estimated input tokens before API call: "
        f"{estimated_input_tokens:,}"
    )

    # --------------------------------------------------
    # 10. Call GPT-4o-mini
    # --------------------------------------------------
    try:
        with st.chat_message("assistant"):

            with st.spinner("Calling GPT-4o-mini..."):

                response = client.chat.completions.create(
                    model=MODEL,
                    messages=st.session_state.messages,
                    temperature=0.7
                )

                answer = response.choices[0].message.content

                st.markdown(answer)

                # --------------------------------------------------
                # 11. Get actual token usage from API
                # --------------------------------------------------
                actual_input_tokens = response.usage.prompt_tokens
                actual_output_tokens = response.usage.completion_tokens
                actual_total_tokens = response.usage.total_tokens

                # --------------------------------------------------
                # 12. Calculate individual costs
                # --------------------------------------------------
                input_cost = calculate_cost(
                    actual_input_tokens,
                    INPUT_PRICE
                )

                output_cost = calculate_cost(
                    actual_output_tokens,
                    OUTPUT_PRICE
                )

                total_cost = input_cost + output_cost

                # --------------------------------------------------
                # 13. Update cumulative usage
                # --------------------------------------------------
                st.session_state.total_input_tokens += actual_input_tokens
                st.session_state.total_output_tokens += actual_output_tokens

                st.session_state.total_input_cost += input_cost
                st.session_state.total_output_cost += output_cost

                # Save assistant response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

                # --------------------------------------------------
                # 14. Display current API call metrics
                # --------------------------------------------------
                st.divider()
                st.subheader("Current API Call - Token & Cost Breakdown")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Input Tokens",
                        f"{actual_input_tokens:,}"
                    )
                    st.metric(
                        "Input Cost",
                        f"${input_cost:.8f}"
                    )

                with col2:
                    st.metric(
                        "Output Tokens",
                        f"{actual_output_tokens:,}"
                    )
                    st.metric(
                        "Output Cost",
                        f"${output_cost:.8f}"
                    )

                with col3:
                    st.metric(
                        "Total Tokens",
                        f"{actual_total_tokens:,}"
                    )
                    st.metric(
                        "Combined API Cost",
                        f"${total_cost:.8f}"
                    )

    except Exception as e:
        st.error(f"API Error: {str(e)}")

        # Remove failed user message so the next attempt
        # does not retain an unanswered message.
        if (
            st.session_state.messages
            and st.session_state.messages[-1]["role"] == "user"
        ):
            st.session_state.messages.pop()

# --------------------------------------------------
# 15. Cumulative conversation metrics
# --------------------------------------------------
st.divider()

st.header("📊 Cumulative Conversation Cost")

total_tokens = (
    st.session_state.total_input_tokens
    + st.session_state.total_output_tokens
)

total_cost = (
    st.session_state.total_input_cost
    + st.session_state.total_output_cost
)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Total Input Tokens",
        f"{st.session_state.total_input_tokens:,}"
    )

with col2:
    st.metric(
        "Total Output Tokens",
        f"{st.session_state.total_output_tokens:,}"
    )

with col3:
    st.metric(
        "Total Tokens",
        f"{total_tokens:,}"
    )

with col4:
    st.metric(
        "Total LLM Cost",
        f"${total_cost:.8f}"
    )

# --------------------------------------------------
# 16. Cost summary
# --------------------------------------------------
st.subheader("Cumulative Cost Breakdown")

st.write(
    f"Input Cost: **${st.session_state.total_input_cost:.8f}**"
)

st.write(
    f"Output Cost: **${st.session_state.total_output_cost:.8f}**"
)

st.success(
    f"Combined LLM API Cost: ${total_cost:.8f}"
)

st.caption(
    "Token usage is taken from the actual API response. "
    "Costs are calculated using the configured per-token rates."
)
