
import os
import re
import streamlit as st
import tiktoken
from dotenv import load_dotenv
from openai import OpenAI

# ==========================================================
# 1. CONFIGURATION
# ==========================================================

load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = "gpt-4o-mini"

# USD per million tokens - update when pricing changes
INPUT_PRICE = 0.15
OUTPUT_PRICE = 0.60

if not API_KEY:
    st.error("OPENAI_API_KEY missing in .env file")
    st.stop()

client = OpenAI(api_key=API_KEY)


@st.cache_resource
def load_tokenizer():
    return tiktoken.encoding_for_model(MODEL)


encoding = load_tokenizer()


# ==========================================================
# 2. TOKEN AND COST FUNCTIONS
# ==========================================================

def count_tokens(text):
    return len(encoding.encode(text))


def calculate_cost(input_tokens, output_tokens):
    input_cost = (input_tokens / 1_000_000) * INPUT_PRICE
    output_cost = (output_tokens / 1_000_000) * OUTPUT_PRICE

    return {
        "input_cost": input_cost,
        "output_cost": output_cost,
        "total_cost": input_cost + output_cost
    }


# ==========================================================
# 3. PROMPT OPTIMIZATION FUNCTIONS
# ==========================================================

def clean_text(text):
    """Remove unnecessary whitespace and blank lines."""

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)

    return text.strip()


def remove_duplicate_lines(text):
    """Remove repeated exact lines while preserving order."""

    seen = set()
    result = []

    for line in text.splitlines():
        normalized = line.strip()

        if not normalized:
            continue

        if normalized not in seen:
            seen.add(normalized)
            result.append(normalized)

    return "\n".join(result)


def optimize_prompt(prompt, context, max_context_tokens,
                    use_cleaning, use_deduplication):

    optimized_prompt = prompt
    optimized_context = context

    if use_cleaning:
        optimized_prompt = clean_text(optimized_prompt)
        optimized_context = clean_text(optimized_context)

    if use_deduplication:
        optimized_prompt = remove_duplicate_lines(
            optimized_prompt
        )
        optimized_context = remove_duplicate_lines(
            optimized_context
        )

    # Apply token budget only to supporting context.
    # Preserve the actual task/instructions.
    context_tokens = encoding.encode(optimized_context)

    if max_context_tokens >= 0:
        context_tokens = context_tokens[:max_context_tokens]

    optimized_context = encoding.decode(context_tokens)

    return optimized_prompt, optimized_context


# ==========================================================
# 4. OPENAI API CALL
# ==========================================================

def call_llm(prompt, context, max_output_tokens):

    messages = [
        {
            "role": "system",
            "content": "Answer the user's request accurately and clearly."
        },
        {
            "role": "user",
            "content": f"""
TASK:
{prompt}

SUPPORTING CONTEXT:
{context}
"""
        }
    ]

    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0.2,
        max_completion_tokens=max_output_tokens
    )

    answer = response.choices[0].message.content or ""

    usage = response.usage

    return {
        "answer": answer,
        "input_tokens": usage.prompt_tokens,
        "output_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "cost": calculate_cost(
            usage.prompt_tokens,
            usage.completion_tokens
        )
    }


# ==========================================================
# 5. SAMPLE DATASET
# ==========================================================

SAMPLES = {

    "Customer Support - Order Status": {
        "prompt": """
        Analyze the customer query and provide a helpful response.
        Be professional and concise.
        Do not make assumptions.
        Provide a helpful response.
        Be professional and concise.
        """,
        "context": """
        Customer Name: Rahul
        Order ID: ORD1001
        Order Status: Shipped
        Expected Delivery: 15 December
        Courier: BlueDart

        Customer Name: Rahul
        Order ID: ORD1001
        Order Status: Shipped
        Expected Delivery: 15 December
        Courier: BlueDart

        Additional Information:
        The customer wants to know when the package will arrive.
        """,
    },

    "Data Engineering - SQL Analysis": {
        "prompt": """
        Analyze the following SQL query.
        Explain what it does.
        Identify performance issues.
        Suggest optimization.
        Keep the response practical.
        Explain what it does.
        Identify performance issues.
        """,
        "context": """
        SELECT customer_id, COUNT(*)
        FROM orders
        GROUP BY customer_id;

        Database: PostgreSQL
        Table: orders
        Approximate Rows: 10 million
        Index: customer_id

        Database: PostgreSQL
        Table: orders
        Approximate Rows: 10 million
        Index: customer_id

        The query is used in a daily reporting pipeline.
        """,
    },

    "Business Analysis - Sales Summary": {
        "prompt": """
        Analyze the sales data.
        Identify trends and provide three business insights.
        Keep the answer concise and actionable.
        Identify trends and provide three business insights.
        """,
        "context": """
        Q1 Sales: 100000
        Q2 Sales: 125000
        Q3 Sales: 110000
        Q4 Sales: 150000

        Q1 Sales: 100000
        Q2 Sales: 125000
        Q3 Sales: 110000
        Q4 Sales: 150000

        Region: North
        Product Category: Electronics
        Currency: USD

        Historical data is provided for quarterly comparison.
        """,
    },

    "RAG - Document Question Answering": {
        "prompt": """
        Answer the question using only the supplied context.
        If information is missing, say that it is unavailable.
        Keep the answer concise.
        Answer the question using only the supplied context.
        """,
        "context": """
        Document: Employee Leave Policy

        Annual Leave: 20 days
        Sick Leave: 10 days
        Carry Forward: Maximum 5 days
        Approval: Manager approval required

        Annual Leave: 20 days
        Sick Leave: 10 days
        Carry Forward: Maximum 5 days
        Approval: Manager approval required

        Policy applies to full-time employees.
        """,
    }
}


# ==========================================================
# 6. STREAMLIT UI
# ==========================================================

st.set_page_config(
    page_title="LLM Cost Optimization Lab",
    page_icon="🚀",
    layout="wide"
)

st.title("🚀 LLM Cost Optimization Playground")

st.markdown("""
Experiment with prompt optimization, context reduction and output
token limits. Compare the actual token consumption and API cost
before and after optimization.
""")

st.caption(
    f"Model: {MODEL} | Input: ${INPUT_PRICE}/1M tokens "
    f"| Output: ${OUTPUT_PRICE}/1M tokens"
)

st.divider()


# ==========================================================
# 7. INPUT SELECTION
# ==========================================================

st.subheader("Step 1: Choose a test scenario")

selected_sample = st.selectbox(
    "Select sample input",
    ["Custom Input"] + list(SAMPLES.keys())
)

if selected_sample == "Custom Input":
    default_prompt = ""
    default_context = ""
else:
    default_prompt = SAMPLES[selected_sample]["prompt"]
    default_context = SAMPLES[selected_sample]["context"]


prompt = st.text_area(
    "Task / User Prompt",
    value=default_prompt,
    height=140,
    help="Enter the actual task or instruction for the LLM."
)

context = st.text_area(
    "Supporting Context",
    value=default_context,
    height=200,
    help="Enter documents, data or additional information."
)


# ==========================================================
# 8. OPTIMIZATION CONTROLS
# ==========================================================

st.divider()

st.subheader("Step 2: Configure optimization techniques")

col1, col2 = st.columns(2)

with col1:

    st.markdown("**Prompt and context optimization**")

    use_cleaning = st.checkbox(
        "Remove unnecessary whitespace",
        value=True
    )

    use_deduplication = st.checkbox(
        "Remove duplicate lines",
        value=True
    )

    context_budget = st.slider(
        "Maximum supporting context tokens",
        min_value=100,
        max_value=5000,
        value=1500,
        step=100
    )

with col2:

    st.markdown("**Output optimization**")

    baseline_output_limit = st.number_input(
        "Baseline maximum output tokens",
        min_value=50,
        max_value=4000,
        value=1000,
        step=50
    )

    optimized_output_limit = st.number_input(
        "Optimized maximum output tokens",
        min_value=50,
        max_value=4000,
        value=300,
        step=50
    )

    st.caption(
        "A smaller output limit can reduce cost but may truncate "
        "answers. Choose based on the task."
    )


# ==========================================================
# 9. TOKEN ESTIMATION
# ==========================================================

baseline_payload = (
    "Answer the user's request accurately and clearly.\n"
    + prompt + "\n" + context
)

optimized_prompt, optimized_context = optimize_prompt(
    prompt,
    context,
    context_budget,
    use_cleaning,
    use_deduplication
)

optimized_payload = (
    "Answer the user's request accurately and clearly.\n"
    + optimized_prompt + "\n" + optimized_context
)

baseline_estimate = count_tokens(baseline_payload)
optimized_estimate = count_tokens(optimized_payload)

estimated_savings = (
    (baseline_estimate - optimized_estimate)
    / baseline_estimate * 100
    if baseline_estimate else 0
)

st.divider()

st.subheader("Step 3: Estimated token comparison")

c1, c2, c3 = st.columns(3)

c1.metric("Baseline estimated tokens", f"{baseline_estimate:,}")
c2.metric("Optimized estimated tokens", f"{optimized_estimate:,}")
c3.metric("Estimated input reduction", f"{estimated_savings:.2f}%")

with st.expander("Inspect optimized prompt and context"):
    st.markdown("**Optimized task prompt**")
    st.code(optimized_prompt or "(Empty)")
    st.markdown("**Optimized supporting context**")
    st.code(optimized_context or "(Empty)")


# ==========================================================
# 10. RUN BASELINE AND OPTIMIZED CALLS
# ==========================================================

st.divider()

st.subheader("Step 4: Execute comparison")

st.warning(
    "This experiment makes two separate API calls. "
    "Both calls incur real API charges."
)

if st.button("Run Baseline vs Optimized", type="primary"):

    if not prompt.strip():
        st.error("Please enter a task prompt.")
        st.stop()

    try:
        with st.spinner("Running baseline and optimized LLM calls..."):

            # Baseline call
            baseline = call_llm(
                prompt,
                context,
                int(baseline_output_limit)
            )

            # Optimized call
            optimized = call_llm(
                optimized_prompt,
                optimized_context,
                int(optimized_output_limit)
            )

            st.session_state["baseline_result"] = baseline
            st.session_state["optimized_result"] = optimized

    except Exception as e:
        st.error(f"API Error: {str(e)}")
        st.stop()


# ==========================================================
# 11. RESULTS
# ==========================================================

if (
    "baseline_result" in st.session_state
    and "optimized_result" in st.session_state
):

    baseline = st.session_state["baseline_result"]
    optimized = st.session_state["optimized_result"]

    st.divider()
    st.header("📊 Actual LLM Cost Comparison")

    bcost = baseline["cost"]["total_cost"]
    ocost = optimized["cost"]["total_cost"]

    savings = bcost - ocost

    savings_percent = (
        (savings / bcost) * 100 if bcost > 0 else 0
    )

    # ----------------------------------------------
    # Actual metrics comparison
    # ----------------------------------------------

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Baseline Total Tokens",
        f"{baseline['total_tokens']:,}"
    )

    col2.metric(
        "Optimized Total Tokens",
        f"{optimized['total_tokens']:,}"
    )

    if baseline["total_tokens"]:
        token_reduction = (
            (baseline["total_tokens"] - optimized["total_tokens"])
            / baseline["total_tokens"] * 100
        )
        token_reduction_label = f"{token_reduction:.2f}%"
    else:
        token_reduction_label = "N/A"

    col3.metric("Actual Token Reduction", token_reduction_label)

    st.markdown("### Input and Output Cost Breakdown")

    comparison = {
        "Baseline": baseline,
        "Optimized": optimized
    }

    for name, result in comparison.items():

        with st.expander(f"{name} API usage", expanded=True):

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Input Tokens",
                f"{result['input_tokens']:,}"
            )

            c2.metric(
                "Output Tokens",
                f"{result['output_tokens']:,}"
            )

            c3.metric(
                "Total Tokens",
                f"{result['total_tokens']:,}"
            )

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Input Cost",
                f"${result['cost']['input_cost']:.8f}"
            )

            c2.metric(
                "Output Cost",
                f"${result['cost']['output_cost']:.8f}"
            )

            c3.metric(
                "Combined LLM Cost",
                f"${result['cost']['total_cost']:.8f}"
            )

            st.markdown("**LLM Response**")
            st.write(result["answer"])

    # ----------------------------------------------
    # Savings
    # ----------------------------------------------

    st.divider()
    st.subheader("💰 Cost Optimization Results")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Baseline Cost",
        f"${bcost:.8f}"
    )

    c2.metric(
        "Optimized Cost",
        f"${ocost:.8f}"
    )

    c3.metric(
        "Cost Savings",
        f"${savings:.8f}",
        delta=f"{savings_percent:.2f}%"
    )

    st.success(
        f"Optimization reduced the API cost by "
        f"{savings_percent:.2f}% for this comparison."
        if savings > 0
        else "The optimized call did not produce a cost saving. "
             "Review the output quality and optimization settings."
    )

    # ----------------------------------------------
    # Detailed comparison table
    # ----------------------------------------------

    st.subheader("Side-by-side Comparison")

    import pandas as pd

    comparison_df = pd.DataFrame({
        "Metric": [
            "Input Tokens",
            "Output Tokens",
            "Total Tokens",
            "Input Cost ($)",
            "Output Cost ($)",
            "Total Cost ($)"
        ],
        "Baseline": [
            baseline["input_tokens"],
            baseline["output_tokens"],
            baseline["total_tokens"],
            baseline["cost"]["input_cost"],
            baseline["cost"]["output_cost"],
            bcost
        ],
        "Optimized": [
            optimized["input_tokens"],
            optimized["output_tokens"],
            optimized["total_tokens"],
            optimized["cost"]["input_cost"],
            optimized["cost"]["output_cost"],
            ocost
        ]
    })

    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Actual usage comes from the OpenAI API response. "
        "Input token estimates are approximate. "
        "The comparison uses two independent requests, so response "
        "length and content can differ."
    )

    if st.button("Clear Results"):
        st.session_state.pop("baseline_result", None)
        st.session_state.pop("optimized_result", None)
        st.rerun()
