import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/ask"

st.set_page_config(
    page_title="Capstone AI Assistant",
    page_icon="🤖"
)

st.title("Capstone AI Assistant")

st.caption("Ask a question and receive an AI-generated answer.")

question = st.text_input(
    "Enter your question"
)

if st.button("Generate Answer"):

    if not question.strip():

        st.warning("Please enter a question.")

    else:

        st.subheader("AI Response")

        placeholder = st.empty()
        answer = ""

        try:

            with requests.post(
                API_URL,
                json={"question": question},
                timeout=(5, 120)
            ) as response:
                response.raise_for_status()
                answer = response.json()["message"]
                placeholder.markdown(answer)

        except requests.RequestException as error:

            st.error(f"API request failed: {error}")