"""Streamlit UI for the FastAPI question-answer endpoint.

From the async_pipeline_v1 folder, run the API and UI in separate terminals:
    uvicorn api_v1:app --reload
    streamlit run fastapi_ui.py
"""

import requests
import streamlit as st


st.set_page_config(
    page_title="Capstone AI Assistant",
    page_icon=":material/chat:",
)

st.title("Capstone AI Assistant")
st.caption("Ask a question and receive an AI-generated answer.")

api_url = st.sidebar.text_input(
    "FastAPI endpoint",
    value="http://127.0.0.1:8000/ask",
    help="The backend endpoint that accepts a JSON question.",
)

with st.form("question_form"):
    question = st.text_area("Your question", placeholder="Type a question...")
    submitted = st.form_submit_button("Generate answer", type="primary")

if submitted:
    cleaned_question = question.strip()

    if not cleaned_question:
        st.warning("Enter a question first.")
    else:
        try:
            with st.spinner("Generating answer..."):
                response = requests.post(
                    api_url.strip(),
                    json={"question": cleaned_question},
                    timeout=(5, 120),
                )
                response.raise_for_status()
                payload = response.json()

            # async_pipeline_v1 returns an Answer Pydantic model whose text is
            # in `content`. The fallback also supports simple APIs returning
            # an `answer` or `message` field.
            answer = (
                payload.get("content")
                or payload.get("answer")
                or payload.get("message")
            ) if isinstance(payload, dict) else None

            if answer:
                st.subheader("Answer")
                st.markdown(answer)
            else:
                st.error("The API response did not contain answer text.")
                st.json(payload)

        except requests.exceptions.Timeout:
            st.error("The API took too long to respond. Please try again.")
        except requests.exceptions.ConnectionError:
            st.error(
                "Could not connect to the API. Check that FastAPI is running "
                "and that the endpoint URL is correct."
            )
        except requests.exceptions.HTTPError as error:
            st.error(f"The API returned an error: {error}")
            if error.response is not None:
                st.code(error.response.text)
        except requests.exceptions.RequestException as error:
            st.error(f"Request failed: {error}")
        except ValueError:
            st.error("The API response was not valid JSON.")

