# Async Pipeline v1

FastAPI question-answer service using OpenAI, with a Streamlit UI and SQLite result storage.

## Setup

From this folder, install dependencies and add your API key to `.env`:

```powershell
pip install fastapi uvicorn streamlit requests python-dotenv openai pydantic
```

```env
OPENAI_API_KEY=your-api-key
OPENAI_BASE_URL=
```

## Run

Start the API and UI in separate terminals:

```cmd to run
uvicorn api_v1:app --reload
```

```cmd to run
streamlit run fastapi_ui.py
```

The API is available at `http://127.0.0.1:8000`; interactive API docs are at `/docs`. The UI sends questions to `/ask`. Repeated questions reuse their saved answer from SQLite.

## CSV pipeline

Put questions in `questions.csv` under a `text` column, then run:

```powershell
python main.py
```

Results are stored in `results.db`; `python read.py` prints saved results. The pipeline checks saved question text and calls the LLM only for questions without a successful saved answer.
