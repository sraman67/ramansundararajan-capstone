
from fastapi import FastAPI

if __package__:
    from .main import Answer, Question, call_llm
    from .question_cache import get_cached_answer, save_cached_answer
else:
    from main import Answer, Question, call_llm
    from question_cache import get_cached_answer, save_cached_answer

app = FastAPI(title="Capstone AI API")


# GET endpoint
@app.get("/")
async def home():

    return {
        "message": "Welcome to Capstone AI API"
    }


# Health endpoint
@app.get("/health")
async def health():

    return {"status": "ok"}


# POST endpoint
@app.post("/ask", response_model=Answer)
async def ask(question: Question) -> Answer:
    cached = get_cached_answer(question.question)
    if cached is not None:
        return Answer(content=cached)

    answer = await call_llm(question.question)
    save_cached_answer(question.question, answer.content)
    return answer
