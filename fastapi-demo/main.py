from async_pipeline.api import QuestionRequest
from fastapi import FastAPI
app = FastAPI()
@app.get("/")
def read_root():
    return {"message": "Hello FastAPI"}
@app.get("/users")
def get_users():
    return [
        {"id":1,"name":"Alice"},
        {"id":2,"name":"Bob"}
    ]

@app.post("/ask")
def ask_question(request: QuestionRequest):
    return {
        "question": request.question,
        "message": request.answer if hasattr(request, 'answer') else "Question received successfully!"
    }