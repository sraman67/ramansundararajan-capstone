from typing import Annotated

from fastapi import FastAPI
from pydantic import BaseModel, StringConstraints

app = FastAPI()


class QuestionRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=5)]


@app.post("/ask")
def ask_question(request: QuestionRequest):
    return {
        "question": request.question,
        "message": "Question received successfully!",
    }