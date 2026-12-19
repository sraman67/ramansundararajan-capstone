import asyncio
from collections.abc import AsyncIterator

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field


class Question(BaseModel):
    question: str = Field(min_length=1)


class Answer(BaseModel):
    content: str
    cost_usd: float
    retries: int


app = FastAPI(title="Demo API", version="1.0.0")


@app.get("/")
async def root():
    return {"message": "Demo API is running", "docs": "/docs"}


async def stand_in_model(question: str) -> str:
    await asyncio.sleep(0.3)
    return "RAG retrieves passages from your documents and gives them to the model."


async def words(text: str) -> AsyncIterator[str]:
    for index, word in enumerate(text.split(" ")):
        yield word if index == 0 else " " + word
        await asyncio.sleep(0.05)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/ask_batched", response_model=Answer)
async def ask_batched(question: Question) -> Answer:
    text = await stand_in_model(question.question)
    return Answer(content=text, cost_usd=0.0, retries=0)


@app.post("/ask")
async def ask(question: Question):
    text = await stand_in_model(question.question)
    return StreamingResponse(words(text), media_type="text/plain")
