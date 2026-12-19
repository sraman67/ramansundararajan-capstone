
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

# Define the expected request structure
class QuestionRequest(BaseModel):
    question: str


# First GET endpoint
@app.get("/")
def home():
    return {"message": "Welcome to the AI API"}

# Health endpoint
@app.get("/health")
async def health():

    return {"status": "ok"}


# POST endpoint
@app.post("/ask")
def ask_question(request: QuestionRequest):

    question = request.question

    return {
        "question": question,
        "message": request.answer if hasattr(request, 'answer') else "Question received successfully!"
    }
