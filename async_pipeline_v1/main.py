
import os
import csv
import json
import time
import asyncio
import logging
import sqlite3

from datetime import datetime, timezone
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from openai import (
    AsyncOpenAI,
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
    InternalServerError,
)

if __package__:
    from .question_cache import get_cached_answer, save_cached_answer
else:
    from question_cache import get_cached_answer, save_cached_answer

# ------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------

load_dotenv()

client = AsyncOpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    max_retries=0
)

MODEL = "gpt-4o-mini"
BATCH_SIZE = 3
MAX_RETRIES = 3

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILE = os.path.join(BASE_DIR, "questions.csv")
DB_FILE = os.path.join(BASE_DIR, "results.db")


# ------------------------------------------------
# 2. PYDANTIC MODELS
# ------------------------------------------------

class Question(BaseModel):
    question: str = Field(..., min_length=1)


class Answer(BaseModel):
    content: str
    cost_usd: float = 0.0001
    retries: int = 0


# ------------------------------------------------
# 3. JSON LOGGING
# ------------------------------------------------

logging.basicConfig(
    filename="pipeline.log",
    level=logging.INFO,
    format="%(message)s"
)

logger = logging.getLogger("llm_pipeline")


def log_event(event, **details):

    logger.info(json.dumps({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": event,
        **details
    }))


# ------------------------------------------------
# 4. CORE LLM FUNCTION
# ------------------------------------------------

async def call_llm(question: str) -> Answer:

    for attempt in range(1, MAX_RETRIES + 1):

        try:
            start = time.perf_counter()

            response = await client.chat.completions.create(
                model=MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": question
                    }
                ]
            )

            content = response.choices[0].message.content or ""

            duration = round(
                time.perf_counter() - start, 2
            )

            log_event(
                "llm_success",
                model=MODEL,
                attempt=attempt,
                duration_seconds=duration
            )

            return Answer(
                content=content,
                cost_usd=0.0001,  # Placeholder for teaching
                retries=attempt - 1
            )

        except (
            RateLimitError,
            APIConnectionError,
            APITimeoutError,
            InternalServerError
        ) as error:

            log_event(
                "llm_retry",
                attempt=attempt,
                error=str(error)
            )

            if attempt == MAX_RETRIES:
                raise

            await asyncio.sleep(2 ** (attempt - 1))


# ------------------------------------------------
# 5. CSV READING
# ------------------------------------------------

def read_questions():

    questions = []

    with open(CSV_FILE, "r", encoding="utf-8") as file:

        reader = csv.DictReader(file)

        for index, row in enumerate(reader, start=1):

            question = (row.get("text") or "").strip()

            if question:
                questions.append({
                    "id": str(index),
                    "question": question
                })

    return questions


# ------------------------------------------------
# 6. SQLITE
# ------------------------------------------------

def initialize_db():

    with sqlite3.connect(DB_FILE) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS llm_results (
                id TEXT PRIMARY KEY,
                question TEXT,
                answer TEXT,
                status TEXT,
                created_at TEXT
            )
        """)


def save_to_sqlite(results):

    with sqlite3.connect(DB_FILE) as conn:

        for result in results:

            conn.execute("""
                INSERT OR REPLACE INTO llm_results
                (id, question, answer, status, created_at)
                VALUES (?, ?, ?, ?, ?)
            """, (
                result["id"],
                result["question"],
                result["answer"],
                result["status"],
                datetime.now(timezone.utc).isoformat()
            ))

    log_event("database_saved", records=len(results))


def get_saved_results():

    initialize_db()

    with sqlite3.connect(DB_FILE) as conn:

        conn.row_factory = sqlite3.Row

        rows = conn.execute("""
            SELECT id, question, answer, status, created_at
            FROM llm_results
        """).fetchall()

    return [dict(row) for row in rows]


# ------------------------------------------------
# 7. BATCH PROCESSING
# ------------------------------------------------

async def process_question(item):

    try:

        result = await call_llm(item["question"])

        return {
            "id": item["id"],
            "question": item["question"],
            "answer": result.content,
            "status": "success"
        }

    except Exception as error:

        log_event(
            "question_failed",
            question_id=item["id"],
            error=str(error)
        )

        return {
            "id": item["id"],
            "question": item["question"],
            "answer": None,
            "status": "failed"
        }


async def process_csv():

    initialize_db()

    questions = read_questions()

    cached_answers = {}
    pending = []
    queued_questions = set()

    for item in questions:
        cached = get_cached_answer(item["question"], DB_FILE)
        if cached is not None:
            cached_answers[item["question"]] = cached
        elif item["question"] not in queued_questions:
            pending.append(item)
            queued_questions.add(item["question"])

    newly_processed = []

    for start in range(0, len(pending), BATCH_SIZE):
        batch = pending[start:start + BATCH_SIZE]

        tasks = [
            process_question(item)
            for item in batch
        ]

        results = await asyncio.gather(*tasks)

        successful = [result for result in results if result["status"] == "success"]
        if successful:
            save_to_sqlite(successful)
            for result in successful:
                save_cached_answer(result["question"], result["answer"], DB_FILE)

        newly_processed.extend(results)

    generated_answers = {
        result["question"]: result["answer"]
        for result in newly_processed
        if result["status"] == "success"
    }
    all_results = [
        {
            "id": item["id"],
            "question": item["question"],
            "answer": cached_answers.get(
                item["question"], generated_answers.get(item["question"])
            ),
            "status": "cached" if item["question"] in cached_answers else (
                "success" if item["question"] in generated_answers else "failed"
            ),
        }
        for item in questions
    ]

    return {
        "total_questions": len(questions),
        "reused_from_db": sum(
            item["question"] in cached_answers for item in questions
        ),
        "newly_processed": len(newly_processed),
        "results": all_results
    }


# ------------------------------------------------
# 8. SCRIPT ENTRY POINT
# ------------------------------------------------

if __name__ == "__main__":

    async def run_pipeline():

        result = await process_csv()

        print(json.dumps(result, indent=2))

    asyncio.run(run_pipeline())
