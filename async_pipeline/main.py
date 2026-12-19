
import os
import csv
import json
import time
import asyncio
import logging
import sqlite3

from datetime import datetime, timezone
from dotenv import load_dotenv
from openai import (
    AsyncOpenAI,
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
    InternalServerError,
)

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

load_dotenv()

client = AsyncOpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    max_retries=0  # We will implement our own retry logic
)

MODEL = "gpt-4o-mini"
BATCH_SIZE = 3
MAX_RETRIES = 3
CSV_FILE = "questions.csv"
DB_FILE = "results.db"


# --------------------------------------------------
# 2. JSON LOGGING
# --------------------------------------------------

logging.basicConfig(
    filename="pipeline.log",
    level=logging.INFO,
    format="%(message)s"
)

logger = logging.getLogger("llm_pipeline")


def log_event(event, **details):
    log_data = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": event,
        **details
    }

    logger.info(json.dumps(log_data))


# --------------------------------------------------
# 3. READ QUESTIONS FROM CSV
# --------------------------------------------------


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

    print(f"Loaded {len(questions)} questions")

    return questions



# --------------------------------------------------
# 4. CALL LLM WITH RETRY
# --------------------------------------------------

async def call_llm(question):

    for attempt in range(1, MAX_RETRIES + 1):

        try:
            start_time = time.perf_counter()

            response = await client.chat.completions.create(
                model=MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": question
                    }
                ]
            )

            answer = response.choices[0].message.content

            duration = round(
                time.perf_counter() - start_time, 2
            )

            log_event(
                "llm_success",
                question=question,
                attempt=attempt,
                duration_seconds=duration
            )

            return answer

        except (
            RateLimitError,
            APIConnectionError,
            APITimeoutError,
            InternalServerError,
        ) as error:

            log_event(
                "llm_retry",
                attempt=attempt,
                error=str(error)
            )

            if attempt == MAX_RETRIES:
                raise

            # Exponential backoff: 1, 2, 4 seconds
            await asyncio.sleep(2 ** (attempt - 1))


# --------------------------------------------------
# 5. PROCESS ONE QUESTION
# --------------------------------------------------

async def process_question(item):

    try:
        answer = await call_llm(item["question"])

        return {
            "id": item["id"],
            "question": item["question"],
            "answer": answer,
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


# --------------------------------------------------
# 6. SAVE RESULTS TO SQLITE
# --------------------------------------------------

def save_to_sqlite(results):

    connection = sqlite3.connect(DB_FILE)
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS llm_results (
            id TEXT PRIMARY KEY,
            question TEXT,
            answer TEXT,
            status TEXT,
            created_at TEXT
        )
    """)

    for result in results:

        cursor.execute("""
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

    connection.commit()
    connection.close()

    log_event(
        "database_saved",
        records=len(results)
    )


# --------------------------------------------------
# 7. PROCESS QUESTIONS IN PARALLEL BATCHES
# --------------------------------------------------

async def main():

    questions = read_questions()

    total = len(questions)

    for start in range(0, total, BATCH_SIZE):

        batch = questions[start:start + BATCH_SIZE]

        print(f"\nProcessing batch: {start // BATCH_SIZE + 1}")

        # Run questions in this batch concurrently
        tasks = [
            process_question(item)
            for item in batch
        ]

        results = await asyncio.gather(*tasks)

        # Persist each batch before moving to the next
        save_to_sqlite(results)

        print(f"Completed {len(results)} questions")

    log_event(
        "pipeline_completed",
        total_questions=total
    )

    print("\nPipeline completed!")


# --------------------------------------------------
# 8. APPLICATION ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    asyncio.run(main())
