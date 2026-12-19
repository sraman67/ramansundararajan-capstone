#retrieve previously generated answers saved in sqlite without calling the LLM again—and avoid unnecessary API costs.

import sqlite3

DB_FILE = "results.db"

def read_from_sqlite():

    connection = sqlite3.connect(DB_FILE)
    cursor = connection.cursor()

    cursor.execute("""
        SELECT id, question, answer, status
        FROM llm_results
    """)

    rows = cursor.fetchall()

    for row in rows:
        print("\n" + "=" * 60)
        print("ID:", row[0])
        print("Question:", row[1])
        print("Answer:", row[2])
        print("Status:", row[3])

    connection.close()


if __name__ == "__main__":
    read_from_sqlite()