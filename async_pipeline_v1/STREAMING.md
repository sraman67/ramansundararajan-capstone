# Streaming responses

Streaming sends an answer to the client in pieces as the model generates it. The UI can show the beginning of the answer without waiting for the full response.

## Current behavior

The current `/ask` endpoint waits for `call_llm()` to finish and then returns one JSON response:

```json
{"content":"The complete answer","cost_usd":0.0001,"retries":0}
```

The Streamlit UI also waits for this complete response before displaying it. The fact that the API function is `async` does not make its response stream.

## What a streaming endpoint does

FastAPI can return an async generator with `StreamingResponse`. The generator yields text chunks as they arrive:

```python
from fastapi.responses import StreamingResponse


async def answer_chunks(question: str):
    stream = await client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": question}],
        stream=True,
    )

    async for chunk in stream:
        text = chunk.choices[0].delta.content
        if text:
            yield text


@app.post("/ask/stream")
async def ask_stream(question: Question):
    return StreamingResponse(
        answer_chunks(question.question),
        media_type="text/plain; charset=utf-8",
    )
```

The client must read the response as a stream and append each received chunk to the displayed answer. A normal JSON request reads the response only after it is complete.

## Cache behavior

A cached answer is already complete, so it can be returned as one chunk. To keep one endpoint contract, the streaming endpoint can check the question cache first and yield the cached text, or stream newly generated text and save the assembled answer after generation. Streaming and caching need to be wired together deliberately; the current `/ask` endpoint remains non-streaming.

To support streaming in this project, both `api_v1.py` and `fastapi_ui.py` need corresponding changes.
