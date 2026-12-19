"""Standalone FastAPI streaming demo; does not change api_v1.py or fastapi_ui.py."""

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse

if __package__:
    from .main import MODEL, Question, client
    from .question_cache import get_cached_answer, save_cached_answer
else:
    from main import MODEL, Question, client
    from question_cache import get_cached_answer, save_cached_answer


app = FastAPI(title="Streaming Demo")


@app.get("/", response_class=HTMLResponse)
async def home():
    return """
    <!doctype html>
    <html>
      <head>
        <meta charset="utf-8">
        <title>Streaming Demo</title>
        <style>
          body { max-width: 760px; margin: 3rem auto; padding: 0 1rem;
                 font: 16px system-ui, sans-serif; }
          textarea { box-sizing: border-box; width: 100%; min-height: 100px; }
          button { margin: 1rem 0; padding: .6rem 1rem; }
          pre { white-space: pre-wrap; font: inherit; }
        </style>
      </head>
      <body>
        <h1>FastAPI streaming demo</h1>
        <p>Submit a question and watch the answer arrive in chunks.</p>
        <textarea id="question" placeholder="Enter a question"></textarea>
        <br><button id="send">Generate answer</button>
        <pre id="answer"></pre>
        <script>
          document.querySelector("#send").addEventListener("click", async () => {
            const question = document.querySelector("#question").value.trim();
            const output = document.querySelector("#answer");
            output.textContent = "";
            if (!question) { output.textContent = "Enter a question first."; return; }

            try {
              output.textContent = "Generating...";
              const response = await fetch("/stream", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ question })
              });
              if (!response.ok) throw new Error(await response.text());

              const reader = response.body.getReader();
              const decoder = new TextDecoder();
              let receivedText = false;
              while (true) {
                const { value, done } = await reader.read();
                if (done) break;
                const text = decoder.decode(value, { stream: true });
                if (text) {
                  if (!receivedText) output.textContent = "";
                  receivedText = true;
                  output.textContent += text;
                }
              }
              const finalText = decoder.decode();
              if (finalText) {
                if (!receivedText) output.textContent = "";
                receivedText = true;
                output.textContent += finalText;
              }
              if (!receivedText) output.textContent = "No response text was received.";
            } catch (error) {
              output.textContent = "Request failed: " + error.message;
            }
          });
        </script>
      </body>
    </html>
    """


async def answer_chunks(question: str):
    complete_answer = []
    try:
        cached_answer = get_cached_answer(question)
        if cached_answer is not None:
            yield cached_answer
            return

        stream = await client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": question}],
            stream=True,
        )

        async for chunk in stream:
            # Some chunks contain only metadata and have no choices.
            if not chunk.choices:
                continue

            text = chunk.choices[0].delta.content
            if text:
                complete_answer.append(text)
                yield text

        if complete_answer:
            save_cached_answer(question, "".join(complete_answer))
    except Exception as error:
        # The HTTP response has started by the time generation runs, so return
        # the error in the stream for the demo page to display.
        yield f"\n\n[Error generating response: {error}]"


@app.post("/stream")
async def stream_answer(request: Question):
    return StreamingResponse(
        answer_chunks(request.question),
        media_type="text/plain; charset=utf-8",
    )
