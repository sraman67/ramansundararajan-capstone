# Week 6 Day 1 RAG runner

The notebook's policy corpus and shared functions remain in `wk06_helpers.py`.
These files make the Day 1 pipeline runnable from a terminal and a local web page:

- `wk06_day1_naive_rag_build.py` runs one CLI prompt and prints retrieved chunks, token use, and latency.
- `wk06_rag_settings_app.py` lets you adjust chunking, Top-K, models, temperature, and the system prompt, then inspect each prompt's retrieved chunks and metrics.

From the repository root, create an isolated environment, install the Week 6 dependencies,
and provide an OpenAI API key:

```bash
python3 -m venv week6/.venv
week6/.venv/bin/python -m pip install -r week6/requirements-dev.txt
export OPENAI_API_KEY="..."
```

Run a CLI question:

```bash
week6/.venv/bin/python "week6/Demo Files/wk06_day1_naive_rag_build.py" --query "How many sick days do I get?"
```

Run the local, no-API unit tests:

```bash
week6/.venv/bin/python -m unittest discover -s "week6/Demo Files" -p "test_*.py"
```

Launch the local web page:

```bash
week6/.venv/bin/streamlit run "week6/Demo Files/wk06_rag_settings_app.py"
```

The existing `demo_embeddings.json` is reused when its model, corpus, and default
500/50 character-chunk settings match. Other index configurations are cached under
`.rag_indexes/`. Building an uncached index and submitting a prompt make API calls
that may incur charges. The displayed cost is an estimate based on rates in
`wk06_helpers.py`.
