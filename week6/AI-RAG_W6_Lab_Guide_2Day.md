# Week 6 — Lab Guide (2-Day)

**Naive RAG from Scratch + First KPI Snapshot**
Phase 2 · RAG Engineering · Week 1 of Phase 2

**Companion files:** deck `AI-RAG_W6_Deck_2Day.pptx` (78 slides) · notebooks `wk06_day1_naive_rag_build.ipynb` and `wk06_day2_rag_knobs_kpis.ipynb` · helper `wk06_helpers.py` · plus `wk05_helpers.py` from Week 5

---

## What you'll be able to do by the end of this lab

1. Say when RAG is the right architecture, and when long-context, fine-tuning or a database query is better — and back it with a measured long-context comparison.
2. Build naive RAG in plain Python: chunk, embed, retrieve with cosine similarity, build a grounded prompt, generate.
3. Measure the effect of four knobs — chunk size, K, embedding model, system prompt — on the same golden set.
4. Diagnose five classic failures and name the stage that broke, from evidence: where the right document ranked, free checks on refusals and citations, and a long-context probe.
5. Turn your capstone's `/ask_batched` into a RAG endpoint that returns real chunk ids as `sources`.
6. Publish your first **KPI snapshot** (`docs/kpi/wk6-snapshot.md`) from your 20-entry golden set and the W5 judge.

## How this week is organised

Every demo runs in a **Jupyter notebook — one per day**. The only Python files are `wk06_helpers.py` (imported by both notebooks) and `wk05_helpers.py` (the Week 5 judge, imported by Day 2). The one exception is your capstone **FastAPI service**: this week you add one module to it, `src/rag/naive_rag.py`, because a web server can't import code from a notebook. The full file is in Step 1c below.

| When | In class | Your lab work | Time |
|---|---|---|---|
| **Day 1** (Sat) | Live build: Day 1 notebook §1–§12, typed together | — | 75 min |
| **Saturday evening** | — | **Step 1** Wire your repo: corpus, golden `sources`, `naive_rag.py`, `/ask_batched` | ~60 min |
| **Day 2** (Sun) | Day 2 notebook §1–§8 inside the concept blocks; **Step 2** and the start of **Step 3** | Steps 2–3 | 25 min |
| **Sunday evening** | — | Finish **Step 3** (3d recommended) · **Step 4** limits, ADR, API check · take-home sweep | ~2 h 40 |

**API spend:** under $1 per learner for the weekend. The Day 1 notebook costs about $0.01; Day 2 §1–§8 about $0.20; your capstone golden run (§9c, 20 answers + 20 `gpt-4o` judge calls) $0.20–0.40; the recommended long-context probe (§9d) $0.05–0.30; the take-home sweep about $0.01. Both notebooks print running totals.

**If you must cut something,** this is the priority order: Step 1 → Step 2 → Step 3 (3a–3c) → Step 4 → take-home → Step 3d. Steps 1–4 are required by Friday; Step 3d is recommended.

**Lab time:** Step 1 ~60 min · Step 2 ~10 · Step 3 ~40 (+ 3d ~15, recommended) · Step 4 ~35 — about 2 h 25 required, 2 h 40 with 3d. The take-home (~60 min) is separate.

---

## Prerequisites checklist

- [ ] W5 complete: 20-entry golden set at `data/golden_set.jsonl`, `wk05_helpers.py` in `notebooks/`, M1 shipped.
- [ ] W4 service works: `/ask_batched` returns the six-field `Answer`, and `pytest` is green.
- [ ] **8+ documents** for your capstone corpus — Week 5's corpus rule: workplace documents covering 5+ policy areas; 10–20 is typical — (the ones named in your ADR), as `.md` or `.txt`. Exporting PDFs to clean text is W8; this week, copy-paste or save as text.
- [ ] Recommended pre-read (15 min): Anthropic, *Introducing Contextual Retrieval* — https://www.anthropic.com/news/contextual-retrieval. Read it for the problem it describes: chunks that lose their context. You'll see that problem on Day 1.

## Finding things in Vocareum

1. Open **Vocareum** from the course menu → open the lab in a new window → **Week 6**.
2. The **Files** tab holds the two notebooks and `wk06_helpers.py`. `wk05_helpers.py` is in the Week 5 folder — copy it next to the Week 6 notebooks.
3. Open a notebook by double-clicking it. Open a terminal with **File → New → Terminal**.
4. `OPENAI_API_KEY` is preset in Vocareum. Each notebook's §0 prints `API key : set ✓`.

## Files for this week

| File | Put it in your repo at | Used in |
|---|---|---|
| `wk06_day1_naive_rag_build.ipynb` | `notebooks/` | Day 1 live build |
| `wk06_day2_rag_knobs_kpis.ipynb` | `notebooks/` | Day 2 demos · Steps 2–4 (§9) · take-home (§10) |
| `wk06_helpers.py` | `notebooks/` | imported by both notebooks |
| `wk05_helpers.py` (from W5) | `notebooks/` (already there) | the judge, imported by Day 2 |

Your capstone gains one module (`src/rag/naive_rag.py`, Step 1c), one test file (Step 1d) and two markdown files you write (`docs/kpi/wk6-snapshot.md` — drafted by the notebook — and the ADR section). There are no other templates or scripts.

---

# Day 1 hands-on — the live build

Open `wk06_day1_naive_rag_build.ipynb`. The facilitator types the six ✍️ cells live; type along, or run the finished cell if you fall behind — the session doesn't backtrack.

| § | What you do | ✅ Checkpoint |
|---|---|---|
| 0 | Setup: key, models, client | `API key : set ✓` |
| 1 | Read the five Acme policies; corpus checks | 5 documents, 557–787 characters each; all flagged *tiny* (on purpose); fingerprint `accb4ad88a15…` |
| 2 | ✍️ 1/6 `chunk_text` | **10 chunks** (exact); chunk 0 ends `…next year. C` |
| 3 | Sentence and section chunking | sentence splitter leaves 5-character fragments like `## 2.` |
| 4 | ✍️ 2/6 `embed_batch` | 10 vectors × 1,536 numbers; 880 tokens (tiktoken `cl100k_base`) ≈ $0.000018 |
| 5 | ✍️ 3/6 `cosine` | toy pairs give 1.0, 0.0 and 0.707 |
| 6 | Similarity playground | your own sentence pairs rank sensibly |
| 7 | ✍️ 4/6 `retrieve` | the BYOD question returns `byod_policy` chunks first |
| 8 | ✍️ 5/6 `build_prompt` | the user message shows `[chunk_id]` labels |
| 8b | Assembling the context | prompt size 224 / 426 / 617 / 1,030 tokens at K = 1 / 3 / 5 / 10 (tiktoken, exact) |
| 9 | ✍️ 6/6 `ask_rag` | the carry-over answer cites `[leave_policy#1]`; chat ≈ $0.0001 vs question embedding ≈ $0.0000002 |
| 9b | Check the answer in code (provided) | the four example answers give the exact flags shown in the notebook |
| 10 | *Optional reading:* system prompt as a knob | skipped in class (Day 2 §5 scores it) |
| 11 | `save_index` / `load_index`; stale index | reload uses **0** embedding tokens; the edited corpus gives **1** stale warning |
| 12 | Break it: four failures | you predicted each result before running it |
| 13 | Check your build | your six functions match the helper |

---

# Step 1 — Wire your repo (~60 min · Saturday evening)

After this step your API answers from your documents. The Day 2 notebook then measures how well.

## 1a — Build your corpus (15 min)

### What and why
RAG can only be as good as its documents. File names become **source ids** (`leave_policy.md` → `leave_policy`), and the golden set will refer to them — so name files meaningfully.

### Make the change
```bash
mkdir -p data/corpus
# copy your 8+ documents in as .md or .txt
ls data/corpus
```
Guidelines: each document roughly 300–5,000 words; plain text, no navigation menus or boilerplate; one topic per file where possible.

### Run it
```bash
wc -w data/corpus/*
```

### See *(example)*
```
  1204 data/corpus/expense_policy.md
   986 data/corpus/leave_policy.md
   ...
 14873 total
```

### What happened
Under 200 words per file won't chunk meaningfully; over 10,000 words is slow to read and check. If a golden question has no document that answers it, either add the document or turn the entry into an edge case.

## 1b — Add `sources` to the golden set (15 min)

### What and why
To measure **retrieval hit rate** you need to know which document holds each answer. Add a `sources` list of document ids — file names without extension — to every entry. Edge entries (no answer in the corpus) get `[]`. Document ids, not chunk ids, because chunk ids change whenever chunking changes (W7) and document ids don't.

### Make the change
Edit `data/golden_set.jsonl`; each line gains one field:
```json
{"id": "g009", "question": "Can I expense a monitor for working from home, and what do I need to claim it?", "ideal_answer": "Yes, up to $300 per calendar year ...", "notes": "harder. Expense + WFH policies.", "sources": ["expense_policy", "wfh_policy"]}
{"id": "g020", "question": "How much parental leave do I get?", "ideal_answer": "A refusal: not covered by the policies.", "notes": "edge. Not in the corpus · held-out", "sources": []}
```
Add the field and leave `notes` as it is: the ` · held-out` tag you put at the end of four entries in Week 5 (Lab 3a) must stay there, because §9c reports those entries on their own line. This is a deliberate golden-set change (W5 versioning): note it in your golden-set notes as **v1.1 — added sources**.

### Run it
From `notebooks/`:
```bash
python -c "
import json, pathlib
ids = {p.stem for p in pathlib.Path('../data/corpus').glob('*') if p.suffix in {'.md', '.txt'}}
rows = [json.loads(l) for l in open('../data/golden_set.jsonl') if l.strip()]
print(len(rows), 'entries ·', sum('sources' in r for r in rows), 'with sources')
print('unknown ids:', sorted({s for r in rows for s in r.get('sources', []) if s not in ids}) or 'none')
print('held-out:', [r['id'] for r in rows if 'held-out' in str(r.get('notes', '')).lower()])"
```

### See
```
20 entries · 20 with sources
unknown ids: none
held-out: ['g005', 'g011', 'g016', 'g020']
```
*(the held-out ids are yours from Week 5; four of them)*

### What happened
Every entry now names where its answer lives. The Day 2 notebook runs the same check (§9b) before scoring.

## 1c — Add `src/rag/naive_rag.py` (15 min)

### What and why
The six functions from Day 1 as one importable module, plus `load_corpus` and `build_and_save`. It writes and reads **the same index format** as the notebooks, so you can build `data/embeddings.json` from either place. The OpenAI client is created on first use, so importing the module — in your app or in `pytest` — never needs an API key.

The index's `meta` block also records a **fingerprint of `data/corpus`** (`corpus_sha256`: a SHA-256 of every file name and text — Day 1 §11b). When the API loads the index, `load_index` recomputes it and **warns** if the documents changed after the index was built — the stale index that otherwise fails silently. It warns rather than refuses, so a demo never breaks; rebuilding is your call.

### Make the change
```bash
mkdir -p src/rag
touch src/rag/__init__.py
```
Create `src/rag/naive_rag.py`:
```python
"""Naive RAG for the capstone (Week 6).

Same functions you typed in the Day 1 notebook, in one importable module.
The index file is the one the Day 2 notebook (§9a) writes: data/embeddings.json.
Rebuild it from the terminal with:  python -m src.rag.naive_rag --build
The index records a fingerprint of data/corpus, so a stale index is reported when it loads.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from openai import OpenAI

EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
CORPUS_DIR = Path("data/corpus")
INDEX_PATH = Path("data/embeddings.json")
CHUNK_SIZE, OVERLAP, TOP_K = 500, 50, 3
PRICES = {"gpt-4o-mini": (0.15, 0.60), "text-embedding-3-small": (0.02, 0.0)}   # USD per 1M tokens

REFUSAL = "I don't have enough information in the documents to answer that."
SYSTEM_PROMPT = f"""You answer questions using ONLY the CONTEXT provided.
- Cite the chunk id in square brackets after each fact, e.g. [leave_policy#2].
- If the context does not contain the answer, reply exactly: "{REFUSAL}"
- Never use outside knowledge. Keep answers under 80 words."""

_client: OpenAI | None = None


def _openai() -> OpenAI:
    """Create the client on first use, so importing this module needs no API key."""
    global _client
    if _client is None:
        _client = OpenAI()
    return _client


# --- Chunking and indexing -------------------------------------------------

def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    """Fixed-size character windows; each starts `size - overlap` after the last."""
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        if start + size >= len(text):
            break
        start += size - overlap
    return chunks


def load_corpus(corpus_dir: Path = CORPUS_DIR) -> list[dict]:
    """Every .md/.txt file -> chunks {chunk_id, source, text}. File stems are the source ids."""
    chunks = []
    for path in sorted(Path(corpus_dir).glob("*")):
        if path.suffix.lower() in {".md", ".txt"}:
            text = path.read_text(encoding="utf-8", errors="replace")
            for i, piece in enumerate(chunk_text(text)):
                chunks.append({"chunk_id": f"{path.stem}#{i}", "source": path.stem, "text": piece})
    return chunks


def corpus_sha256(corpus_dir: Path = CORPUS_DIR) -> str:
    """Fingerprint of the corpus (file stems + texts); the same value as wk06_helpers.corpus_sha256."""
    docs = {p.stem: p.read_text(encoding="utf-8", errors="replace")
            for p in Path(corpus_dir).glob("*") if p.suffix.lower() in {".md", ".txt"}}
    digest = hashlib.sha256()
    for doc_id in sorted(docs):
        digest.update(doc_id.encode("utf-8") + b"\0" + docs[doc_id].encode("utf-8") + b"\0")
    return digest.hexdigest()


def embed_batch(texts: list[str]) -> tuple[list[list[float]], int]:
    """Embed in batches of 100. Returns (vectors, tokens used)."""
    vectors, tokens = [], 0
    for i in range(0, len(texts), 100):
        resp = _openai().embeddings.create(model=EMBED_MODEL, input=texts[i:i + 100])
        vectors += [d.embedding for d in resp.data]
        tokens += resp.usage.prompt_tokens
    return vectors, tokens


def build_and_save(corpus_dir: Path = CORPUS_DIR, path: Path = INDEX_PATH) -> list[dict]:
    """Chunk + embed the corpus and write the index in the same format as the notebook."""
    chunks = load_corpus(corpus_dir)
    vectors, _ = embed_batch([c["text"] for c in chunks])
    for c, v in zip(chunks, vectors):
        c["embedding"] = v
    meta = {"embed_model": EMBED_MODEL, "chunk_size": CHUNK_SIZE, "overlap": OVERLAP, "n_chunks": len(chunks),
            "corpus_sha256": corpus_sha256(corpus_dir)}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"meta": meta, "chunks": chunks}))
    return chunks


def load_index(path: Path = INDEX_PATH, corpus_dir: Path = CORPUS_DIR) -> list[dict]:
    """Load data/embeddings.json; refuse another embedding model; warn if the corpus changed since."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    model = data["meta"].get("embed_model")
    if model != EMBED_MODEL:
        raise ValueError(f"{path} was built with {model}, but EMBED_MODEL is {EMBED_MODEL}: rebuild it.")
    built_from = data["meta"].get("corpus_sha256")
    if built_from and Path(corpus_dir).is_dir() and built_from != corpus_sha256(corpus_dir):
        warnings.warn(f"{path} is stale: {corpus_dir} changed after it was built. "
                      "Rebuild: python -m src.rag.naive_rag --build", stacklevel=2)
    return data["chunks"]


# --- Retrieval and generation ----------------------------------------------

def retrieve(question: str, index: list[dict], k: int = TOP_K) -> tuple[list[dict], int]:
    """Top-k chunks by cosine similarity. Returns (hits, query-embedding tokens)."""
    (q,), tokens = embed_batch([question])
    m = np.array([c["embedding"] for c in index])
    q = np.array(q)
    scores = m @ q / (np.linalg.norm(m, axis=1) * np.linalg.norm(q))
    top = np.argsort(scores)[::-1][:k]
    return [{**index[i], "score": float(scores[i])} for i in top], tokens


def ask_rag(question: str, index: list[dict], k: int = TOP_K) -> dict:
    """Retrieve -> build the prompt -> generate. Returns answer, sources and cost."""
    t0 = time.perf_counter()
    hits, embed_tokens = retrieve(question, index, k)
    context = "\n\n".join(f"[{h['chunk_id']}]\n{h['text']}" for h in hits)
    resp = _openai().chat.completions.create(
        model=CHAT_MODEL, temperature=0,
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION: {question}"}])
    tin, tout = resp.usage.prompt_tokens, resp.usage.completion_tokens
    cost = (tin * PRICES[CHAT_MODEL][0] + tout * PRICES[CHAT_MODEL][1]
            + embed_tokens * PRICES[EMBED_MODEL][0]) / 1_000_000
    return {"answer": resp.choices[0].message.content,
            "sources": [h["chunk_id"] for h in hits],
            "top_score": hits[0]["score"] if hits else 0.0,
            "cost_usd": cost, "tokens_in": tin, "tokens_out": tout,
            "latency_s": round(time.perf_counter() - t0, 3)}


if __name__ == "__main__":
    if "--build" in sys.argv:
        built = build_and_save()
        print(f"Indexed {len(built)} chunks from {len({c['source'] for c in built})} documents -> {INDEX_PATH}")
    else:
        idx = load_index()
        print(ask_rag(" ".join(sys.argv[1:]) or "How many days of annual leave do I get?", idx)["answer"])
```
If your corpus documents use a different folder or your settings already hold model names, change the constants at the top; keep the index format as it is. The fingerprint is the same value the notebook helper computes, so an index built by Day 2 §9a loads without a warning.

### Run it
```bash
python -c "
from src.rag.naive_rag import load_corpus
chunks = load_corpus()
print(len(chunks), 'chunks from', len({c['source'] for c in chunks}), 'documents')"
```

### See *(example)*
```
168 chunks from 14 documents
```

### What happened
Nothing has been embedded yet, so this costs nothing. Expect 50–300 chunks for a 10–20 document corpus. The index itself is built on Day 2 (§9a) — or now, if you want to try the API tonight: `python -m src.rag.naive_rag --build` (under a cent).

## 1d — Swap `/ask_batched` to naive RAG (15 min)

### What and why
The `Answer` contract from W4 doesn't change; only what fills it does. The index is loaded **lazily** — once, on the first request, then cached — so importing the app (and running `pytest`) never needs `data/embeddings.json`.

### Make the change
In `src/api/main.py`, add the imports and the cached loader, and replace the body of `/ask_batched`. Keep your own field logic where you had it (for example how `retries` or `confidence` were computed):
```python
from functools import lru_cache
from fastapi.concurrency import run_in_threadpool
from src.rag import naive_rag


@lru_cache(maxsize=1)
def get_index():
    """Load data/embeddings.json on first use, then reuse it."""
    return naive_rag.load_index()


@app.post("/ask_batched", response_model=Answer)
async def ask_batched(q: Question) -> Answer:
    result = await run_in_threadpool(naive_rag.ask_rag, q.question, get_index())
    return Answer(
        content=result["answer"],
        sources=result["sources"],                  # real chunk ids now
        cost_usd=result["cost_usd"],                # chat + question embedding
        retries=0,
        confidence=round(result["top_score"], 2),   # stand-in until W9; keep yours if you had one
        schema_version="v1",
    )
```
`/ask` (streaming) stays on the W4 path this week.

Add a test, `tests/test_rag_endpoint.py`. It replaces the index and `ask_rag` with fakes, and builds a one-file corpus in a temporary folder for the stale-index check, so it needs no key and no index file:
```python
"""W6: /ask_batched now returns retrieval sources; a stale index is reported. No API key or index file needed."""
import json
import warnings

import pytest
from fastapi.testclient import TestClient

from src.api import main
from src.rag import naive_rag


def test_chunk_text_overlap():
    chunks = naive_rag.chunk_text("x" * 1200, size=500, overlap=50)
    assert [len(c) for c in chunks] == [500, 500, 300]


def test_ask_batched_returns_sources(monkeypatch):
    fake = {"answer": "20 days [leave_policy#0].", "sources": ["leave_policy#0"],
            "top_score": 0.61, "cost_usd": 0.0001}
    monkeypatch.setattr(main, "get_index", lambda: [])
    monkeypatch.setattr(naive_rag, "ask_rag", lambda question, index, k=3: fake)
    r = TestClient(main.app).post("/ask_batched", json={"question": "leave?"})
    assert r.status_code == 200
    body = r.json()
    assert body["sources"] == ["leave_policy#0"]
    assert body["schema_version"] == "v1"


def test_stale_index_warns(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "leave_policy.md").write_text("20 days of annual leave.", encoding="utf-8")
    index = tmp_path / "embeddings.json"
    meta = {"embed_model": naive_rag.EMBED_MODEL, "corpus_sha256": naive_rag.corpus_sha256(corpus)}
    index.write_text(json.dumps({"meta": meta, "chunks": []}))
    with warnings.catch_warnings():
        warnings.simplefilter("error")                     # unchanged corpus: no warning at all
        naive_rag.load_index(index, corpus)
    (corpus / "leave_policy.md").write_text("22 days of annual leave.", encoding="utf-8")
    with pytest.warns(UserWarning, match="stale"):
        naive_rag.load_index(index, corpus)
```
Then delete three Week 4 tests from `tests/test_api.py`: `test_ask_batched_returns_the_contract`, `test_ask_batched_saves_an_api_run` and `test_ask_batched_model_failure_is_502`. They patch `pipeline.ask_llm`, which `/ask_batched` no longer calls, and they check what this endpoint no longer does (save to `answers`, and Week 4's 502 on a model failure); left in, all three fail with `FileNotFoundError: ... data/embeddings.json`. `test_ask_batched_returns_sources` above now covers `/ask_batched`. Keep the rest of the file: the `/ask` tests, the 422 table and `/health`.

And keep the generated index out of git:
```bash
echo "data/embeddings.json" >> .gitignore
echo "notebooks/*.json" >> .gitignore
```

### Run it
```bash
pytest tests/ -q
```

### See *(exact apart from the time)*
```
20 passed in 0.66s
```
The 17 Week 3–4 tests you kept plus the three new ones (on their own: `3 passed`; one or two more if you kept the Week 4 practice tests). If another test of yours patched `ask_llm` for `/ask_batched`, patch `naive_rag.ask_rag` instead, as above.

### What happened
`/ask_batched` now retrieves before it generates. You'll call it for real at the end of Step 4 (§9e), once the index exists.

Commit:
```bash
git add data/corpus data/golden_set.jsonl src/rag tests/test_rag_endpoint.py src/api/main.py .gitignore
git commit -m "W6: naive RAG module, corpus, golden sources"
```

---

# Day 2 hands-on — the knobs, the failures, the snapshot

Open `wk06_day2_rag_knobs_kpis.ipynb` from your repo's `notebooks/` folder. §1–§8 run on the demo corpus during the concept blocks:

| § | What you do | ✅ Checkpoint |
|---|---|---|
| 1 | Load the demo index and the 10-entry demo golden set | 10 chunks; g010 has `sources: []` |
| 1b | Long context, measured: RAG vs the whole corpus, judged | long-context prompt 4,098 chars, 924 tokens (exact); you can state the token ratio |
| 2 | Knob 1 — chunk size, retrieval only | 22 / 10 / 5 / 20 chunks (exact) for 200, 500, 1000, by-section |
| 3 | Knob 2 — K on g009 | tokens in rise ~100 per extra chunk; K=1 misses a document |
| 3b | Where the right document ranks | hit@1/3/5/10 printed; you can say whether a miss at K = 3 is ranking or representation |
| 4 | Knob 3 — `3-small` vs `3-large` | both indexes work; you can state the 6.5× price ratio |
| 5 | Knob 4 — four system prompts, judged | the default refuses g010; "no rules" doesn't |
| 5b | Assembly choices + a poisoned chunk, judged | you can say which change moved which column, and what the canary means |
| 6 | Five failures | you named the stage for each |
| 7 | Demo KPI snapshot | `demo-snapshot.md` with all eight rows and a **Checks** line; `demo_answers.db` has `rag_runs` |
| 8 | Reading the snapshot (+ optional §8b: scores) | you can read the 2×2 (hit rate × groundedness) and the Checks line |

---

# Step 2 — Index your corpus (10 min · Day 2, in class)

### What and why
Embed every chunk of your corpus once and save it to `data/embeddings.json` — the file your API loads.

### Where
Day 2 notebook, §9. Set the flag in the first §9 cell:
```python
RUN_CAPSTONE = True
```
Leave `CHUNK_SIZE, OVERLAP, K = 500, 50, 3` — that is the baseline everyone reports.

### Run it
Run the §9 settings cell, then **§9a**.

### See *(example)*
```
document                       chars  ≈tokens
expense_policy                 7,310    1,827
leave_policy                   6,420    1,605
...
TOTAL (14 docs)               71,230   17,807

index: 168 chunks -> ../data/embeddings.json (5.2 MB)
notebook spend so far: $0.03520
```

### What happened
About 18,000 tokens embedded for well under a cent (the notebook-spend line also includes §1–§8). A JSON index of 50–300 chunks is typically 1.5–10 MB. If you later change model, chunk size or overlap, the notebook rebuilds; otherwise it reuses the file.

---

# Step 3 — Run, judge and snapshot (40 min + 15 min recommended · started in class, finished Sunday evening)

## 3a — Check the golden set against the index (§9b)

### Run it
Run **§9b**.

### See
```
20 entries · without a sources field: none · unknown doc ids: none
```

### What happened
Any unknown id would count as a retrieval miss that isn't one. Fix ids before 3b. Entries without `sources` fall back to document ids mentioned in `notes`.

## 3b — Run the golden set and write the snapshot (§9c)

### What and why
Every golden question goes through `ask_rag` (K = 3); **your** W5 judge scores each answer **against the chunks that were retrieved** (the §9 settings cell loads `data/judge-system.txt`, the judge prompt with your anchor from Week 5 Lab 3a, and passes it as `judge_system=`; without the file it uses Week 5's default `JUDGE_SYSTEM`); free code checks look at each answer (exact refusal sentence, citations of retrieved ids); retrieval also ranks the top 10 chunks so you can see *where* the right document landed (the prompt still gets the top 3); the KPIs are computed; every row is saved to the `rag_runs` table with the label `wk6-naive`; and the snapshot is drafted.

### Run it
Run **§9c**. It takes 1–3 minutes (40 API calls).

### See *(example)*
```
  g001 [happy ] retrieval hit  a4 g4  1.12s
  g002 [happy ] retrieval hit  a4 g4  0.98s
  ...
  g012 [happy ] retrieval MISS a2 g4  1.30s
  ...
  g020 [edge  ] retrieval n/a  a4 g4  0.91s

  Task success rate      : 13 / 20
  Grounded response rate : 85%
  Retrieval hit rate     : 15 / 18  (answerable entries; misses: ['g012', 'g015', 'g016'])
  Cost / query           : $0.00021
  Latency p50 / p95      : 1.32s / 2.41s
  Checks (no model)      : edge refusals 2 / 2 · false refusals 1 (g012) · invalid citations 0 · uncited answers 1 (g016)

Retrieval is the bottleneck: answers stay grounded but the right chunk often isn't retrieved -> chunking / K / embeddings (W7).
held-out (reported, not tuned on): g005 a4 g4 · g011 a4 g4 · g016 a1 g4 · g020 a4 g4

Draft written to ../docs/kpi/wk6-snapshot.md — now write your three Top observations.
```

### What happened
`docs/kpi/wk6-snapshot.md` now holds the locked eight-row table — five measured rows, three N/A — a **Checks** line under it, a generated **Reading** line, and three empty **Top observations**. `data/answers.db` gains a `rag_runs` table next to W5's `eval_runs`, with three nullable evidence columns: `first_hit_rank`, `refused`, `invalid_cites`.

**Trusting the two judged rows.** Task success and grounded rate are only as good as your judge. You checked it in Week 5: pass/fail agreement with your own labels ≥ 90% at score ≥ 3, with every missed failure explained (Week 5 slides 50–51, `docs/judge-calibration.md`). The held-out line reports the entries you set aside in Week 5; read them, but don't tune on them.

**Reading the Checks line.** A *false refusal* is the exact refusal sentence on an answerable entry; an *invalid citation* cites a chunk id that was never retrieved; an *uncited answer* is neither a refusal nor cited. They cost nothing and are exact — use them before arguing with a judge score. (`sources` in your API stays the **retrieved** chunk ids; cited ids are checked here, not returned.)

**Typical naive-RAG baselines** on a 10–20 document corpus: task success 12–16 / 20, grounded 80–95%, hit rate 14–18 of the answerable entries, cost under $0.001 per query, p95 under 3 s. Far below? Check the corpus covers the questions, then the golden `sources`, then chunk size. A perfect score on a large corpus usually means the golden set is too easy.

## 3c — Look at the failing rows, with ranks

### Run it
Run the cell after §9c. It prints hit rate at K = 1/3/5/10, then every failing row (miss, low score, false refusal or invalid citation) with the **rank of the first expected chunk**, the checks, the expected and retrieved documents and the judge's reasoning.

### See *(example)*
```
  hit@1 14/18   hit@3 15/18   hit@5 16/18   hit@10 17/18
  below rank 1: ['g004@2', 'g012@6', 'g015@4'] · not in the list: ['g016']

g012 [happy] hit=False (rank 6) a2 g4 refused=True invalid_cites=[]
   Q: ...
```

### What happened
These rows are the raw material for your Top 3 limits. The rank already separates two kinds of miss: **found at rank 4–10** is a ranking problem (a larger K or reranking would bring it in); **not in the top 10** is a representation problem — chunking or embedding (W7). For the rest, decide which stage failed — documents, chunking, embedding, retrieval or generation — using the deck's failure map (slide 24).

## 3d — Long-context probe on the failing rows (§9d · ~15 min · recommended)

### What and why
For each failing row, the same question is answered with your **whole corpus** in the prompt (same grounding rules, no retrieval), and judged. It answers one question per row: *can the corpus answer this at all?* If long context passes where RAG failed, retrieval is to blame. If both fail, the corpus or the golden entry is — no retrieval fix will help. It also gives your ADR a measured **Why RAG** line. Only failing rows are probed, and the judge reads only the expected documents, so it costs $0.05–0.30. A guard skips the probe (and prints why) if the whole-corpus prompt is above 100K tokens (counted with tiktoken).

### Run it
Run **§9d** (`RUN_LONGCTX_PROBE = True`).

### See *(example)*
```
whole corpus = 16,214 tokens · guard 100,000 · 7 failing entries
...
id          RAG  long ctx  RAG tok in  LC tok in  reading
...
g012      a2/g4     a4/g4         602     16,241  RAG fails, LC passes -> retrieval
g016      a1/g4     a1/g4         571     16,230  both fail -> corpus / golden entry
...
mean tokens in: RAG 590 · long context 16,236 (27.5×) · cost / query: RAG $0.000110 · long context $0.002460 (22.4×)
```

### What happened
Copy the last line into the ADR (Step 4b). A *both fail* row is either a gap in the corpus (add the document) or a golden entry whose ideal answer the documents don't support (fix it as a versioned change, W5) — not a retrieval limit. If the probe was skipped by the guard, that is evidence too: long context is not an option for your corpus.

---

# Step 4 — Limits, ADR and API check (~35 min · Sunday evening)

## 4a — Write the Top 3 observations in the snapshot

Run the stage-suggestion cell at the end of §9d. It prints a first-pass stage label and the evidence for every failing row (it works with or without Step 3d):
```
g004: chunking / retrieval context hit at rank 2, grounded (g4) but inaccurate (a2): faithful to a chunk that lacks the fact
g008: generation                   hit at rank 1, but groundedness 2: the answer goes beyond the chunks
g012: K / ranking                  first expected chunk at rank 6, below K = 3 (reranking: later in Phase 2)
g013: chunking / retrieval context hit at rank 2, grounded (g3) but inaccurate (a2): faithful to a chunk that lacks the fact
g015: K / ranking                  first expected chunk at rank 4, below K = 3 (reranking: later in Phase 2)
g016: corpus / golden entry        long context (whole corpus) also fails: a1
g018: generation                   hit at rank 1, but groundedness 2: the answer goes beyond the chunks
```
*(example: task success 13 / 20 in 3b leaves seven failing rows, so seven lines)* It is a rule, not a diagnosis: **confirm or override** each label after reading the row in 3c. Then open `docs/kpi/wk6-snapshot.md` and fill **Top observations**. Each one names golden ids, the stage that failed, the evidence and the week that should fix it:
```markdown
## Top observations

1. g012: the first expected chunk ranks 6th (below K = 3), so the rule never reaches the prompt and the model refuses (K / ranking; long context answers it → retrieval, not the corpus).
2. g013: right document at rank 2, but the window split the rule; the answer is faithful to the half it got (a2 g3) (chunking → W7).
3. g016: long context fails too — no document states the rule the ideal answer expects (corpus / golden entry: add the document or fix the entry as v1.2).
```
"Retrieval could be better" is not an observation. "g012 ranks 6th, below K = 3" is.

## 4b — Add the W6 section to your ADR

Append to `docs/adr/0001-capstone-framing.md` (the ADR locked in W5 grows one section per decision):
```markdown
## W6 — Naive RAG is the default answer path

**Decision:** /ask_batched retrieves the top 3 chunks (500 characters, 50 overlap,
text-embedding-3-small) from data/corpus before generating with gpt-4o-mini.
/ask (streaming) stays on the W4 path until W7.

**Baseline** (docs/kpi/wk6-snapshot.md, run label wk6-naive):
task success X/20 · grounded X% · hit rate X/Y · $0.000XX per query · p95 X.X s
Checks: false refusals X · invalid citations X · uncited X

**Why RAG — evidence** (Step 3d, or "not run"): whole corpus = X tokens; long context
costs X× RAG per question; on the failing rows it fixed X of Y.

**Top 3 limits** (from the snapshot):
1. ...
2. ...
3. ...

**Status:** live for the demo API. Not ready for real users until retrieval
improves (W7–W9).
```

## 4c — Check the API end to end (§9e)

### Run it
Terminal (repo root):
```bash
uvicorn src.api.main:app --port 8000
```
Then run **§9e** in the notebook.

### See *(example)*
```
g001: sources=['leave_policy#0', 'leave_policy#2', 'wfh_policy#1'] cost=$0.000102
   You get 20 days of paid annual leave per year [leave_policy#0] ...
```

### What happened
`sources` is no longer empty: your API is a RAG system. They are the **retrieved** chunk ids, as before; citations are checked in the snapshot, not returned. Empty `sources` means `/ask_batched` is still on the W4 path — revisit Step 1d. A `FileNotFoundError` in the server log means `data/embeddings.json` is missing — run §9a.

## 4d — Commit
```bash
git add docs/kpi/wk6-snapshot.md docs/adr/0001-capstone-framing.md data/golden_set.jsonl
git commit -m "W6: naive RAG baseline snapshot + ADR W6 section"
```
`data/answers.db` follows whatever rule you set in W2–W5 for the database; `data/embeddings.json` stays out of git.

---

# Take-home — chunk-size sweep

Day 2 notebook §10, instructions in `AI-RAG_W6_Practice_Assignment.md`. Three indexes (300/30, 500/50, 800/80), golden set without the judge, a generated comparison table pasted into your snapshot with a one-line recommendation. Optional stretch: local embeddings from Hugging Face. About 60 minutes and a cent.

---

## By Friday — deliverables checklist

- [ ] `data/corpus/` with 8+ documents covering 5+ policy areas
- [ ] `data/golden_set.jsonl` — every entry has `sources` (v1.1)
- [ ] `src/rag/__init__.py` and `src/rag/naive_rag.py`
- [ ] `src/api/main.py` — `/ask_batched` calls `naive_rag.ask_rag`; `tests/test_rag_endpoint.py` passes
- [ ] `data/embeddings.json` built (gitignored)
- [ ] `rag_runs` rows labelled `wk6-naive` in `data/answers.db` (with `first_hit_rank`, `refused`, `invalid_cites`)
- [ ] `docs/kpi/wk6-snapshot.md` — eight rows, Checks line, Reading, three Top observations with evidence (rank, checks or probe), sweep table
- [ ] ADR W6 section with baseline numbers, the Why-RAG evidence line (if Step 3d run) and Top 3 limits

**Don't tune your baseline.** W7's improvements are measured against these numbers, so commit them as they are.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: wk05_helpers` | Copy `wk05_helpers.py` from Week 5 next to the notebooks |
| `ValueError: … judge-system.txt: expected the full JUDGE_SYSTEM text` (§9 settings) | The file holds only your anchor line: save `print(h.JUDGE_SYSTEM)` plus your line, as in Week 5 Lab 3a |
| `held-out: []` in 1b | The ` · held-out` tag was dropped while editing `notes`: put it back at the end of the four entries' notes |
| `ModuleNotFoundError: No module named 'src.rag'` | Missing `src/rag/__init__.py`, or uvicorn/pytest not run from the repo root |
| `FileNotFoundError: No .md or .txt files` | Documents not in `data/corpus/`, or wrong `CORPUS_DIR` |
| `FileNotFoundError: data/embeddings.json` (server log) | Build the index: Day 2 §9a, or `python -m src.rag.naive_rag --build` |
| `ValueError: ... was built with ...` | The index's embedding model differs from `EMBED_MODEL`; rebuild |
| Hit rate 0 / N | Golden `sources` don't match file names — run §9b |
| Grounded rate below 70% | Check the system prompt in `naive_rag.py` matches the grounded one; check K |
| Cost / query above $0.01 | Chunks or K too large; look at tokens in |
| §9e `ConnectionError` | uvicorn isn't running, or the port differs from `API_URL` |
| §9e sources empty | `/ask_batched` still calls the W4 path — Step 1d |
| `UserWarning: data/embeddings.json is stale` (server log) | `data/corpus` changed after the index was built — rerun §9a or `python -m src.rag.naive_rag --build` |
| §9d prints `skipped: prompt ≈ … tokens` | Your corpus is over the 100K-token guard — record "long context not viable" as the Why-RAG evidence |
| Many invalid citations | Read one: a model can copy the prompt's own example id (`[leave_policy#0]`); if so, it is a real generation problem — note it, don't tune yet |
| Many false refusals with a high hit rate | The right document arrives but not the chunk that holds the fact — chunking (W7), not the prompt |
| Old pytest fails after Step 1d (`FileNotFoundError: ... data/embeddings.json`) | A Week 4 `/ask_batched` test still patches `ask_llm`: delete the three named in Step 1d (or patch `naive_rag.ask_rag` in a test of your own) |
| `RateLimitError` in §9c | Wait a minute and re-run §9c; rows are saved only when the run completes, so nothing is duplicated |

## What we intentionally did not do

- **No framework** (LangChain, LlamaIndex). You can now read what any framework does under the hood.
- **No vector database.** A full scan of 100–300 chunks takes milliseconds. Qdrant arrives in W7, when the corpus and the features justify it.
- **No smart chunking, PDFs, hybrid search or reranking.** Each is a later week (W7, W8, W9), measured against today's snapshot.
- **No tuning.** This week's numbers are the baseline.

## Next week — W7

Embeddings in depth, better chunking, and moving the index into Qdrant. Bring your Top 3 limits and your `wk6-naive` run.
