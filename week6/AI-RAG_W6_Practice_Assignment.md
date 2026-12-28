# Week 6 — Practice Assignment

**Chunk-size sweep (core) + local embeddings (optional stretch)**
Take-home · self-paced · ~60 min core, ~45 min stretch · due before the W7 Day 1 session

**Runs in:** `wk06_day2_rag_knobs_kpis.ipynb`, §10 · **Prerequisite:** Lab Steps 1–3 done (your index and golden set work) · **Cost:** about $0.01 for the core activity; the stretch is free.

---

## Why this matters

Your W6 snapshot measured one setting: 500-character chunks, 50 overlap, K = 3. Before W7 introduces smarter chunking, you should know whether a *simple* change to chunk size would already help. If it does, W7's improvements have to beat that, not just the baseline. The core skill is the Phase 2 habit: **change one knob, measure on the same golden set, write down what moved and why.**

---

## Activity A · Core — Chunk-size sweep (~60 min)

### Step 1 · Predict (5 min)

Before running anything, write one line in your notes for each question:
- Which of 300 / 500 / 800 characters will have the best retrieval hit rate on **your** corpus, and why?
- Which golden entries do you expect to change (look at your `misses` list from §9c)?

### Step 2 · Run the sweep (10 min)

In the Day 2 notebook, keep `RUN_CAPSTONE = True` and run §9 settings and §9a–§9b if the kernel restarted. Then in §10 set:
```python
RUN_SWEEP = True
```
and run the cell. It builds three indexes — `../data/sweep_300_30.json`, `sweep_500_50.json`, `sweep_800_80.json` — and runs every **answerable** golden entry through `ask_rag` for each, without the judge. Hit rate, cost and latency need no judge, which keeps it cheap.

### See *(example)*
```
300/30: 281 chunks, hit 14/18, cost/q $0.00015, p95 1.92s, misses ['g012@6', 'g015@4', 'g016@>10', 'g019@5']
500/50: 168 chunks, hit 15/18, cost/q $0.00021, p95 2.10s, misses ['g012@6', 'g015@4', 'g016@>10']
800/80: 105 chunks, hit 16/18, cost/q $0.00030, p95 2.38s, misses ['g015@5', 'g016@>10']

| Profile | size | overlap | chunks | Hit rate | Cost / q | p95 latency |
|---|---|---|---|---|---|---|
| Small | 300 | 30 | 281 | 14 / 18 | $0.00015 | 1.92s |
| Medium (baseline) | 500 | 50 | 168 | 15 / 18 | $0.00021 | 2.10s |
| Large | 800 | 80 | 105 | 16 / 18 | $0.00030 | 2.38s |
```
Each miss carries the rank of its first expected chunk: `g012@6` = found, but at rank 6 (below K = 3); `g016@>10` = not in the top 10 at all. Your numbers will differ. The 500/50 hit rate (and its ranks) should match your §9c snapshot (same index settings, same questions); if it doesn't, check you didn't change the golden set in between.

Add the three `sweep_*.json` files to `.gitignore` (or delete them afterwards).

### Step 3 · Compare the misses (15 min)

Start from the ranks. An id whose rank moves (`g012@6` at 500 → a hit at 800) changed because of chunk size; an id that stays `@>10` in every profile is not a chunk-size problem. For each golden id that is a miss in one profile but a hit in another, open the retrieved chunks:
```python
e = next(x for x in cap_golden if x["id"] == "g012")
for size, ov in SWEEP:
    idx = h.load_index(f"../data/sweep_{size}_{ov}.json")
    print(size, [(r["chunk_id"], round(r["score"], 2)) for r in h.retrieve(e["question"], idx, k=K)])
```
Write one sentence per changed id saying *why* it changed — for example "at 800 characters the eligibility rule and the allowance fall in the same chunk".

### Step 4 · Add the results to your snapshot (10 min)

Append to `docs/kpi/wk6-snapshot.md`:
```markdown
## Take-home — chunk-size sweep

<paste the generated table>

**Changed entries:** g012 — ...; g016 — ...

**Recommendation:** <one line: keep 500/50, or switch, and why — including cost>
```

### Step 5 · Decide, but don't switch yet (5 min)

Your baseline stays 500/50 in the snapshot and the ADR. Note your recommendation in the ADR's W6 section as a candidate for W7. W7 compares structure-aware chunking against **both** your baseline and your best sweep setting.

### What "done" looks like

- [ ] Prediction written before running
- [ ] Generated sweep table in `wk6-snapshot.md`
- [ ] One sentence per changed golden id
- [ ] A one-line recommendation that mentions both hit rate and cost
- [ ] Sweep index files not committed

### Things to look for

- **Hit rate barely moves.** Common on clean, well-structured corpora. That is a result: chunk size is not your bottleneck.
- **Large chunks win on hit rate but cost more.** Each prompt carries more text. Is +1 hit worth +40% cost per query?
- **Small chunks lose multi-fact entries.** The facts end up in different chunks and K = 3 can't hold them all.
- **A miss in every profile.** Probably not a chunking problem: check the embedding (acronyms, codes) or the golden `sources`. If it is `@>10` everywhere and your Lab Step 3d probe said *both fail*, it's the corpus or the golden entry.
- **A hit that still answers badly.** Hit rate counts *any* expected document in the top K. A two-document question can be a hit while one of its facts never arrives — read the answer, not just the hit.

---

## Activity B · Optional stretch — Local embeddings (~45 min)

OpenAI `text-embedding-3-small` stays the default for the course. This stretch shows what a free model running on your own machine does on your corpus.

### Step 1 · Install (10 min)
```python
%pip install -q sentence-transformers
```
The first use downloads `all-MiniLM-L6-v2` (about 90 MB) from Hugging Face. If your environment blocks Hugging Face, stop here; nothing else in the course depends on this.

### Step 2 · Run (10 min)
In §10 set `USE_LOCAL = True` and run the cell. It builds a 384-dimension index with the local model (`model="local:all-MiniLM-L6-v2"` in the helper) and runs the answerable golden entries without the judge.

### See *(example)*
```
local: dims 384, hit 13/18, cost/q $0.00014 (chat only), p50 1.08s
```

### Step 3 · Compare and write up (25 min)

Add three lines to your snapshot under the sweep:
```markdown
## Stretch — local embeddings

all-MiniLM-L6-v2 (384 dims, local): hit X / Y vs text-embedding-3-small X / Y at 500/50.
Entries that changed: ...
Would I use it? <privacy, cost, quality, ops — one line>
```

### Things to look for

- **Lower hit rate on paraphrases and domain terms** is typical: the model is small and general.
- **Cost per query barely changes** — the chat call dominates (Day 1, slide 25). The saving is at index time and in keeping text on your machine.
- **Index and query must use the same model.** The helper stores the model in the index metadata for exactly this reason.

---

## Deliverables

| Item | Where | Required |
|---|---|---|
| Sweep table + changed entries + recommendation | `docs/kpi/wk6-snapshot.md` | Yes |
| Recommendation noted as a W7 candidate | ADR W6 section | Yes |
| Local-embeddings comparison | `docs/kpi/wk6-snapshot.md` | Optional |

A worked walkthrough is in `AI-RAG_W6_Practice_Assignment_Solution.md` — try the assignment first.
