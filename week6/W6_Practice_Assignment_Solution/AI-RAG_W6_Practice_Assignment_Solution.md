# Week 6 — Practice Assignment: Worked Solution

**For learners after attempting the assignment, and for facilitators marking it.**

This walkthrough runs the sweep on the **demo corpus** (the five Acme policies in `wk06_helpers.py`), where chunk counts are exact and can be checked. Hit rates, costs and latencies are an example run — your capstone numbers will differ, and that is fine. What is being marked is the reasoning, not the numbers.

---

## Activity A — Chunk-size sweep

### Step 1 · A good prediction

> "800 will win on hit rate because my documents are short and most answers sit inside one section; at 300, g004 may slip because the hotel rule splits: the $250 international limit lands in a chunk without the 'Travel' heading or the word 'hotel'. Cost will rise with chunk size."

What makes it good: it names a profile, a mechanism and specific golden ids — so the result can confirm or refute it.

### Step 2 · The run on the demo corpus

Chunk statistics (**exact** for the demo corpus):

| Profile | size / overlap | Chunks | Average characters |
|---|---|---|---|
| Small | 300 / 30 | 14 | 276 |
| Medium (baseline) | 500 / 50 | 10 | 385 |
| Large | 800 / 80 | 5 | 720 |

Note the large profile: every Acme policy is under 800 characters, so **each document becomes a single chunk**. Retrieval is then choosing between whole documents — which is why "hit rate" (right document in the top-K) is almost guaranteed and tells you little.

Example results, K = 3, nine answerable entries:

| Profile | Hit rate | Cost / q | p95 latency |
|---|---|---|---|
| Small | 8 / 9 | $0.00008 | 1.6 s |
| Medium (baseline) | 9 / 9 | $0.00010 | 1.7 s |
| Large | 9 / 9 | $0.00013 | 1.9 s |

### Step 3 · Reading the changed entries

At 300 characters the expense policy splits into three chunks (**exact**). Chunk 0 ends `…up to $180 per night for domestic travel`; chunk 1 starts mid-sentence — `' per night for domestic travel and $250 per night '` — and carries the `$250` international limit without the *Travel* heading; the home-office allowance is in chunk 2. Check it yourself:
```python
for c in h.chunk_documents(h.POLICIES, 300, 30):
    if c["source"] == "expense_policy":
        print(c["chunk_id"], repr(c["text"][:50]), "…", repr(c["text"][-40:]))
```
Output that matches those numbers (example): `300/30: … misses ['g004@4']`. A typical changed entry: **g004** (hotel limit abroad). Read the rank correctly: `g004@4` means **no** expense chunk made the top 3 — not even chunk 0, because hit rate counts any chunk of the expected document. At 300 the hotel rule is split across two weak matches: chunk 0 is mostly the receipt rule and ends at the domestic rate (`Hotel stays… $180 per night for domestic travel`); chunk 1 has the `$250` international rate but neither the *Travel* heading nor the word *hotel*. Neither matches *hotel abroad* strongly, so three chunks from other policies outrank both and the first expense chunk lands 4th, just below K. At 500 and 800 the whole *Travel* section — heading, `Hotel stays`, `$180` and `$250` — sits in one chunk, and it ranks first.

A trap worth naming: **g009** (monitor allowance + how to claim) is a *hit* in every profile, because hit rate counts any expected document in the top K. Yet at 300 the receipt rule (chunk 0) and the allowance (chunk 2) are separate chunks, and only one may arrive — the answer can lose half its facts while hit rate stays perfect. Read the answer, not just the hit.

Model sentences:
- "g004 misses at 300/30 (rank 4): the hotel rule is split — chunk 0 stops at the domestic rate, chunk 1 has the $250 rate without the heading or the word 'hotel' — so no expense chunk reaches the top 3."
- "Nothing changes between 500 and 800 on the demo, because at 800 every document is one chunk."

### Step 4 · Model snapshot addition

```markdown
## Take-home — chunk-size sweep

| Profile | size | overlap | chunks | Hit rate | Cost / q | p95 latency |
|---|---|---|---|---|---|---|
| Small | 300 | 30 | 14 | 8 / 9 | $0.00008 | 1.60s |
| Medium (baseline) | 500 | 50 | 10 | 9 / 9 | $0.00010 | 1.70s |
| Large | 800 | 80 | 5 | 9 / 9 | $0.00013 | 1.90s |

**Changed entries:** g004 — rank 4 at 300 (the hotel rule split across two chunks, neither a strong match); a hit at 500 and 800 (the whole Travel section in one chunk).

**Recommendation:** keep 500/50. 800/80 matches its hit rate at about +30% cost per query,
and on this corpus it is whole-document retrieval, which won't scale to longer documents.
```

### Step 5 · What goes in the ADR

> "W7 candidate: 500/50 remains the baseline. On the demo corpus chunk size changes one entry (g004 misses at 300/30 only, where the hotel rule splits across two chunks), and 800/80 is whole-document retrieval at about 30% more cost per query, so chunk size is not the bottleneck here. W7 should test structure-aware chunking (one chunk per section: the Travel section, about 230 characters, stays whole) against 500/50."

On your capstone the line names **your** ids. A miss that stays in every profile (for example `@>10` at 300, 500 and 800) is not a chunk-size problem: name it as the W7 embedding or corpus question, with its rank.

### Common mistakes

| Mistake | Why it matters |
|---|---|
| Recommending the highest hit rate without mentioning cost | Every prompt carries the bigger chunks; cost per query is part of the decision |
| Switching the baseline to the sweep winner | W7 must be measured against the committed `wk6-naive` run |
| Changing K or the golden set during the sweep | Two knobs at once — you can't attribute the change |
| Explaining a miss without looking at the retrieved chunks | The reason is usually visible in the chunk text |
| Ignoring the rank | `@6` (ranking) and `@>10` (representation) need different fixes |
| Treating a hit as a correct answer | A two-document question can be a hit with one fact missing (g009 above) |
| A miss in every profile blamed on chunking | If size doesn't fix it, the cause is elsewhere: embedding (acronyms), golden `sources`, or the corpus |

---

## Activity B — Local embeddings (stretch)

Example on the demo corpus at 500/50:

| Model | Dimensions | Hit rate | Index cost |
|---|---|---|---|
| text-embedding-3-small | 1,536 | 9 / 9 | ~$0.00002 |
| all-MiniLM-L6-v2 (local) | 384 | 8 / 9 | $0 |

A typical changed entry is **g006** ("Can I read work email on my own phone?") where the small local model ranks the WFH policy (which also mentions security and devices) above the BYOD policy.

Model write-up:
> "MiniLM: 8/9 vs 9/9 for 3-small. Lost g006 — weaker on paraphrase ('own phone' vs 'personal device'). Cost per query is unchanged because the chat call dominates. I'd only use it for a corpus that must not leave our machines."

---

## Marking guide (facilitators)

| Criterion | Full marks | Partial | None |
|---|---|---|---|
| Prediction | Written first; names a profile, a mechanism and golden ids | Profile only | Missing or written afterwards |
| Sweep table | Generated table pasted, 500/50 row matches the §9c snapshot | Table present but baseline row differs without explanation | Missing |
| Changed entries | One evidence-based sentence per changed id, using its rank and the chunk text | Generic explanation | Missing |
| Recommendation | Weighs hit rate **and** cost; baseline left unchanged | Only one of the two | Missing, or baseline silently changed |
| Stretch (bonus) | Comparison with a changed entry explained | Numbers only | — |
