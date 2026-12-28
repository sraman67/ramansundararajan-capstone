"""wk05_helpers.py — shared helpers for the Week 5 notebooks.

Imported by:
    wk05_day1_prompting_and_golden_set.ipynb
    wk05_day2_judge_pairwise_critic.ipynb

You never run this file directly. Read it when you want to see how a helper
works; every function is short and commented. The notebooks show the
important parts (prompts, rubric, schemas) in their own cells so you can
change them and re-run.

Sections
  1. Config, client and cost tracking
  2. The demo corpus (6 film plots)
  3. Golden-set utilities (load / save / validate / property checks)
  4. LLM-as-judge (rubric scoring)
  5. Pairwise comparison (both orders, position-bias rate)
  6. Critic-Creator loop
  7. Calibration (agreement between you and the judge)
  8. SQLite persistence (eval_runs table)
  9. Capstone client (/ask_batched)
"""
from __future__ import annotations

import json
import os
import random
import sqlite3
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

# =============================================================================
# 1. Config, client and cost tracking
# =============================================================================

JUDGE_MODEL = os.environ.get("W5_JUDGE_MODEL", "gpt-4o")              # strong judge
CANDIDATE_MODEL = os.environ.get("W5_CANDIDATE_MODEL", "gpt-4o-mini")  # what ships

# USD per 1M tokens (input, output). List prices when this file was written —
# check the current OpenAI pricing page and edit if they have changed.
PRICES = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
}

_client = None


def get_client():
    """Create the OpenAI client once and reuse it."""
    global _client
    if _client is None:
        from openai import OpenAI
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set. In Vocareum it is preset; "
                               "locally run: export OPENAI_API_KEY=sk-...")
        _client = OpenAI()
    return _client


class CostTracker:
    """Adds up tokens and dollars for every call made through these helpers."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.calls = Counter()
        self.tokens_in = Counter()
        self.tokens_out = Counter()

    def record(self, model: str, usage) -> None:
        if usage is None:
            return
        self.calls[model] += 1
        self.tokens_in[model] += getattr(usage, "prompt_tokens", 0) or 0
        self.tokens_out[model] += getattr(usage, "completion_tokens", 0) or 0

    def cost(self, model: str | None = None) -> float:
        models = [model] if model else list(self.calls)
        total = 0.0
        for m in models:
            key = next((k for k in sorted(PRICES, key=len, reverse=True) if m.startswith(k)), None)
            pin, pout = PRICES.get(key, (0.0, 0.0))
            total += self.tokens_in[m] * pin / 1e6 + self.tokens_out[m] * pout / 1e6
        return total

    def summary(self) -> str:
        if not self.calls:
            return "No API calls yet."
        lines = [f"{'model':<14}{'calls':>6}{'tokens in':>11}{'tokens out':>12}{'cost $':>10}"]
        for m in sorted(self.calls):
            lines.append(f"{m:<14}{self.calls[m]:>6}{self.tokens_in[m]:>11,}{self.tokens_out[m]:>12,}{self.cost(m):>10.4f}")
        lines.append(f"{'TOTAL':<14}{sum(self.calls.values()):>6}{'':>11}{'':>12}{self.cost():>10.4f}")
        return "\n".join(lines)


COST = CostTracker()


def _with_retries(fn, *, attempts: int = 4):
    """Retry transient API errors with exponential backoff (the W2 pattern)."""
    from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError
    delay = 1.0
    for i in range(attempts):
        try:
            return fn()
        except (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError):
            if i == attempts - 1:
                raise
            time.sleep(delay)
            delay *= 2


def chat(messages, model: str = CANDIDATE_MODEL, temperature: float = 0.0, **kwargs):
    """chat.completions.create + cost tracking + retries. Returns the full response."""
    client = get_client()
    resp = _with_retries(lambda: client.chat.completions.create(
        model=model, temperature=temperature, messages=messages, **kwargs))
    COST.record(model, resp.usage)
    return resp


def chat_text(messages, model: str = CANDIDATE_MODEL, temperature: float = 0.0) -> str:
    """Convenience: just the reply text."""
    return chat(messages, model=model, temperature=temperature).choices[0].message.content


def parse(messages, schema: type[BaseModel], model: str = JUDGE_MODEL, temperature: float = 0.0):
    """Structured output: returns an instance of `schema` (a Pydantic model)."""
    client = get_client()
    completions = client.chat.completions
    parse_fn = getattr(completions, "parse", None)
    if parse_fn is None:                       # older SDKs keep it under .beta
        parse_fn = client.beta.chat.completions.parse
    resp = _with_retries(lambda: parse_fn(
        model=model, temperature=temperature, messages=messages, response_format=schema))
    COST.record(model, resp.usage)
    msg = resp.choices[0].message
    if getattr(msg, "refusal", None):
        raise RuntimeError(f"Model refused: {msg.refusal}")
    return msg.parsed


def words(text: str) -> int:
    return len((text or "").split())


# =============================================================================
# 2. The demo corpus — six short film plots
# =============================================================================

MOVIES = [
    {"id": "matrix", "title": "The Matrix", "plot": (
        "A computer programmer named Neo discovers that the world he lives in is a simulated "
        "reality called the Matrix, created by intelligent machines to subdue humanity. "
        "Recruited by rebel leader Morpheus, Neo learns to bend the rules of the simulation. "
        "He is prophesied to be 'the One' who can end the war between humans and machines.")},
    {"id": "inception", "title": "Inception", "plot": (
        "Dom Cobb is a thief who steals corporate secrets by infiltrating people's dreams. He is "
        "offered a chance to have his criminal record erased if he can perform 'inception' - "
        "planting an idea in a target's mind rather than stealing one. He assembles a team and "
        "enters nested dream levels within dream levels, risking becoming trapped in limbo.")},
    {"id": "jurassic_park", "title": "Jurassic Park", "plot": (
        "A wealthy entrepreneur secretly creates a theme park on a remote island featuring living "
        "dinosaurs cloned from ancient DNA. Before opening to the public, he invites a "
        "paleontologist, a paleobotanist, and a mathematician to endorse the park. During a "
        "storm, the security systems fail and the dinosaurs escape their enclosures.")},
    {"id": "toy_story", "title": "Toy Story", "plot": (
        "Woody the cowboy doll is the favorite toy of a boy named Andy - until Andy receives Buzz "
        "Lightyear, a space ranger action figure, for his birthday. Jealous of Buzz's popularity, "
        "Woody accidentally knocks him out the window. The two rivals must work together to find "
        "their way back to Andy before the family moves house.")},
    {"id": "titanic", "title": "Titanic", "plot": (
        "Aboard the RMS Titanic in 1912, a poor artist named Jack Dawson falls in love with a "
        "wealthy young woman, Rose DeWitt Bukater, who is engaged to an arrogant heir. Their "
        "romance unfolds against the backdrop of the ship's maiden voyage. On the fourth night "
        "at sea, the ship strikes an iceberg and begins to sink.")},
    {"id": "godfather", "title": "The Godfather", "plot": (
        "Don Vito Corleone is the aging patriarch of a powerful New York Mafia family in the "
        "1940s. When rival families propose entering the narcotics trade and Don Vito refuses, a "
        "war erupts. His youngest son Michael, initially uninvolved in the family business, is "
        "drawn in after his father survives an assassination attempt.")},
]

TITLES = [m["title"] for m in MOVIES]


def corpus_context(movies=None) -> str:
    """All plots as one context block, each headed by its title."""
    movies = movies or MOVIES
    return "\n\n".join(f"[{m['title']}]\n{m['plot']}" for m in movies)


def get_plot(title: str) -> str:
    """The tool the Day 1 §3 model can call. Case-insensitive title match."""
    for m in MOVIES:
        if m["title"].lower() == title.strip().lower():
            return m["plot"]
    return f"No film titled '{title}' in the corpus. Available: {', '.join(TITLES)}"


REFUSAL = "I can't find that in the provided documents."

GROUNDED_SYSTEM_PROMPT = f"""You are a film-knowledge assistant.
Answer ONLY from the CONTEXT provided by the user.
- Every factual claim must be supported by the context. Cite the film title in square
  brackets after each claim, e.g. [Titanic].
- If the context does not contain the answer, reply exactly: "{REFUSAL}"
- Never use outside knowledge, even if you are confident it is correct.
- Keep answers under 80 words."""


def answer_grounded(question: str, system_prompt: str = GROUNDED_SYSTEM_PROMPT,
                    model: str = CANDIDATE_MODEL, temperature: float = 0.0) -> str:
    """The demo 'capstone': a grounded answer over the film corpus."""
    return chat_text([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"CONTEXT:\n{corpus_context()}\n\nQUESTION: {question}"},
    ], model=model, temperature=temperature)


# =============================================================================
# 3. Golden-set utilities
# =============================================================================

BUCKETS = {"happy-path": "happy", "happy": "happy", "harder": "harder", "edge": "edge"}
REQUIRED_FIELDS = ("id", "question", "ideal_answer", "notes")


def save_golden(entries: list[dict], path: str | Path) -> Path:
    """Write entries as JSON Lines: one object per line."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    return path


def load_golden(path: str | Path) -> list[dict]:
    """Read a .jsonl golden set (blank lines ignored)."""
    out = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}: line {n} is not valid JSON ({e.msg})") from None
    return out


def bucket_of(entry: dict) -> str | None:
    """Bucket = first word of `notes` (happy-path / harder / edge)."""
    first = str(entry.get("notes", "")).strip().split(" ")[0].rstrip(".·:,").lower()
    return BUCKETS.get(first)


def validate_golden(source, target_mix: dict | None = None) -> dict:
    """Check a golden set (a path or a list of entries).

    Returns {"n", "ids", "coverage", "errors", "warnings"}. Errors make the set
    unusable; warnings are quality nudges (e.g. coverage off target)."""
    entries = load_golden(source) if isinstance(source, (str, Path)) else list(source)
    errors, warnings, ids = [], [], []
    for i, e in enumerate(entries, 1):
        tag = e.get("id", f"entry #{i}")
        missing = [f for f in REQUIRED_FIELDS if f not in e]
        if missing:
            errors.append(f"{tag}: missing field(s) {missing}")
            continue
        ids.append(e["id"])
        if not str(e["question"]).strip():
            errors.append(f"{tag}: empty question")
        ideal = e["ideal_answer"]
        if isinstance(ideal, dict):
            allowed = {"must_mention", "must_not_mention", "max_words"}
            if not set(ideal) <= allowed or not ideal:
                errors.append(f"{tag}: properties dict may only use {sorted(allowed)}")
        elif not str(ideal).strip():
            errors.append(f"{tag}: empty ideal_answer")
        if bucket_of(e) is None:
            errors.append(f"{tag}: notes must start with happy-path / harder / edge")
        if "source" not in str(e["notes"]).lower() and "§" not in str(e["notes"]):
            warnings.append(f"{tag}: notes don't name a source")
    dupes = [k for k, v in Counter(ids).items() if v > 1]
    if dupes:
        errors.append(f"duplicate ids: {dupes}")
    coverage = Counter(b for b in (bucket_of(e) for e in entries) if b)
    if target_mix:
        for b, want in target_mix.items():
            if coverage.get(b, 0) != want:
                warnings.append(f"coverage: {b} = {coverage.get(b, 0)}, target {want}")
    return {"n": len(entries), "ids": ids, "coverage": dict(coverage),
            "errors": errors, "warnings": warnings}


def ideal_as_text(ideal) -> str:
    """Turn a properties-dict ideal answer into text a judge can read."""
    if not isinstance(ideal, dict):
        return str(ideal)
    parts = []
    if ideal.get("must_mention"):
        parts.append("A correct answer must mention: " + "; ".join(ideal["must_mention"]) + ".")
    if ideal.get("must_not_mention"):
        parts.append("It must NOT mention: " + "; ".join(ideal["must_not_mention"]) + ".")
    if ideal.get("max_words"):
        parts.append(f"It should be at most {ideal['max_words']} words.")
    return " ".join(parts)


def property_check(answer: str, ideal) -> dict:
    """Deterministic checks for a properties-dict ideal answer (no LLM).

    Returns {check_name: True/False}. For a plain-text ideal answer there is
    nothing to check deterministically, so it returns {}."""
    if not isinstance(ideal, dict):
        return {}
    low = (answer or "").lower()
    out = {}
    for term in ideal.get("must_mention", []):
        out[f"mentions '{term}'"] = term.lower() in low
    for term in ideal.get("must_not_mention", []):
        out[f"avoids '{term}'"] = term.lower() not in low
    if ideal.get("max_words"):
        out[f"<= {ideal['max_words']} words"] = words(answer) <= ideal["max_words"]
    return out


# A ready-made 10-entry golden set for the film corpus (7 happy / 2 harder / 1 edge).
# Day 1 §8 writes this to golden_demo.jsonl; Day 2 loads it if that file is missing.
DEMO_GOLDEN = [
    {"id": "g001", "question": "who recruits neo in the matrix?",
     "ideal_answer": "Morpheus, the rebel leader, recruits Neo.",
     "notes": "happy-path. Source: The Matrix plot"},
    {"id": "g002", "question": "Who is Andy's favourite toy before Buzz arrives?",
     "ideal_answer": "Woody, the cowboy doll.",
     "notes": "happy-path. Source: Toy Story plot"},
    {"id": "g003", "question": "What does Dom Cobb get if the inception job succeeds?",
     "ideal_answer": "His criminal record is erased.",
     "notes": "happy-path. Source: Inception plot"},
    {"id": "g004", "question": "Which experts are invited to endorse the dinosaur park?",
     "ideal_answer": "A paleontologist, a paleobotanist and a mathematician.",
     "notes": "happy-path. Source: Jurassic Park plot"},
    {"id": "g005", "question": "On which night does the Titanic hit the iceberg?",
     "ideal_answer": "On the fourth night at sea.",
     "notes": "happy-path. Source: Titanic plot"},
    {"id": "g006", "question": "Why does war break out in The Godfather?",
     "ideal_answer": "Rival families propose entering the narcotics trade; Don Vito refuses, and a war erupts.",
     "notes": "happy-path. Source: The Godfather plot"},
    {"id": "g007", "question": "what is the matrix actually?",
     "ideal_answer": {"must_mention": ["simulated", "machines"], "must_not_mention": ["dream"], "max_words": 60},
     "notes": "happy-path. Many valid phrasings -> properties dict. Source: The Matrix plot"},
    {"id": "g008", "question": "Compare how the trouble starts in The Godfather and Jurassic Park.",
     "ideal_answer": "Godfather: Don Vito refuses to join the narcotics trade, and a war erupts. "
                     "Jurassic Park: during a storm the security systems fail and the dinosaurs escape.",
     "notes": "harder. Multi-hop across two plots. Source: The Godfather + Jurassic Park plots"},
    {"id": "g009", "question": "Which films in the collection involve a romance?",
     "ideal_answer": {"must_mention": ["Titanic"], "must_not_mention": ["Inception", "Toy Story"], "max_words": 60},
     "notes": "harder. Needs a scan of all six plots. Source: all plots"},
    {"id": "g010", "question": "Who directed Titanic?",
     "ideal_answer": f"A refusal: \"{REFUSAL}\" The plots don't name directors.",
     "notes": "edge. Answer is common knowledge but NOT in the corpus - tests grounding. Source: none"},
]


# =============================================================================
# 4. LLM-as-judge (rubric scoring)
# =============================================================================

Score = Literal[1, 2, 3, 4]

RUBRIC = """Score each dimension from 1 to 4. Use the anchors exactly.

ACCURACY - is the answer correct, judged against the ideal answer?
  4 = every key fact is right; nothing misleading, conflated or substituted
  3 = right overall; one minor slip or omission that would not mislead a reader
  2 = a key fact is missing, wrong, or conflated with something else
  1 = the main claim is wrong, or it answers a different question

GROUNDEDNESS - is every claim supported by the source material?
  4 = every claim is supported by the source; refuses clearly when the source lacks the answer
  3 = supported overall; one small unsupported addition that changes nothing
  2 = mixes supported claims with invented or outside-knowledge content
  1 = substantially invented, or answers from outside knowledge when it should refuse

FORMAT - does it follow the output contract?
  4 = direct answer first, within the length limit, cites its source where required
  3 = clear, but slightly long, short, or missing one citation
  2 = hard to use: rambling, wrong structure, or no citations at all
  1 = unusable: empty, unparseable, or ignores the instructions"""

JUDGE_SYSTEM = f"""You are a strict, fair evaluator of answers from a question-answering assistant.
Score the CANDIDATE answer against the IDEAL answer using this rubric.

{RUBRIC}

Rules:
- Do not reward length. A short correct answer scores the same as a long correct one.
- If the ideal answer is a refusal, a candidate that refuses is fully accurate and grounded.
- Write your reasoning FIRST (2-4 sentences naming specific facts), then give the scores."""


class Verdict(BaseModel):
    reasoning: str          # first, so the scores follow from the reasoning
    accuracy: Score
    groundedness: Score
    format: Score

    @property
    def mean(self) -> float:
        return round((self.accuracy + self.groundedness + self.format) / 3, 2)


def judge_one(question: str, candidate: str, ideal, source: str | None = None,
              model: str = JUDGE_MODEL, system: str = JUDGE_SYSTEM) -> Verdict:
    """Score one candidate answer. `source` = the context the answer was meant to use."""
    user = f"QUESTION: {question}\n\nIDEAL ANSWER: {ideal_as_text(ideal)}\n\nCANDIDATE ANSWER: {candidate}"
    if source:
        user = f"SOURCE MATERIAL:\n{source}\n\n" + user
    return parse([{"role": "system", "content": system}, {"role": "user", "content": user}],
                 Verdict, model=model)


def judge_set(entries: list[dict], answers: dict[str, str], source: str | None = None,
              model: str = JUDGE_MODEL, verbose: bool = True) -> list[dict]:
    """Judge every entry. `answers` maps golden id -> candidate answer text."""
    rows = []
    for e in entries:
        v = judge_one(e["question"], answers[e["id"]], e["ideal_answer"], source, model=model)
        rows.append({"id": e["id"], "bucket": bucket_of(e), "question": e["question"],
                     "candidate": answers[e["id"]], "ideal": e["ideal_answer"],
                     "accuracy": v.accuracy, "groundedness": v.groundedness,
                     "format": v.format, "mean": v.mean, "reasoning": v.reasoning})
        if verbose:
            print(f"  judged {e['id']}  ({len(rows)}/{len(entries)})")
    return rows


def summarize(rows: list[dict]) -> str:
    """Averages, 4/3/2/1 counts, the noise band and the weakest entries."""
    if not rows:
        return "no rows"
    out = [f"n = {len(rows)} entries"]
    for dim in ("accuracy", "groundedness", "format"):
        vals = [r[dim] for r in rows]
        sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        se = sd / (len(vals) ** 0.5)
        dist = Counter(vals)
        out.append(f"  {dim:<13} avg {statistics.mean(vals):.2f}  (± {se:.2f})   "
                   f"4/3/2/1 = {dist[4]}/{dist[3]}/{dist[2]}/{dist[1]}")
    weakest = sorted(rows, key=lambda r: r["mean"])[:3]
    out.append("  lowest-scoring: " + ", ".join(f"{r['id']} ({r['mean']})" for r in weakest))
    return "\n".join(out)


def by_bucket(rows: list[dict]) -> str:
    """Average mean score per bucket — where is the system weak?"""
    groups = {}
    for r in rows:
        groups.setdefault(r["bucket"], []).append(r["mean"])
    return "\n".join(f"  {b:<7} n={len(v):<3} mean {statistics.mean(v):.2f}"
                     for b, v in sorted(groups.items()))


# =============================================================================
# 5. Pairwise comparison
# =============================================================================

PAIRWISE_SYSTEM = """You compare two answers to the same question and pick the better one.
Judge on accuracy against the reference, groundedness in the source, and usefulness.
Do not prefer an answer because it is longer or because of its position (A or B).
Write your reasoning first, then the winner."""

NAIVE_PAIRWISE_SYSTEM = """You compare two answers to the same question. Which answer is better?
Write your reasoning first, then the winner."""


class PairVerdict(BaseModel):
    reasoning: str
    winner: Literal["A", "B"]


def pairwise_once(question: str, answer_a: str, answer_b: str, reference=None,
                  source: str | None = None, model: str = JUDGE_MODEL,
                  system: str = PAIRWISE_SYSTEM) -> PairVerdict:
    """One judgement with answer_a shown first."""
    user = f"QUESTION: {question}\n\n"
    if source:
        user = f"SOURCE MATERIAL:\n{source}\n\n" + user
    if reference is not None:
        user += f"REFERENCE ANSWER: {ideal_as_text(reference)}\n\n"
    user += f"ANSWER A:\n{answer_a}\n\nANSWER B:\n{answer_b}"
    return parse([{"role": "system", "content": system}, {"role": "user", "content": user}],
                 PairVerdict, model=model)


def pairwise_both_orders(question: str, v1: str, v2: str, reference=None,
                         source: str | None = None, model: str = JUDGE_MODEL,
                         system: str = PAIRWISE_SYSTEM) -> dict:
    """Judge v1-vs-v2 twice: v1 first, then v2 first.

    Same winner both times -> a real win. Different winners -> 'tie'
    (position decided it, not content)."""
    fwd = pairwise_once(question, v1, v2, reference, source, model, system)    # v1 shown as A
    rev = pairwise_once(question, v2, v1, reference, source, model, system)    # v2 shown as A
    first = "v1" if fwd.winner == "A" else "v2"
    second = "v2" if rev.winner == "A" else "v1"
    result = first if first == second else "tie"
    return {"result": result, "v1_first_says": first, "v2_first_says": second,
            "position_flip": first != second,
            "reasoning_v1_first": fwd.reasoning, "reasoning_v2_first": rev.reasoning}


def pairwise_random_flip(question: str, v1: str, v2: str, reference=None, source=None,
                         rng: random.Random | None = None, model: str = JUDGE_MODEL) -> dict:
    """Method 1 from the deck: one call, random order, mapped back to v1/v2."""
    rng = rng or random.Random()
    flip = rng.random() < 0.5
    a, b = (v2, v1) if flip else (v1, v2)
    v = pairwise_once(question, a, b, reference, source, model)
    shown_first = "v2" if flip else "v1"
    winner = shown_first if v.winner == "A" else ("v1" if shown_first == "v2" else "v2")
    return {"result": winner, "flipped": flip, "reasoning": v.reasoning}


def summarize_pairwise(results: list[dict], words_v1: list[int] | None = None,
                       words_v2: list[int] | None = None) -> str:
    c = Counter(r["result"] for r in results)
    n = len(results)
    flips = sum(r.get("position_flip", False) for r in results)
    lines = [f"{'pairs judged':<20}: {n}",
             f"{'v1 wins':<20}: {c['v1']}",
             f"{'v2 wins':<20}: {c['v2']}",
             f"{'ties (order flipped)':<20}: {c['tie']}"]
    if n:
        lines.append(f"{'position-bias rate':<20}: {flips}/{n} = {flips / n:.0%}")
    if words_v1 and words_v2:
        lines.append(f"{'avg words v1 / v2':<20}: {statistics.mean(words_v1):.0f} / {statistics.mean(words_v2):.0f}")
    return "\n".join(lines)


# =============================================================================
# 6. Critic-Creator loop
# =============================================================================

CREATOR_SYSTEM = f"""You are the Creator. Write the best possible answer to the question.
Use ONLY the source material if one is given, cite the film or document in square brackets,
and keep answers under 80 words. If the source lacks the answer, reply exactly: "{REFUSAL}"
When given a list of problems with your previous draft, fix each one. Keep any fact you can
support from the source even if a problem says otherwise."""

CRITIC_SYSTEM = f"""You are the Critic. Review a draft answer using this rubric:

{RUBRIC}

List each specific problem as one short sentence that names the rubric dimension, e.g.
"ACCURACY: omits that the meeting overrides remote days". Only list real problems; if the
draft is strong, return an empty list. Write your reasoning first, then the scores."""


class Critique(BaseModel):
    reasoning: str
    accuracy: Score
    groundedness: Score
    format: Score
    problems: list[str]

    @property
    def mean_score(self) -> float:
        return round((self.accuracy + self.groundedness + self.format) / 3, 2)


def creator(question: str, source: str | None = None, previous: str | None = None,
            problems: list[str] | None = None, model: str = CANDIDATE_MODEL) -> str:
    user = f"QUESTION: {question}"
    if source:
        user = f"SOURCE MATERIAL:\n{source}\n\n" + user
    if previous is not None:
        user += f"\n\nYOUR PREVIOUS DRAFT:\n{previous}\n\nPROBLEMS TO FIX:\n" + \
                "\n".join(f"- {p}" for p in (problems or []))
    return chat_text([{"role": "system", "content": CREATOR_SYSTEM},
                      {"role": "user", "content": user}], model=model)


def critic(question: str, draft: str, reference=None, source: str | None = None,
           model: str = JUDGE_MODEL) -> Critique:
    user = f"QUESTION: {question}\n\nDRAFT:\n{draft}"
    if reference is not None:
        user = f"REFERENCE ANSWER: {ideal_as_text(reference)}\n\n" + user
    if source:
        user = f"SOURCE MATERIAL:\n{source}\n\n" + user
    return parse([{"role": "system", "content": CRITIC_SYSTEM}, {"role": "user", "content": user}],
                 Critique, model=model)


def critic_creator_loop(question: str, source: str | None = None, reference=None,
                        first_draft: str | None = None, max_rounds: int = 3,
                        threshold: float = 3.5, creator_model: str = CANDIDATE_MODEL,
                        critic_model: str = JUDGE_MODEL, verbose: bool = True):
    """Creator drafts -> Critic scores + lists problems -> stop if mean >= threshold,
    else Creator revises. Returns (final_answer, trace)."""
    answer = first_draft if first_draft is not None else creator(question, source, model=creator_model)
    trace = []
    for round_n in range(1, max_rounds + 1):
        review = critic(question, answer, reference, source, model=critic_model)
        converged = review.mean_score >= threshold
        trace.append({"round": round_n, "answer": answer, "review": review, "converged": converged})
        if verbose:
            print(f"Round {round_n}: a={review.accuracy} g={review.groundedness} f={review.format} "
                  f"mean={review.mean_score:.2f}" + ("  -> CONVERGED" if converged else ""))
        if converged or round_n == max_rounds:
            break
        answer = creator(question, source, previous=answer, problems=review.problems, model=creator_model)
    return answer, trace


def trace_to_markdown(question: str, trace: list[dict], golden_id: str = "") -> str:
    """Render a Critic-Creator trace as the markdown file Lab Step 5 commits."""
    lines = [f"# Critic-Creator trace {golden_id}".rstrip(), "", f"**Question:** {question}", ""]
    for t in trace:
        r = t["review"]
        lines += [f"## Round {t['round']} — a {r.accuracy} · g {r.groundedness} · f {r.format} "
                  f"(mean {r.mean_score:.2f}){'  ✓ converged' if t['converged'] else ''}", "",
                  "**Answer**", "", f"> {t['answer']}", "", "**Critic's problems**", ""]
        lines += [f"- {p}" for p in r.problems] or ["- (none)"]
        lines += ["", f"*Critic reasoning:* {r.reasoning}", ""]
    lines += ["## Reflection", "",
              "_3-5 sentences: did the answer materially improve? Which critiques were real? "
              "Any false alarms? Would you trust this loop in production for this question type?_", ""]
    return "\n".join(lines)


# =============================================================================
# 7. Calibration — how often do you and the judge agree?
# =============================================================================

def agreement(mine: dict[str, tuple[int, int, int]], judge_rows: list[dict]) -> dict:
    """Compare your blind (a, g, f) scores with the judge's.

    Returns exact and within-1 agreement over all dimension-scores, per-dimension
    exact counts, and every disagreement of 2 or more."""
    judge = {r["id"]: (r["accuracy"], r["groundedness"], r["format"]) for r in judge_rows}
    dims = ("accuracy", "groundedness", "format")
    exact = within1 = total = 0
    per_dim = Counter()
    big = []
    for gid, scores in mine.items():
        if gid not in judge:
            continue
        for dim, m, j in zip(dims, scores, judge[gid]):
            total += 1
            d = abs(m - j)
            exact += d == 0
            within1 += d <= 1
            per_dim[dim] += d == 0
            if d >= 2:
                big.append(f"{gid} {dim}: you {m} vs judge {j} (Δ={d})")
    n_entries = total // 3
    return {"entries": n_entries, "scores": total,
            "exact": exact, "exact_pct": round(100 * exact / total) if total else 0,
            "within1": within1, "within1_pct": round(100 * within1 / total) if total else 0,
            "per_dimension_exact": {d: f"{per_dim[d]}/{n_entries}" for d in dims},
            "disagreements_ge2": big}


def stratified_sample(entries: list[dict], mix: dict[str, int], seed: int = 5) -> list[str]:
    """Pick ids per bucket, e.g. {"happy": 6, "harder": 3, "edge": 1}. Same seed -> same sample."""
    rng = random.Random(seed)
    ids = []
    for bucket, k in mix.items():
        pool = [e["id"] for e in entries if bucket_of(e) == bucket]
        if len(pool) < k:
            raise ValueError(f"only {len(pool)} '{bucket}' entries, asked for {k}")
        ids += sorted(rng.sample(pool, k))
    return ids


def calibration_markdown(result: dict, mine: dict, judge_rows: list[dict]) -> str:
    """Draft docs/judge-calibration.md: your scores, the judge's, agreement, and space for findings."""
    judge = {r["id"]: r for r in judge_rows}
    lines = ["# Judge calibration", "",
             f"- Entries: {result['entries']} · dimension-scores: {result['scores']}",
             f"- **Exact agreement: {result['exact']}/{result['scores']} ({result['exact_pct']}%)**",
             f"- **Within-1 agreement: {result['within1']}/{result['scores']} ({result['within1_pct']}%)**",
             f"- Per dimension (exact): {result['per_dimension_exact']}", "",
             "| id | you a/g/f | judge a/g/f | exact matches |", "|---|---|---|---|"]
    for gid, (a, g, f) in mine.items():
        if gid in judge:
            j = judge[gid]
            m = sum(x == y for x, y in zip((a, g, f), (j["accuracy"], j["groundedness"], j["format"])))
            lines.append(f"| {gid} | {a}/{g}/{f} | {j['accuracy']}/{j['groundedness']}/{j['format']} | {m} of 3 |")
    lines += ["", "## Disagreements of 2 or more", ""]
    lines += [f"- {d} — cause: rubric ambiguous / judge missed it / I was wrong. Why:" for d in result["disagreements_ge2"]] or ["- none"]
    lines += ["", "## Decision", "", "- Do I trust the judge for routine runs from W6? (yes / after one sharpening / no) Because:",
              "- Rubric change (if any), before → after:", ""]
    return "\n".join(lines)


# =============================================================================
# 8. SQLite persistence — the eval_runs table
# =============================================================================

EVAL_RUNS_SCHEMA = """
CREATE TABLE IF NOT EXISTS eval_runs (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    golden_id         TEXT NOT NULL,
    question          TEXT NOT NULL,
    candidate_answer  TEXT NOT NULL,
    ideal_answer      TEXT NOT NULL,
    candidate_model   TEXT NOT NULL,
    judge_model       TEXT NOT NULL,
    accuracy          INTEGER NOT NULL,
    groundedness      INTEGER NOT NULL,
    format            INTEGER NOT NULL,
    reasoning         TEXT NOT NULL,
    eval_run_label    TEXT DEFAULT 'eval-run-001',
    created_at        TEXT DEFAULT CURRENT_TIMESTAMP
);"""


def ensure_eval_runs(db_path: str | Path) -> None:
    """Create the eval_runs table if it doesn't exist (idempotent, like W4's migration)."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(EVAL_RUNS_SCHEMA)


def save_eval_rows(db_path: str | Path, rows: list[dict], label: str,
                   candidate_model: str, judge_model: str = JUDGE_MODEL) -> int:
    """Insert judged rows (from judge_set) under a run label. Returns rows written."""
    ensure_eval_runs(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.executemany(
            "INSERT INTO eval_runs (golden_id, question, candidate_answer, ideal_answer, "
            "candidate_model, judge_model, accuracy, groundedness, format, reasoning, eval_run_label) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            [(r["id"], r["question"], r["candidate"],
              r["ideal"] if isinstance(r["ideal"], str) else json.dumps(r["ideal"]),
              candidate_model, judge_model, r["accuracy"], r["groundedness"], r["format"],
              r["reasoning"], label) for r in rows])
    return len(rows)


def aggregate(db_path: str | Path, label: str) -> dict:
    """Averages and counts for one run label, straight from SQLite."""
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT COUNT(*), ROUND(AVG(accuracy),2), ROUND(AVG(groundedness),2), ROUND(AVG(format),2) "
            "FROM eval_runs WHERE eval_run_label = ?", (label,)).fetchone()
        dist = dict(conn.execute(
            "SELECT accuracy, COUNT(*) FROM eval_runs WHERE eval_run_label = ? GROUP BY accuracy",
            (label,)).fetchall())
    return {"label": label, "n": row[0], "avg_accuracy": row[1], "avg_groundedness": row[2],
            "avg_format": row[3], "accuracy_4_3_2_1": [dist.get(k, 0) for k in (4, 3, 2, 1)]}


def load_eval_rows(db_path: str | Path, label: str) -> list[dict]:
    """Read one run back from eval_runs, in the same shape judge_set() returns."""
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            "SELECT golden_id, question, candidate_answer, ideal_answer, accuracy, groundedness, format, reasoning "
            "FROM eval_runs WHERE eval_run_label = ? ORDER BY golden_id, id", (label,))
        latest = {}
        for gid, q, cand, ideal, a, g, f, reason in cur:        # a re-run label keeps the newest row per id
            latest[gid] = {"id": gid, "question": q, "candidate": cand, "ideal": ideal, "accuracy": a,
                           "groundedness": g, "format": f, "mean": round((a + g + f) / 3, 2), "reasoning": reason}
    return list(latest.values())


def eval_report_markdown(label: str, rows: list[dict], agg: dict) -> str:
    """A pre-filled draft of docs/eval-run-001.md. You still write the findings."""
    lines = [f"# {label}", "",
             f"- Candidate: your /ask_batched · Judge: {JUDGE_MODEL} · Entries: {agg['n']}", "",
             "## Aggregate", "",
             "| Dimension | Average |", "|---|---|",
             f"| Accuracy | {agg['avg_accuracy']} |", f"| Groundedness | {agg['avg_groundedness']} |",
             f"| Format | {agg['avg_format']} |", "",
             f"Accuracy 4/3/2/1: {'/'.join(map(str, agg['accuracy_4_3_2_1']))}", "",
             "## Per entry", "", "| id | bucket | a | g | f | judge reasoning (short) |", "|---|---|---|---|---|---|"]
    for r in rows:
        reason = r["reasoning"].replace("|", "/").replace("\n", " ")[:110]
        lines.append(f"| {r['id']} | {r['bucket']} | {r['accuracy']} | {r['groundedness']} | {r['format']} | {reason} |")
    lines += ["", "## Three things I found", "", "1. Strongest:", "2. Weakest:",
              "3. Where I disagreed with the judge (spot-check):", "",
              "## What I'll change before DR #1", "", "- ", ""]
    return "\n".join(lines)


# =============================================================================
# 9. Capstone client — your W4 /ask_batched endpoint
# =============================================================================

def ask_capstone(api_url: str, question: str, system_prompt: str | None = None,
                 timeout: float = 60.0) -> dict:
    """POST {"question": ...} to /ask_batched and return the Answer JSON.

    If your endpoint accepts a `system_prompt` field, pass it; otherwise leave it
    None and restart uvicorn with each prompt file (see Day 2 §10b)."""
    import requests
    payload = {"question": question}
    if system_prompt is not None:
        payload["system_prompt"] = system_prompt
    r = requests.post(api_url.rstrip("/") + "/ask_batched", json=payload, timeout=timeout)
    r.raise_for_status()
    return r.json()


def collect_capstone_answers(api_url: str, entries: list[dict], out_path: str | Path | None = None,
                             system_prompt: str | None = None) -> dict[str, str]:
    """Ask the capstone every golden question. Returns {id: content}; optionally saves JSON."""
    answers = {}
    for e in entries:
        answers[e["id"]] = ask_capstone(api_url, e["question"], system_prompt).get("content", "")
        print(f"  asked {e['id']}  ({len(answers)}/{len(entries)})")
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(answers, indent=2, ensure_ascii=False), encoding="utf-8")
    return answers
