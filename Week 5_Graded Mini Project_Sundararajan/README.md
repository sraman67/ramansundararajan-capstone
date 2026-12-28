# MP1 · Prompt Lab — Compare LLM Strategies on a Task

> *Mini Project 1 · Week 5 deliverable · Foundations phase closing.
> Doable in 3 days. Revision of W1-W5 skills via one integrative build.*

---

## What this package contains

This folder contains the MP1 notebook, its input and scoring data, the saved
comparison and reflection, and supporting course/reference files. The complete
folder layout is shown under [Where this lives in the cohort's repo](#where-this-lives-in-the-cohorts-repo).

---

## At a glance

- **Project:** Compare 5 prompting strategies (zero-shot, few-shot, structured, chain-of-thought, and self-verification) on a structured extraction task.
- **Task:** Extract `company`, `role`, and `years_experience_required` from a job posting snippet.
- **Inputs:** 10 job snippets (provided)
- **Golden set:** 10 reference extractions (provided)
- **Effort:** ~5-8 hours over 3 days
- **Spend:** ~$0.05 to $0.20 on OpenAI API calls
- **Submission:** Notebook + 1-page writeup

---

## Run the notebook

Run the notebook from this project folder so its relative `data/` paths resolve:

1. Install the dependencies:

   ```bash
   python3 -m pip install -r requirements.txt
   ```

2. Ensure `OPENAI_API_KEY` is set in the capstone repository's `.env` file. The notebook loads it from there; do not commit the `.env` file.
3. Open `mp1_prompt_lab.ipynb` in VS Code or Jupyter, select a Python 3.10+ kernel, and run cells from top to bottom. The first code cell also installs the listed requirements into the active notebook kernel.
4. Step 3 sends **50 extraction requests** (10 snippets × 5 strategies) to `gpt-4o-mini`. Step 4 sends **50 judge requests** to `gpt-4o`. These are live API calls and incur usage costs; avoid rerunning them unless needed.
5. Step 5 builds the comparison table. The saved version is in [`mp1_comparison.md`](./mp1_comparison.md).

## Interpret the comparison

- **Accuracy (mean of 3):** Average number of correctly extracted fields per snippet, from 0 to 3; higher is better.
- **Parse rate:** Fraction of responses successfully parsed as JSON; higher is better.
- **Judge score:** The `gpt-4o` judge's average score from 1 to 4; higher is better, but it is a model-based assessment rather than ground truth.
- **Total cost ($):** Sum of `gpt-4o-mini` extraction costs by strategy. The notebook rounds to three decimals, so `0.000` does not mean free. Judge-call costs are not included in this column.
- **Latency p50 (s):** Median extraction-call latency; lower is faster, but network variability can affect it.

In the current saved comparison, few-shot has the highest accuracy (**3.0/3**); few-shot and self-verification tie on judge score (**4.0/4**), and all strategies have a **1.0 parse rate**. These results use only 10 job postings, so treat them as a small experiment—not proof that the same strategy will win on other data or on support tickets.

---

## Where this fits in the curriculum

MP1 sits at the **closing of Phase 1 (Foundations)** — the same week as M1 / DR #1.

It's deliberately small. The point isn't to test new skills; it's to give learners one integrative build that touches everything they learned in W1-W5:

| W1-W5 skill | How MP1 exercises it |
|---|---|
| W1 — System prompt leverage | The 5 strategies *are* 5 different prompting choices |
| W2 — Async batch pipeline | Run 10 inputs × 5 strategies = 50 calls in parallel |
| W3 — Clean code structure | Single notebook with logical section breaks |
| W4 — Cost + latency tracking | Each strategy reports cost/latency for comparison |
| W5 — Golden set + LLM judge | The scoring step uses the W5 judge pattern |

No new concepts. No new tools. Just revision via integration.

---

## Assignment and reference materials

The assignment brief and learner/reference materials included with this folder
are listed in the project tree below. Instructor solution and rubric files are
not included in this folder.

---

## Where this lives in the cohort's repo

In the cohort's repo, the project lives in
`Week 5_Graded Mini Project_Sundararajan/`. Its files are arranged as follows:

```text
Week 5_Graded Mini Project_Sundararajan/
├── README.md                              # run and interpretation instructions
├── Week 5_Graded Mini Project (1).docx    # assignment brief
├── mp1_prompt_lab.ipynb                   # five-strategy experiment
├── mp1_comparison.md                      # saved Step 5 results
├── mp1_writeup.md                         # experiment reflection
├── requirements.txt                       # Python dependencies
├── data/
│   ├── Capstone Milestone 1_Learner Guide.docx  # learner reference
│   ├── golden_set.jsonl                        # expected extractions
│   └── job_snippets.jsonl                      # experiment inputs
├── docs/
│   ├── Capstone Milestone.docx                 # course reference
│   ├── Capstone Milestone 1_Learner Guide.docx # learner reference
│   ├── MP1_FAQ.md                              # project FAQ
│   ├── Week 5_Graded Mini Project (1).docx    # assignment brief copy
│   ├── prompt_engineering_frameworks.md        # prompting reference
│   ├── test.py                                 # auxiliary test script
│   ├── test1.ipynb                             # auxiliary test notebook
│   └── adr/
│       └── 0002-prompting-strategy.md          # capstone strategy decision
└── personal_calibration/
    └── run_ticket_calibration.py               # optional synthetic ticket test
```

Run the notebook with this project folder as the working directory so its
relative `data/` paths resolve. The `docs/` directory contains the listed
reference, FAQ, framework, test, and ADR files.

---

