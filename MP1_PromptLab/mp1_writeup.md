# MP1 Prompt Lab Reflection

## 1. Which strategy won, and on what dimension?

In this ten-snippet run, few-shot performed best overall: it averaged **3.0/3** on extraction accuracy and **4.0/4** from the LLM judge. Every strategy had a **1.0 parse rate**, so formatting reliability did not separate them. Cost was similarly low across the board; the comparison table rounds totals to three decimals, so its `$0.000` entries should not be read as free.

## 2. What surprised me?

I expected chain-of-thought prompting to improve accuracy, but it scored **2.7/3**, below few-shot, and had the slowest median latency at **4.307 seconds** versus **2.400 seconds** for few-shot. I was also glad that all four strategies parsed successfully, including responses that needed the JSON parser to handle formatting.

## 3. For my capstone domain, which strategy would I reach for first?

For the customer-support ticket analysis and routing part of my capstone, I would start with a structured prompt because downstream code needs predictable fields such as priority, route, and response template. I would add a few representative ticket examples for ambiguous cases, since few-shot performed best in this experiment. I would validate that combination on labelled support tickets before assuming the job-posting results transfer.

## 4. If I had another day, what would I try next?

I would build a larger, labelled set of support tickets covering billing issues, urgent low-sentiment cases, ambiguous routing, and missing details. Then I would compare structured prompting with structured-plus-few-shot on the same model, tracking per-field accuracy, parse rate, cost, and latency across repeated runs.
