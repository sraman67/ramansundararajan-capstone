"""Calibrate the MP1 few-shot strategy on synthetic support-ticket cases.

Replace or extend CALIBRATION_CASES with 5-10 labelled, anonymised tickets
approved for API processing before using the results for a real decision.
"""

from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI


ROOT_DIR = Path(__file__).resolve().parents[2]
MODEL = "gpt-4o-mini"
RATES = {"in": 0.15 / 1_000_000, "out": 0.60 / 1_000_000}
OUTPUT_FIELDS = (
    "priority",
    "route_to",
    "suggested_response_time",
    "initial_response_template",
    "escalation_trigger",
)

ROUTING_RULES = """
Apply the first matching rule in this order:
1. Enterprise customer with sentiment below 0.3:
   priority=URGENT, route_to=Senior Support, response time=1 hour,
   escalation trigger=If not acknowledged in 30 minutes.
2. Billing product area with a refund, charge, or payment keyword:
   route_to=Billing Team, response time=4 hours,
   template=Billing_Issue_Response.
3. Premium customer with a bug, error, or broken keyword:
   priority=HIGH, route_to=Technical Team, response time=2 hours,
   template=Tech_Error_Response.
4. Otherwise:
   priority=MEDIUM, route_to=General Support, response time=6 hours,
   template=Generic_Response.

For fields not specified by the matched rule, return JSON null. Do not infer
missing values. The five output keys are priority, route_to,
suggested_response_time, initial_response_template, and escalation_trigger.
"""

DEMONSTRATIONS = [
    {
        "input": {
            "customer_tier": "Enterprise",
            "product_area": "Access",
            "sentiment_score": 0.18,
            "extracted_keywords": ["login"],
            "ticket_text": "Our team cannot sign in and this is blocking work.",
        },
        "expected": {
            "priority": "URGENT",
            "route_to": "Senior Support",
            "suggested_response_time": "1 hour",
            "initial_response_template": None,
            "escalation_trigger": "If not acknowledged in 30 minutes",
        },
    },
    {
        "input": {
            "customer_tier": "Standard",
            "product_area": "Billing",
            "sentiment_score": 0.72,
            "extracted_keywords": ["refund", "charge"],
            "ticket_text": "I was charged twice and would like a refund.",
        },
        "expected": {
            "priority": None,
            "route_to": "Billing Team",
            "suggested_response_time": "4 hours",
            "initial_response_template": "Billing_Issue_Response",
            "escalation_trigger": None,
        },
    },
    {
        "input": {
            "customer_tier": "Premium",
            "product_area": "Software",
            "sentiment_score": 0.61,
            "extracted_keywords": ["bug", "error"],
            "ticket_text": "The dashboard has a bug and shows an error on export.",
        },
        "expected": {
            "priority": "HIGH",
            "route_to": "Technical Team",
            "suggested_response_time": "2 hours",
            "initial_response_template": "Tech_Error_Response",
            "escalation_trigger": None,
        },
    },
]

CALIBRATION_CASES = [
    {
        "id": "C01",
        "input": {
            "customer_tier": "Enterprise",
            "product_area": "Access",
            "sentiment_score": 0.22,
            "extracted_keywords": ["locked out", "sign-in"],
            "ticket_text": "Our enterprise team is locked out after repeated sign-in failures.",
        },
        "expected": {
            "priority": "URGENT",
            "route_to": "Senior Support",
            "suggested_response_time": "1 hour",
            "initial_response_template": None,
            "escalation_trigger": "If not acknowledged in 30 minutes",
        },
    },
    {
        "id": "C02",
        "input": {
            "customer_tier": "Standard",
            "product_area": "Billing",
            "sentiment_score": 0.54,
            "extracted_keywords": ["payment", "duplicate"],
            "ticket_text": "A duplicate payment appeared on my latest invoice.",
        },
        "expected": {
            "priority": None,
            "route_to": "Billing Team",
            "suggested_response_time": "4 hours",
            "initial_response_template": "Billing_Issue_Response",
            "escalation_trigger": None,
        },
    },
    {
        "id": "C03",
        "input": {
            "customer_tier": "Premium",
            "product_area": "Platform",
            "sentiment_score": 0.66,
            "extracted_keywords": ["error", "export"],
            "ticket_text": "Exporting the report returns an error for our premium account.",
        },
        "expected": {
            "priority": "HIGH",
            "route_to": "Technical Team",
            "suggested_response_time": "2 hours",
            "initial_response_template": "Tech_Error_Response",
            "escalation_trigger": None,
        },
    },
    {
        "id": "C04",
        "input": {
            "customer_tier": "Standard",
            "product_area": "Software",
            "sentiment_score": 0.24,
            "extracted_keywords": ["error"],
            "ticket_text": "I see an error when opening the settings page.",
        },
        "expected": {
            "priority": "MEDIUM",
            "route_to": "General Support",
            "suggested_response_time": "6 hours",
            "initial_response_template": "Generic_Response",
            "escalation_trigger": None,
        },
    },
    {
        "id": "C05",
        "input": {
            "customer_tier": "Standard",
            "product_area": "Billing",
            "sentiment_score": 0.82,
            "extracted_keywords": ["invoice", "due date"],
            "ticket_text": "Where can I find the due date on my invoice?",
        },
        "expected": {
            "priority": "MEDIUM",
            "route_to": "General Support",
            "suggested_response_time": "6 hours",
            "initial_response_template": "Generic_Response",
            "escalation_trigger": None,
        },
    },
]


def build_messages(ticket: dict[str, Any]) -> list[dict[str, str]]:
    examples = "\n\n".join(
        f"Ticket:\n{json.dumps(example['input'], indent=2)}\n"
        f"Expected JSON:\n{json.dumps(example['expected'], indent=2)}"
        for example in DEMONSTRATIONS
    )
    return [
        {
            "role": "system",
            "content": (
                "You classify customer-support tickets using the supplied routing rules. "
                "Follow the examples, do not invent values, and return only a JSON object "
                "with the five specified output keys.\n\n"
                f"Routing rules:\n{ROUTING_RULES}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"Examples:\n{examples}\n\n"
                f"Classify this new ticket:\n{json.dumps(ticket, indent=2)}"
            ),
        },
    ]


def normalise(value: Any) -> Any:
    return value.strip().casefold() if isinstance(value, str) else value


def compare_fields(actual: dict[str, Any], expected: dict[str, Any]) -> dict[str, bool]:
    return {
        field: (
            field in actual
            and normalise(actual[field]) == normalise(expected[field])
        )
        for field in OUTPUT_FIELDS
    }


def parse_object(content: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def main() -> None:
    load_dotenv(ROOT_DIR / ".env")
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError(f"OPENAI_API_KEY is missing from {ROOT_DIR / '.env'} or the environment.")

    client = OpenAI()
    field_matches = dict.fromkeys(OUTPUT_FIELDS, 0)
    correct_total = 0
    parse_successes = 0
    costs = []
    latencies = []

    for case in CALIBRATION_CASES:
        started_at = time.perf_counter()
        response = client.chat.completions.create(
            model=MODEL,
            messages=build_messages(case["input"]),
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        latency_s = time.perf_counter() - started_at
        content = response.choices[0].message.content
        if not content or not content.strip():
            raise RuntimeError(f"Model returned no response text for {case['id']}.")
        if response.usage is None:
            raise RuntimeError(f"Model returned no token usage for {case['id']}.")

        costs.append(
            response.usage.prompt_tokens * RATES["in"]
            + response.usage.completion_tokens * RATES["out"]
        )
        latencies.append(latency_s)
        prediction = parse_object(content)

        if prediction is None:
            print(f"{case['id']}: JSON parse failed; 0/{len(OUTPUT_FIELDS)} fields matched.")
            continue

        parse_successes += 1
        matches = compare_fields(prediction, case["expected"])
        correct = sum(matches.values())
        correct_total += correct
        for field, matched in matches.items():
            field_matches[field] += int(matched)

        mismatches = [field for field, matched in matches.items() if not matched]
        status = ", ".join(mismatches) if mismatches else "none"
        print(f"{case['id']}: {correct}/{len(OUTPUT_FIELDS)} fields matched; mismatches: {status}")

    case_count = len(CALIBRATION_CASES)
    field_count = case_count * len(OUTPUT_FIELDS)
    print("\nCalibration summary")
    print(f"Overall field accuracy: {correct_total}/{field_count} ({correct_total / field_count:.1%})")
    print(f"JSON parse rate: {parse_successes}/{case_count} ({parse_successes / case_count:.1%})")
    for field, matched in field_matches.items():
        print(f"{field}: {matched}/{case_count} ({matched / case_count:.1%})")
    print(f"Total estimated cost: ${sum(costs):.6f}")
    print(f"Median latency: {statistics.median(latencies):.3f}s")


if __name__ == "__main__":
    main()
