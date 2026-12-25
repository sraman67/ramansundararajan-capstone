# ADR 0002: Prompting Strategy for Ticket Analysis

- **Status:** Accepted for the initial capstone implementation; validate with ticket data
- **Date:** 2026-12-25

## Context

The capstone analyzes customer-support tickets and returns routing decisions such as priority, team, response time, and escalation details. These outputs need to be consistent and machine-readable.

In the MP1 comparison on 10 job-posting snippets, few-shot prompting scored highest on extraction accuracy (**3.0/3**) and tied for the highest judge score (**4.0/4**). All five strategies had a **1.0 parse rate**. This is useful evidence, but job-posting extraction is only a proxy for support-ticket routing.

## Decision

Use **few-shot prompting** as the initial strategy for the ticket-analysis prompt. Keep an explicit JSON output contract and add a small set of representative support-ticket examples, especially for billing, urgent escalation, and technical issues. This combination is a starting point; it was not directly tested in MP1 and must be evaluated against labelled tickets before being treated as the best approach.

## Consequences

- Examples can clarify how the routing rules apply to real ticket scenarios.
- The JSON contract keeps the response aligned with downstream application fields.
- Examples add prompt tokens and must be kept consistent with current routing rules.
- Evaluate against labelled support tickets for routing accuracy, parse rate, cost, and latency; do not rely on the job-posting benchmark alone.

## Alternatives considered

- **Structured-only prompting:** Strong fit for fixed output fields, but scored 2.8/3 accuracy and 3.9/4 judge score in MP1.
- **Self-verification:** Scored 2.9/3 accuracy and 4.0/4 judge score, but did not exceed few-shot accuracy in MP1.
- **Chain-of-thought:** Scored 2.7/3 and had the slowest median latency in the comparison.
