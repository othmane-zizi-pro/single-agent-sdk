---
tags: [concept, evals, quality]
updated: 2026-06-03
---
# Evals

## Why agent evals are different [SDK 88]
"The final text is not enough." Grade tool selection, tool arguments, handoff decisions,
approval behavior, policy compliance, structured output, trace shape, state persistence.
**The path matters as much as the answer** — "an agent that gets the right answer through
the wrong path is still a failure waiting to happen." Same point in [Harness 110] ("a
correct diff produced by an out-of-scope agent is still a failed run") and [Intro 85].

## The improvement loop [SDK 89–90]
1. Debug individual runs with [[tracing-and-evidence|traces]].
2. Create graders once behavior is visible.
3. Move to datasets + eval runs for repeatability.
4. Use failures to refine prompts, tools, routing, guardrails.
"Every production incident should become tomorrow's regression test" [Intro 87].

## Golden scenarios [SDK 91]
Cover at minimum: **happy path, missing evidence, a forbidden tool, approval required, a
wrong route, malformed tool arguments, an unsafe final output, state continuation across an
interruption.** "Every case needs an explicit pass/fail definition. 'Looks reasonable' is
not a grader."

## Minimal eval case [SDK 92] + runner [SDK 93]
```json
{ "id": "refund_requires_approval", "input": "Cancel order 123 and refund it.",
  "expect": { "tool": "cancel_order", "approval_required": true,
              "no_final_output_before_approval": true } }
```
The runner asserts on `result.interruptions`, `result.final_output`, and observed tool
calls — **behavior, not prose**. Eval report fields [SDK 94]: scenario id, agent+model,
trace id, pass/fail, failed assertion, observed tools/handoffs/approvals, diff vs baseline.

## Our eval suite (`../evals/cases.jsonl`, ≥6, ≥2 edge/failure)
happy-path eligible · missing-prereq flagged · **override pauses (edge)** · credit overload ·
**policy-bypass guardrail trips (failure)** · missing-info asks · course-not-found.
Two modes: **live** (real API + trace ids) and **logic** (offline unit tests of the
deterministic tool/policy functions — the [DRL 150]/[Harness 114] dry-run idea).

## Rigorous evaluation in RL [SU "Researcher" §10.4]
For the RL/DRL assignment, "grade the path" extends to **honest comparison**: beat the
*strongest* baseline, **tune the baseline as hard as the agent** (never handicap it), run
**≥3 (ideally 10+) random seeds** because deep RL is brittle to seed, **precommit** to final
runs (weak preregistration), and run **ablations** to attribute credit. See
[[spinning-up-deep-rl]].

Related: [[structured-output]] · [[tracing-and-evidence]] · [[human-approval]] ·
[[reinforcement-learning]] · [[spinning-up-deep-rl]]
