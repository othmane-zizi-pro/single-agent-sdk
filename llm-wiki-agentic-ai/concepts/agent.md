---
tags: [concept, core]
updated: 2026-06-03
---
# Agent

**The agent is not the model.** It is "the model plus memory, tools, policies, evaluation,
and the execution loop that holds them together" [Intro 7]; "a worker with a job
description, a model, a set of tools, local context, memory/state, safety checks, and a
trail" [SDK 7].

## The seven fields (Agents SDK) [SDK 24–25]
| field | answers |
|---|---|
| `name` | identity in traces & handoff surfaces |
| `instructions` | the job, constraints, style, what to refuse/escalate |
| `model` | quality/cost/latency choice — make it explicit |
| `tools` | the capabilities it can call → [[typed-tools]] |
| `handoffs` | specialists that may take over → [[orchestration]] |
| `output_type` | typed final output → [[structured-output]] |
| `guardrails` | validation & review boundaries → [[guardrails]] |

"Skipping any of them is a decision — usually a costly one."

## Start with ONE focused agent [SDK 26]
"One focused agent is almost always better than five vague specialists." Split **only** when
the *contract* changes (different tools, approval policy, model, output type, or owner of
the answer). "Premature multi-agent design is the most common architectural trap." This is
why our assignment is single-agent → [[orchestration]].

## Instructions: what belongs in them [SDK 28–29]
Say what the agent owns, what it must refuse/escalate, how to use tools, the expected output
shape, and what to do when evidence is missing. **Start static**; dynamic instructions only
when behavior genuinely depends on tenant/user/role. Don't encode the whole app in prose.

## Our agent
`McGill MMA Course Advisor` — one agent, `output_type=CourseRecommendation`, four
[[typed-tools]], one [[guardrails|input guardrail]] + one [[human-approval|approval gate]],
profile in [[local-vs-model-context|local context]]. See
[[../synthesis/assignment-mapping]].

Related: [[agentic-foundations]] · [[runner-and-state]]
