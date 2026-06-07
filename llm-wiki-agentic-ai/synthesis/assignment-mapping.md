---
tags: [synthesis, assignment, design]
updated: 2026-06-03
---
# Assignment mapping — requirement → concept → our design

Maps every `../../instructions.md` requirement and grading category to the wiki concept that
justifies it and the concrete decision in `../../plan.md` / `../../src/advising_agent/`.

## Build requirements
| `instructions.md` asks for | grounded in | our design decision |
|---|---|---|
| **One agent** (no multi-agent, no handoffs) | [[../concepts/orchestration]], [[../concepts/agent]] | single `Agent`; no `handoffs`; split only when the contract changes — it doesn't [SDK 26] |
| **≥2 typed tools** | [[../concepts/typed-tools]] | 4: `search_courses`, `check_prerequisites`, `flag_policy_risk`, `request_advisor_override` — typed args, named side effects [SDK 38] |
| **Structured output** | [[../concepts/structured-output]] | `output_type=CourseRecommendation` (Pydantic) — consumable application data [SDK 30] |
| **One guardrail / escalation, explicit + blocking + named** | [[../concepts/guardrails]], [[../concepts/human-approval]] | **both:** input guardrail `POLICY_BYPASS_OR_OUT_OF_SCOPE` (tripwire) + escalation `ADVISOR_APPROVAL_REQUIRED` (`needs_approval=True` → run pauses) |
| **Clear state strategy** (stored / passed / recomputed) | [[../concepts/runner-and-state]], [[../concepts/local-vs-model-context]] | one strategy = **application-owned replay** (`to_input_list()`); profile **passed** in local context; catalog/policy/eligibility **recomputed** from read-only JSON; resume-from-`RunState` on approval (no `context=` re-pass); avoid duplicate-state bug [SDK 52] |
| **≥5 eval cases (≥2 edge/failure)** | [[../concepts/evals]] | 7 behavior-asserted cases inc. 2 edge/failure; live + offline "logic" modes [SDK 91] |
| **Evidence packet** | [[../concepts/tracing-and-evidence]] | trace ids + screenshots, transcripts, eval report, persisted recommendations [Harness 115] |
| **Reflection (1–2 pp)** | [[../concepts/evals]] (improvement loop) | `../../report/` LaTeX→PDF: what failed, improved, still risky |

## Grading rubric (25 pts) → where we earn it
- **Agent design & use-case clarity (4)** → [[../concepts/agent]], [[../concepts/agentic-foundations]]: narrow job, the three questions [SDK 137], building-block checklist [Intro 39].
- **Correct SDK use — tools, structured output (5)** → [[../concepts/typed-tools]] + [[../concepts/structured-output]].
- **Guardrails, approval, state (5)** → [[../concepts/guardrails]] + [[../concepts/human-approval]] + [[../concepts/runner-and-state]].
- **Eval & trace/evidence (5)** → [[../concepts/evals]] + [[../concepts/tracing-and-evidence]].
- **README, reproducibility (3)** → `../../README.md`: uv setup, run, evals, evidence, arch diagram, 9-item production checklist [SDK 105].
- **Reflection & failure analysis (3)** → report; honest failures, not the illusion everything worked.

## The three-way decision split [SDK 137] for our agent
- **Model decides:** which courses to discuss, phrasing of rationale, when to ask for missing info, when to *propose* an override.
- **Code decides (deterministic [[../concepts/typed-tools|tools]]):** does the course exist, are prereqs met, credit total, which policy rules fire, severity. (Avoids [[../concepts/reinforcement-learning|reward-hacking]] — the model never self-grades eligibility.)
- **Human (advisor) decides:** any override / overload / instructor-permission case — via [[../concepts/human-approval|`ADVISOR_APPROVAL_REQUIRED`]].

## Building-block checklist [Intro 39], answered
objective = help a student pick a valid, low-risk course set · environment = fixture world
(catalog/prereqs/profile/policies) · allowed actions = search/check/flag/recommend/ask;
propose-override-with-approval · memory = `SQLiteSession` + local-context profile · tool
permissions = 4 typed tools, override gated · evaluation = `../../evals/` · stop condition =
structured recommendation OR approval pause OR guardrail block · human-escalation =
`request_advisor_override` + guardrail → "see an advisor."
