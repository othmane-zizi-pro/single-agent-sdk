---
tags: [source, sdk, agents-sdk]
updated: 2026-06-03
---
# Source — Building AI Agents with the OpenAI Agents SDK

**Deck code:** `SDK` · 137 slides · Dr. Fatih Nayebi (MMA). The most directly relevant
deck — it is the SDK we build on and it contains **this assignment's exact lab**.

## Spine of the deck
- **Cold open [SDK 2]:** an agent cancels 12,000 orders at 02:47. Three things saved the
  company — *a typed tool, an approval pause, a trace*. "The agent was wrong. The system
  was correct." That gap is the whole subject.
- **Five words [SDK 5]:** Agent (specialist definition), Runner/run (the loop), tool
  (callable capability), handoff (delegated ownership), result (output + history + state).
- **Mental model [SDK 7]:** an agent = a worker with a job description, model, tools, local
  context, memory/state, safety checks, and a trail. *The agent is not the model.*
- **Agent fields [SDK 24–25]:** `name`, `instructions`, `model`, `tools`, `handoffs`,
  `output_type`, `guardrails`. "Skipping any of them is a decision — usually costly."
- **Start with ONE focused agent [SDK 26]:** "Premature multi-agent design is the most
  common architectural trap." Split only when the *contract* changes.

## The pieces (each is a concept page)
- **Typed tools [SDK 36–40]** → see [[typed-tools]]. `run_action(query)` (poor) →
  `cancel_order(order_id, reason_code)` (better) → `request_order_cancellation` requiring
  approval (best). "A generic tool is a generic blast radius."
- **Structured output [SDK 30–31]** → see [[structured-output]]. `output_type=Pydantic`;
  "the result can become application data."
- **Local vs model context [SDK 32–34]** → see [[local-vs-model-context]].
  `RunContextWrapper`; the model never sees local context.
- **Models [SDK 43–46]:** make model choice explicit; settings are part of the contract.
- **State [SDK 48–52]** → see [[runner-and-state]]. Replay / SDK session / Conversation ID /
  previous-response-ID — **pick exactly one**; mixing = the duplicate-state bug.
- **Orchestration [SDK 56–61]** → see [[orchestration]]. Handoff (specialist owns reply) vs
  agent-as-tool (manager keeps reply). Ownership decides the pattern.
- **Guardrails & approvals [SDK 64–71]** → see [[guardrails]] + [[human-approval]].
  `@input_guardrail` tripwire; `@function_tool(needs_approval=True)` → `interruptions` +
  resume from `result.to_state()`. "Would we be comfortable at 3 a.m. with no human?"
- **Results & state [SDK 73–76]:** result surfaces (`final_output`, `to_input_list`,
  `last_agent`, `last_response_id`, `interruptions`+state). An interrupted run has no final
  answer — that's expected.
- **Tracing [SDK 83–86]** → see [[tracing-and-evidence]]. Inspect traces before tuning.
- **Evals [SDK 88–94]** → see [[evals]]. Golden scenarios; grade the *path*, not just the
  answer; every case needs explicit pass/fail.
- **Production checklist [SDK 105]:** model, tool allowlist, approval policy, state
  strategy, trace policy, eval gate, cost/latency, fallback, rollback.

## The lab — our assignment [SDK 124–126]
> *Course-advising agent.* The agent must: **ask for missing constraints → check policy →
> produce a recommendation → pause before submitting an override → return structured next
> steps.** Graded on agent design, tool design, state, safety, observability, evals.

## Closing question [SDK 137]
What should the **model** decide? What should **code** decide? What should a **human**
decide? — the three-way split we answer in [[../synthesis/assignment-mapping]].
