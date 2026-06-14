---
tags: [concept, observability, evidence]
updated: 2026-06-03
---
# Tracing & evidence

## Trace early [SDK 83–86]
The SDK turns on tracing for server-side runs by default. A trace shows the workflow run,
model calls, tool calls + outputs, handoffs, guardrails, custom spans. **"Inspect traces
before tuning prompts."** Wrap multi-step work in `with trace("workflow name"):`.

The debugging posture [SDK 86]: don't ask "why did the model say something weird?" — ask
**"what did the run actually do?"** Then read model input, tool call, tool result, active
agent, guardrails, state in order.

Six questions a trace answers [SDK 85]: did it choose the expected tool? did a handoff
happen? did a guardrail run? did approval pause the side effect? where were latency & cost?
what would we add to the eval set tonight?

## The evidence packet [Harness 115], [Intro 76], [DRL 152]
Every meaningful run leaves a packet: task id, prompt/plan path, agent + model version,
changed files / outputs, commands run, test results, **screenshots or traces**, **approval
events**, follow-up tasks. "Without evidence, success is a story. With it, success is a
record someone can audit on Friday." Observability trace example [Intro 94] includes
`tool_calls`, `policy_decisions`, `latency_ms`, `cost_usd`, `outcome`. "If you cannot trace
it, you cannot govern it."

## Our evidence packet (`../evidence/`)
- `traces/` — OpenAI trace IDs + dashboard screenshots + local JSONL of run items.
- `transcripts/` — full CLI sessions of the lab scenario (incl. an approval pause).
- `eval-runs/` — the eval report (scenario id, model, pass/fail, failed assertion, observed
  tools/approvals) + raw outputs.
- persisted `CourseRecommendation` JSON per run.

## "Measure everything" in RL [SU "Researcher"]
The RL analog of tracing: instrument the learning process — mean/std/min/max of returns,
episode lengths, value-function estimates, losses, and exploration params (policy entropy,
ε). "You can't tell it's broken if you can't see it breaking." Broken RL **fails silently**,
so the reward curve and these stats *are* the trace. See [[spinning-up-deep-rl]].

Related: [[evals]] · [[runner-and-state]] · [[human-approval]] · [[reinforcement-learning]] ·
[[spinning-up-deep-rl]]
