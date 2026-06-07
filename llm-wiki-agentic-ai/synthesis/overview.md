---
tags: [synthesis, thesis]
updated: 2026-06-03
---
# Overview — the one thesis across all five decks

> **The agent is not the model. It is a *system* — model + typed tools + explicit state +
> guardrails + human approval + traces + evals — and the engineering is in everything
> around the model.**

Every deck says this in its own dialect:

- **[[../sources/intro-to-agentic-ai|Intro]]:** "the agent is the model plus memory, tools,
  policies, evaluation, and the execution loop" [Intro 7]. *Autonomy needs a boundary.*
- **[[../sources/openai-agents-sdk|SDK]]:** "the agent was wrong; the system was correct" —
  saved by a typed tool, an approval pause, a trace [SDK 2]. The SDK just *names* the pieces.
- **[[../sources/harness-engineering|Harness]]:** "agents amplify the environment they're
  placed in" [Harness 2]. Legibility, plans, approvals, evidence, cleanup.
- **[[../sources/multi-agent-systems|MAS]]:** societies of agents — but "start with one,"
  and the boring single-agent rules are what keep even big systems sane [MAS 112].
- **[[../sources/deep-rl-for-agentic-ai|DRL]]:** agents that learn from consequences — but
  "safety constraints are enforced, not learned" [DRL 153]; "preference is not permission."

## The three recurring questions
1. **Who notices if the agent is wrong, and when?** [SDK 17] = [DRL 15].
2. **Would we be comfortable if this happened at 3 a.m. with no human?** [SDK 71] = [Intro 93].
3. **What should the model decide / code decide / a human decide?** [SDK 137].

## How the concepts connect
[[../concepts/agent]] is configured by seven fields. Its capabilities are
[[../concepts/typed-tools]] (contracts, not plugins) returning into
[[../concepts/structured-output]]. Secrets/profile ride in
[[../concepts/local-vs-model-context]]. Safety is two-layered:
[[../concepts/guardrails]] (automatic) + [[../concepts/human-approval]] (human pause).
[[../concepts/runner-and-state]] keeps exactly one state strategy.
[[../concepts/tracing-and-evidence]] proves what happened; [[../concepts/evals]] turn
failures into repeatable checks. [[../concepts/orchestration]] explains why we stay
single-agent. Breadth: [[../concepts/agentic-foundations]],
[[../concepts/cognitive-frameworks]], [[../concepts/autonomy-and-risk]],
[[../concepts/reinforcement-learning]], [[../concepts/multi-agent-coordination]].

The payoff is [[assignment-mapping]]: every requirement of `../instructions.md` traced to
the concept that justifies our design.
