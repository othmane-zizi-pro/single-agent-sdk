---
tags: [synthesis, thesis]
updated: 2026-06-14
---
# Overview — the thesis for the RL/DRL assignment

> **The MDP design beats the algorithm.** A sequential-decision agent is only as good as how
> cleanly you frame the decision (state · action · reward · transition · horizon), how
> *honestly* you evaluate it against a fairly-tuned baseline, and whether its safety
> constraints are **enforced, not learned**. The learning algorithm is the easy part.

This is the same doctrine the whole course has taught, now pointed at a *learned* policy
instead of an LLM tool-caller. Earlier the lesson was "the agent is not the model"; here it is
**"the agent is not the algorithm."** The agent is the policy **plus** the MDP framing, the
baseline it must beat, the safety envelope around it, the evaluation that proves it, and the
deploy/shadow/reject decision at the end.

Every deck says it in its own dialect:

- **[[../sources/deep-rl-for-agentic-ai|DRL]]:** the **MDP design checklist** — state, allowed
  actions, constraints, transition, reward, horizon, evaluator — "beats the algorithm most of
  the time" [DRL 30–32]; "safety constraints are **enforced, not learned**" [DRL 153];
  reward is "optimized relentlessly, literally, forever," so reward hacking is the default
  failure mode [DRL 147].
- **[[../sources/spinning-up-deep-rl|SU]]:** the precise MDP ⟨S, A, R, P, ρ₀⟩ [SU §7.3], the
  policy-optimization-vs-Q-learning fork [SU §8], and the rigor playbook — **simplest
  algorithm first**, broken RL **fails silently**, **iterate fast in toy envs**, evaluate
  against a **fairly-tuned baseline over ≥3 seeds** [SU "Researcher"].
- **[[../sources/intro-to-agentic-ai|Intro]]:** an agent is the model/policy *plus* memory,
  tools, policies, evaluation, and the execution loop [Intro 7]. *Autonomy needs a boundary.*
  The building-block checklist [Intro 39] is just the MDP design checklist by another name.
- **[[../sources/openai-agents-sdk|SDK]] / [[../sources/harness-engineering|Harness]]:**
  "the agent was wrong; the system was correct" [SDK 2]; "agents amplify the environment they're
  placed in" [Harness 2]. Legibility, evidence, and approvals govern a learned policy exactly
  as they govern an LLM agent — "if you cannot trace it, you cannot govern it" [Intro 94].
- **[[../sources/multi-agent-systems|MAS]]:** "start with one" [MAS 112] — a single, well-framed
  decision agent beats a fancy one. We stay single-agent and single-algorithm-first.

## The three recurring questions — still the spine
1. **Who notices if the agent learns the wrong policy, and when?** [SDK 17] = [DRL 15] → the
   reward curve, the baseline gap, and the policy heatmap *are* the early-warning system.
2. **Would we be comfortable if this ran at 3 a.m. with no human?** [SDK 71] = [Intro 93] →
   only inside a hard action envelope (order caps, no negative cash) + shadow mode first.
3. **What should the model/policy decide vs. code decide vs. a human decide?** [SDK 137] →
   the *policy* picks order quantity; *code* enforces capacity/budget constraints the policy
   may not violate; a *human* signs off on large orders and on the deploy decision.

## How the concepts connect (for this assignment)
[[../concepts/reinforcement-learning]] (now **core**) frames the problem as an MDP and picks
the algorithm by **action space** + operational risk. [[../concepts/agentic-foundations]] gives
the building-block / MDP design checklist. The baseline-vs-agent proof lives in
[[../concepts/evals]], instrumented per [[../concepts/tracing-and-evidence]] ("measure
everything"). Governance is two-layered: hard constraints (the [[../concepts/guardrails|enforced
envelope]]) + a [[../concepts/human-approval|human sign-off]] on deploy and large orders, scaled
by the [[../concepts/autonomy-and-risk|autonomy ladder]] (shadow → staged → autonomous). Breadth:
[[../concepts/cognitive-frameworks]], [[../concepts/multi-agent-coordination]].

The payoff is [[assignment-mapping]]: every requirement of `../../instructions.md` traced to
the concept that justifies our design, and to the concrete decision we'll implement.
