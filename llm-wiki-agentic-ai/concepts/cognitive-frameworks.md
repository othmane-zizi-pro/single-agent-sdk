---
tags: [concept, reasoning, breadth]
updated: 2026-06-03
---
# Cognitive frameworks

How an agent *thinks*. Frameworks give a team shared vocabulary for "what does the agent
believe / want / commit to, and how should it reason?" [Intro 57].

| framework | best for | one-line shape |
|---|---|---|
| **BDI** | competing goals, mid-term plans | Beliefs → Desires → Intentions → Actions [Intro 60] |
| **OODA** | high-velocity loops | Observe-Orient-Decide-Act, win on timing [Intro 62] |
| **ReAct** | tool-rich language agents | thought → action → observation → revised thought [Intro 64] |
| **Reflection/Reflexion** | self-improvement | add a "what failed?" step after an attempt [Intro 66] |
| **Tree-of-Thoughts** | uncertain planning | expand & score multiple paths, backtrack [Intro 67] |
| **ReWOO / Self-Discover** | cost efficiency / dynamic style | separate plan from execution / pick a reasoning structure [Intro 68] |

Each has a misuse risk [Intro 69]: stale beliefs (BDI), acting on weak evidence (OODA),
tool-output injection (ReAct), self-confirming loops (Reflection), cost without payoff (ToT).

## What our agent uses
Effectively **ReAct** — the SDK agent loop alternates reasoning and typed [[typed-tools|tool]]
calls until it produces the structured recommendation, with a Reflection-style
"ask-for-missing-constraints" step ([SDK 125] "ask for missing constraints"). We don't need
ToT/BDI: the action space is small and policy-bounded.

Related: [[agentic-foundations]] · [[reinforcement-learning]]
