---
tags: [concept, foundations]
updated: 2026-06-03
---
# Agentic foundations: the loop & the checklist

## Perceive → Reason → Act → Learn [Intro 19–25]
- **Perceive:** turn messy signals into usable context. "Most 'the model got confused'
  stories are actually 'perception got it wrong' stories."
- **Reason:** more than "ask the model" — classification, planning, retrieval, constraint
  checks, self-critique. Produce an **inspectable next step**.
- **Act:** where the system touches the world — typed, scoped, logged, reversible when the
  domain allows. "The action layer is where governance lives or dies."
- **Learn:** the next run is better because the last was observed (usually: add an eval
  case, tune a prompt/policy — not retrain).

The loop has **audit points** [Intro 25]: a trail from goal → policy check → tool call →
human review → evidence → outcome. "No trace, no review."

## Workflow vs agent [Intro 26–28]
Workflows win when the path is known; agents earn their keep when the path must be
discovered. "A lot of demos labeled 'agents' are really boring workflow automation. The
agent label should be earned." → Our advisor is genuinely agentic on *which courses to
discuss & what to ask*, but it leans on deterministic [[typed-tools]] for the parts a
workflow does better (eligibility, credit math).

## The building-block checklist [Intro 39]
objective · environment · allowed actions · memory policy · tool permissions · evaluation
method · stop condition · human-escalation path. "If any are still TBD, the system is a
prototype with PR copy." We answer all eight in [[../synthesis/assignment-mapping]].

## Four capabilities & the autonomy boundary [Intro 12–13]
autonomy, reactivity, proactivity, social ability. **Autonomy needs a boundary**: permitted
/ forbidden / approval-required / reversible vs irreversible / spend ceiling / non-negotiable
logging → [[autonomy-and-risk]].

Related: [[agent]] · [[autonomy-and-risk]] · [[cognitive-frameworks]]
