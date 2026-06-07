---
tags: [source, foundations]
updated: 2026-06-03
---
# Source — Building Agentic AI Systems (intro)

**Deck code:** `Intro` · 137 slides. The conceptual foundation: what an agent *is* as a
system, and the governance that has to come with autonomy.

## Core ideas
- **Definition [Intro 7–8]:** agentic AI = software that can sense context, reason over
  goals/constraints, choose & execute actions, learn, and collaborate. *The agent is not
  the model* — it is "the model plus memory, tools, policies, evaluation, and the execution
  loop." "If nothing irreversible can happen, you have a chatbot. If something can, you
  have a system." → [[agent]].
- **Four capabilities [Intro 12–16]:** autonomy, reactivity, proactivity, social ability —
  each with a design question. **Autonomy needs a boundary** [Intro 13]: permitted /
  forbidden / approval-required / reversible / spend ceiling / non-negotiable logging.
- **Perceive–Reason–Act–Learn loop [Intro 19–25]** → [[agentic-foundations]]. The loop has
  *audit points*: every serious agent needs a trail from goal to outcome. "No trace, no
  review."
- **Workflows vs agents [Intro 26–28]:** workflows win when the path is known; agents earn
  their keep when the path must be discovered. "The agent label should be earned."
- **The agent stack [Intro 29–39]:** orchestrator, skills, tools, memory (working/episodic/
  semantic/procedural), policy, evaluation. **Building-block checklist [Intro 39]:**
  objective, environment, allowed actions, memory policy, tool permissions, eval method,
  stop condition, human-escalation path. "If any are TBD, it's a prototype with PR copy."
- **AGENTS.md [Intro 34–35]:** repo-level contract (Mission, Roles, Skills, Tools, Memory,
  Evaluation) → [[agents-as-context]] idea, expanded in [[../sources/harness-engineering]].
- **Cognitive frameworks [Intro 57–69]** → [[cognitive-frameworks]]: BDI, OODA, ReAct,
  Reflection, Tree-of-Thoughts, ReWOO, Self-Discover.
- **Multi-agent [Intro 71–82]:** collaboration patterns + anti-patterns → [[multi-agent-coordination]].
- **Eval / safety / governance [Intro 84–96]:** multi-dimensional eval (functionality,
  safety, security, cost, latency, trust); guardrails; **risk levels** low→critical with
  controls; rollout stages (offline→shadow→assistive→semi-auto→autonomous);
  "autonomy should rise only as evidence rises" → [[autonomy-and-risk]].
- **Engineering playbook [Intro 98–107]:** contracts first → prototype one agent → guardrails
  early → compare to a boring baseline → instrument → scale carefully. The mini-labs (agent
  charter, skill card, red-team case) are the assignment in miniature.

## The practical test [Intro 134]
Seven questions: What decision does it own? What action can it take? What can go wrong?
What evidence will we keep? What evals block a bad change? What human can stop it? What
changes after we learn something? — answered for our agent in
[[../synthesis/assignment-mapping]].
