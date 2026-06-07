---
tags: [source, reinforcement-learning, breadth]
updated: 2026-06-03
---
# Source — Deep Reinforcement Learning for Agentic AI

**Deck code:** `DRL` · 189 slides. Module 3: the discipline for agents that **decide
repeatedly and learn from delayed consequences**. Breadth context for us — our advisor does
not *learn* a policy, but the RL lens sharpens reward/risk thinking and the "improvement
loop" behind [[evals]].

## Core ideas
- **Five words [DRL 5]:** state, action, reward, policy, return.
- **When RL fits [DRL 13, 141–142]:** sequential decisions, actions move future state,
  delayed feedback, exploration can be made safe, a simulator/logs exist. "If the decision
  happens once, RL is the wrong tool." Our advisor is **not** an RL problem — it's
  closer to a workflow + policy check + LLM reasoning ([Intro 26–28]).
- **MDP [DRL 30–32]:** ⟨S, A, P, R, γ⟩; the **MDP design checklist** (state, allowed
  actions, constraints, transition, reward, horizon, evaluator) "beats the algorithm most
  of the time." Markov property rarely strictly holds → partial observability.
- **Values & Bellman [DRL 35–48]:** V(s), Q(s,a); Bellman = "value now = immediate reward +
  discounted value of next state"; TD learning; Q-learning update.
- **Exploration [DRL 53–56]:** explore vs exploit; ε-greedy, UCB, softmax, entropy bonus.
  **Exploration is fenced in production** — action limits, holdouts, human approval,
  simulator-first, staged rollout. "An explorer without guardrails is a liability that
  learns."
- **Algorithm families [DRL 57–123]:** model-free vs model-based; on-policy (REINFORCE, A2C,
  **PPO**) vs off-policy (Q-learning, **DQN**, DDPG, TD3, **SAC**). Pick by action space &
  operational risk; "fancy is rarely required." DQN = Q-learning + replay buffer + target
  network. PPO = clipped on-policy actor-critic ("change carefully").
- **RLHF [DRL 125–138]:** when reward "is a paragraph, not a number," learn a reward model
  from human *comparisons*, then PPO-fine-tune with a KL leash. Risks: rater inconsistency,
  reward-model gaming, sycophancy, over-refusal. "Preference is not permission" — hard rules
  still apply. This is the alignment story behind the LLMs our agent uses.
- **Reward hacking [DRL 147]:** the agent maximizes the number while violating intent
  (engagement→addictive content, conversion→over-discounting, queue-clearing→unresolved
  tickets). "Every one of these is the agent doing exactly what you told it to." →
  [[reward-design-and-hacking]] within [[reinforcement-learning]].
- **Practical stack [DRL 143–153]:** problem formulation → simulator/logs → baseline →
  training → offline eval → guarded rollout → monitoring. **Safety constraints are
  enforced, not learned** — "RL is allowed to optimize within boundaries; it is not allowed
  to discover them by running into the wall." Mirrors [[autonomy-and-risk]].

## Takeaway for our build
"If this agent learns the wrong policy, who notices, and when?" [DRL 15] is the same
question as [SDK 17]. We answer it with hard policy checks + an [[human-approval|approval
gate]], not a learned reward. The RL deck's reward-hacking warning is why our *tools*
(not the model) compute eligibility and risk.
