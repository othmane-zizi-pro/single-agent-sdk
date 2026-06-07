---
tags: [concept, reinforcement-learning, breadth]
updated: 2026-06-03
---
# Reinforcement learning (breadth)

RL = the discipline for agents that **decide repeatedly and learn from delayed
consequences** [DRL 3]. Our advisor is **not** an RL system — but the RL lens sharpens how
we think about reward, risk, and the improvement loop.

## Vocabulary [DRL 5, 20, 30]
state · action · reward · policy · return (discounted cumulative reward). Formalized as an
**MDP** ⟨S, A, P, R, γ⟩. γ is "time preference" — short-term vs lifetime value [DRL 29].
Value functions V(s)/Q(s,a) and the **Bellman** recursion ("value now = immediate reward +
discounted value of next state") make it learnable [DRL 39].

## Algorithm literacy [DRL 57–123]
model-free vs model-based; on-policy (REINFORCE, A2C, **PPO**) vs off-policy (Q-learning,
**DQN**, DDPG, TD3, **SAC**). Choose by **action space** and operational risk; "fancy is
rarely required" [DRL 123]. DQN = Q-learning + replay buffer + target network. PPO = clipped
update ("change carefully") — and the workhorse inside RLHF.

## RLHF & alignment [DRL 125–138]
When the objective "is a paragraph, not a number," collect human **comparisons**, train a
reward model, PPO-fine-tune with a **KL leash**. This is how the LLMs our agent runs on were
aligned. Limits: rater inconsistency, reward-model gaming, sycophancy, over-refusal.
**"Preference is not permission"** [DRL 134] — hard rules still apply → [[guardrails]].

## Reward design & reward hacking [DRL 24–25, 147]
"Reward is the signal the agent optimizes — relentlessly, literally, forever." Reward
hacking = maximizing the number while violating intent (engagement→addictive content,
conversion→over-discounting, queue-clearing→unresolved tickets). **Design lesson for us:**
don't let the *model* self-grade eligibility or risk — put that in deterministic
[[typed-tools]] with hard policy. Safety constraints are **enforced, not learned** [DRL 153]:
"RL may optimize within boundaries; it may not discover them by running into the wall."

## The human question [DRL 15] = [SDK 17]
"If this agent learns/picks the wrong policy, who notices, and when?" Our answer: a human
advisor, via the [[human-approval|approval gate]] — before any override is submitted.

Related: [[cognitive-frameworks]] · [[autonomy-and-risk]] · [[evals]]
