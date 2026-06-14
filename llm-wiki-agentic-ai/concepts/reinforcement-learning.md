---
tags: [concept, reinforcement-learning, deep-rl, assignment-core]
updated: 2026-06-14
---
# Reinforcement learning

RL = the discipline for agents that **decide repeatedly and learn from delayed
consequences** [DRL 3]. RL formalizes "rewarding or punishing an agent makes it more likely
to repeat or forego a behavior" [SU §7]. The RL lens sharpens how we think about reward,
risk, and the improvement loop.

> **Assignment note.** `../instructions.md` is now a *sequential decision agent — RL/DRL*
> task, so this is **core**, not breadth. The implementation-grade reference is
> [[spinning-up-deep-rl|OpenAI Spinning Up]] (`SU`); the [[deep-rl-for-agentic-ai|DRL deck]]
> gives the business framing. Earlier wiki pages that call "our advisor *not* an RL system"
> describe the *previous* (course-advising) build.

## Vocabulary [DRL 5, 20, 30] · [SU §7.2]
**state** (`s`, complete) vs **observation** (`o`, partial) · **action** · **reward** ·
**policy** (`a∼πθ(·|s)` stochastic or `a=μθ(s)` deterministic) · **trajectory** (episode /
rollout) · **return** (cumulative reward). Formalized as an **MDP** — ⟨S, A, R, P, ρ₀⟩ in
Spinning Up [SU §7.3], ⟨S, A, P, R, γ⟩ in the deck [DRL 30]. γ is "time preference" — and is
what makes the infinite-horizon sum converge [SU §7.2.5]. Value functions `V(s)`/`Q(s,a)`,
the **Bellman** recursion ("value now = reward + discounted value of next state") [DRL 39, SU
§7.2.9], and the **advantage** `A(s,a)=Q(s,a)−V(s)` [SU §7.2.10] make it learnable.

## Algorithm literacy [DRL 57–123] · [SU §8]
The big fork [SU §8.1.1]: **model-free vs model-based** (a *model* predicts transitions +
rewards → enables planning, but model bias gets exploited). Within model-free [SU §8.1.2]:
- **Policy optimization** (on-policy): REINFORCE/VPG, A2C, **PPO**. *Principled, stable* —
  you optimize `J(πθ)` directly. The **policy gradient** is
  `∇θ J = E[Σ ∇θ log πθ(aₜ|sₜ) · A(sₜ,aₜ)]` [SU §9].
- **Q-learning** (off-policy): **DQN**, C51. *Sample-efficient but less stable* (the "deadly
  triad"). DQN = Q-learning + replay buffer + target network.
- **In between:** DDPG, TD3, **SAC** (entropy-regularized).

Choose by **action space** (discrete → categorical/Q-learning; continuous → Gaussian/DDPG-SAC)
and operational risk; "fancy is rarely required" [DRL 123]. PPO-Clip = clip the ratio
`πθ/πθ_k` to `[1−ε,1+ε]` ("change carefully") — the default workhorse and the workhorse inside
RLHF [SU §16].

## Doing RL honestly [SU "Researcher"]
Spinning Up's rigor playbook is the discipline behind our [[evals]]: **simplest algorithm
first**; broken RL **fails silently** (assume a bug before tuning hyperparameters); **iterate
fast in toy envs** (<5 min, CPU) — aligning with the assignment's 10–15 min limit;
**measure everything**; and evaluate against a **fairly-tuned baseline over ≥3 seeds**, never
handicapping the baseline. → [[tracing-and-evidence]].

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

Related: [[spinning-up-deep-rl]] · [[deep-rl-for-agentic-ai]] · [[cognitive-frameworks]] ·
[[autonomy-and-risk]] · [[evals]]
