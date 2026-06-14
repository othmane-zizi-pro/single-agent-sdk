---
tags: [source, reinforcement-learning, deep-rl, assignment-core]
updated: 2026-06-14
---
# Source — OpenAI Spinning Up in Deep RL

**Deck code:** `SU` · Joshua Achiam / OpenAI, "Spinning Up Documentation" (release Feb 2020).
Not a slide deck — a documentation site. **Citations use section numbers**, e.g. `[SU §7.2.5]`
(Reward and Return), `[SU §8.1.1]` (Model-free vs model-based), or the chapter name for prose
(`[SU "Researcher"]`). Sections map to the converted markdown headings in
`../raw/converted-md/spinningup-openai-com-en-latest.md`.

> **Why this source matters now.** The current assignment (`../instructions.md`) is a
> *sequential decision agent — RL/DRL*. Where [[deep-rl-for-agentic-ai|the DRL deck]] gives the
> business-facing tour, Spinning Up is the **precise, implementation-grade reference**: the
> exact definitions, the taxonomy, the policy-gradient derivation, and OpenAI's own advice on
> how to run *rigorous, reproducible* RL experiments. It is the backbone reference for our MDP
> framing, our baseline-vs-agent evaluation, and our failure analysis.

## Part 1 — Key concepts [SU §7]
- **Agent–environment loop [SU §7.2]:** at each step the agent sees a (possibly partial)
  **observation** of the **state**, picks an **action**, and receives a scalar **reward**. Goal:
  maximize **return** (cumulative reward). State `s` = complete description; observation `o` =
  partial. **Fully vs partially observed** — notation often writes `s` where `o` is meant.
- **Action spaces [SU §7.2.2]:** **discrete** (Atari, Go) vs **continuous** (robot control,
  real-valued vectors). "Profound consequences" — some algorithm families fit only one.
- **Policies [SU §7.2.3]:** the rule for choosing actions. **Deterministic** `a=μθ(s)` or
  **stochastic** `a∼πθ(·|s)`. In deep RL the policy is a parameterized net; "the policy is
  essentially the agent's brain." Two stochastic families: **categorical** (discrete) and
  **diagonal Gaussian** (continuous). The two computations that matter for training: *sampling*
  and *log-likelihood* `log πθ(a|s)`.
- **Trajectories / episodes / rollouts [SU §7.2.4]:** `τ=(s₀,a₀,s₁,a₁,…)`; `s₀∼ρ₀`; transitions
  `s′∼P(·|s,a)` depend only on the most recent action (Markov).
- **Reward & return [SU §7.2.5]:** `rₜ=R(sₜ,aₜ,sₜ₊₁)`. **Finite-horizon undiscounted** `Σrₜ` vs
  **infinite-horizon discounted** `Σγᵗrₜ`, `γ∈(0,1)`. γ is intuitively "cash now > cash later"
  and mathematically makes the infinite sum converge. Practice blurs the line (optimize
  undiscounted return, but use γ in value estimates).
- **The RL problem [SU §7.2.6]:** pick the policy maximizing **expected return** `J(π)=E_{τ∼π}[R(τ)]`;
  optimal policy `π*=argmaxπ J(π)`.
- **Value functions [SU §7.2.7]:** `Vπ(s)`, `Qπ(s,a)` (on-policy) and `V*`, `Q*` (optimal). Used
  "one way or another, in almost every RL algorithm."
- **Optimal action [SU §7.2.8]:** if you have `Q*`, act greedily: `a*(s)=argmaxₐ Q*(s,a)`.
- **Bellman equations [SU §7.2.9]:** "value of your starting point = reward you expect there +
  value of where you land next." The optimal equations add a `max` over actions. RHS = the
  **Bellman backup**.
- **Advantage function [SU §7.2.10]:** `Aπ(s,a)=Qπ(s,a)−Vπ(s)` — how much better an action is than
  the policy's average. "Crucially important to policy gradient methods."
- **MDP formalism [SU §7.3]:** ⟨S, A, R, P, ρ₀⟩. Markov property = transitions depend only on the
  most recent state+action. (Note the tuple ordering differs from the DRL deck's ⟨S,A,P,R,γ⟩.)

## Part 2 — Taxonomy of algorithms [SU §8]
- **Model-free vs model-based [SU §8.1.1]:** a *model* predicts transitions and rewards. Model-based
  enables **planning** (AlphaZero) and better sample efficiency, but a ground-truth model is rarely
  available and **model bias gets exploited** by the agent. Model-free is easier to implement/tune
  and (as of writing) more developed.
- **What to learn [SU §8.1.2]:** policies, Q-functions, value functions, and/or models. Two model-free
  approaches:
  - **Policy optimization** — represent `πθ(a|s)` explicitly, optimize `J(πθ)` (almost always
    *on-policy*). Examples: A2C/A3C (direct), **PPO** (surrogate objective). "Principled — you
    directly optimize the thing you want" → **stable & reliable**.
  - **Q-learning** — learn `Qθ(s,a)≈Q*` via a Bellman-based objective (almost always *off-policy*);
    act greedily. Examples: **DQN** (launched deep RL), C51. **More sample-efficient** (reuses data)
    but **less stable** (the "deadly triad": function approximation + bootstrapping + off-policy).
  - **In between:** **DDPG**, **SAC** (entropy-regularized) interpolate the two.
- **Model-based families [SU §8.1.3]:** pure planning/MPC, expert iteration (MCTS → distill, AlphaZero),
  data augmentation with imagined rollouts (World Models), planning embedded in the policy (I2A).

## Part 3 — Policy optimization, derived [SU §9]
- **Policy gradient:** `∇θ J(πθ) = E_{τ∼πθ}[ Σₜ ∇θ log πθ(aₜ|sₜ) · R(τ) ]`, estimated as a sample
  mean over collected trajectories `[SU §9.1]`. Derived via the **log-derivative trick**; environment
  terms (`ρ₀`, `P`, `R`) drop out because they don't depend on θ.
- **Improvements:** **reward-to-go** (don't credit an action for rewards earned *before* it),
  **baselines** (subtract `Vφ(s)` to cut variance without adding bias — the EGLP lemma), and the
  **advantage** form `Σ ∇θ log πθ(aₜ|sₜ) Aπ(sₜ,aₜ)` used in VPG `[SU §9.3–9.6]`.

## Algorithm reference (Chapters 14–19)
- **VPG [SU §14]:** simplest on-policy policy gradient (REINFORCE + value baseline). "Entry-level."
- **TRPO [SU §15]:** biggest safe improvement step via a hard KL-divergence trust region (2nd-order).
- **PPO [SU §16]:** same goal as TRPO, but **first-order**. **PPO-Clip** removes the incentive to move
  far from the old policy by *clipping the probability ratio* `πθ/πθ_k` to `[1−ε, 1+ε]`. On-policy;
  discrete or continuous; "simpler to implement, performs at least as well as TRPO." The default
  workhorse and the **stretch-path** algorithm for this assignment.
- **DDPG / TD3 / SAC [SU §17–19]:** off-policy continuous-control. TD3 = DDPG + twin Q-nets +
  delayed updates + target-policy smoothing; SAC adds entropy regularization for stability.

## "Spinning Up as a Deep RL Researcher" — the rigor playbook [SU "Researcher"]
The single most assignment-relevant chapter. OpenAI's own advice on doing RL *correctly*:
- **Learn by doing; simplicity first.** Write the shortest correct implementation; add complexity
  only gradually. Suggested order: VPG → DQN → A2C → PPO(-Clip) → DDPG.
- **Broken RL code fails *silently*** — it runs fine but never learns. The bug is usually a wrong
  equation, wrong distribution, or data piped to the wrong place. **"If it doesn't work, assume
  there's a bug"** before tuning hyperparameters.
- **Iterate fast in simple environments** (CartPole, FrozenLake, InvertedPendulum). Target debug
  turnaround **<5 min on CPU**. Don't touch Atari/Humanoid until the toy task works. → directly
  supports the assignment's **10–15 min compute limit**.
- **Measure everything:** mean/std/min/max of returns, episode lengths, value estimates, losses,
  and exploration params (entropy, ε). "You can't tell it's broken if you can't see it breaking."
  → [[tracing-and-evidence]].
- **Rigorous evaluation [SU "Researcher" §10.4]:** beat the **strongest** baseline; **tune the
  baseline as hard as your own method** ("never handicap the baseline"); run **≥3 (ideally 10+)
  random seeds** because deep RL is brittle to seed; **precommit** to final runs (weak
  preregistration); run **ablations** to attribute credit. → the discipline behind our
  [[evals|baseline-vs-agent evaluation]].

## Takeaway for our build (RL/DRL assignment)
Spinning Up gives us the **vocabulary and the guardrails for honest RL**: frame the problem as an
MDP ⟨S,A,R,P,ρ₀⟩ first ("the MDP design beats the algorithm"); pick the **simplest** algorithm that
fits the action space (tabular/bandit core, PPO stretch); **keep training small and fast**; and
prove value against a **fairly-tuned baseline over multiple seeds**, not a single lucky run. The
model-bias and silent-failure warnings are exactly the kind of material our **failure analysis**
section must address.

Related: [[reinforcement-learning]] · [[deep-rl-for-agentic-ai]] · [[evals]] ·
[[tracing-and-evidence]] · [[autonomy-and-risk]]
