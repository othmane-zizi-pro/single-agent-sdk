---
tags: [synthesis, assignment, design]
updated: 2026-06-14
---
# Assignment mapping — requirement → concept → our design

Maps every `../../instructions.md` deliverable and grading category to the wiki concept that
justifies it and the concrete decision we'll implement in `../../plan.md` (to be written) and
`../../src/`. **Domain:** retail inventory replenishment. **Path:** tabular **Q-learning** as
the headline result + a **DQN/PPO stretch** as a bonus comparison (both earn full marks; the
assignment is "not a compute contest").

## The MDP we'll build [DRL 30–32] · [SU §7.3]
| element | our design decision |
|---|---|
| **State** `s` | discretized on-hand inventory level (+ orders-in-transit if lead time > 0); small enough for a tabular Q-table. Keep it Markov [SU §7.3]. |
| **Action** `a` | discrete order quantity from a small menu (e.g. `{0, 5, 10, …, Qmax}`) — or order-up-to level. Discrete → tabular Q-learning / categorical policy [SU §7.2.2]. |
| **Reward** `r` | per-period **profit** = sales revenue − holding cost·(on-hand) − stockout penalty·(unmet demand) − ordering cost. The one knob the agent optimizes "relentlessly, literally, forever" [DRL 24]. |
| **Transition** `P` | stochastic demand (e.g. Poisson, optionally seasonal); `next_inv = on_hand + received − sold`, `sold = min(demand, available)`; lost-sales model; lead time `L` (start `L=0/1`). |
| **Horizon** | finite episodes (e.g. 52 weeks) for evaluation; discount `γ` used in value estimates — practice blurs finite/infinite [SU §7.2.5]. |
| **Evaluator** | mean episodic profit vs baseline over **≥3 seeds**, plus edge-episode behavior. |

## Submission requirements → concept → design
| `instructions.md` asks for | grounded in | our design decision |
|---|---|---|
| **Problem framing** (state/action/reward/transition/horizon) | [[../concepts/reinforcement-learning]], [[../concepts/agentic-foundations]] | the MDP table above; "the MDP design beats the algorithm" [DRL 30–32] |
| **A baseline** (random / rule-based / heuristic) | [[../concepts/evals]], [[../sources/spinning-up-deep-rl|SU]] | **two**: a random-order lower bound + a classic **(s, S) / base-stock** heuristic, *tuned as hard as the agent* — "never handicap the baseline" [SU "Researcher"] |
| **A learning agent** | [[../concepts/reinforcement-learning]] | **core:** tabular **Q-learning** (ε-greedy w/ decay, Bellman backup); **stretch bonus:** **DQN or PPO** via Gymnasium + Stable-Baselines3 with a **saved run artifact** [SU §8, §16] |
| **Evaluation against baseline** (+ edge episodes) | [[../concepts/evals]], [[../concepts/tracing-and-evidence]] | mean profit over ≥3 seeds; edge episodes = demand spike, demand drought, high-holding-cost, high-stockout-penalty regimes; ablations (γ, ε-decay, reward weights) [SU "Researcher" §10.4] |
| **Plots** | [[../concepts/tracing-and-evidence]] | learning curve (return vs episodes), baseline-vs-agent bar chart, **policy heatmap** (order qty vs inventory), sample inventory trajectory |
| **Failure analysis** (reward hacking, unsafe, instability, overfitting) | [[../concepts/reinforcement-learning]], [[../concepts/autonomy-and-risk]] | see the failure table below — broken RL **fails silently** [SU "Researcher"] |
| **Business memo (1–2 pp)**: deploy / shadow / reject | [[../concepts/autonomy-and-risk]], [[../concepts/human-approval]] | recommend **shadow first → staged rollout** with enforced caps + human sign-off on large orders; `../../report/` LaTeX → PDF (tectonic) |
| **Great README + reproducibility** | [[../concepts/tracing-and-evidence]] | uv setup, one-command train+eval, fixed seeds, saved artifacts, runs **< 10–15 min on a laptop** [SU "Researcher": iterate fast in simple envs] |

## Grading rubric (25 pts) → where we earn it
- **MDP & reward design (5)** → [[../concepts/reinforcement-learning]] + [[../concepts/agentic-foundations]]: the MDP design checklist, deliberate reward weights, horizon/γ choice.
- **Implementation & reproducibility (5)** → README + fixed seeds + saved DQN/PPO artifact + < 10–15 min runtime [SU "Researcher"]; [[../concepts/tracing-and-evidence|evidence packet]].
- **Evaluation against baseline (5)** → [[../concepts/evals]]: fairly-tuned (s,S) baseline, ≥3 seeds, edge episodes, ablations — honest comparison, not a single lucky run.
- **Correct use of RL/DRL concepts (4)** → [[../concepts/reinforcement-learning]]: Bellman/Q-learning update, exploration (ε-greedy), on- vs off-policy, PPO clip for the stretch [SU §8, §16].
- **Safety, reward hacking, governance (3)** → [[../concepts/autonomy-and-risk]] + [[../concepts/guardrails]] + [[../concepts/human-approval]]: constraints **enforced, not learned** [DRL 153]; documented reward-hacking modes.
- **Business communication (3)** → the memo: deploy/shadow/reject argued from evidence; "if you cannot trace it, you cannot govern it" [Intro 94].

## Failure analysis we must cover [DRL 147] · [SU §8.1.1]
| failure mode | how it shows up here | mitigation |
|---|---|---|
| **Reward hacking** | stockout penalty ≫ holding → agent **hoards** (over-orders for a perfect service level); holding ≫ penalty → agent starves stock | tune reward weights to real business costs; report the trade-off curve |
| **Unsafe behavior** | orders exceed warehouse capacity / budget; negative cash | hard **action clamp** + capacity/budget constraints — *enforced, not learned* [DRL 153] |
| **Instability** | Q-learning diverges with bad α/γ; DQN "deadly triad" [SU §8.1.1] | small α, target net + replay (DQN), ≥3 seeds to expose variance |
| **Overfitting** | policy tuned to one demand distribution fails under a regime shift | evaluate on **held-out demand regimes**; report the generalization gap |

## The three-way decision split [SDK 137] for this agent
- **Policy decides:** the order quantity each period (what the Q-table / network learns).
- **Code decides (enforced):** capacity cap, budget cap, non-negativity — the boundaries the
  policy "may optimize within but may not discover by running into the wall" [DRL 153].
- **Human decides:** the deploy/shadow/reject call, and sign-off on orders above a threshold —
  via the [[../concepts/human-approval|approval gate]], scaled by the
  [[../concepts/autonomy-and-risk|autonomy ladder]].

## MDP design checklist [DRL 30–32] / building blocks [Intro 39], answered
objective = maximize long-run profit under uncertain demand · environment = a small inventory
simulator (demand process + cost structure) · state = discretized inventory (+ pipeline) ·
actions = discrete order quantities · constraints = capacity / budget / non-negativity
(enforced) · transition = lost-sales dynamics w/ stochastic demand · reward = profit with
explicit holding/stockout weights · horizon = finite episodes, γ in value estimates ·
evaluator = mean profit vs tuned (s,S) baseline over ≥3 seeds + edge episodes · stop condition =
episode end · governance = enforced envelope + human sign-off + shadow-mode rollout.
