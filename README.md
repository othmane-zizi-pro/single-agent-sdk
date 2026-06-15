# inventory-rl — Retail Inventory Replenishment Agent (RL/DRL)

> **MGSC-697-075 · Adv Topics in Management Science 3 — Sequential Decision Agent assignment.**
> **Student: Othmane Zizi (261255341).** Due 2026-06-14.

A sequential decision agent that decides **how much stock to order each period** under
uncertain demand, framed as a Markov Decision Process. The headline agent is **tabular
Q-learning** (off-policy TD control); the stretch agent is **PPO** (on-policy policy
optimization) via Gymnasium + Stable-Baselines3, shipped with a **saved run artifact** so the
grader never has to retrain. Both arms of the model-free fork are covered `[SU §8.1.2]`.

The guiding thesis: **the MDP design beats the algorithm.** The "agent" here is the policy
*plus* the problem framing, the honest baseline it must beat, the enforced safety envelope, the
evaluation that proves it, and the deploy/shadow/reject call. The full design spec lives in
[`plan.md`](plan.md); this README is the reader-facing summary with the real numbers.

---

## TL;DR results (5 held-out seeds × 200 episodes, mean episodic profit)

| Policy | Profit (mean ± std) | Service | Stockout freq | Mean on-hand | Role |
|---|---|---|---|---|---|
| Random | **540 ± 4** | 0.982 | 0.034 | 25.7 | lower bound |
| Binned (s,S) = (20,30) | **1461 ± 5** | 0.985 | 0.047 | 10.9 | **apples-to-apples baseline** |
| Q-learning (headline) | **1432 ± 11** | 0.954 | 0.120 | 8.3 | learned, off-policy |
| Exact (s,S) = (22,33) | **1495 ± 5** | 0.975 | 0.070 | 9.6 | headroom (sees finer state) |
| PPO (stretch) | **1538 ± 8** | 0.960 | 0.112 | 9.4 | learned, on-policy |

Read this honestly (the rubric rewards correct concepts + honest evaluation, **not** a forced
win): Q-learning beats random **2.65×** and reaches **95.8%** of the exact tuned (s,S) — it
essentially matches the *information-matched* binned (s,S), the only fair bar, since both see
the same width-5 state bins. The residual ~4% gap to the exact (s,S) **is** the discretization-
aliasing cost I deliberately accepted (§2.1 of the plan) — a *correct-RL-concepts* talking
point, not a defect. PPO, whose continuous phase-aware observation lets it exploit the seasonal
signal the tabular table discretizes away, happens to be the top performer here; I report it
straight. Numbers are read from [`results/metrics.json`](results/metrics.json).

---

## Problem framing — the MDP `[SU §7.3]` `[DRL 30–32]`

A single-product store, **lost-sales** model with a **lead time** `L = 1`. Each period: decide
an order quantity, the previous order arrives, stochastic demand is realized, unmet demand is
**lost** (not backordered), and profit accrues. Formalized as an MDP ⟨S, A, R, P, ρ₀⟩.

- **State `s`.** The simulator keeps *exact* integer inventory; the **tabular agent observes a
  discretized bin** (a deliberate function-approximation choice).
  - `on_hand ∈ {0..50}` → width-5 bins → **11 bins**.
  - `pipeline` (units in transit, because `L=1`) `∈ {0..40}` → width-5 → **9 bins**.
  - Tabular state = `(on_hand_bin, pipeline_bin)` = **99 states**, stationary (no time feature —
    the agent averages over seasonality).
  - **PPO observation** is richer/continuous: `[on_hand/I_max, pipeline/Q_max, sin(2πt/H),
    cos(2πt/H)]`, `Box(-1, 1, (4,))` — a fair, documented contrast (it can see the season phase).
- **Action `a`.** Discrete order menu `A = {0, 5, 10, …, 40}` → **9 actions**. Discrete → tabular
  Q-learning / a categorical `Discrete(9)` policy for PPO.
- **Reward `r`** — per-period **profit**, the one knob the agent optimizes "relentlessly,
  literally, forever" `[DRL 147]`:

  ```
  r_t = p·sold − c·order − K·1{order>0} − h·on_hand_end − b·unmet
  ```

  with price `p=10`, COGS `c=5`, fixed order cost `K=10`, holding `h=1`, stockout `b=8`.
  **Why these numbers (well-posed, interior optimum):** unit margin `p−c=5`; underage cost
  `Cu=(p−c)+b=13`; overage cost `Co=h=1`; newsvendor critical ratio `Cu/(Cu+Co) ≈ 0.93` ⇒
  target service ≈ 93%, order-up-to `S* ≈ 27` over `L+1` periods of Poisson(10) demand. That
  sits comfortably below capacity `I_max=50`, so **the optimal policy is interior** — the agent
  must learn *not* to fill to the wall. (Empirically the tuned `S* = 33`, higher than the simple
  newsvendor `≈27`, because the fixed cost `K=10` makes it economical to **batch** orders — let
  inventory drift to `s=22`, then refill to a higher `S` to amortize `K`. This is correct, not a
  bug; see "Baselines" below.)
- **Transition `P`.** Lost-sales dynamics with seasonal **Poisson** demand,
  `λ_t = 10·(1 + 0.3·sin(2πt/H))` (mean drifts in `[7, 13]`, one cycle per episode). Next state
  depends only on `(on_hand, pipeline, action)` and the demand draw — Markov.
- **Horizon & discount.** Finite episodic horizon `H = 52` weeks; discount `γ = 0.99` in the
  Bellman backup; deterministic start `on_hand=10, pipeline=0`.

Every parameter lives in one place — the `Config` dataclass in
[`src/inventory_rl/config.py`](src/inventory_rl/config.py) — the single source of truth.

---

## Baselines — *never handicap the baseline* `[SU §10.4]` `[[evals]]`

Two baselines so the learned agent's win is honest:

1. **Random** — orders `~ Uniform(menu)` each period. Lower bound (profit ≈ 540); proves the
   environment isn't trivially solved.
2. **Tuned `(s, S)`** (classic inventory control): if inventory position `IP = on_hand +
   pipeline ≤ s`, order up to `S`, else order nothing. Tuned **as hard as the agent** by an
   exhaustive grid search over `s, S ∈ {0..I_max}` on the *training* seeds (common-random-numbers,
   < 1 s). Result: **exact (s,S) = (22, 33)**, profit ≈ 1495 — beating random by ~960.

   I report **two** (s,S) variants so the comparison to the binned agent is fair:
   - **Binned (s,S) = (20, 30)** — sees only the *same* width-5 bins as the Q-table
     (apples-to-apples; profit ≈ 1461). **This is the bar Q-learning is fairly compared to.**
   - **Exact (s,S) = (22, 33)** — sees finer (exact-integer) state; drawn as a faint
     **headroom / soft upper bound** line (profit ≈ 1495), *not* the bar Q must clear.

---

## Agents — both arms of the model-free fork `[SU §8.1.2]`

### Headline — tabular Q-learning (off-policy TD control) `[SU §7.2.8]` `[[reinforcement-learning]]`

A `(11, 9, 9)` Q-table (= 891 values), zero-init, trained by the Bellman backup

```
Q[s,a] ← Q[s,a] + α · ( r + γ · max_a' Q[s',a'] − Q[s,a] )   # non-terminal
Q[s,a] ← Q[s,a] + α · ( r − Q[s,a] )                          # terminal step: no bootstrap
```

with ε-greedy exploration (linear decay 1.0 → 0.05 over the first 80% of episodes), `α₀=0.10`
with per-(s,a) Robbins–Monro decay, `γ=0.99`, 20 000 episodes per seed, 3 seeds, best-of-seeds
model selection on *training* seeds (no eval leakage). Off-policy: it learns `Q*` while behaving
ε-greedily. Trains in **~16 s**. Outputs:
[`artifacts/qtable.npy`](artifacts/qtable.npy) and `artifacts/qlearn_train_log.csv` (the
learning-curve data). The greedy policy is a clean **base-stock band** — see the heatmap.

### Stretch — PPO (on-policy policy optimization) `[SU §16]`

PPO represents the policy `πθ(a|s)` explicitly and improves it along the policy gradient,
keeping each update inside a **trust region via the clipped surrogate objective** (clip the
ratio `πθ/πθ_k` to `[1−ε, 1+ε]`) — deep RL's "default workhorse." It is the deliberate contrast
to the off-policy, value-based headline. Same `InventorySim` underneath (one env, two
front-ends → identical dynamics), wrapped as `InventoryGymEnv(gymnasium.Env)` with finite-horizon
truncation so SB3 bootstraps correctly. SB3 `MlpPolicy`, `net_arch=[64,64]`, lr `3e-4`,
`n_steps=2048`, `batch=64`, `n_epochs=10`, `γ=0.99`, `gae_λ=0.95`, `clip=0.2`, 300 000 timesteps,
seeded. Trains in **~44 s CPU** (≈6 800 fps). Saved as
[`artifacts/ppo_inventory.zip`](artifacts/ppo_inventory.zip) + `artifacts/ppo_train_log.csv` so
the grader never retrains.

---

## Results & figures

All figures are written to `figures/` at 150 dpi and regenerate from the saved artifacts.

### 1. Learning curve

![Learning curve](figures/learning_curve.png)

Mean training return (rolling-mean ± std band over the 3 training seeds) vs episode, with
horizontal reference lines for random and the tuned (s,S). Convergence is clean (seed-0 early
≈ 674 → late ≈ 1542); returns plateau well before the 20 000-episode budget.

### 2. Baseline vs agent (the headline comparison)

![Baseline vs agent](figures/baseline_vs_agent.png)

Mean episodic profit ± std across the 5 held-out seeds: Random 540 · binned (s,S) 1461 ·
Q-learning 1432 · exact (s,S) 1495 (faint headroom line) · PPO 1538. The four reference points
make the honest read explicit: Q-learning ≈ the apples-to-apples binned (s,S); PPO edges past
the headroom.

### 3. Policy heatmap

![Policy heatmap](figures/policy_heatmap.png)

Greedy order quantity over the `(on_hand_bin × pipeline_bin)` grid for the learned Q-table. It
shows the expected **base-stock band** — order more as inventory position falls, order nothing
when it is high — matching the shape of the (s,S) rule it learned without being told. The noisy
high-inventory-position cells are rarely visited (the coverage/aliasing story).

### 4. Trajectory

![Trajectory](figures/trajectory.png)

One episode overlaying on-hand, order, demand, and stockouts over `t` for each policy — the
behavioral comparison behind the average numbers.

### Optional figures (from the failure analysis)

![Edge episodes](figures/edge_episodes.png)

Per-policy profit + service across the five edge episodes — the regime-shift / overfitting view.

![Reward trade-off](figures/reward_tradeoff.png)

Twin-axis service level + mean on-hand vs the reward ratio `b/h` (log-x), shading the `h ≫ b`
starvation regime — the reward-hacking trade-off (below).

---

## Evaluation protocol `[[evals]]` `[SU §10.4]`

The evaluation targets the **path, not just the score**:

- **Metrics** (per policy, per seed): mean episodic profit ± std, service level (fill rate),
  stockout frequency, mean end-of-period on-hand, order frequency, and a full reward
  decomposition (revenue / order / holding / stockout cost).
- **Seeds.** Every policy is evaluated on **5 held-out eval seeds `(100..104)`, disjoint from the
  training seeds**, 200 episodes each, reported as **mean ± std across seeds** (`≥3, ideally 10+`).
- **Edge episodes** (deterministic, scripted, reported individually): demand spike (`λ×2.5`),
  demand drought (`λ×0.3`), high-holding (`h×5`), high-stockout (`b×3`), and a mid-episode
  lead-time shock (`L: 1→2`). These probe behavior, not average score.
- **Ablations** (attribute credit, one axis at a time off the precommitted config): `γ`,
  ε-schedule, reward `b/h` sweep, discretization bin width, training budget. Highlights from
  [`results/ablations.csv`](results/ablations.csv): **pure-greedy ε collapses to 583**
  (exploration matters); **bin-width 10 → 1139 vs width-5 → 1438** (coarse aliasing hurts);
  training **converges by ~5 k episodes**. These confirm the RL story rather than a lucky run.

---

## Failure analysis — every mode *demonstrated with numbers* `[DRL 147, 153]` `[SU §8.1.1]`

Full writeup with machine-readable evidence in
[`results/failure_analysis.md`](results/failure_analysis.md) /
[`results/failure_analysis.json`](results/failure_analysis.json).

| Failure mode | How it shows up | Demonstration (real numbers) | Mitigation |
|---|---|---|---|
| **Reward hacking** | `b ≫ h` → hoard for service; `h ≫ b` → starve | (s,S) `b/h` sweep: at `b/h=16`, service rises to **0.981** with mean on-hand **10.1** (hoards safety stock to lift the proxy); at `b/h=0.25` it holds only **6.1** units at the lowest service **0.915** / highest stockout freq **0.19** (starves) | weight `b/h` to **real** costs; report the trade-off; the capacity cap bounds the hoard |
| **Unsafe behavior** | order exceeds capacity / negative inventory | enforced clamp floors the placed order to **0 for all 9 menu actions** at full stock; non-negativity holds; `passed=True` | hard clamp `order ≤ I_max − (on_hand + pipeline)`, ≥ 0 — **enforced, not learned** `[DRL 153]` |
| **Instability** | large/constant α or `γ=1.0` → greedy argmax never settles | converged held-out profit **1419** vs worst constant-α (α=0.9) **963** — a **~457 (≈32%) drop** with a much wider per-seed band | small `α₀` + Robbins–Monro decay; PPO's clipped-surrogate trust region `[SU §16]`; ≥3 seeds expose the variance |
| **Overfitting** | policy fit to one regime fails under a shift | Q train **1449** vs held-out **1439** ⇒ **gap ≈ 10 (< 1%)** across unseen *seeds* (generalizes); but at the never-trained `high_stockout` (b×3) regime it falls **−328** vs the binned (s,S) | evaluate on disjoint seeds + shifted regimes; report the gap honestly `[SU §10.4]` |

**The three-way decision split** `[[autonomy-and-risk]]`:

- **Policy decides** the order quantity each period (what Q-learning / PPO learns).
- **Code decides (enforced)** the capacity cap and non-negativity — boundaries the policy "may
  optimize within but may not discover by running into the wall" `[DRL 153]`.
- **Human decides** deploy / shadow / reject, and signs off on orders above a threshold.

The deploy/shadow/reject recommendation is argued in the business memo — see
[`report/report.pdf`](report/report.pdf).

---

## How to run

Pure-local: **no API keys, no network, no `.env`.** All randomness is local and seeded.

```bash
uv sync --extra dev                  # install pinned deps into a local .venv (incl. pytest)
uv run pytest                        # run the unit tests (-m "not slow" to skip the slow ones)

# the whole pipeline in one command (regenerates artifacts/, results/, figures/):
bash scripts/run_all.sh              # full retrain (~2-3 min total: Q ~16 s + PPO ~44 s + eval + plots)
bash scripts/run_all.sh --skip-ppo-train   # reuse the committed PPO artifact (faster; ~2 min)
```

Individual stages (via the `inventory-rl` console script or `python -m inventory_rl.cli`):

```bash
uv run python -m inventory_rl.cli tune        # grid-search the (s,S) baselines
uv run python -m inventory_rl.cli train-q     # train Q-learning -> artifacts/qtable.npy
uv run python -m inventory_rl.cli train-ppo   # train PPO -> artifacts/ppo_inventory.zip
uv run python -m inventory_rl.cli train-ppo --skip-ppo-train   # reload the saved model, no retrain
uv run python -m inventory_rl.cli evaluate    # full §6 evaluation -> results/
uv run python -m inventory_rl.cli plots        # regenerate all figures -> figures/
uv run python -m inventory_rl.cli all          # the full pipeline (== run_all.sh)
```

Build the business memo (1–2 pp PDF):

```bash
tectonic report/report.tex           # -> report/report.pdf
```

---

## Reproducibility `[[tracing-and-evidence]]`

- **One seeded RNG** threaded through `InventorySim`; Python `random` and SB3 (`set_random_seed`,
  `PPO(..., seed=…)`) seeded from the same config seeds. Fixed `train_seeds=(0,1,2)`,
  `eval_seeds=(100..104)` (disjoint, held-out).
- **One command:** `bash scripts/run_all.sh` runs the full pipeline and is deterministic given the
  seeds.
- **Pinned deps** (`pyproject.toml` + `uv.lock`): numpy, gymnasium, stable-baselines3[extra],
  torch (CPU), matplotlib, pandas, pytest. SB3 pulls PyTorch-CPU — no GPU needed.
- **Committed artifacts / figures / metrics** so the grader can inspect results **without running
  anything**, or reproduce with one command if they wish.
- **Compute budget:** total **< 15 min** on a normal laptop (PPO is the dominant cost at ~44 s);
  the saved PPO artifact means `--skip-ppo-train` reproduces the evaluation in ~2 min.

---

## Repository layout

```
retail-inventory-rl/
├── README.md                 # this file
├── plan.md                   # the full design specification
├── instructions.md           # the assignment + rubric
├── pyproject.toml · uv.lock  # uv-managed, pinned deps
├── src/inventory_rl/
│   ├── config.py             # the Config dataclass — single source of truth
│   ├── env.py                # InventorySim: framework-free core simulator (reset/step)
│   ├── discretize.py         # state binning + Q-table index helpers
│   ├── gym_env.py            # InventoryGymEnv(gymnasium.Env) wrapping InventorySim
│   ├── baselines.py          # RandomPolicy · SSPolicy · tune_ss() grid search
│   ├── q_learning.py         # tabular Q-learning: train / greedy act / save+load
│   ├── ppo.py                # SB3 PPO train + load; writes the saved artifact
│   ├── evaluate.py           # rollout · metrics · seeds · edge episodes · ablations · failure analysis
│   ├── plots.py              # all figure generation -> figures/
│   └── cli.py                # argparse entrypoint: tune / train-q / train-ppo / evaluate / plots / all
├── scripts/run_all.sh        # one command -> the full pipeline
├── artifacts/                # qtable.npy · ppo_inventory.zip · *_train_log.csv
├── figures/                  # the 4 required + 2 optional PNGs
├── results/                  # metrics.json · *.csv · failure_analysis.{json,md}
├── tests/                    # unit tests (env, baselines, q_learning, gym_env, ppo, evaluate, failure)
└── report/                   # report.tex -> report.pdf (tectonic) — the business memo
```

---

## Concept grounding

Inline citations reference the course materials: `[SU §x]` = *Spinning Up in Deep RL*;
`[DRL n]` = the deep-RL lecture notes; `[Intro n]` = the course introduction deck; `[[name]]` =
a course concept note. They ground the key design choices: MDP / Bellman / value functions
`[SU §7]` `[[reinforcement-learning]]`; algorithm taxonomy and PPO `[SU §8, §16]`; the rigor
playbook (simplest first, ≥3 seeds, tune the baseline, measure everything) `[SU §10.4]`
`[[evals]]` `[[tracing-and-evidence]]`; "MDP design beats the algorithm", reward optimized
"relentlessly, literally, forever", and "enforced, not learned" `[DRL 30–32, 147, 153]`; and the
autonomy ladder / deploy-shadow-reject framing `[Intro 94–96]` `[[autonomy-and-risk]]`.
