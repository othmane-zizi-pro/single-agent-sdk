# inventory-rl — Retail Inventory Replenishment Agent (RL/DRL)

> **MGSC-697-075 · Adv Topics in Management Science 3 — Sequential Decision Agent assignment.**
> Student: Othmane Zizi (261255341).

A sequential decision agent that decides **how much stock to order each period**
under uncertain demand, framed as a Markov Decision Process. Headline agent:
**tabular Q-learning** (off-policy TD control). Stretch agent: **PPO** via
Gymnasium + Stable-Baselines3 (with a saved run artifact so graders need not retrain).

See [`plan.md`](plan.md) for the full build spec (MDP, reward design, baselines,
evaluation protocol, plots, failure analysis, and the business memo).

> ⏳ **Scaffold stage (M0).** This README is a placeholder; the full README —
> problem framing, how-to-run, results, embedded figures, and failure analysis —
> is produced in milestone **M7** per the plan.

## Quick start (once implemented)

```bash
uv sync --extra dev          # install pinned deps into a local .venv
uv run pytest                # run unit tests
uv run python -m inventory_rl.cli all   # full pipeline (planned: M4/M5)
```

## Project layout

```
src/inventory_rl/   # the package (config, env, agents, evaluation, plots, cli)
tests/              # unit tests
scripts/            # run_all.sh one-command pipeline
artifacts/          # saved Q-table, PPO model, training logs, metrics
figures/            # generated plots (PNG)
results/            # evaluation tables (csv/json)
report/             # LaTeX -> PDF business memo
```
