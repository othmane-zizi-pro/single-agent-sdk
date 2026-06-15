#!/usr/bin/env bash
#
# run_all.sh — one command -> the full reproducibility pipeline (plan.md §9).
#
# Runs: tune (s,S) -> train Q-learning -> train PPO -> evaluate (metrics + edge
# episodes + ablations + failure analysis) -> render every figure. Regenerates
# everything in artifacts/, results/, and figures/ from scratch.
#
# A full retrain finishes well under the 10-15 min laptop budget (tune + Q-learning
# ~16 s + PPO ~44 s + evaluation/ablations/failure-analysis + plots ~2 min total).
#
# Usage:
#   bash scripts/run_all.sh                  # full pipeline (retrains PPO)
#   bash scripts/run_all.sh --skip-ppo-train # reuse the committed PPO artifact (fast)
#   # any extra args are forwarded to `inventory-rl all` (e.g. --no-ablations)
#
set -euo pipefail

# Run from the repository root regardless of where the script is invoked from.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

echo "[run_all] repo root: ${REPO_ROOT}"
echo "[run_all] launching: uv run python -m inventory_rl.cli all $*"

uv run python -m inventory_rl.cli all "$@"

echo "[run_all] complete. See artifacts/, results/, and figures/."
