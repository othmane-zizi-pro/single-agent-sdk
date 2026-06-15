"""inventory_rl.cli — one argparse entrypoint that wires the whole pipeline (plan.md §8/§9).

Subcommands
-----------
- ``tune``       — grid-search the (s, S) baselines (exact + information-matched binned).
- ``train-q``    — train tabular Q-learning -> ``artifacts/qtable.npy`` + train log (§4).
- ``train-ppo``  — train PPO -> ``artifacts/ppo_inventory.zip``; ``--skip-ppo-train`` reloads
                   the saved artifact instead of retraining (§5, the "grader need not retrain"
                   requirement).
- ``evaluate``   — run the full §6 evaluation (metrics + edges + ablations + failure analysis)
                   -> ``results/`` (``--no-ablations`` / ``--no-failure-analysis`` to trim).
- ``plots``      — regenerate every figure -> ``figures/`` (§7).
- ``all``        — the full pipeline: tune -> train-q -> train-ppo -> evaluate -> plots.

The console script ``inventory-rl`` (declared in pyproject.toml) routes to :func:`main`;
``python -m inventory_rl.cli ...`` works identically.
"""

from __future__ import annotations

import argparse

from .config import DEFAULT_CONFIG


# --------------------------------------------------------------------------- #
# Subcommand implementations (thin wrappers over the existing module funcs).
# --------------------------------------------------------------------------- #
def cmd_tune(args: argparse.Namespace) -> None:
    from .baselines import tune_ss

    cfg = DEFAULT_CONFIG
    exact = tune_ss(cfg)
    binned = tune_ss(cfg, binned=True)
    print(
        f"[tune] exact (s,S)=({exact.s},{exact.S}) "
        f"mean train profit={exact.mean_profit:.1f}"
    )
    print(
        f"[tune] binned (s,S)=({binned.s},{binned.S}) "
        f"mean train profit={binned.mean_profit:.1f}  (information-matched, M3 framing)"
    )


def cmd_train_q(args: argparse.Namespace) -> None:
    from .q_learning import train

    cfg = DEFAULT_CONFIG
    table, log = train(cfg, q_episodes=args.episodes, save=True)
    print(
        f"[train-q] trained {len(set(r['seed'] for r in log))} seed(s); "
        f"saved Q-table {table.shape} and per-episode log ({len(log)} rows)."
    )


def cmd_train_ppo(args: argparse.Namespace) -> None:
    from pathlib import Path

    from .ppo import PPO_PATH, load_ppo_policy, train_ppo

    cfg = DEFAULT_CONFIG
    if args.skip_ppo_train:
        if not Path(PPO_PATH).exists():
            raise SystemExit(
                f"[train-ppo] --skip-ppo-train but {PPO_PATH} is missing; train first."
            )
        policy = load_ppo_policy(PPO_PATH, cfg)
        from .baselines import rollout_profits

        prof = rollout_profits(policy, cfg, seeds=cfg.eval_seeds, episodes_per_seed=50)
        print(
            f"[train-ppo] loaded {PPO_PATH}; held-out mean profit "
            f"(5 seeds x 50 ep) = {prof.mean():.1f} ± {prof.std():.1f} (no retrain)."
        )
        return
    train_ppo(cfg, total_timesteps=args.timesteps)


def cmd_evaluate(args: argparse.Namespace) -> None:
    from .evaluate import run_full_evaluation

    run_full_evaluation(
        DEFAULT_CONFIG,
        with_ablations=not args.no_ablations,
        with_failure_analysis=not args.no_failure_analysis,
    )


def cmd_plots(args: argparse.Namespace) -> None:
    from .plots import generate_all

    generate_all(DEFAULT_CONFIG)


def cmd_all(args: argparse.Namespace) -> None:
    """The full reproducibility pipeline (plan.md §9): tune -> q -> ppo -> eval -> plots."""
    print("=" * 70)
    print("[all] (1/5) tuning (s,S) baselines")
    print("=" * 70)
    cmd_tune(args)

    print("=" * 70)
    print("[all] (2/5) training tabular Q-learning (headline)")
    print("=" * 70)
    cmd_train_q(args)

    print("=" * 70)
    label = "loading saved PPO artifact" if args.skip_ppo_train else "training PPO (stretch)"
    print(f"[all] (3/5) {label}")
    print("=" * 70)
    cmd_train_ppo(args)

    print("=" * 70)
    print("[all] (4/5) full evaluation (metrics + edges + ablations + failure analysis)")
    print("=" * 70)
    cmd_evaluate(args)

    print("=" * 70)
    print("[all] (5/5) rendering figures")
    print("=" * 70)
    cmd_plots(args)

    print("=" * 70)
    print("[all] done — artifacts/, results/, and figures/ regenerated.")
    print("=" * 70)


# --------------------------------------------------------------------------- #
# Argument parser.
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="inventory-rl",
        description=(
            "Sequential decision agent for retail inventory replenishment "
            "(tabular Q-learning headline + PPO stretch). See plan.md for the full spec."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_tune = sub.add_parser("tune", help="grid-search the (s,S) baselines (exact + binned)")
    p_tune.set_defaults(func=cmd_tune)

    p_q = sub.add_parser("train-q", help="train tabular Q-learning -> artifacts/")
    p_q.add_argument(
        "--episodes", type=int, default=None,
        help="override q_episodes (default: cfg.q_episodes=20000)",
    )
    p_q.set_defaults(func=cmd_train_q)

    p_ppo = sub.add_parser("train-ppo", help="train PPO -> artifacts/ (or --skip-ppo-train to reload)")
    p_ppo.add_argument(
        "--skip-ppo-train", action="store_true",
        help="load the saved artifacts/ppo_inventory.zip instead of retraining",
    )
    p_ppo.add_argument(
        "--timesteps", type=int, default=None,
        help="override total training timesteps (default: cfg.ppo_total_timesteps=300000)",
    )
    p_ppo.set_defaults(func=cmd_train_ppo)

    p_eval = sub.add_parser("evaluate", help="full §6 evaluation -> results/")
    p_eval.add_argument("--no-ablations", action="store_true", help="skip the §6.4 ablations")
    p_eval.add_argument(
        "--no-failure-analysis", action="store_true", help="skip the §11/M6 failure analysis"
    )
    p_eval.set_defaults(func=cmd_evaluate)

    p_plots = sub.add_parser("plots", help="regenerate all figures -> figures/")
    p_plots.set_defaults(func=cmd_plots)

    p_all = sub.add_parser("all", help="full pipeline: tune -> train-q -> train-ppo -> evaluate -> plots")
    p_all.add_argument(
        "--skip-ppo-train", action="store_true",
        help="reload the saved PPO artifact instead of retraining (fast re-verify)",
    )
    p_all.add_argument(
        "--timesteps", type=int, default=None,
        help="override PPO total training timesteps",
    )
    p_all.add_argument(
        "--episodes", type=int, default=None,
        help="override Q-learning q_episodes",
    )
    p_all.add_argument("--no-ablations", action="store_true", help="skip the §6.4 ablations")
    p_all.add_argument(
        "--no-failure-analysis", action="store_true", help="skip the §11/M6 failure analysis"
    )
    p_all.set_defaults(func=cmd_all)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":  # pragma: no cover
    main()
