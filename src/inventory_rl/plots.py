"""The four required figures (plan.md §7), written to ``figures/`` at 150 dpi.

All are regenerable from committed artifacts (``artifacts/qtable.npy``,
``artifacts/qlearn_train_log.csv``) + ``results/metrics.json``:

  1. learning_curve.png   — Q-learning training return (rolling mean ± std band
                            over train_seeds) with random / (s,S) reference lines.
  2. baseline_vs_agent.png — bar chart of held-out mean profit ± std per policy,
                            with the exact-state (s,S) as a faint headroom line.
  3. policy_heatmap.png    — greedy order quantity over the (on_hand x pipeline)
                            bin grid from the learned Q-table (a base-stock band).
  4. trajectory.png        — one episode per policy: on-hand, order, demand,
                            stockouts over time.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless, deterministic
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import DEFAULT_CONFIG, Config  # noqa: E402
from .discretize import index_to_action, n_onhand_bins, n_pipeline_bins  # noqa: E402
from .evaluate import HEADROOM_KEY, METRICS_PATH, rollout_episode  # noqa: E402
from .q_learning import QTABLE_PATH, QLearningPolicy  # noqa: E402

FIGURES_DIR = Path("figures")
TRAIN_LOG_PATH = Path("artifacts") / "qlearn_train_log.csv"
DPI = 150

# Bar / line colors per policy (stable across figures).
_COLORS = {
    "Random": "#9e9e9e",
    "binned (s,S)": "#1f77b4",
    "Q-learning": "#d62728",
    "exact (s,S)": "#2ca02c",
    "PPO": "#9467bd",
}


def _load_metrics(metrics_path: Path = METRICS_PATH) -> dict | None:
    p = Path(metrics_path)
    return json.loads(p.read_text()) if p.exists() else None


# --------------------------------------------------------------------------- #
# 1. Learning curve.
# --------------------------------------------------------------------------- #
def plot_learning_curve(cfg: Config = DEFAULT_CONFIG, log_path: Path = TRAIN_LOG_PATH,
                        metrics: dict | None = None, out: Path | None = None) -> Path:
    out = Path(out or FIGURES_DIR / "learning_curve.png")
    df = pd.read_csv(log_path)
    window = max(1, int(0.02 * cfg.q_episodes))  # ~2% rolling window
    # rolling-mean return per seed, aligned on episode index
    pivot = df.pivot_table(index="episode", columns="seed", values="return")
    roll = pivot.rolling(window, min_periods=1).mean()
    mean = roll.mean(axis=1)
    std = roll.std(axis=1).fillna(0.0)
    episodes = mean.index.values

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(episodes, mean.values, color=_COLORS["Q-learning"], lw=1.6,
            label=f"Q-learning (rolling mean over {pivot.shape[1]} seeds)")
    ax.fill_between(episodes, (mean - std).values, (mean + std).values,
                    color=_COLORS["Q-learning"], alpha=0.20, label="±1 std across seeds")

    if metrics:
        m = metrics["metrics"]
        if "Random" in m:
            ax.axhline(m["Random"]["profit_mean"], color=_COLORS["Random"], ls=":",
                       lw=1.4, label="Random (held-out)")
        if "binned (s,S)" in m:
            ax.axhline(m["binned (s,S)"]["profit_mean"], color=_COLORS["binned (s,S)"], ls="--",
                       lw=1.4, label="binned (s,S) — apples-to-apples")
        if HEADROOM_KEY in m:
            ax.axhline(m[HEADROOM_KEY]["profit_mean"], color=_COLORS["exact (s,S)"], ls="-.",
                       lw=1.2, alpha=0.7, label="exact (s,S) — headroom")

    ax.set_xlabel("training episode")
    ax.set_ylabel("episodic profit (return)")
    ax.set_title("Q-learning learning curve vs baselines")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# 2. Baseline vs agent bar chart.
# --------------------------------------------------------------------------- #
def plot_baseline_vs_agent(metrics: dict, out: Path | None = None) -> Path:
    out = Path(out or FIGURES_DIR / "baseline_vs_agent.png")
    m = metrics["metrics"]
    # bars for everything except the headroom policy (drawn as a line)
    bar_names = [n for n in m if n != HEADROOM_KEY]
    means = [m[n]["profit_mean"] for n in bar_names]
    stds = [m[n]["profit_std"] for n in bar_names]
    colors = [_COLORS.get(n, "#777777") for n in bar_names]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(bar_names))
    ax.bar(x, means, yerr=stds, capsize=5, color=colors, alpha=0.9)
    for xi, mu in zip(x, means):
        ax.text(xi, mu, f"{mu:.0f}", ha="center", va="bottom", fontsize=9)

    if HEADROOM_KEY in m:
        hv = m[HEADROOM_KEY]["profit_mean"]
        ax.axhline(hv, color=_COLORS["exact (s,S)"], ls="--", lw=1.5,
                   label=f"{HEADROOM_KEY} headroom = {hv:.0f}")
        ax.legend(loc="lower right", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(bar_names, rotation=10)
    ax.set_ylabel("mean episodic profit ± std (held-out seeds)")
    ax.set_title("Held-out performance: baselines vs Q-learning")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# 3. Greedy policy heatmap (order quantity over the bin grid).
# --------------------------------------------------------------------------- #
def plot_policy_heatmap(cfg: Config = DEFAULT_CONFIG, qtable_path: Path = QTABLE_PATH,
                        out: Path | None = None) -> Path:
    out = Path(out or FIGURES_DIR / "policy_heatmap.png")
    table = np.load(Path(qtable_path))  # (on_hand_bin, pipeline_bin, action)
    greedy_idx = table.argmax(axis=2)
    order_qty = np.vectorize(lambda i: index_to_action(int(i), cfg))(greedy_idx)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(order_qty, origin="lower", aspect="auto", cmap="viridis")
    for i in range(order_qty.shape[0]):
        for j in range(order_qty.shape[1]):
            ax.text(j, i, int(order_qty[i, j]), ha="center", va="center",
                    color="white", fontsize=8)
    ax.set_xlabel("pipeline bin (in-transit, x5 units)")
    ax.set_ylabel("on-hand bin (x5 units)")
    ax.set_xticks(range(n_pipeline_bins(cfg)))
    ax.set_yticks(range(n_onhand_bins(cfg)))
    ax.set_title("Greedy order quantity (learned Q-table)\nlow inventory -> order more = base-stock band")
    fig.colorbar(im, ax=ax, label="order quantity")
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# 4. Trajectory (one episode per policy).
# --------------------------------------------------------------------------- #
def plot_trajectory(policies: dict, cfg: Config = DEFAULT_CONFIG, seed: int = 100,
                    out: Path | None = None) -> Path:
    out = Path(out or FIGURES_DIR / "trajectory.png")
    from .env import InventorySim

    names = list(policies)
    fig, axes = plt.subplots(len(names), 1, figsize=(9, 2.3 * len(names)), sharex=True)
    if len(names) == 1:
        axes = [axes]

    for ax, name in zip(axes, names):
        sim = InventorySim(cfg, seed=seed)
        rows = rollout_episode(policies[name], sim)
        t = np.arange(len(rows))
        on_hand = [r["on_hand_end"] for r in rows]
        order = [r["order"] for r in rows]
        demand = [r["demand"] for r in rows]
        unmet = [r["unmet"] for r in rows]
        color = _COLORS.get(name, "#333333")

        ax.bar(t, order, color=color, alpha=0.30, label="order")
        ax.plot(t, on_hand, color=color, lw=1.8, label="on-hand")
        ax.plot(t, demand, color="#666666", lw=1.0, ls=":", label="demand")
        so = [ti for ti, u in zip(t, unmet) if u > 0]
        ax.scatter(so, [0] * len(so), marker="x", color="red", s=30, zorder=5,
                   label="stockout" if so else None)
        profit = sum(r["reward"] for r in rows)
        ax.set_ylabel(f"{name}\n(profit {profit:.0f})", fontsize=8)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", fontsize=7, ncol=4)

    axes[-1].set_xlabel("period t")
    axes[0].set_title(f"One episode (seed {seed}): on-hand, orders, demand, stockouts")
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# Driver.
# --------------------------------------------------------------------------- #
def generate_all(cfg: Config = DEFAULT_CONFIG) -> list[Path]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    metrics = _load_metrics()
    from .evaluate import build_policies

    policies = build_policies(cfg)
    paths = [
        plot_learning_curve(cfg, metrics=metrics),
        plot_policy_heatmap(cfg),
        plot_trajectory(policies, cfg),
    ]
    if metrics:
        paths.insert(1, plot_baseline_vs_agent(metrics))
    else:
        print("[plots] results/metrics.json missing — skipping baseline_vs_agent; run evaluate first")
    for p in paths:
        print(f"[plots] wrote {p}")
    return paths


def main() -> None:  # pragma: no cover - thin CLI shim
    generate_all(DEFAULT_CONFIG)


if __name__ == "__main__":  # pragma: no cover
    main()
