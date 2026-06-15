"""Tests for the M4 evaluation harness + plots (plan.md §6, §7, M4 DoD).

Covers: per-episode metric decomposition, the metric dict shape, the four
reference policies, all five edge episodes, the information-matched binned (s,S),
the bin-width discretization scaling, and that all four required figures render
to non-empty PNGs.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from inventory_rl import Config
from inventory_rl.baselines import SSPolicy, tune_ss
from inventory_rl.discretize import qtable_shape
from inventory_rl.env import InventorySim, Observation
from inventory_rl import evaluate as ev
from inventory_rl import plots


# --------------------------------------------------------------------------- #
# Metrics (§6.1).
# --------------------------------------------------------------------------- #
def test_episode_summary_decomposition_and_ranges():
    cfg = Config()
    sim = InventorySim(cfg, seed=100)
    rows = ev.rollout_episode(tune_ss(cfg).policy, sim)
    s = ev.episode_summary(rows)
    # profit reconstructs from the decomposition
    recon = s["revenue"] - s["order_cost"] - s["holding_cost"] - s["stockout_cost"]
    assert recon == s["profit"]
    assert 0.0 <= s["service"] <= 1.0
    assert 0.0 <= s["stockout_freq"] <= 1.0
    assert 0.0 <= s["order_freq"] <= 1.0


def test_policy_metrics_has_mean_and_std_keys():
    cfg = Config()
    m = ev.policy_metrics(tune_ss(cfg).policy, cfg, seeds=cfg.eval_seeds[:2], episodes_per_seed=5)
    for k in ev._EPISODE_KEYS:
        assert f"{k}_mean" in m and f"{k}_std" in m
    assert m["service_mean"] <= 1.0


# --------------------------------------------------------------------------- #
# Policy set + edge episodes (§6.3).
# --------------------------------------------------------------------------- #
def test_build_policies_four_reference_points():
    cfg = Config()
    pols = ev.build_policies(cfg)
    assert {"Random", "binned (s,S)", "Q-learning", "exact (s,S)"} <= set(pols)
    assert ev.HEADROOM_KEY == "exact (s,S)"


def test_edge_episodes_all_five():
    cfg = Config()
    pols = {"Q-learning": ev.build_policies(cfg)["Q-learning"]}
    edges = ev.run_edge_episodes(pols, cfg)
    assert set(edges) == {"demand_spike", "demand_drought", "high_holding",
                          "high_stockout", "lead_time_shock"}
    for e in edges.values():
        assert "Q-learning" in e and "profit" in e["Q-learning"]


def test_lead_time_shock_default_sim_unchanged():
    """Edge hooks must not perturb the default sim (M1 invariant)."""
    cfg = Config()
    plain = InventorySim(cfg, seed=7)
    assert plain.L == 1
    # constructing with an edge hook leaves the default path intact until triggered
    shocked = InventorySim(cfg, seed=7, lead_time_change=(cfg.horizon // 2, 2))
    assert shocked.L == 1  # not yet grown at t=0


# --------------------------------------------------------------------------- #
# Information-matched binned (s,S) (M3 framing) + discretization scaling.
# --------------------------------------------------------------------------- #
def test_binned_ss_quantizes_inventory_position():
    cfg = Config()
    # exact: IP = 23 + 0 = 23 -> 23 <= s? use s=25,S=33
    exact = SSPolicy(s=25, S=33, cfg=cfg, binned=False)
    binned = SSPolicy(s=25, S=33, cfg=cfg, binned=True)
    obs = Observation(on_hand=23, pipeline=2, t=0)
    # exact IP = 25 -> raw = 33-25 = 8 -> snap to 5
    assert exact.act(obs) == 5
    # binned IP: on_hand bin 4 -> 20, pipeline bin 0 -> 0 => IP=20 -> raw=13 -> snap 10
    assert binned.act(obs) == 10


def test_bin_width_scaling_changes_table_shape():
    cfg = Config()
    assert qtable_shape(cfg) == (11, 9, 9)
    assert qtable_shape(replace(cfg, onhand_bin_width=2, pipeline_bin_width=2)) == (26, 21, 9)
    assert qtable_shape(replace(cfg, onhand_bin_width=10, pipeline_bin_width=10)) == (6, 5, 9)


# --------------------------------------------------------------------------- #
# Plots (§7): each of the four required figures renders to a non-empty PNG.
# --------------------------------------------------------------------------- #
def test_all_four_figures_render(tmp_path):
    cfg = Config()
    fake_metrics = {
        "metrics": {
            "Random": {"profit_mean": 540.0, "profit_std": 10.0},
            "binned (s,S)": {"profit_mean": 1461.0, "profit_std": 10.0},
            "Q-learning": {"profit_mean": 1432.0, "profit_std": 10.0},
            "exact (s,S)": {"profit_mean": 1495.0, "profit_std": 10.0},
        }
    }
    pols = ev.build_policies(cfg)
    outs = [
        plots.plot_learning_curve(cfg, metrics=fake_metrics, out=tmp_path / "lc.png"),
        plots.plot_baseline_vs_agent(fake_metrics, out=tmp_path / "bva.png"),
        plots.plot_policy_heatmap(cfg, out=tmp_path / "heat.png"),
        plots.plot_trajectory(pols, cfg, out=tmp_path / "traj.png"),
    ]
    for p in outs:
        assert p.exists() and p.stat().st_size > 0
