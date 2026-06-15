"""Tests for the M6 failure analysis (plan.md §11, M6 DoD §13).

Each of the four `instructions.md` failure modes is *demonstrated with results*,
not asserted — these tests check that the demonstrations actually produce the
expected signatures:

  * reward hacking — the b/h sweep returns the trade-off (service rises, inventory
    hoards as b/h grows) and the ``reward_tradeoff.png`` plot renders;
  * unsafe behavior — the enforced clamp holds for EVERY menu action at full stock
    (on-hand AND pipeline saturated) plus non-negativity (mirrors test_env.py, kept
    green as the §11 evidence);
  * instability — large constant α underperforms the converged config, with a
    per-seed variance band;
  * overfitting — the analysis returns a (train, eval, gap) triple and the
    regime-shift edges.

The heavy multi-seed instability run is marked ``slow`` and trains at a reduced
budget; everything else stays fast.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from inventory_rl import Config
from inventory_rl import evaluate as ev
from inventory_rl import plots
from inventory_rl.env import InventorySim


# --------------------------------------------------------------------------- #
# 1. Reward hacking — the b/h trade-off + the reward_tradeoff plot.
# --------------------------------------------------------------------------- #
def test_reward_bh_sweep_shows_hoarding_tradeoff():
    """As b/h rises, service -> ~1 and inventory hoarding grows (the proxy hack)."""
    cfg = Config()
    rh = ev.reward_bh_sweep(cfg, ratios=(0.25, 1, 8, 16), eval_episodes=30)
    assert set(rh) == {0.25, 1.0, 8.0, 16.0}
    for r in rh.values():
        assert {"profit", "service", "mean_on_hand", "stockout_freq"} <= set(r)
    # high b/h drives a higher service level than low b/h (reward-hacking signature)...
    assert rh[16.0]["service"] >= rh[0.25]["service"]
    # ... by holding MORE safety stock (hoarding) than the h>=b regime.
    assert rh[16.0]["mean_on_hand"] >= rh[0.25]["mean_on_hand"]
    # service is a valid fill rate
    assert all(0.0 <= r["service"] <= 1.0 for r in rh.values())


def test_reward_tradeoff_plot_renders(tmp_path):
    bh = {0.25: {"service": 0.91, "mean_on_hand": 6.1, "profit": 1671, "stockout_freq": 0.19},
          1.0: {"service": 0.92, "mean_on_hand": 6.1, "profit": 1638, "stockout_freq": 0.19},
          8.0: {"service": 0.975, "mean_on_hand": 9.7, "profit": 1488, "stockout_freq": 0.07},
          16.0: {"service": 0.981, "mean_on_hand": 10.1, "profit": 1401, "stockout_freq": 0.06}}
    out = plots.plot_reward_tradeoff(bh, Config(), out=tmp_path / "reward_tradeoff.png")
    assert out.exists() and out.stat().st_size > 0


# --------------------------------------------------------------------------- #
# 2. Unsafe behavior — the enforced clamp holds for every action at full stock.
# --------------------------------------------------------------------------- #
def test_clamp_safety_check_passes():
    """The §11 clamp evidence record: every menu action at full stock -> order 0."""
    cfg = Config()
    res = ev.clamp_safety_check(cfg)
    assert res["passed"] is True
    assert res["all_clamped_at_full_stock"] is True
    assert res["non_negativity_enforced"] is True
    assert res["actions_tested"] == list(cfg.action_menu)


def test_clamp_holds_with_full_pipeline_too():
    """Saturate the pipeline (not on-hand) and verify the clamp still floors order."""
    cfg = Config()

    class _NoDemand:
        def poisson(self, lam):
            return 0

    for a in cfg.action_menu:
        sim = InventorySim(cfg, seed=0)
        sim.on_hand = 0
        sim.pipeline[0] = cfg.I_max  # all capacity tied up in transit
        sim.rng = _NoDemand()
        _, _, _, info = sim.step(a)
        # capacity = I_max - (0 + I_max) = 0 -> no order may be placed
        assert info["order"] == 0
        assert sim.on_hand + sim._pipeline_total() <= cfg.I_max


# --------------------------------------------------------------------------- #
# 3. Instability — large constant α underperforms the converged config.
# --------------------------------------------------------------------------- #
def test_instability_returns_per_seed_bands_fast():
    """Smoke test the structure on a tiny budget (kept fast)."""
    cfg = Config()
    out = ev.run_instability_ablation(cfg, seeds=(0, 1), episodes=400,
                                      eval_episodes=10, verbose=False)
    assert {"converged", "constant_alpha", "gamma_1.0", "summary"} <= set(out)
    # per-seed variance band is reported (the "seeds expose variance" point)
    assert len(out["converged"]["per_seed"]) == 2
    for d in out["constant_alpha"].values():
        assert "mean" in d and "std" in d and len(d["per_seed"]) == 2
    s = out["summary"]
    assert {"converged_mean", "worst_constant_alpha_mean", "profit_drop"} <= set(s)


@pytest.mark.slow
def test_instability_bad_hyperparams_underperform_converged():
    """The headline §11 result: large constant α degrades the greedy policy.

    At a real (reduced) budget the worst large-constant-α run must land clearly
    below the converged (Robbins-Monro α-decay) config — instability demonstrated.
    """
    cfg = Config()
    out = ev.run_instability_ablation(cfg, episodes=6_000, eval_episodes=40, verbose=False)
    assert out["summary"]["profit_drop"] > 0.0
    assert out["summary"]["worst_constant_alpha_mean"] < out["summary"]["converged_mean"]
    # the degradation is material (not seed noise): >= 15% below the converged ref
    assert (out["summary"]["worst_constant_alpha_mean"]
            <= 0.85 * out["summary"]["converged_mean"])


# --------------------------------------------------------------------------- #
# 4. Overfitting — the (train, eval, gap) triple + regime-shift edges.
# --------------------------------------------------------------------------- #
def test_overfit_analysis_returns_train_eval_gap_triple():
    cfg = Config()
    out = ev.run_overfit_analysis(cfg, episodes=600, episodes_per_seed=10, verbose=False)
    g = out["generalization_gap"]["Q-learning"]
    assert {"train", "eval", "gap"} == set(g)
    assert g["gap"] == pytest.approx(g["train"] - g["eval"])
    # the regime-shift edges are reported for the overfitting story
    assert set(out["regime_shift_edges"]) == {
        "demand_spike", "demand_drought", "high_holding", "high_stockout", "lead_time_shock"
    }
    assert {"q_train", "q_eval", "q_gap", "worst_regime_edge"} <= set(out["summary"])


# --------------------------------------------------------------------------- #
# 5. The §11 writeup artifacts regenerate (json + md backed by real numbers).
# --------------------------------------------------------------------------- #
def test_run_failure_analysis_writes_json_and_md(tmp_path):
    cfg = Config()
    fa = ev.run_failure_analysis(cfg, outdir=tmp_path, instability_episodes=400,
                                 verbose=False)
    assert {"reward_hacking", "unsafe_behavior", "instability", "overfitting"} == set(fa)
    assert (tmp_path / "failure_analysis.json").exists()
    md = (tmp_path / "failure_analysis.md").read_text()
    # the table backs every failure mode with numbers + the key citations
    for token in ("Reward hacking", "Unsafe behavior", "Instability", "Overfitting",
                  "[DRL 153]", "[DRL 147]", "[SU §16]"):
        assert token in md


def test_edge_episodes_plot_renders(tmp_path):
    """The optional §7 #5 edge-episodes figure renders to a non-empty PNG."""
    metrics = {
        "edge_episodes": {
            "demand_spike": {"Q-learning": {"profit": 1100.0, "service": 0.81},
                             "binned (s,S)": {"profit": 1170.0, "service": 0.83}},
            "high_holding": {"Q-learning": {"profit": 197.0, "service": 0.96},
                             "binned (s,S)": {"profit": -405.0, "service": 0.98}},
        }
    }
    out = plots.plot_edge_episodes(metrics, out=tmp_path / "edge_episodes.png")
    assert out.exists() and out.stat().st_size > 0
