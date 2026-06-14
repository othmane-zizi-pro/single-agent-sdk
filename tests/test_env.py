"""Unit tests for InventorySim (plan.md M1 DoD §13).

Covers: reward formula vs a hand-computed example, the enforced capacity clamp
(never exceeds I_max), lost-sales (unmet not carried), determinism (same seed ->
identical trajectory), and the finite horizon (ends at H). Plus discretization
sanity. Runs in well under 5 s.
"""

from __future__ import annotations

import numpy as np
import pytest

from inventory_rl import Config
from inventory_rl.discretize import (
    N_ONHAND_BINS,
    N_PIPELINE_BINS,
    action_to_index,
    index_to_action,
    onhand_bin,
    pipeline_bin,
    qtable_shape,
    state_index,
)
from inventory_rl.env import InventorySim, Observation


class FakeRng:
    """Deterministic stand-in for numpy's Generator: returns scripted demand."""

    def __init__(self, demands):
        self._demands = list(demands)
        self._i = 0

    def poisson(self, lam):  # signature-compatible with Generator.poisson
        d = self._demands[self._i]
        self._i += 1
        return d


# --------------------------------------------------------------------------- #
# 1. Reward formula matches a hand-computed example.
# --------------------------------------------------------------------------- #
def test_reward_hand_computed_sequence():
    """Three steps with scripted demand, rewards computed by hand (plan.md §2.3).

    Defaults: p=10, c=5, K=10, h=1, b=8, I_max=50, init_on_hand=10, L=1.

    Step 1 — order 20, demand 8:
        cap=50-(10+0)=40 -> order=20; arrival=0 -> on_hand=10; sold=8, unmet=0,
        on_hand_end=2; reward = 10*8 - (5*20+10) - 1*2 - 0 = 80-110-2 = -32
    Step 2 — order 0, demand 15:
        cap=50-(2+20)=28 -> order=0; arrival=20 -> on_hand=22; sold=15, unmet=0,
        on_hand_end=7; reward = 10*15 - 0 - 1*7 - 0 = 150-7 = 143
    Step 3 — order 5, demand 20 (stockout):
        cap=50-(7+0)=43 -> order=5; arrival=0 -> on_hand=7; sold=7, unmet=13,
        on_hand_end=0; reward = 10*7 - (5*5+10) - 0 - 8*13 = 70-35-104 = -69
    """
    sim = InventorySim(Config())
    sim.rng = FakeRng([8, 15, 20])

    obs, r, done, info = sim.step(20)
    assert r == pytest.approx(-32.0)
    assert (info["sold"], info["unmet"], info["on_hand_end"]) == (8, 0, 2)
    assert obs == Observation(on_hand=2, pipeline=20, t=1)
    assert not done

    obs, r, done, info = sim.step(0)
    assert r == pytest.approx(143.0)
    assert (info["sold"], info["unmet"], info["on_hand_end"]) == (15, 0, 7)
    assert obs == Observation(on_hand=7, pipeline=0, t=2)
    assert info["order_cost"] == 0.0  # zero order => no fixed cost K

    obs, r, done, info = sim.step(5)
    assert r == pytest.approx(-69.0)
    assert (info["sold"], info["unmet"], info["on_hand_end"]) == (7, 13, 0)


def test_reward_decomposition_sums_to_reward():
    """info components must reconstruct the reward exactly."""
    sim = InventorySim(Config(), seed=7)
    for _ in range(20):
        _, r, _, info = sim.step(15)
        recomposed = (
            info["revenue"] - info["order_cost"] - info["holding_cost"] - info["stockout_cost"]
        )
        assert recomposed == pytest.approx(r)


# --------------------------------------------------------------------------- #
# 2. Enforced capacity clamp never lets inventory exceed I_max.
# --------------------------------------------------------------------------- #
def test_capacity_clamp_never_exceeds_imax():
    """Order the max quantity every period; the clamp must keep us within I_max."""
    cfg = Config()
    sim = InventorySim(cfg, seed=1)
    for _ in range(cfg.horizon):
        on_hand_before = sim.on_hand
        pipeline_before = sim._pipeline_total()
        _, _, done, info = sim.step(cfg.Q_max)  # always try to over-order
        # the placed order respects the remaining capacity ...
        cap = max(0, cfg.I_max - (on_hand_before + pipeline_before))
        assert info["order"] <= cap
        assert info["order"] >= 0
        # ... and the inventory position never exceeds capacity
        assert sim.on_hand <= cfg.I_max
        assert sim.on_hand + sim._pipeline_total() <= cfg.I_max
        if done:
            break


def test_clamp_holds_for_every_action_at_full_stock():
    """At/near full stock, every menu action must be clamped (DoD: clamp holds for *every* action)."""
    cfg = Config()
    for a in cfg.action_menu:
        sim = InventorySim(cfg, seed=0)
        sim.on_hand = cfg.I_max  # saturate on-hand
        sim.rng = FakeRng([0])   # no demand, so nothing leaves before we check
        _, _, _, info = sim.step(a)
        assert info["order"] == 0  # no room to order
        assert sim.on_hand + sim._pipeline_total() <= cfg.I_max


# --------------------------------------------------------------------------- #
# 3. Lost-sales: unmet demand is lost, never backordered.
# --------------------------------------------------------------------------- #
def test_lost_sales_unmet_not_carried():
    cfg = Config()
    sim = InventorySim(cfg)
    sim.on_hand = 5
    sim.rng = FakeRng([12, 3])  # demand 12 (stockout), then 3

    _, _, _, info = sim.step(0)
    assert info["sold"] == 5 and info["unmet"] == 7
    assert info["on_hand_end"] == 0          # cleared, NOT negative
    assert sim.on_hand == 0                   # no backorder carried

    # next period's demand is unaffected by the prior unmet 7
    _, _, _, info = sim.step(0)
    assert info["demand"] == 3
    assert info["unmet"] == 3                  # 3 demand, 0 stock -> all lost
    assert sim.on_hand == 0


# --------------------------------------------------------------------------- #
# 4. Determinism: same seed -> identical trajectory.
# --------------------------------------------------------------------------- #
def test_determinism_same_seed_identical_trajectory():
    cfg = Config()
    actions = [0, 5, 10, 15, 20, 25, 30, 35, 40, 0, 5, 10]

    def rollout(seed):
        sim = InventorySim(cfg, seed=seed)
        traj = []
        for a in actions:
            obs, r, done, info = sim.step(a)
            traj.append((obs, r, info["demand"]))
        return traj

    assert rollout(123) == rollout(123)
    assert rollout(123) != rollout(456)  # different seeds -> different demand


def test_reset_with_seed_is_reproducible():
    cfg = Config()
    sim = InventorySim(cfg, seed=999)
    sim.reset(seed=42)
    first = [sim.step(10)[2:] for _ in range(5)]
    sim.reset(seed=42)
    second = [sim.step(10)[2:] for _ in range(5)]
    assert first == second


# --------------------------------------------------------------------------- #
# 5. Finite horizon: episode ends exactly at H.
# --------------------------------------------------------------------------- #
def test_horizon_ends_at_H():
    cfg = Config()
    sim = InventorySim(cfg, seed=3)
    dones = []
    for _ in range(cfg.horizon):
        _, _, done, _ = sim.step(10)
        dones.append(done)
    assert dones[-1] is True                  # done on the H-th step
    assert not any(dones[:-1])                 # not before
    assert sim.t == cfg.horizon


# --------------------------------------------------------------------------- #
# Demand process + reset invariants.
# --------------------------------------------------------------------------- #
def test_demand_seasonality_range_and_mean():
    cfg = Config()
    sim = InventorySim(cfg)
    lams = [sim.lam(t) for t in range(cfg.horizon)]
    assert sim.lam(0) == pytest.approx(cfg.lam_base)        # sin(0)=0
    lo = cfg.lam_base * (1 - cfg.seasonal_amp)
    hi = cfg.lam_base * (1 + cfg.seasonal_amp)
    assert min(lams) >= lo - 1e-9 and max(lams) <= hi + 1e-9  # in [7, 13]


def test_reset_initial_state():
    cfg = Config()
    sim = InventorySim(cfg)
    obs = sim.reset()
    assert obs == Observation(on_hand=cfg.init_on_hand, pipeline=cfg.init_pipeline, t=0)


def test_lead_time_two_arrival_delay():
    """With L=2 an order arrives two periods later, not one."""
    cfg = Config()
    sim = InventorySim(cfg, seed=0, lead_time=2)
    sim.on_hand = 0
    sim.rng = FakeRng([0, 0, 0])
    sim.step(20)                       # place order at t=0
    assert sim.on_hand == 0            # not yet arrived at t=1
    sim.step(0)
    assert sim.on_hand == 0            # arrives at end-of-step t=2 -> next on_hand
    sim.step(0)
    assert sim.on_hand == 20           # now landed


# --------------------------------------------------------------------------- #
# Discretization sanity (plan.md §2.1, §4).
# --------------------------------------------------------------------------- #
def test_discretization_bins_and_shape():
    cfg = Config()
    assert qtable_shape(cfg) == (11, 9, 9)
    assert onhand_bin(0, cfg) == 0
    assert onhand_bin(50, cfg) == N_ONHAND_BINS - 1      # capped at 10
    assert onhand_bin(999, cfg) == N_ONHAND_BINS - 1
    assert pipeline_bin(0, cfg) == 0
    assert pipeline_bin(40, cfg) == N_PIPELINE_BINS - 1  # capped at 8
    assert pipeline_bin(999, cfg) == N_PIPELINE_BINS - 1
    obs = Observation(on_hand=23, pipeline=12, t=5)
    assert state_index(obs, cfg) == (4, 2)               # 23//5=4, 12//5=2


def test_action_index_roundtrip():
    cfg = Config()
    for i, q in enumerate(cfg.action_menu):
        assert action_to_index(q, cfg) == i
        assert index_to_action(i, cfg) == q
