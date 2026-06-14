"""Unit tests for the baselines + (s, S) tuning (plan.md M2 DoD §13).

Covers: RandomPolicy stays on the menu; SSPolicy order logic + menu snapping;
the vectorized tuning rollout matches the real InventorySim bit-for-bit; and the
headline acceptance — tuned (s,S) returns S* ~ 27 and beats random by a wide
margin over the held-out eval seeds. Runs in a few seconds.
"""

from __future__ import annotations

import numpy as np
import pytest

from inventory_rl import Config
from inventory_rl.baselines import (
    RandomPolicy,
    SSPolicy,
    rollout_profits,
    ss_profits_vectorized,
    tune_ss,
)
from inventory_rl.env import InventorySim, Observation


# --------------------------------------------------------------------------- #
# RandomPolicy.
# --------------------------------------------------------------------------- #
def test_random_policy_stays_on_menu():
    cfg = Config()
    pol = RandomPolicy(cfg, seed=0)
    obs = Observation(on_hand=10, pipeline=0, t=0)
    draws = {pol.act(obs) for _ in range(500)}
    assert draws.issubset(set(cfg.action_menu))
    assert len(draws) > 1  # actually random


def test_random_policy_reproducible():
    cfg = Config()
    a = [RandomPolicy(cfg, seed=1).act(Observation(5, 0, 0)) for _ in range(10)]
    b = [RandomPolicy(cfg, seed=1).act(Observation(5, 0, 0)) for _ in range(10)]
    assert a == b


# --------------------------------------------------------------------------- #
# SSPolicy order logic + snapping.
# --------------------------------------------------------------------------- #
def test_ss_policy_orders_up_to_S_snapped_down():
    cfg = Config()
    pol = SSPolicy(s=10, S=27, cfg=cfg, snap=True)
    # IP = 5 <= s=10 -> raw = 27-5 = 22 -> snap down to 20
    assert pol.act(Observation(on_hand=5, pipeline=0, t=0)) == 20
    # IP = 0 -> raw = 27 -> snap down to 25
    assert pol.act(Observation(on_hand=0, pipeline=0, t=0)) == 25
    # IP = 12 > s=10 -> order 0
    assert pol.act(Observation(on_hand=12, pipeline=0, t=0)) == 0
    # IP counts pipeline too: on_hand=4, pipeline=8 -> IP=12 > s -> 0
    assert pol.act(Observation(on_hand=4, pipeline=8, t=0)) == 0


def test_ss_policy_unconstrained_exact_order():
    cfg = Config()
    pol = SSPolicy(s=10, S=27, cfg=cfg, snap=False)
    assert pol.act(Observation(on_hand=5, pipeline=0, t=0)) == 22  # exact S-IP


def test_ss_policy_requires_S_ge_s():
    with pytest.raises(ValueError):
        SSPolicy(s=20, S=10)


# --------------------------------------------------------------------------- #
# Vectorized tuning rollout must equal the real simulator on identical demand.
# --------------------------------------------------------------------------- #
class _ReplayRng:
    """Returns a precomputed demand sequence in order (ignores lam)."""

    def __init__(self, seq):
        self._seq = list(seq)
        self._i = 0

    def poisson(self, lam):
        v = self._seq[self._i]
        self._i += 1
        return v


@pytest.mark.parametrize("s,S,snap", [(15, 27, True), (10, 40, True), (5, 30, False)])
def test_vectorized_matches_real_sim(s, S, snap):
    cfg = Config()
    rng = np.random.default_rng(0)
    n_ep = 6
    demand = rng.integers(0, 20, size=(n_ep, cfg.horizon)).astype(np.int64)

    fast = ss_profits_vectorized(s, S, demand, cfg, snap=snap)

    # Real sim, fed the SAME demand row-by-row via a replay RNG.
    pol = SSPolicy(s, S, cfg, snap=snap)
    slow = []
    for ep in range(n_ep):
        sim = InventorySim(cfg)
        sim.reset()
        sim.rng = _ReplayRng(demand[ep].tolist())
        total = 0.0
        done = False
        obs = sim._obs()
        while not done:
            obs, r, done, _ = sim.step(pol.act(obs))
            total += r
        slow.append(total)

    np.testing.assert_allclose(fast, np.array(slow))


# --------------------------------------------------------------------------- #
# Headline acceptance: tuned (s,S) ~27 and beats random by a wide margin.
# --------------------------------------------------------------------------- #
def test_tune_ss_finds_reasonable_S_and_beats_random():
    cfg = Config()
    result = tune_ss(cfg)  # tuned on training seeds
    # S* should land near the newsvendor target ~27 (§2.3).
    assert 20 <= result.S <= 40, f"S*={result.S} off expected ~27 band"
    assert 0 <= result.s <= result.S

    # Evaluate BOTH on the held-out eval seeds (disjoint from training).
    tuned = result.policy
    rand = RandomPolicy(cfg, seed=12345)
    tuned_profit = rollout_profits(
        tuned, cfg, seeds=cfg.eval_seeds, episodes_per_seed=50
    ).mean()
    rand_profit = rollout_profits(
        rand, cfg, seeds=cfg.eval_seeds, episodes_per_seed=50
    ).mean()

    assert tuned_profit > rand_profit, "tuned (s,S) must beat random"
    # "wide margin": tuned profit clears random by a large absolute gap.
    assert tuned_profit - rand_profit > 500, (
        f"margin too small: tuned={tuned_profit:.0f} random={rand_profit:.0f}"
    )
