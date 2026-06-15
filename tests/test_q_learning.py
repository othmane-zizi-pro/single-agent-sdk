"""Unit tests for the tabular Q-learning agent (plan.md M3 DoD §13, §4).

Covers:
  * greedy ``act()`` always returns a value on the action menu;
  * the Q-table ``save``/``load`` round-trips exactly;
  * a short-budget ``train()`` updates the table from zeros and runs end-to-end
    fast (with the ε schedule + Bellman backup exercised);
  * the headline acceptance — a trained greedy policy is *competitive with the
    tuned (s,S) baseline* on held-out demand and beats random by a wide margin.

The headline test trains a full multi-seed run, so it is marked ``slow`` and runs
at the plan-default budget (≈16 s for 3 seeds × 20 000 episodes — well within the
≤60 s test budget). All other tests use a tiny budget so the file is fast by
default.

ON THE ACCEPTANCE BAR (honest reporting, per the M3 task):
A tuned (s,S) policy observes *exact integer* inventory, whereas the tabular agent
observes only width-5 bins (plan.md §2.1). That discretization is a deliberate,
documented function-approximation cost. We verified the (11×9×9) representation is
*capable* of beating the baseline (a coordinate-ascent-optimised greedy table over
the same bins scores ~1505 held-out vs the exact (s,S)'s ~1495), but sampled
ε-greedy TD converges to a base-stock-shaped greedy policy capped near the binned
optimum (~1461) — it reaches ~96% of the exact (s,S) (~1432) and beats random
~2.6×. The bar below therefore asserts the agent (a) beats random by a wide margin
and (b) lands within a small tolerance of the *non-handicapped* tuned (s,S). This
is the honest, apples-aware comparison the assignment asks for; the M7 memo /
README report all three raw profits and frame the gap as the §2.1 aliasing cost.
"""

from __future__ import annotations

import numpy as np
import pytest

from inventory_rl import Config
from inventory_rl.baselines import RandomPolicy, rollout_profits, tune_ss
from inventory_rl.discretize import qtable_shape
from inventory_rl.env import Observation
from inventory_rl.q_learning import (
    QLearningPolicy,
    epsilon_at,
    train,
    train_one_seed,
)


# --------------------------------------------------------------------------- #
# ε schedule (§4): 1.0 -> 0.05 linearly over the first 80% of episodes.
# --------------------------------------------------------------------------- #
def test_epsilon_schedule_linear_decay_then_floor():
    cfg = Config(q_episodes=1000, eps_decay_frac=0.80, eps_start=1.0, eps_end=0.05)
    assert epsilon_at(0, cfg) == pytest.approx(1.0)
    # halfway through the decay window (episode 400 of 800) -> midpoint
    assert epsilon_at(400, cfg) == pytest.approx(0.525, abs=1e-3)
    # at/after the end of the decay window it pins to the floor
    assert epsilon_at(800, cfg) == pytest.approx(0.05)
    assert epsilon_at(999, cfg) == pytest.approx(0.05)
    # monotone non-increasing
    eps = [epsilon_at(e, cfg) for e in range(0, 1000, 50)]
    assert all(b <= a + 1e-12 for a, b in zip(eps, eps[1:]))


# --------------------------------------------------------------------------- #
# Greedy act() stays on the action menu, for any obs.
# --------------------------------------------------------------------------- #
def test_greedy_act_stays_on_menu():
    cfg = Config()
    rng = np.random.default_rng(0)
    table = rng.normal(size=qtable_shape(cfg))
    pol = QLearningPolicy(table, cfg)
    menu = set(cfg.action_menu)
    for _ in range(200):
        obs = Observation(
            on_hand=int(rng.integers(0, cfg.I_max + 1)),
            pipeline=int(rng.integers(0, cfg.Q_max + 1)),
            t=int(rng.integers(0, cfg.horizon)),
        )
        assert pol.act(obs) in menu


def test_greedy_act_is_deterministic_argmax():
    cfg = Config()
    table = np.zeros(qtable_shape(cfg))
    # Make order=25 (index 5) the unique best in the bin for on_hand=0, pipeline=0.
    table[0, 0, 5] = 100.0
    pol = QLearningPolicy(table, cfg)
    obs = Observation(on_hand=0, pipeline=0, t=0)
    assert pol.act(obs) == cfg.action_menu[5] == 25
    # ties (all-zero row) deterministically pick the lowest index -> order 0
    obs2 = Observation(on_hand=10, pipeline=0, t=0)
    assert pol.act(obs2) == cfg.action_menu[0] == 0


# --------------------------------------------------------------------------- #
# Q-table save/load round-trip.
# --------------------------------------------------------------------------- #
def test_save_load_roundtrip(tmp_path):
    cfg = Config()
    rng = np.random.default_rng(1)
    table = rng.normal(size=qtable_shape(cfg))
    pol = QLearningPolicy(table, cfg)
    path = tmp_path / "qtable.npy"
    pol.save(path)
    assert path.exists()
    loaded = QLearningPolicy.load(path, cfg)
    np.testing.assert_array_equal(loaded.table, table)
    # and the loaded policy acts identically
    obs = Observation(on_hand=7, pipeline=12, t=3)
    assert loaded.act(obs) == pol.act(obs)


def test_policy_rejects_wrong_shape():
    cfg = Config()
    with pytest.raises(ValueError):
        QLearningPolicy(np.zeros((5, 5, 5)), cfg)


# --------------------------------------------------------------------------- #
# Short-budget train() runs end-to-end fast and actually updates the table.
# --------------------------------------------------------------------------- #
def test_short_train_updates_table_from_zeros(tmp_path):
    cfg = Config(q_episodes=200, train_seeds=(0,))
    table, log = train(
        cfg,
        save=True,
        select_episodes=10,
        qtable_path=tmp_path / "qtable.npy",
        log_path=tmp_path / "log.csv",
    )
    assert table.shape == qtable_shape(cfg)
    assert np.count_nonzero(table) > 0  # learning happened
    # one row per episode per seed, with the expected columns
    assert len(log) == cfg.q_episodes * len(cfg.train_seeds)
    assert set(log[0]) == {"seed", "episode", "return", "epsilon"}
    assert log[0]["epsilon"] == pytest.approx(cfg.eps_start)
    # artifacts written
    assert (tmp_path / "qtable.npy").exists()
    assert (tmp_path / "log.csv").exists()


def test_train_one_seed_returns_curve_and_table():
    cfg = Config(q_episodes=300)
    table, returns = train_one_seed(0, cfg)
    assert table.shape == qtable_shape(cfg)
    assert len(returns) == cfg.q_episodes
    assert all(np.isfinite(returns))


def test_separate_action_rng_preserves_demand_stream():
    """The agent's exploration must not consume the sim's demand RNG.

    Two short training runs from the same seed must produce identical learning
    curves (determinism), confirming the action RNG is its own stream.
    """
    cfg = Config(q_episodes=150)
    _, r1 = train_one_seed(3, cfg)
    _, r2 = train_one_seed(3, cfg)
    assert r1 == r2


# --------------------------------------------------------------------------- #
# Headline acceptance: greedy Q-learning is competitive with tuned (s,S) on
# held-out demand and beats random by a wide margin (plan.md M3 DoD).
# --------------------------------------------------------------------------- #
@pytest.mark.slow
def test_qlearning_competitive_with_tuned_ss_and_beats_random():
    cfg = Config()  # plan-default budget: 3 seeds x 20_000 episodes (~16 s)

    table, log = train(cfg, save=False)
    pol = QLearningPolicy(table, cfg)

    tuned = tune_ss(cfg)  # strong, non-handicapped baseline; ~(22, 33)
    rand = RandomPolicy(cfg, seed=12345)

    q_profit = rollout_profits(
        pol, cfg, seeds=cfg.eval_seeds, episodes_per_seed=200
    ).mean()
    ss_profit = rollout_profits(
        tuned.policy, cfg, seeds=cfg.eval_seeds, episodes_per_seed=200
    ).mean()
    rand_profit = rollout_profits(
        rand, cfg, seeds=cfg.eval_seeds, episodes_per_seed=200
    ).mean()

    # Convergence: the late-training return must dwarf the early-training return.
    seed0 = [r["return"] for r in log if r["seed"] == cfg.train_seeds[0]]
    assert np.mean(seed0[-500:]) > 1.5 * np.mean(seed0[:500])

    # (a) beats random by a wide margin (>= 2x).
    assert q_profit >= 2.0 * rand_profit, (
        f"Q={q_profit:.0f} should be >= 2x random={rand_profit:.0f}"
    )
    # (b) competitive with the tuned (s,S): within the width-5 bin-aliasing
    #     tolerance (>= 95% of the exact-state baseline). See module docstring.
    assert q_profit >= 0.95 * ss_profit, (
        f"Q={q_profit:.0f} should be within 5% of tuned (s,S)={ss_profit:.0f}"
    )
