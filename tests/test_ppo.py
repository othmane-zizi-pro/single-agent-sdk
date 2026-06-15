"""Tests for the PPO stretch agent (plan.md §5, M5 DoD §13).

The full 300k-timestep training is OUT of the default run (compute budget). Here
we do a tiny train -> save -> load -> act round-trip (``total_timesteps=2000``)
just to exercise the artifact path and the uniform ``act`` interface, plus a unit
test of the observation encoding. The full-budget train is covered by the saved
artifact committed to the repo (and the ``slow`` marker below).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from inventory_rl import Config
from inventory_rl.env import InventorySim, Observation
from inventory_rl import ppo as ppo_mod


# --------------------------------------------------------------------------- #
# Observation encoding mirrors InventoryGymEnv (plan.md §2.1).
# --------------------------------------------------------------------------- #
def test_encode_obs_matches_gym_env():
    from inventory_rl.gym_env import InventoryGymEnv

    cfg = Config()
    env = InventoryGymEnv(cfg, seed=0)
    obs = Observation(on_hand=23, pipeline=12, t=13)
    vec = ppo_mod.encode_obs(obs, cfg)
    assert vec.shape == (4,)
    np.testing.assert_allclose(vec, env._encode(obs), atol=1e-7)
    # spot-check the formula
    assert vec[0] == pytest.approx(23 / cfg.I_max)
    assert vec[2] == pytest.approx(math.sin(2 * math.pi * 13 / cfg.horizon), abs=1e-6)


# --------------------------------------------------------------------------- #
# Tiny train -> save -> load -> act round-trip (NOT the full 300k budget).
# --------------------------------------------------------------------------- #
def test_train_save_load_act_roundtrip(tmp_path):
    cfg = Config()
    save_path = tmp_path / "ppo_tiny.zip"
    log_path = tmp_path / "ppo_tiny_log.csv"

    ppo_mod.train_ppo(cfg, total_timesteps=2_000, save_path=save_path,
                      log_path=log_path, verbose=0)
    assert save_path.exists()
    assert log_path.exists()  # normalized monitor log written

    policy = ppo_mod.load_ppo_policy(save_path, cfg)
    assert policy.name == "PPO"

    # act(obs) returns a valid menu quantity for a real observation
    sim = InventorySim(cfg, seed=100)
    obs = sim.reset()
    q = policy.act(obs)
    assert q in cfg.action_menu

    # and it runs a full episode through the uniform interface
    done = False
    total = 0.0
    while not done:
        obs, r, done, _ = sim.step(policy.act(obs))
        total += r
    assert np.isfinite(total)


# --------------------------------------------------------------------------- #
# Full-budget training (the saved artifact). Marked slow; deselected by default.
# --------------------------------------------------------------------------- #
@pytest.mark.slow
def test_full_ppo_train_competitive(tmp_path):
    """Train the full §2.7 budget and check PPO clears the random baseline."""
    from inventory_rl.baselines import RandomPolicy, rollout_profits

    cfg = Config()
    save_path = tmp_path / "ppo_full.zip"
    ppo_mod.train_ppo(cfg, save_path=save_path, log_path=tmp_path / "log.csv", verbose=0)
    policy = ppo_mod.load_ppo_policy(save_path, cfg)

    ppo_profit = rollout_profits(policy, cfg, seeds=cfg.eval_seeds, episodes_per_seed=50).mean()
    rand_profit = rollout_profits(RandomPolicy(cfg, seed=12345), cfg,
                                  seeds=cfg.eval_seeds, episodes_per_seed=50).mean()
    assert ppo_profit > rand_profit  # at minimum PPO beats random
