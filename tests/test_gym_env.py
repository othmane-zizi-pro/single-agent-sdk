"""Tests for the Gymnasium wrapper (plan.md §5, M5 DoD §13).

Covers: observation is inside the Box and shape (4,); the action index maps to the
right menu quantity; reset/step honor the Gymnasium 5-tuple contract; the wrapped
dynamics match :class:`InventorySim` for a fixed action sequence + seed (one env,
two front-ends); and the env passes ``gymnasium.utils.env_checker.check_env``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from inventory_rl import Config
from inventory_rl.discretize import index_to_action
from inventory_rl.env import InventorySim
from inventory_rl.gym_env import InventoryGymEnv


# --------------------------------------------------------------------------- #
# Spaces (plan.md §2.1, §2.2).
# --------------------------------------------------------------------------- #
def test_spaces_shapes():
    cfg = Config()
    env = InventoryGymEnv(cfg, seed=0)
    assert env.action_space.n == len(cfg.action_menu) == 9
    assert env.observation_space.shape == (4,)
    assert env.observation_space.dtype == np.float32


def test_reset_returns_obs_in_box_and_info():
    cfg = Config()
    env = InventoryGymEnv(cfg, seed=0)
    obs, info = env.reset(seed=0)
    assert obs.shape == (4,)
    assert env.observation_space.contains(obs)
    assert isinstance(info, dict)
    # rho_0: on_hand=10/I_max, pipeline=0, t=0 -> sin=0, cos=1
    assert obs[0] == pytest.approx(cfg.init_on_hand / cfg.I_max, abs=1e-6)
    assert obs[1] == pytest.approx(0.0, abs=1e-6)
    assert obs[2] == pytest.approx(0.0, abs=1e-6)
    assert obs[3] == pytest.approx(1.0, abs=1e-6)


def test_obs_in_box_throughout_episode():
    cfg = Config()
    env = InventoryGymEnv(cfg, seed=3)
    obs, _ = env.reset(seed=3)
    done = False
    while not done:
        obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs)
        done = terminated or truncated


# --------------------------------------------------------------------------- #
# 5-tuple step contract + finite-horizon truncation (plan.md §2.6).
# --------------------------------------------------------------------------- #
def test_step_five_tuple_and_truncation_at_horizon():
    cfg = Config()
    env = InventoryGymEnv(cfg, seed=1)
    env.reset(seed=1)
    terminated = truncated = False
    steps = 0
    while not (terminated or truncated):
        out = env.step(0)
        assert len(out) == 5
        obs, reward, terminated, truncated, info = out
        assert isinstance(reward, float)
        steps += 1
    # finite-horizon time limit: truncated at H, never an internal terminated state
    assert steps == cfg.horizon
    assert truncated is True
    assert terminated is False


def test_action_index_maps_to_menu_quantity():
    """A Discrete index must drive the SAME order quantity the menu mapping gives."""
    cfg = Config()
    # Pick action index 4 -> menu[4] = 20. Step the gym env and a raw sim with the
    # mapped quantity from the SAME state/seed; the executed order must match.
    env = InventoryGymEnv(cfg, seed=42)
    env.reset(seed=42)
    _, _, _, _, info = env.step(4)
    assert info["order"] == index_to_action(4, cfg) == 20


# --------------------------------------------------------------------------- #
# One env, two front-ends: identical dynamics (the fairness guarantee).
# --------------------------------------------------------------------------- #
def test_wrapped_dynamics_match_inventory_sim():
    cfg = Config()
    actions = [3, 0, 5, 1, 8, 2, 4, 0, 6, 7]  # arbitrary fixed index sequence

    env = InventoryGymEnv(cfg, seed=2024)
    gym_obs, _ = env.reset(seed=2024)

    sim = InventorySim(cfg, seed=2024)
    sim.reset(seed=2024)

    for a in actions:
        g_obs, g_reward, g_term, g_trunc, g_info = env.step(a)
        s_obs, s_reward, s_done, s_info = sim.step(index_to_action(a, cfg))
        # identical reward + identical underlying state from identical dynamics
        assert g_reward == pytest.approx(s_reward)
        assert g_info["order"] == s_info["order"]
        assert g_info["demand"] == s_info["demand"]
        assert g_info["on_hand_end"] == s_info["on_hand_end"]
        # the gym obs is the deterministic encoding of the same raw observation
        expected = np.array([
            s_obs.on_hand / cfg.I_max, s_obs.pipeline / cfg.Q_max,
            math.sin(2 * math.pi * s_obs.t / cfg.horizon),
            math.cos(2 * math.pi * s_obs.t / cfg.horizon),
        ], dtype=np.float32)
        np.testing.assert_allclose(g_obs, np.clip(expected, -1, 1), atol=1e-6)


# --------------------------------------------------------------------------- #
# Gymnasium API compliance.
# --------------------------------------------------------------------------- #
def test_passes_gymnasium_env_checker():
    from gymnasium.utils.env_checker import check_env

    env = InventoryGymEnv(Config(), seed=0)
    # check_env raises on any API violation; warnings (e.g. about non-normalized
    # obs) are allowed. skip_render_check since this env has no render mode.
    check_env(env, skip_render_check=True)
