"""Gymnasium wrapper around the framework-free :class:`InventorySim` (plan.md §5).

PPO (the M5 stretch) needs a Gymnasium ``Env``; the tabular Q-learning headline
needs none. To keep the comparison honest we expose **one set of dynamics behind
two front-ends**: ``InventoryGymEnv`` wraps the *same* :class:`InventorySim` the
tabular path uses, so any difference between Q-learning and PPO is the *agent*,
not the environment.

This is the **only** module that imports Gymnasium for the environment (plan.md
§8 module contract: ``env.py`` stays dependency-light). The observation /
action spaces follow plan.md §2.1–§2.2:

* ``action_space = Discrete(9)`` — an index into ``cfg.action_menu``; mapped to an
  order quantity via :func:`discretize.index_to_action` before stepping the sim,
  exactly like the tabular agent. PPO uses a **categorical** policy over these 9
  discrete orders.
* ``observation_space = Box(-1, 1, (4,))`` — the *richer*, continuous observation
  ``[on_hand/I_max, pipeline/Q_max, sin(2*pi*t/H), cos(2*pi*t/H)]``. The phase
  features let the net exploit the seasonal signal the tabular table discretizes
  away — a fair, documented contrast (plan.md §2.1). The first two coordinates are
  in ``[0, 1]`` and the sin/cos in ``[-1, 1]``, all inside the Box.

Episode termination follows the Gymnasium convention for a **finite-horizon time
limit**: reaching ``t == H`` is a *truncation* (``truncated=True``), not an
environment-internal ``terminated`` state. This is the correct convention so SB3
bootstraps the value of the final state rather than treating ``H`` as an absorbing
terminal — i.e. PPO's GAE/value targets stay consistent with the episodic-but-
discounted objective (plan.md §2.6).
"""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import DEFAULT_CONFIG, Config
from .discretize import index_to_action, n_actions
from .env import InventorySim, Observation


class InventoryGymEnv(gym.Env):
    """Gymnasium ``Env`` view of :class:`InventorySim` for PPO (plan.md §5).

    Same dynamics as the tabular path (one env, two front-ends). The action is an
    *index* into ``cfg.action_menu``; the observation is the §2.1 4-vector.
    """

    metadata = {"render_modes": []}

    def __init__(self, config: Config = DEFAULT_CONFIG, seed: int | None = None) -> None:
        super().__init__()
        self.cfg = config
        # The wrapped, framework-free simulator (identical dynamics to Q-learning).
        self.sim = InventorySim(config, seed=seed)
        self.action_space = spaces.Discrete(n_actions(config))
        # [on_hand/I_max, pipeline/Q_max, sin(2pi t/H), cos(2pi t/H)] in [-1, 1].
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(4,), dtype=np.float32
        )

    # ------------------------------------------------------------------ #
    # Observation encoding (plan.md §2.1): raw Observation -> 4-vector.
    # ------------------------------------------------------------------ #
    def _encode(self, obs: Observation) -> np.ndarray:
        c = self.cfg
        phase = 2.0 * math.pi * obs.t / c.horizon
        vec = np.array(
            [
                obs.on_hand / c.I_max,
                obs.pipeline / c.Q_max,
                math.sin(phase),
                math.cos(phase),
            ],
            dtype=np.float32,
        )
        # Guard the Box contract: on_hand/pipeline are clamped by the sim to the
        # capacity envelope, so the ratios sit in [0, 1]; clip defensively anyway.
        return np.clip(vec, -1.0, 1.0)

    # ------------------------------------------------------------------ #
    # Gymnasium 5-tuple API.
    # ------------------------------------------------------------------ #
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """Reset to rho_0; re-seed the underlying sim's demand RNG when ``seed`` given."""
        super().reset(seed=seed)
        obs = self.sim.reset(seed=seed)
        return self._encode(obs), {}

    def step(self, action):
        """Step the wrapped sim. Returns ``(obs, reward, terminated, truncated, info)``.

        ``action`` is a Discrete index -> mapped to an order quantity. Reaching the
        finite horizon ``H`` is a *time-limit truncation* (``truncated=True``,
        ``terminated=False``) per the Gymnasium convention.
        """
        order_qty = index_to_action(int(action), self.cfg)
        obs, reward, done, info = self.sim.step(order_qty)
        terminated = False          # no absorbing/failure state in this MDP
        truncated = bool(done)      # done == reached the finite horizon H
        return self._encode(obs), float(reward), terminated, truncated, info
