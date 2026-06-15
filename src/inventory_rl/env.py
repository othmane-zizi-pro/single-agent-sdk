"""InventorySim — framework-free single-product lost-sales replenishment simulator.

Implements the MDP transition of plan.md §2.4 *exactly* (the canonical step
order), with seasonal Poisson demand (§2.5), a finite horizon (§2.6, H=52), and
the **enforced capacity clamp** (§2.2, §11) — a *coded* safety boundary the policy
may optimize within but cannot learn its way around.

No Gymnasium / Stable-Baselines3 import lives here: the tabular Q-learning path
must stay dependency-light (plan.md §8 module contract — ``env.py`` depends only
on ``config.py``). ``gym_env.py`` (M5) wraps this same class for PPO so both
agents see identical dynamics.
"""

from __future__ import annotations

import math
from collections import deque
from typing import NamedTuple

import numpy as np

from .config import DEFAULT_CONFIG, Config


class Observation(NamedTuple):
    """Raw simulator state handed to policies.

    ``discretize.py`` bins this for the tabular agent; ``gym_env.py`` turns it
    into the 4-vector PPO observation. Carrying ``t`` lets the PPO wrapper add
    the seasonal phase features ``sin/cos(2*pi*t/H)`` (plan.md §2.1).
    """

    on_hand: int   # units in stock at end of the step (after the sale)
    pipeline: int  # total units in transit (sum over the lead-time deque)
    t: int         # period index, in [0, horizon]


class InventorySim:
    """Single-product, lost-sales inventory environment with lead time ``L``.

    Default ``L = config.lead_time = 1`` reproduces the scalar-pipeline dynamics
    in plan.md §2.4; ``L > 1`` is supported via a length-``L`` arrival deque
    (orders shift one slot per period). The simulator is framework-agnostic:
    ``reset() -> Observation`` and ``step(order_qty) -> (obs, reward, done, info)``.
    """

    def __init__(
        self,
        config: Config = DEFAULT_CONFIG,
        seed: int | None = None,
        lead_time: int | None = None,
        demand_multiplier=None,
        lead_time_change: tuple[int, int] | None = None,
    ) -> None:
        """Construct the simulator.

        ``demand_multiplier`` and ``lead_time_change`` are **optional, default-off
        hooks** used only by the M4 edge episodes (plan.md §6.3). When both are
        ``None`` the dynamics are byte-for-byte the plan.md §2.4 default — every M1
        test exercises this default path, so it must stay unchanged.

        * ``demand_multiplier`` — either a scalar or a callable ``t -> float`` that
          scales ``lam_t`` for the period(s) it covers (demand spike / drought
          edges). ``None`` means a constant multiplier of 1.0.
        * ``lead_time_change`` — ``(at_t, new_L)`` grows the lead-time pipeline to
          ``new_L`` slots starting at period ``at_t`` (the supply-delay shock edge).
        """
        self.cfg = config
        self.L = int(lead_time if lead_time is not None else config.lead_time)
        if self.L < 1:
            raise ValueError("lead_time must be >= 1")
        self._demand_multiplier = demand_multiplier
        self._lead_time_change = lead_time_change
        # One seeded Generator threaded through the whole sim (plan.md §9).
        self.rng = np.random.default_rng(seed)
        self.reset()

    # ------------------------------------------------------------------ #
    # demand process (§2.5): Poisson with mild weekly seasonality.
    # lam_t = lam_base * (1 + amp * sin(2*pi*t/H)) in [7, 13] for defaults.
    # ------------------------------------------------------------------ #
    def lam(self, t: int) -> float:
        c = self.cfg
        base = c.lam_base * (1.0 + c.seasonal_amp * math.sin(2.0 * math.pi * t / c.horizon))
        return base * self._demand_mult(t)

    def _demand_mult(self, t: int) -> float:
        """Optional per-period demand multiplier (default 1.0). Edge hook (§6.3)."""
        m = self._demand_multiplier
        if m is None:
            return 1.0
        return float(m(t)) if callable(m) else float(m)

    # ------------------------------------------------------------------ #
    # reset to rho_0 (§2.6): on_hand=init_on_hand, pipeline=init_pipeline, t=0.
    # Re-seeds only if an explicit seed is given; otherwise the RNG stream
    # continues across episodes (so one seed -> a deterministic multi-episode
    # rollout, exactly what the evaluation protocol in §6.2 relies on).
    # ------------------------------------------------------------------ #
    def reset(self, seed: int | None = None) -> Observation:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        c = self.cfg
        self.on_hand = int(c.init_on_hand)
        # Lead-time pipeline: L slots; the *next* arrival = init_pipeline, rest 0.
        self.pipeline: deque[int] = deque([0] * self.L, maxlen=self.L)
        self.pipeline[0] = int(c.init_pipeline)
        self.t = 0
        return self._obs()

    def _pipeline_total(self) -> int:
        return int(sum(self.pipeline))

    def _maybe_apply_lead_time_change(self) -> None:
        """Grow the lead-time pipeline mid-episode (default-off edge hook, §6.3).

        ``lead_time_change = (at_t, new_L)`` lengthens the arrival deque to
        ``new_L`` slots once ``t >= at_t``. Existing in-transit orders keep their
        relative position (left = arriving soonest); the extra slots are appended
        at the right (furthest out), so nothing already ordered is lost. No-op when
        the hook is unset or ``new_L`` is not larger than the current ``L``.
        """
        chg = self._lead_time_change
        if chg is None:
            return
        at_t, new_L = int(chg[0]), int(chg[1])
        if self.t < at_t or new_L <= self.L:
            return
        contents = list(self.pipeline)
        contents += [0] * (new_L - len(contents))
        self.L = new_L
        self.pipeline = deque(contents, maxlen=new_L)

    def _obs(self) -> Observation:
        return Observation(
            on_hand=int(self.on_hand),
            pipeline=self._pipeline_total(),
            t=int(self.t),
        )

    # ------------------------------------------------------------------ #
    # transition (§2.4 canonical step order). `order_qty` is an actual order
    # quantity (a value from the action menu), not an action index — the gym
    # wrapper and the tabular agent map index -> quantity before calling here.
    # ------------------------------------------------------------------ #
    def step(self, order_qty: int):
        c = self.cfg
        self._maybe_apply_lead_time_change()
        pipeline_before = self._pipeline_total()

        # Enforced capacity clamp (coded, NOT learned): keep the inventory
        # position on_hand + pipeline + order <= I_max. Also forces order >= 0.
        cap = max(0, c.I_max - (self.on_hand + pipeline_before))
        order = int(min(max(int(order_qty), 0), cap))

        # Arrival placed L periods ago lands now.
        arrival = int(self.pipeline.popleft())
        self.on_hand += arrival

        # Stochastic demand this period.
        d = int(self.rng.poisson(self.lam(self.t)))
        sold = min(d, self.on_hand)
        unmet = d - sold            # lost, NOT backordered (lost-sales model)
        self.on_hand -= sold

        # Per-period profit; holding charged on END on-hand (§2.3).
        revenue = c.price * sold
        order_cost = c.cost * order + c.order_fixed * (1 if order > 0 else 0)
        holding_cost = c.holding * self.on_hand
        stockout_cost = c.stockout * unmet
        reward = revenue - order_cost - holding_cost - stockout_cost

        # New order enters the pipeline (arrives after L periods).
        self.pipeline.append(order)
        executed_t = self.t
        self.t += 1
        done = self.t >= c.horizon

        info = {
            "t": executed_t,
            "lam": self.lam(executed_t),
            "demand": d,
            "sold": sold,
            "unmet": unmet,
            "order": order,
            "on_hand_end": int(self.on_hand),
            "pipeline_end": self._pipeline_total(),
            # reward decomposition for the metrics in §6.1
            "revenue": float(revenue),
            "order_cost": float(order_cost),
            "holding_cost": float(holding_cost),
            "stockout_cost": float(stockout_cost),
            "reward": float(reward),
        }
        return self._obs(), float(reward), done, info
