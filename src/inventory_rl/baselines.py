"""Baseline replenishment policies + (s, S) tuning (plan.md §3).

Two honest baselines so the learning agent's win is credible — *never handicap
the baseline* [SU "Researcher" §10.4]:

  * ``RandomPolicy`` — orders ~ Uniform(action_menu). The lower bound; proves the
    environment isn't trivially solved.
  * ``SSPolicy`` — classic (s, S) inventory control: let inventory position
    ``IP = on_hand + pipeline``; if ``IP <= s`` order up to ``S`` (i.e. ``S-IP``),
    else order 0. The order is snapped **down** to the nearest action-menu value
    so it competes on the same action set as the learning agents.

``tune_ss()`` grid-searches ``s in {0..I_max}``, ``S in {s..I_max}`` on the
**training seeds** by mean episodic profit and returns the argmax ``(s*, S*)``.
With the default reward (newsvendor critical ratio ~0.93 over L+1=2 periods of
Poisson(10)) the optimal order-up-to level is ``S* ~ 27`` (§2.3).

Every policy exposes a uniform ``act(obs) -> order_qty`` interface (``obs`` is an
:class:`~inventory_rl.env.Observation`) so the evaluation harness (M4) can treat
baselines, Q-learning and PPO identically.

The grid search uses a **vectorized, common-random-numbers** rollout (all (s,S)
pairs see the *same* precomputed demand — a variance-reduction technique that
also makes the comparison fair and the search fast). ``test_baselines.py`` checks
that this vectorized rollout reproduces the real :class:`InventorySim` dynamics.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass

import numpy as np

from .config import DEFAULT_CONFIG, Config
from .discretize import onhand_bin, pipeline_bin
from .env import InventorySim, Observation


# --------------------------------------------------------------------------- #
# Policies (uniform act(obs) -> order quantity interface).
# --------------------------------------------------------------------------- #
class RandomPolicy:
    """Orders a quantity drawn uniformly from the action menu each period."""

    def __init__(self, cfg: Config = DEFAULT_CONFIG, seed: int | None = 0) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.name = "Random"

    def act(self, obs: Observation) -> int:
        return int(self.rng.choice(self.cfg.action_menu))


def _snap_down(qty: float, menu: tuple) -> int:
    """Largest menu value <= qty (0 if none); menu must be sorted ascending."""
    i = bisect.bisect_right(menu, qty) - 1
    return int(menu[i]) if i >= 0 else 0


class SSPolicy:
    """(s, S) base-stock policy. Order up to S when IP <= s, else 0.

    With ``snap=True`` (default) the order quantity is snapped down to the
    nearest action-menu value; ``snap=False`` orders the exact ``S-IP`` (the
    "unconstrained" headroom reference of §3). The environment still applies the
    enforced capacity clamp on top.

    ``binned`` (default ``False``) is the **information-matched** variant
    (plan.md M3 framing block / §2.1): before applying the (s, S) rule the policy
    sees ``on_hand``/``pipeline`` only through the *same* width-5 bins as the
    tabular Q-table — each value is quantized to its bin's representative
    ``bin_index * bin_width``. This makes the (s, S) baseline an apples-to-apples
    bar for Q-learning (both see the same coarse state), as opposed to the
    default exact-state policy which observes finer information than the agent and
    serves as the faint "headroom / soft upper-bound" reference. ``binned=False``
    by default so existing M2 behaviour and tests are unchanged.
    """

    def __init__(
        self,
        s: int,
        S: int,
        cfg: Config = DEFAULT_CONFIG,
        snap: bool = True,
        binned: bool = False,
    ) -> None:
        if S < s:
            raise ValueError("require S >= s")
        self.s = int(s)
        self.S = int(S)
        self.cfg = cfg
        self.snap = snap
        self.binned = binned
        tag = "binned (s,S)" if binned else "(s,S)"
        self.name = f"{tag}=({self.s},{self.S})"

    def _ip(self, obs: Observation) -> int:
        """Inventory position; quantized to bin representatives when ``binned``."""
        if not self.binned:
            return obs.on_hand + obs.pipeline
        on_hand = onhand_bin(obs.on_hand, self.cfg) * self.cfg.onhand_bin_width
        pipeline = pipeline_bin(obs.pipeline, self.cfg) * self.cfg.pipeline_bin_width
        return on_hand + pipeline

    def act(self, obs: Observation) -> int:
        ip = self._ip(obs)
        raw = self.S - ip if ip <= self.s else 0
        if raw <= 0:
            return 0
        return _snap_down(raw, self.cfg.action_menu) if self.snap else int(raw)


# --------------------------------------------------------------------------- #
# Generic rollout against the real simulator (reused by the M4 harness).
# --------------------------------------------------------------------------- #
def rollout_profits(
    policy,
    cfg: Config = DEFAULT_CONFIG,
    seeds=(0,),
    episodes_per_seed: int = 1,
    lead_time: int | None = None,
) -> np.ndarray:
    """Total episodic profit for ``policy`` over ``seeds`` x ``episodes_per_seed``.

    Uses the real :class:`InventorySim`; the RNG stream continues across episodes
    within a seed, so one seed yields a deterministic multi-episode rollout.
    Returns a 1-D array of per-episode profits.
    """
    profits: list[float] = []
    for seed in seeds:
        sim = InventorySim(cfg, seed=seed, lead_time=lead_time)
        for _ in range(episodes_per_seed):
            obs = sim.reset()
            total = 0.0
            done = False
            while not done:
                obs, r, done, _ = sim.step(policy.act(obs))
                total += r
            profits.append(total)
    return np.asarray(profits, dtype=np.float64)


# --------------------------------------------------------------------------- #
# (s, S) grid search with common random numbers (vectorized over episodes).
# --------------------------------------------------------------------------- #
def _demand_matrix(cfg: Config, seeds, episodes_per_seed: int) -> np.ndarray:
    """Precompute a [E, H] Poisson demand matrix (E = seeds x episodes_per_seed).

    Demand depends only on the period t (via lam_t), never on the policy, so the
    same matrix is valid for every (s,S) pair — common random numbers.
    """
    h = cfg.horizon
    t = np.arange(h)
    lam = cfg.lam_base * (1.0 + cfg.seasonal_amp * np.sin(2.0 * np.pi * t / h))
    blocks = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        blocks.append(rng.poisson(np.broadcast_to(lam, (episodes_per_seed, h))))
    return np.vstack(blocks).astype(np.int64)


def _bin_repr(values: np.ndarray, width: int, n_bins: int) -> np.ndarray:
    """Quantize integer values to their bin representative ``bin_index*width``.

    Vectorized counterpart of the ``binned`` path in :class:`SSPolicy` (matches
    ``discretize.onhand_bin`` / ``pipeline_bin`` capping at ``n_bins-1``).
    """
    idx = np.minimum(values // width, n_bins - 1)
    return idx * width


def ss_profits_vectorized(
    s: int,
    S: int,
    demand: np.ndarray,
    cfg: Config = DEFAULT_CONFIG,
    snap: bool = True,
    binned: bool = False,
) -> np.ndarray:
    """Per-episode profit of the (s,S) policy over a [E, H] demand matrix (L=1).

    Replicates the §2.4 dynamics exactly, vectorized across episodes. Assumes the
    default lead time L=1 (the only regime used for tuning). Verified against the
    real :class:`InventorySim` in the tests. With ``binned=True`` the inventory
    position is quantized to width-5 bin representatives before the (s,S) rule —
    the information-matched variant (plan.md M3 framing block).
    """
    if cfg.lead_time != 1:
        raise ValueError("vectorized (s,S) rollout assumes lead_time == 1")
    from .discretize import N_ONHAND_BINS, N_PIPELINE_BINS

    menu = np.asarray(cfg.action_menu)
    e, h = demand.shape
    on_hand = np.full(e, cfg.init_on_hand, dtype=np.int64)
    pipeline = np.full(e, cfg.init_pipeline, dtype=np.int64)
    profit = np.zeros(e, dtype=np.float64)

    for t in range(h):
        if binned:
            ip = _bin_repr(on_hand, cfg.onhand_bin_width, N_ONHAND_BINS) + _bin_repr(
                pipeline, cfg.pipeline_bin_width, N_PIPELINE_BINS
            )
        else:
            ip = on_hand + pipeline
        raw = np.where(ip <= s, S - ip, 0)
        raw = np.maximum(raw, 0)
        if snap:
            idx = np.searchsorted(menu, raw, side="right") - 1
            order = menu[np.clip(idx, 0, len(menu) - 1)]
        else:
            order = raw
        # enforced capacity clamp
        cap = np.maximum(0, cfg.I_max - (on_hand + pipeline))
        order = np.minimum(np.maximum(order, 0), cap)
        # L=1: the whole pipeline arrives now
        on_hand = on_hand + pipeline
        d = demand[:, t]
        sold = np.minimum(d, on_hand)
        unmet = d - sold
        on_hand = on_hand - sold
        reward = (
            cfg.price * sold
            - cfg.cost * order
            - cfg.order_fixed * (order > 0)
            - cfg.holding * on_hand
            - cfg.stockout * unmet
        )
        profit += reward
        pipeline = order
    return profit


@dataclass(frozen=True)
class SSTuneResult:
    """Outcome of the (s, S) grid search."""

    s: int
    S: int
    mean_profit: float
    snap: bool
    binned: bool = False

    @property
    def policy(self) -> SSPolicy:
        return SSPolicy(self.s, self.S, snap=self.snap, binned=self.binned)


def tune_ss(
    cfg: Config = DEFAULT_CONFIG,
    seeds=None,
    episodes_per_seed: int = 50,
    snap: bool = True,
    binned: bool = False,
) -> SSTuneResult:
    """Grid-search (s, S) on the training seeds; return the profit-maximizing pair.

    s ranges over {0..I_max}, S over {s..I_max} (§3). Common random numbers make
    every pair see the same demand, so the ranking is low-variance and the search
    runs in well under a second. ``binned=True`` tunes the information-matched
    variant that sees only the width-5 bins (plan.md M3 framing block).
    """
    seeds = tuple(seeds) if seeds is not None else cfg.train_seeds
    demand = _demand_matrix(cfg, seeds, episodes_per_seed)

    best = SSTuneResult(s=0, S=0, mean_profit=float("-inf"), snap=snap, binned=binned)
    for s in range(cfg.I_max + 1):
        for big_s in range(s, cfg.I_max + 1):
            mean_profit = float(
                ss_profits_vectorized(s, big_s, demand, cfg, snap, binned).mean()
            )
            if mean_profit > best.mean_profit:
                best = SSTuneResult(
                    s=s, S=big_s, mean_profit=mean_profit, snap=snap, binned=binned
                )
    return best
