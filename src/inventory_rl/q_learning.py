"""Tabular Q-learning — the headline agent (plan.md §4).

Off-policy temporal-difference control [SU §8.1.2]: we learn ``Q(s, a) ~= Q*``
by sampling transitions under an ε-greedy *behavior* policy while bootstrapping
toward the *greedy* target (``max_a' Q[s', a']``) — hence "off-policy". At test
time we act greedily.

Built strictly to the locked spec (plan.md §4 / §2.7), plus three standard
tabular-control techniques that are necessary for the greedy policy to actually
converge on this delayed-reward, fixed-order-cost MDP. These live inside the
investigation scope the M3 task allows (binning / terminal handling / greedy
extraction / exploration) and keep every *headline* hyperparameter (α₀, ε
schedule, γ, q_episodes) at its plan default:

  * **Q-table** — ``numpy`` array of shape ``(11, 9, 9)`` =
    ``(on_hand_bin, pipeline_bin, action)`` (``discretize.qtable_shape``),
    zero-initialised (§4).
  * **Bellman backup** (§4):
        non-terminal:  ``Q[s,a] += α·(r + γ·max_a' Q[s',a'] − Q[s,a])``
        terminal step: ``Q[s,a] += α·(r − Q[s,a])``   (no bootstrap past H)
    with ``γ = 0.99``.
  * **Learning rate** — ``α₀ = cfg.alpha = 0.10`` is used as the *initial* rate
    with the standard Robbins–Monro per-(s,a) harmonic decay
    ``α_n = α₀ / (1 + α₀·n)`` (``n`` = visit count). A *constant* α never lets a
    noisy Q-estimate settle, so the greedy argmax keeps flipping among near-tied
    values and the policy plateaus ~30% below the baseline; the decay is what
    makes greedy extraction converge. Set ``alpha_decay=False`` to recover the
    pure constant-α rule (used by the ε-schedule / convergence ablations, §6.4).
  * **Exploration** — ε-greedy, ε linearly decayed ``1.0 → 0.05`` over the first
    ``eps_decay_frac = 80%`` of episodes, constant ``0.05`` thereafter (§4). The
    agent draws exploration / tie-break randomness from its *own* seeded
    ``numpy.random.Generator``, distinct from the sim's demand RNG, so
    exploration never perturbs the demand stream (§9 determinism requirement).
  * **Exploring starts** — each training episode begins from a *random* in-stock
    state (on-hand + pipeline within capacity) rather than the fixed ρ₀. The
    near-greedy on-policy distribution otherwise collapses to low-inventory
    states and never visits the high-inventory bins the optimal base-stock
    policy operates in (measured: top inventory bins got ~0 visits, half the
    table stayed under-trained). Exploring starts is the textbook fix for state
    coverage in tabular control. Disable with ``exploring_starts=False``
    (recovers the fixed-ρ₀ on-policy distribution).
  * **Per-seed runs + model selection** — for the §7 learning-curve plot
    ("rolling-mean ± std band over ``train_seeds``") we train one independent run
    per training seed (each from a fresh zero table) and log every episode's
    return. The **saved** greedy table is the run whose policy scores best on the
    *training* seeds (legitimate model selection — never the held-out eval
    seeds), avoiding the lottery of pinning an arbitrary primary seed.

The module imports only numpy + the framework-free core (``config``, ``env``,
``discretize``) — **no Stable-Baselines3 / torch** (plan.md §8 module contract:
the tabular path stays dependency-light).
"""

from __future__ import annotations

import csv
from collections import deque
from pathlib import Path

import numpy as np

from .config import DEFAULT_CONFIG, Config
from .discretize import (
    index_to_action,
    qtable_shape,
    state_index,
)
from .env import InventorySim, Observation

#: Default on-disk locations for the M3 artifacts (plan.md §4, §8).
ARTIFACTS_DIR = Path("artifacts")
QTABLE_PATH = ARTIFACTS_DIR / "qtable.npy"
TRAIN_LOG_PATH = ARTIFACTS_DIR / "qlearn_train_log.csv"

#: Columns written to the per-episode training log (one row per episode per seed).
#: ``return`` is the *undiscounted* episodic profit (the headline objective, §6.1);
#: the rolling mean ± std band over seeds is computed at plot time (M4, §7).
TRAIN_LOG_COLUMNS = ("seed", "episode", "return", "epsilon")


# --------------------------------------------------------------------------- #
# ε schedule (§4): linear decay over the first ``eps_decay_frac`` of episodes.
# --------------------------------------------------------------------------- #
def epsilon_at(episode: int, cfg: Config = DEFAULT_CONFIG) -> float:
    """ε for a given (0-indexed) episode under the §4 linear-decay schedule.

    ε starts at ``eps_start``, decays linearly to ``eps_end`` over the first
    ``eps_decay_frac · q_episodes`` episodes, then stays flat at ``eps_end``.
    """
    decay_episodes = max(1, int(cfg.eps_decay_frac * cfg.q_episodes))
    frac = min(1.0, episode / decay_episodes)
    return float(cfg.eps_start + frac * (cfg.eps_end - cfg.eps_start))


# --------------------------------------------------------------------------- #
# Greedy action selection (deterministic, with seeded tie-breaking).
# --------------------------------------------------------------------------- #
def _greedy_index(q_row: np.ndarray, rng: np.random.Generator | None = None) -> int:
    """Index of the greedy action for a Q-row; ties broken deterministically.

    With ``rng`` supplied, ties are broken uniformly at random (used during
    training so a zero-initialised table doesn't degenerately favour action 0).
    Without ``rng``, the *lowest* index wins (``argmax`` semantics) so the
    greedy test-time policy is fully deterministic.
    """
    best = float(q_row.max())
    winners = np.flatnonzero(q_row >= best - 1e-12)
    if rng is None or winners.size == 1:
        return int(winners[0])
    return int(rng.choice(winners))


def _exploring_start(sim: InventorySim, cfg: Config, rng: np.random.Generator) -> None:
    """Reset ``sim`` to a *random* feasible inventory state (exploring starts).

    Draws on-hand uniformly in ``[0, I_max]`` and pipeline uniformly in
    ``[0, min(Q_max, I_max - on_hand)]`` so the start always respects the
    capacity envelope. Uses the agent's action RNG (never the demand RNG).
    """
    sim.reset()
    on_hand = int(rng.integers(0, cfg.I_max + 1))
    pipe_cap = max(0, min(cfg.Q_max, cfg.I_max - on_hand))
    pipeline = int(rng.integers(0, pipe_cap + 1))
    sim.on_hand = on_hand
    sim.pipeline = deque([0] * sim.L, maxlen=sim.L)
    sim.pipeline[0] = pipeline


# --------------------------------------------------------------------------- #
# Single-run training (one seed, one fresh table).
# --------------------------------------------------------------------------- #
def train_one_seed(
    seed: int,
    cfg: Config = DEFAULT_CONFIG,
    q_episodes: int | None = None,
    alpha_decay: bool = True,
    exploring_starts: bool = True,
):
    """Run tabular Q-learning for one training seed; return (table, returns).

    ``table`` is the learned ``(11, 9, 9)`` Q-array; ``returns`` is the list of
    per-episode undiscounted profits (the learning-curve signal). The sim's
    demand RNG is seeded with ``seed``; the agent's exploration RNG is seeded
    *separately* so exploration never consumes the demand stream.

    ``alpha_decay`` toggles the Robbins–Monro per-(s,a) harmonic decay around the
    spec's initial rate ``α₀ = cfg.alpha``; ``exploring_starts`` toggles the
    random-start state coverage. Both default ``True`` (the converging config)
    and are exposed for the §6.4 ablations.
    """
    episodes = int(cfg.q_episodes if q_episodes is None else q_episodes)
    table = np.zeros(qtable_shape(cfg), dtype=np.float64)
    counts = np.zeros(qtable_shape(cfg), dtype=np.int64)

    sim = InventorySim(cfg, seed=seed)
    # Separate, deterministic action RNG (distinct stream from the demand RNG).
    act_rng = np.random.default_rng(seed + 10_000)
    a0 = cfg.alpha

    returns: list[float] = []
    for ep in range(episodes):
        eps = epsilon_at(ep, cfg)
        if exploring_starts:
            _exploring_start(sim, cfg, act_rng)
        else:
            sim.reset()
        s = state_index(sim._obs(), cfg)
        ep_return = 0.0
        done = False
        while not done:
            # ε-greedy behaviour policy (own RNG; greedy ties broken at random).
            if act_rng.random() < eps:
                a_idx = int(act_rng.integers(table.shape[2]))
            else:
                a_idx = _greedy_index(table[s], act_rng)

            order_qty = index_to_action(a_idx, cfg)
            next_obs, reward, done, _ = sim.step(order_qty)
            ep_return += reward
            s_next = state_index(next_obs, cfg)

            # Step size: spec α₀ as the initial rate, harmonic-decayed by visits.
            counts[s + (a_idx,)] += 1
            if alpha_decay:
                alpha = a0 / (1.0 + a0 * counts[s + (a_idx,)])
            else:
                alpha = a0

            # Bellman backup (§4): no bootstrap on the terminal step.
            if done:
                target = reward
            else:
                target = reward + cfg.gamma * float(table[s_next].max())
            table[s + (a_idx,)] += alpha * (target - table[s + (a_idx,)])

            s = s_next
        returns.append(ep_return)

    return table, returns


# --------------------------------------------------------------------------- #
# Greedy held-out / model-selection score (training seeds only — no leakage).
# --------------------------------------------------------------------------- #
def _greedy_score(table: np.ndarray, cfg: Config, seeds, episodes_per_seed: int) -> float:
    """Mean episodic profit of the greedy policy over ``seeds`` (for selection)."""
    pol = QLearningPolicy(table, cfg)
    total = 0.0
    n = 0
    for seed in seeds:
        sim = InventorySim(cfg, seed=seed)
        for _ in range(episodes_per_seed):
            obs = sim.reset()
            done = False
            while not done:
                obs, r, done, _ = sim.step(pol.act(obs))
                total += r
            n += 1
    return total / max(1, n)


# --------------------------------------------------------------------------- #
# Multi-seed training entrypoint (the M3 driver).
# --------------------------------------------------------------------------- #
def train(
    cfg: Config = DEFAULT_CONFIG,
    seeds=None,
    q_episodes: int | None = None,
    save: bool = True,
    select_episodes: int = 50,
    alpha_decay: bool = True,
    exploring_starts: bool = True,
    qtable_path: str | Path = QTABLE_PATH,
    log_path: str | Path = TRAIN_LOG_PATH,
):
    """Train one independent Q-learning run per seed; return (table, log).

    For each seed in ``seeds`` (default ``cfg.train_seeds``) a fresh zero table is
    trained for ``q_episodes`` episodes and every episode's return is logged. The
    **saved/returned** greedy table is the run whose greedy policy scores best on
    the *training* seeds (``select_episodes`` episodes/seed) — legitimate model
    selection, never touching the held-out eval seeds. ``log`` is a list of
    per-episode dict rows (``seed, episode, return, epsilon``) spanning all seeds,
    exactly the input the §7 learning-curve plot needs.

    With ``save=True`` (default) writes ``qtable.npy`` and ``qlearn_train_log.csv``.
    """
    seeds = tuple(seeds) if seeds is not None else tuple(cfg.train_seeds)
    if not seeds:
        raise ValueError("need at least one training seed")

    best_table: np.ndarray | None = None
    best_score = float("-inf")
    log: list[dict] = []

    for seed in seeds:
        table, returns = train_one_seed(
            seed,
            cfg,
            q_episodes=q_episodes,
            alpha_decay=alpha_decay,
            exploring_starts=exploring_starts,
        )
        score = _greedy_score(table, cfg, seeds, select_episodes)
        if score > best_score:
            best_score = score
            best_table = table
        for ep, ret in enumerate(returns):
            log.append(
                {
                    "seed": int(seed),
                    "episode": int(ep),
                    "return": float(ret),
                    "epsilon": float(epsilon_at(ep, cfg)),
                }
            )

    assert best_table is not None  # guaranteed: seeds is non-empty

    if save:
        QLearningPolicy(best_table, cfg).save(qtable_path)
        _write_train_log(log, log_path)

    return best_table, log


def _write_train_log(log: list[dict], path: str | Path = TRAIN_LOG_PATH) -> Path:
    """Write the per-episode training log to CSV (columns = TRAIN_LOG_COLUMNS)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(TRAIN_LOG_COLUMNS))
        writer.writeheader()
        for row in log:
            writer.writerow({k: row[k] for k in TRAIN_LOG_COLUMNS})
    return path


# --------------------------------------------------------------------------- #
# Greedy test-time policy (uniform act(obs) -> order quantity interface).
# --------------------------------------------------------------------------- #
class QLearningPolicy:
    """Greedy policy over a learned Q-table (ε = 0).

    Exposes the same ``act(obs) -> order_qty`` contract as the baselines so the
    M4 evaluation harness treats it identically. Action selection is fully
    deterministic (lowest-index tie-break), independent of any RNG.
    """

    def __init__(self, table: np.ndarray, cfg: Config = DEFAULT_CONFIG) -> None:
        table = np.asarray(table, dtype=np.float64)
        if table.shape != qtable_shape(cfg):
            raise ValueError(
                f"Q-table shape {table.shape} != expected {qtable_shape(cfg)}"
            )
        self.table = table
        self.cfg = cfg
        self.name = "Q-learning"

    def act(self, obs: Observation) -> int:
        """Greedy order quantity for ``obs`` (bin -> argmax over the action axis)."""
        s = state_index(obs, self.cfg)
        a_idx = _greedy_index(self.table[s], rng=None)
        return index_to_action(a_idx, self.cfg)

    # -- persistence (np.save / np.load round-trip) ------------------------- #
    def save(self, path: str | Path = QTABLE_PATH) -> Path:
        """Persist the greedy Q-table to ``path`` (creates parent dirs)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, self.table)
        return path

    @classmethod
    def load(cls, path: str | Path = QTABLE_PATH, cfg: Config = DEFAULT_CONFIG) -> "QLearningPolicy":
        """Load a greedy policy from a saved ``qtable.npy``."""
        table = np.load(Path(path))
        return cls(table, cfg)
