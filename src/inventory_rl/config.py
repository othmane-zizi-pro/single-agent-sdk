"""Single source of truth for every MDP / agent / evaluation parameter.

Every module in :mod:`inventory_rl` imports :class:`Config` rather than
hard-coding numbers, so the whole project is reconfigured from one place.
Defaults are the *precommitted final-run* values from plan.md §2.7; they are
deliberately chosen (newsvendor critical ratio ~0.93 => interior optimum
S* ~ 27, comfortably below I_max=50 and within Q_max=40) so the optimal policy
is non-degenerate. See plan.md §2 for the full derivation.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    """Frozen, hashable bundle of all tunable knobs (plan.md §2.7)."""

    # --- MDP / dynamics (§2.1, §2.2, §2.4, §2.5, §2.6) ---
    I_max: int = 50                 # warehouse capacity (units on hand)
    Q_max: int = 40                 # max order quantity (largest action)
    lead_time: int = 1              # periods between order and arrival (L)
    action_menu: tuple = (0, 5, 10, 15, 20, 25, 30, 35, 40)  # 9 discrete orders
    horizon: int = 52               # episode length H (one year of weeks)
    lam_base: float = 10.0          # base Poisson demand mean
    seasonal_amp: float = 0.3       # seasonality amplitude => lam_t in [7, 13]
    init_on_hand: int = 10          # rho_0: starting on-hand inventory
    init_pipeline: int = 0          # rho_0: starting in-transit inventory

    # --- reward (§2.3): r = p*sold - c*order - K*1{order>0} - h*on_hand - b*unmet ---
    price: float = 10               # p: unit selling price
    cost: float = 5                 # c: unit purchase cost (COGS)
    order_fixed: float = 10         # K: fixed cost per non-zero order
    holding: float = 1              # h: holding cost per unit of end-period on-hand
    stockout: float = 8             # b: lost-sale penalty per unmet unit

    # --- discretization for the tabular agent (§2.1) ---
    onhand_bin_width: int = 5       # on_hand bin = min(on_hand // 5, 10) -> 11 bins
    pipeline_bin_width: int = 5     # pipeline bin = pipeline // 5         -> 9 bins

    # --- tabular Q-learning (§4) ---
    gamma: float = 0.99             # discount used in the Bellman backup
    alpha: float = 0.10             # constant learning rate
    eps_start: float = 1.0          # epsilon-greedy: initial exploration
    eps_end: float = 0.05           # epsilon-greedy: floor
    eps_decay_frac: float = 0.80    # fraction of episodes over which eps decays
    q_episodes: int = 20_000        # training episodes

    # --- PPO via Stable-Baselines3 (§5) ---
    ppo_total_timesteps: int = 300_000
    ppo_lr: float = 3e-4
    ppo_n_steps: int = 2_048
    ppo_batch: int = 64
    ppo_n_epochs: int = 10
    ppo_gamma: float = 0.99
    ppo_gae_lambda: float = 0.95
    ppo_clip_range: float = 0.2
    ppo_ent_coef: float = 0.0
    ppo_net: tuple = (64, 64)

    # --- seeds / evaluation (§6) ---
    train_seeds: tuple = (0, 1, 2)
    eval_seeds: tuple = (100, 101, 102, 103, 104)  # DISJOINT from train (held-out demand)
    eval_episodes: int = 200


#: A ready-to-use default configuration instance.
DEFAULT_CONFIG = Config()
