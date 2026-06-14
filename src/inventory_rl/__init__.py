"""inventory_rl — a sequential decision agent for retail inventory replenishment.

Headline agent: tabular Q-learning (off-policy TD control).
Stretch agent: PPO via Gymnasium + Stable-Baselines3.

The package is built bottom-up (plan.md §8): ``config`` has no internal deps;
``env`` depends only on ``config``; everything else builds on ``env``. Only the
always-available pieces (the :class:`Config` dataclass) are imported eagerly here
so that ``import inventory_rl`` works before the heavier RL deps are installed.
"""

from __future__ import annotations

from .config import DEFAULT_CONFIG, Config

__all__ = ["Config", "DEFAULT_CONFIG", "__version__"]

__version__ = "0.1.0"
