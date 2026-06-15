"""State discretization for the tabular Q-learning agent (plan.md §2.1).

The simulator keeps *exact* integer inventory; the tabular agent observes a
**binned** state. This is a deliberate function-approximation choice: it keeps
the Q-table tiny (11 x 9 = 99 states) and lets the agent generalize across nearby
inventory levels. The bin aliasing is a documented, mild approximation cost
(cf. observation-vs-state, [SU §7.2]) and is itself an ablation axis (§6.4).

Binning (§2.1):
  on_hand_bin  = min(on_hand  // 5, 10)   -> 11 bins (on_hand in {0..I_max=50})
  pipeline_bin = min(pipeline // 5,  8)   ->  9 bins (pipeline in {0..Q_max=40})

Q-table shape (§4): (11, 9, 9) = (on_hand_bin, pipeline_bin, action).
"""

from __future__ import annotations

from .config import DEFAULT_CONFIG, Config
from .env import Observation

#: Number of bins along each axis (kept in sync with the §4 Q-table shape).
N_ONHAND_BINS = 11
N_PIPELINE_BINS = 9


def n_onhand_bins(cfg: Config = DEFAULT_CONFIG) -> int:
    """Number of on-hand bins, derived from the bin width: ``I_max // width + 1``.

    For the default width-5 config this is ``50 // 5 + 1 = 11`` (== N_ONHAND_BINS).
    Deriving it from the width lets the §6.4 bin-width ablation ({2, 5, 10}) resize
    the table sensibly instead of clipping the whole inventory range into one bin.
    """
    return cfg.I_max // cfg.onhand_bin_width + 1


def n_pipeline_bins(cfg: Config = DEFAULT_CONFIG) -> int:
    """Number of pipeline bins, derived from the bin width: ``Q_max // width + 1``.

    For the default width-5 config this is ``40 // 5 + 1 = 9`` (== N_PIPELINE_BINS).
    """
    return cfg.Q_max // cfg.pipeline_bin_width + 1


def onhand_bin(on_hand: int, cfg: Config = DEFAULT_CONFIG) -> int:
    """Bin index for on-hand inventory, capped at the top bin."""
    return min(int(on_hand) // cfg.onhand_bin_width, n_onhand_bins(cfg) - 1)


def pipeline_bin(pipeline: int, cfg: Config = DEFAULT_CONFIG) -> int:
    """Bin index for in-transit (pipeline) inventory, capped at the top bin."""
    return min(int(pipeline) // cfg.pipeline_bin_width, n_pipeline_bins(cfg) - 1)


def state_index(obs: Observation, cfg: Config = DEFAULT_CONFIG) -> tuple[int, int]:
    """(on_hand_bin, pipeline_bin) — the discrete state used to index the Q-table."""
    return onhand_bin(obs.on_hand, cfg), pipeline_bin(obs.pipeline, cfg)


def n_actions(cfg: Config = DEFAULT_CONFIG) -> int:
    """Number of discrete order quantities in the action menu (9)."""
    return len(cfg.action_menu)


def qtable_shape(cfg: Config = DEFAULT_CONFIG) -> tuple[int, int, int]:
    """Shape of the tabular Q array: (on_hand_bin, pipeline_bin, action).

    Derived from the cfg bin widths (so the §6.4 bin-width ablation resizes it);
    the default width-5 config gives the canonical ``(11, 9, 9)``.
    """
    return (n_onhand_bins(cfg), n_pipeline_bins(cfg), len(cfg.action_menu))


def index_to_action(idx: int, cfg: Config = DEFAULT_CONFIG) -> int:
    """Map an action index in [0, 9) to its order quantity in the menu."""
    return int(cfg.action_menu[idx])


def action_to_index(order_qty: int, cfg: Config = DEFAULT_CONFIG) -> int:
    """Map an order quantity (must be on the menu) back to its action index."""
    return cfg.action_menu.index(int(order_qty))
