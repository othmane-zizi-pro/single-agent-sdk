"""PPO stretch agent via Stable-Baselines3 (plan.md §5).

PPO (Proximal Policy Optimization) is the deliberate *contrast* to the headline
tabular Q-learning. The headline is **off-policy, value-based** TD control; PPO is
**on-policy policy optimization** — it represents ``pi_theta(a|s)`` explicitly and
improves it along the policy gradient, keeping each update inside a trust region
via the **clipped surrogate objective** (the ratio ``pi_theta/pi_theta_k`` clipped
to ``[1-eps, 1+eps]``) [SU §16]. Together they span both arms of the model-free
fork [SU §8.1.2]; PPO is deep RL's "default workhorse."

This module:

* trains PPO on :class:`InventoryGymEnv` with the **locked** §2.7 hyperparameters,
* writes a **saved run artifact** (``artifacts/ppo_inventory.zip`` +
  ``artifacts/ppo_train_log.csv``) so the grader never has to retrain
  (instructions.md compute limit), and
* exposes :func:`load_ppo_policy`, a thin wrapper with the uniform
  ``act(obs) -> order_qty`` interface so the M4 evaluation harness treats PPO
  identically to the baselines and Q-learning (``evaluate.build_policies`` imports
  it lazily once the artifact exists).

The ``main()`` CLI carries ``--skip-ppo-train``: with that flag set it loads and
validates the saved artifact instead of retraining.

Only this module + ``gym_env.py`` touch Stable-Baselines3 / torch (plan.md §8).
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from .config import DEFAULT_CONFIG, Config
from .discretize import index_to_action
from .env import Observation

ARTIFACTS_DIR = Path("artifacts")
PPO_PATH = ARTIFACTS_DIR / "ppo_inventory.zip"
PPO_TRAIN_LOG_PATH = ARTIFACTS_DIR / "ppo_train_log.csv"


# --------------------------------------------------------------------------- #
# Observation encoding shared with InventoryGymEnv (plan.md §2.1).
# Kept here so the policy wrapper can encode a raw `Observation` without holding
# a live env, but it mirrors InventoryGymEnv._encode exactly (same dynamics).
# --------------------------------------------------------------------------- #
def encode_obs(obs: Observation, cfg: Config = DEFAULT_CONFIG) -> np.ndarray:
    """Encode a raw :class:`Observation` into the §2.1 4-vector PPO observation."""
    import math

    phase = 2.0 * math.pi * obs.t / cfg.horizon
    vec = np.array(
        [obs.on_hand / cfg.I_max, obs.pipeline / cfg.Q_max,
         math.sin(phase), math.cos(phase)],
        dtype=np.float32,
    )
    return np.clip(vec, -1.0, 1.0)


# --------------------------------------------------------------------------- #
# Training (writes the saved artifact + per-episode return log).
# --------------------------------------------------------------------------- #
def train_ppo(
    cfg: Config = DEFAULT_CONFIG,
    total_timesteps: int | None = None,
    save_path: str | Path = PPO_PATH,
    log_path: str | Path = PPO_TRAIN_LOG_PATH,
    verbose: int = 1,
):
    """Train PPO with the locked §2.7 hyperparameters; save the artifact.

    Returns the trained SB3 ``PPO`` model. With the default ``total_timesteps``
    (``cfg.ppo_total_timesteps = 300_000``) this fits the compute budget (~3-6 min
    CPU). A smaller ``total_timesteps`` is accepted for the fast train->save->load
    round-trip test. Writes ``ppo_inventory.zip`` and ``ppo_train_log.csv`` (the
    Monitor per-episode returns).
    """
    # Heavy deps imported lazily so `import inventory_rl` stays light (plan.md §8).
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.utils import set_random_seed

    from .gym_env import InventoryGymEnv

    steps = int(cfg.ppo_total_timesteps if total_timesteps is None else total_timesteps)
    seed = int(cfg.train_seeds[0])

    # Single, fully seeded env wrapped in Monitor (logs episode return/length).
    set_random_seed(seed)
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    # SB3's Monitor appends ".monitor.csv" to `filename`; write that raw file to a
    # sibling and normalize it into `log_path` afterwards (then delete the raw one).
    raw_monitor_base = log_path.with_name(log_path.stem + "_raw")
    env = Monitor(InventoryGymEnv(cfg, seed=seed), filename=str(raw_monitor_base))

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=cfg.ppo_lr,
        n_steps=cfg.ppo_n_steps,
        batch_size=cfg.ppo_batch,
        n_epochs=cfg.ppo_n_epochs,
        gamma=cfg.ppo_gamma,
        gae_lambda=cfg.ppo_gae_lambda,
        clip_range=cfg.ppo_clip_range,
        ent_coef=cfg.ppo_ent_coef,
        policy_kwargs={"net_arch": list(cfg.ppo_net)},
        seed=seed,
        verbose=verbose,
    )

    t0 = time.perf_counter()
    model.learn(total_timesteps=steps, progress_bar=False)
    wall = time.perf_counter() - t0

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    model.save(str(save_path))

    # Monitor wrote "<base>.monitor.csv"; normalize it to the plan's
    # ppo_train_log.csv, then remove the raw SB3 file (one clean log committed).
    raw_monitor = raw_monitor_base.with_suffix(".monitor.csv")
    _normalize_monitor_log(raw_monitor, log_path, wall)
    raw_monitor.unlink(missing_ok=True)
    if verbose:
        print(f"[ppo] trained {steps} timesteps in {wall:.1f}s "
              f"({wall/60:.2f} min) -> saved {save_path}")
    return model


def _normalize_monitor_log(monitor_csv: Path, out_path: Path, wall_clock: float) -> None:
    """Rewrite SB3's Monitor CSV into ``ppo_train_log.csv`` (episode, return, length).

    SB3's Monitor writes a one-line ``#{json}`` header then ``r,l,t`` rows. We strip
    the header and emit clean ``episode,return,length,wall_time_s`` rows so the log
    matches the project's CSV conventions and is directly plottable.
    """
    monitor_csv = Path(monitor_csv)
    rows: list[tuple[float, float]] = []
    if monitor_csv.exists():
        with monitor_csv.open() as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#") or line.startswith("r,"):
                    continue
                parts = line.split(",")
                if len(parts) >= 2:
                    try:
                        rows.append((float(parts[0]), float(parts[1])))
                    except ValueError:
                        continue
    with Path(out_path).open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["episode", "return", "length", "total_wall_time_s"])
        for i, (ret, length) in enumerate(rows):
            w.writerow([i, ret, int(length), round(wall_clock, 1) if i == 0 else ""])


# --------------------------------------------------------------------------- #
# Greedy test-time policy (uniform act(obs) -> order quantity interface).
# --------------------------------------------------------------------------- #
class PPOPolicy:
    """Greedy (deterministic) PPO policy with the uniform ``act`` contract.

    Wraps a loaded SB3 model: encodes the raw :class:`Observation` into the §2.1
    4-vector, predicts the action index deterministically, and maps it to an order
    quantity from ``cfg.action_menu`` — the same ``act(obs) -> order_qty`` interface
    the baselines and Q-learning expose, so the M4 harness treats PPO identically.
    """

    def __init__(self, model, cfg: Config = DEFAULT_CONFIG) -> None:
        self.model = model
        self.cfg = cfg
        self.name = "PPO"

    def act(self, obs: Observation) -> int:
        vec = encode_obs(obs, self.cfg)
        action_idx, _ = self.model.predict(vec, deterministic=True)
        return index_to_action(int(action_idx), self.cfg)


def load_ppo_policy(path: str | Path = PPO_PATH, cfg: Config = DEFAULT_CONFIG) -> PPOPolicy:
    """Load the saved PPO artifact and return a :class:`PPOPolicy` wrapper.

    Used by ``evaluate.build_policies`` (lazily) once ``artifacts/ppo_inventory.zip``
    exists, so PPO joins the evaluation/plots automatically without a retrain.
    """
    from stable_baselines3 import PPO

    model = PPO.load(str(path))
    return PPOPolicy(model, cfg)


# --------------------------------------------------------------------------- #
# CLI: train (default) or --skip-ppo-train (load the saved artifact).
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> None:  # pragma: no cover - thin CLI shim
    parser = argparse.ArgumentParser(
        description="Train PPO on InventoryGymEnv (plan.md §5), or reload the saved artifact."
    )
    parser.add_argument(
        "--skip-ppo-train", action="store_true",
        help="Load artifacts/ppo_inventory.zip instead of retraining "
             "(satisfies the 'saved run artifact so the grader need not retrain' requirement).",
    )
    parser.add_argument(
        "--timesteps", type=int, default=None,
        help="Override total training timesteps (default: cfg.ppo_total_timesteps=300000).",
    )
    args = parser.parse_args(argv)
    cfg = DEFAULT_CONFIG

    if args.skip_ppo_train:
        if not Path(PPO_PATH).exists():
            raise SystemExit(f"[ppo] --skip-ppo-train but {PPO_PATH} is missing; train first.")
        policy = load_ppo_policy(PPO_PATH, cfg)
        # Reproduce a quick held-out check so the reload is demonstrably usable.
        from .baselines import rollout_profits

        prof = rollout_profits(policy, cfg, seeds=cfg.eval_seeds, episodes_per_seed=50)
        print(f"[ppo] loaded {PPO_PATH}; held-out mean profit "
              f"(5 seeds x 50 ep) = {prof.mean():.1f} ± {prof.std():.1f} (no retrain)")
        return

    train_ppo(cfg, total_timesteps=args.timesteps)


if __name__ == "__main__":  # pragma: no cover
    main()
