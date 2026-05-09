"""
Hyperparameters for IPPO training on Battlecode 2025.

All tunables live here so train.py / evaluate.py stay clean.
"""
from pathlib import Path
from dataclasses import dataclass, field
from typing import FrozenSet, List, Tuple

# Mopper micro rewards use nearest-enemy-paint / vision fraction; tiny maps often show
# almost no enemy paint early, so policies wander on ally turf. Prefer larger maps.
MOPPER_MICRO_MAP_NAMES: Tuple[str, ...] = (
    "DefaultMedium",
    "DefaultLarge",
    "Bunny",
    "Castle",
    "FourCorners",
)
MOPPER_MICRO_REWARD_NAMES: FrozenSet[str] = frozenset({
    "mopper_clear_micro",
})


def _default_scaffold_dir() -> str:
    """Absolute path to battlecode25-scaffold/python (sibling of rl/ in the repo).

    Training used to default scaffold_dir='.', which breaks when the shell cwd is
    the repo root (there is no ./src/rl_bot there).
    """
    repo_root = Path(__file__).resolve().parent.parent
    candidate = repo_root / "battlecode25-scaffold" / "python"
    if candidate.is_dir():
        return str(candidate)
    return str(Path.cwd())


@dataclass
class Config:
    # ---- environment ----
    scaffold_dir: str = field(default_factory=_default_scaffold_dir)
    rl_bot_name: str = "rl_bot"
    opponent_name: str = "justwokeup_port"
    # Non-empty lists enable per-game sampling (see train.sample_training_opponent).
    opponent_mix_names: List[str] = field(default_factory=list)
    opponent_mix_weights: List[float] = field(default_factory=list)
    map_names: List[str] = field(default_factory=lambda: ["DefaultSmall", "DefaultMedium", "FourCorners"])
    max_rounds: int = 2000

    # ---- observation / action dims ----
    obs_dim: int = 105
    n_move_actions: int = 9
    # Per-unit attack logits: no_engage(0) + engage(1). Tile/refill resolved in bot.
    n_attack_per_type: List[int] = field(default_factory=lambda: [2, 2, 2])

    # ---- model ----
    hidden_dim: int = 128
    head_hidden_dim: int = 64
    n_unit_types: int = 3        # soldier, mopper, splasher

    # ---- PPO ----
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    entropy_coef: float = 0.1    # raised from 0.05 — prevents action collapse
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    ppo_epochs: int = 4
    num_minibatches: int = 4
    chunk_len: int = 16          # for recurrent mini-batches

    # ---- training loop ----
    games_per_batch: int = 4
    total_iterations: int = 50
    log_interval: int = 10
    save_interval: int = 50
    eval_games: int = 20
    checkpoint_dir: str = "rl/checkpoints"

    # ---- reward shaping ----
    reward_name: str = "soldier_paint_micro"  # see rl/rewards.py for options
    dense_reward_weight: float = 0.3     # raised from 0.05 — makes dense signal visible vs ±1 terminal

    # ---- parallelism ----
    num_workers: int = 1                 # 1 = sequential, >1 = multiprocessing
    run_name: str = "soldier_paint_micro"  # subdir under checkpoint_dir for this run

    # ---- replay ----
    replay_interval: int = 50    # keep one .bc25 every N training iterations; 0 = never

    # ---- misc ----
    seed: int = 42
    device: str = "cpu"

    # At most one soldier per team (paint tower only; shared rl_bridge flags for P1/P2).
    single_soldier_mode: bool = False
    # At most one splasher per team (paint tower only; shared rl_bridge flags for P1/P2).
    single_splasher_mode: bool = False
    # At most one mopper per team (paint tower only; shared rl_bridge flags for P1/P2).
    single_mopper_mode: bool = False
