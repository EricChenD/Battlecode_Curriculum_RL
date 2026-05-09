"""
Evaluate a trained RL model over N games and report win rate.
"""
import argparse
import random
from pathlib import Path

import torch

from rl.config import (
    Config,
    MOPPER_MICRO_MAP_NAMES,
    MOPPER_MICRO_REWARD_NAMES,
)
from rl.model import RLPolicy
from rl.env import BattlecodeEnv
import rl.bridge as bridge
from rl.bridge import RolloutBuffer


def main():
    p = argparse.ArgumentParser(description="Evaluate trained RL model")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument(
        "--games",
        type=int,
        default=1,
        help="Number of evaluation games (default: 1 - single match / single replay).",
    )
    p.add_argument(
        "--opponent",
        type=str,
        default=None,
        help="P2 bot package under scaffold/src. Default is inferred from reward family.",
    )
    p.add_argument(
        "--maps",
        type=str,
        default=None,
        help="Comma-separated maps. Default: DefaultSmall; mopper micro checkpoints use "
             "a larger pool (DefaultMedium, DefaultLarge, Bunny, Castle, FourCorners).",
    )
    p.add_argument("--seed", type=int, default=123)
    p.add_argument(
        "--discard-replays",
        action="store_true",
        help="Delete each .bc25 after the game (default: keep files under matches/).",
    )
    p.add_argument(
        "--device",
        type=str,
        default=None,
        choices=("cpu", "cuda", "mps"),
        help="Inference device (default: Config.device, usually cpu). "
        "Training uses --device cuda for GPU; match checkpoint device if unsure.",
    )
    p.add_argument(
        "--single-soldier",
        action="store_true",
        help="Match train.py --single-soldier (one soldier per team from paint towers)",
    )
    p.add_argument(
        "--single-splasher",
        action="store_true",
        help="Match train.py --single-splasher (one splasher per team from paint towers)",
    )
    p.add_argument(
        "--single-mopper",
        action="store_true",
        help="Match train.py --single-mopper (one mopper per team from paint towers)",
    )
    p.add_argument(
        "--opponents",
        type=str,
        default=None,
        help='Comma-separated P2 packages to evaluate sequentially (e.g. '
        '"justwokeup_port,justwokeup_full"). Default: single opponent from checkpoint '
        "logic or --opponent.",
    )
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    cfg = Config()
    ckpt_path = args.checkpoint

    device_str = args.device if args.device is not None else cfg.device
    device = torch.device(device_str)

    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=device)

    ckpt_reward = None
    if isinstance(ckpt, dict):
        ckpt_reward = ckpt.get("config", {}).get("reward_name")
        if ckpt_reward is None:
            ckpt_reward = ckpt.get("reward_fn")

    if args.opponent is not None:
        cfg.opponent_name = args.opponent
    elif ckpt_reward == "splasher_paint_micro":
        cfg.opponent_name = "justwokeup_port"
        cfg.single_splasher_mode = True
        print("[eval] Checkpoint reward splasher_paint_micro -> "
              "opponent=justwokeup_port, single-splasher=ON")
    elif ckpt_reward == "soldier_paint_micro":
        cfg.opponent_name = "justwokeup_port"
        cfg.single_soldier_mode = True
        print("[eval] Checkpoint reward soldier_paint_micro -> "
              "opponent=justwokeup_port, single-soldier=ON")
    elif ckpt_reward == "mopper_clear_micro":
        cfg.opponent_name = "justwokeup_port"
        cfg.single_mopper_mode = True
        print("[eval] Checkpoint reward mopper_clear_micro -> "
              "opponent=justwokeup_port, single-mopper=ON")
    else:
        cfg.opponent_name = "justwokeup_full"

    if args.maps:
        cfg.map_names = [m.strip() for m in args.maps.split(",") if m.strip()]
    elif ckpt_reward in MOPPER_MICRO_REWARD_NAMES:
        cfg.map_names = list(MOPPER_MICRO_MAP_NAMES)
        print("[eval] mopper micro: map pool -> " + ", ".join(cfg.map_names)
              + " (override with --maps ...)")
    else:
        cfg.map_names = ["DefaultSmall"]
    if args.single_soldier:
        cfg.single_soldier_mode = True
    if args.single_splasher:
        cfg.single_splasher_mode = True
    if args.single_mopper:
        cfg.single_mopper_mode = True
    opponent_list = None
    if args.opponents:
        opponent_list = [o.strip() for o in args.opponents.split(",") if o.strip()]
    if opponent_list is None or len(opponent_list) == 0:
        opponent_list = [cfg.opponent_name]

    # Load model
    model = RLPolicy(
        obs_dim=cfg.obs_dim,
        hidden_dim=cfg.hidden_dim,
        head_hidden=cfg.head_hidden_dim,
        n_move=cfg.n_move_actions,
        n_attack_per_type=cfg.n_attack_per_type,
        n_unit_types=cfg.n_unit_types,
    )

    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    print(f"[eval] Loaded checkpoint: {ckpt_path}")
    print(f"[eval] Inference device: {device}")
    if "iteration" in ckpt:
        print(f"[eval] Trained for {ckpt['iteration']} iterations, "
              f"{ckpt.get('total_games', '?')} games")

    bridge.model = model
    bridge.buffer = RolloutBuffer()

    env = BattlecodeEnv(cfg)
    eval_dir = env.match_dir / "eval_kept"
    print(f"[eval] Replay directory (persists; safe vs concurrent train): "
          f"{eval_dir.resolve()}")

    save_rep = not args.discard_replays
    for opp in opponent_list:
        cfg.opponent_name = opp
        bridge.reset()
        wins = 0
        print(f"\n[eval] --- Opponent: {opp} ({args.games} games) ---")
        for i in range(1, args.games + 1):
            result = env.run_episode(
                save_replay=save_rep,
                replay_subdir="eval_kept",
                opponent_name=opp,
            )
            outcome = "WIN" if result["win"] else "LOSS"
            wins = wins + int(result["win"])
            print(f"  Game {i:3d}/{args.games}: {outcome}  "
                  f"(map={result['map']}, transitions={result['n_transitions']})")
            for rp in result.get("replay_paths") or []:
                print(f"           replay: {rp}")

        wr = wins / args.games if args.games > 0 else 0.0
        print(f"[eval] Results vs {opp}: {wins}/{args.games} wins = {wr:.1%}")


if __name__ == "__main__":
    main()
