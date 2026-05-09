"""
Main IPPO training loop for Battlecode 2025.

Usage (from repo root, inside Docker or with battlecode25 installed):
    python -m rl.train
    python -m rl.train --reward paint_territory --run-name paint_exp
    python -m rl.train --opponent examplefuncsplayer --total-iterations 100
    python -m rl.train --resume rl/checkpoints/sparse/model_iter_500.pt
    python -m rl.train --workers 4   # parallel game collection
"""
import os
import sys
import time
import json
import random
import argparse
import multiprocessing as mp
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from rl.config import (
    Config,
    MOPPER_MICRO_MAP_NAMES,
    MOPPER_MICRO_REWARD_NAMES,
)
from rl.model import RLPolicy
from rl.ppo import PPO
from rl.env import BattlecodeEnv
from rl.rewards import get_reward_fn, list_reward_fns
import rl.bridge as bridge
from rl.bridge import RolloutBuffer, Transition


def sample_training_opponent(cfg: Config) -> str:
    names = cfg.opponent_mix_names
    if not names:
        return cfg.opponent_name
    weights = cfg.opponent_mix_weights
    if len(weights) != len(names):
        raise ValueError(
            "opponent_mix_names and opponent_mix_weights must have the same length")
    total = sum(weights)
    if total <= 0:
        raise ValueError("opponent_mix_weights must sum to a positive value")
    wnorm = [x / total for x in weights]
    return random.choices(names, weights=wnorm, k=1)[0]


def _opponent_histogram(opponents: List[str]) -> Dict[str, int]:
    return dict(Counter(opponents))


# ---------------------------------------------------------------------------
# Multiprocessing worker
# ---------------------------------------------------------------------------

def _worker_run_game(args):
    """Run a single game in a worker process.

    Each worker gets its own bridge globals and model copy.  Returns a list
    of serialised transitions + game metadata.
    """
    model_state, config_dict, map_name, seed, save_replay = args

    # Limit torch to 1 thread per worker — 16 workers × 16 OMP threads = 256
    # threads thrashing 16 cores.  Inference on a tiny model is faster with
    # 1 thread per process.
    torch.set_num_threads(1)

    # Rebuild config
    cfg = Config(**config_dict)

    # Rebuild model (inference only)
    model = RLPolicy(
        obs_dim=cfg.obs_dim,
        hidden_dim=cfg.hidden_dim,
        head_hidden=cfg.head_hidden_dim,
        n_move=cfg.n_move_actions,
        n_attack_per_type=cfg.n_attack_per_type,
        n_unit_types=cfg.n_unit_types,
    )
    model.load_state_dict(model_state)
    model.eval()

    # Set up this process's bridge
    bridge.model = model
    bridge.buffer = RolloutBuffer()

    random.seed(seed)

    env = BattlecodeEnv(cfg)
    result = env.run_episode(
        map_name, save_replay=save_replay, opponent_name=cfg.opponent_name)

    # Serialise transitions (can't send Transition objects with tensors across
    # processes easily, so convert hidden states to lists)
    serialised = []
    start = bridge.buffer.game_boundaries[-1] if bridge.buffer.game_boundaries else 0
    for t in bridge.buffer.transitions[start:]:
        serialised.append({
            "obs": t.obs,
            "move_action": t.move_action,
            "attack_action": t.attack_action,
            "move_logprob": t.move_logprob,
            "attack_logprob": t.attack_logprob,
            "value": t.value,
            "reward": t.reward,
            "done": t.done,
            "robot_id": t.robot_id,
            "unit_type": t.unit_type,
            "hidden_list": t.hidden.detach().cpu().numpy().tolist(),
            "round_num": t.round_num,
        })

    return {"result": result, "transitions": serialised}


def _deserialise_transitions(data_list: list) -> List[Transition]:
    """Convert serialised dicts back into Transition objects."""
    transitions = []
    for d in data_list:
        transitions.append(Transition(
            obs=d["obs"],
            move_action=d["move_action"],
            attack_action=d["attack_action"],
            move_logprob=d["move_logprob"],
            attack_logprob=d["attack_logprob"],
            value=d["value"],
            reward=d["reward"],
            done=d["done"],
            robot_id=d["robot_id"],
            unit_type=d["unit_type"],
            hidden=torch.tensor(d["hidden_list"]),
            round_num=d["round_num"],
        ))
    return transitions


# ---------------------------------------------------------------------------
# Main training
# ---------------------------------------------------------------------------

def main():
    # Use 'spawn' instead of 'fork' to avoid deadlocks when PyTorch background
    # threads are inherited by forked worker processes on Linux.
    mp.set_start_method("spawn", force=True)

    args = parse_args()
    cfg = build_config(args)

    # Seed
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    # Reward function
    reward_fn = get_reward_fn(cfg.reward_name)
    print(f"[train] Reward function: '{cfg.reward_name}'")
    print(f"[train] Available reward functions: {list_reward_fns()}")

    # Create model
    model = RLPolicy(
        obs_dim=cfg.obs_dim,
        hidden_dim=cfg.hidden_dim,
        head_hidden=cfg.head_hidden_dim,
        n_move=cfg.n_move_actions,
        n_attack_per_type=cfg.n_attack_per_type,
        n_unit_types=cfg.n_unit_types,
    )
    model.to(cfg.device)
    print(f"[train] Policy device: {cfg.device}")
    print(f"[train] Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # PPO optimizer
    ppo = PPO(model, cfg)

    # Resume from checkpoint
    start_iter = 1
    total_games = 0
    total_wins = 0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=cfg.device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        ppo.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_iter = ckpt.get("iteration", 0) + 1
        total_games = ckpt.get("total_games", 0)
        total_wins = ckpt.get("total_wins", 0)
        print(f"[train] Resumed from {args.resume} (iteration {start_iter - 1}, "
              f"{total_games} games, {total_wins} wins)")

    # Set up bridge (for sequential mode)
    bridge.model = model
    bridge.buffer = RolloutBuffer()

    # Environment (for sequential mode)
    env = BattlecodeEnv(cfg) if cfg.num_workers <= 1 else None

    # Pre-warm .pyc cache before spawning workers — prevents NFS deadlock when
    # multiple workers simultaneously try to recompile invalidated .pyc files.
    if cfg.num_workers > 1:
        import compileall
        compileall.compile_dir("rl", quiet=2, force=True)

    # Create worker pool once — reused across all iterations to avoid
    # per-iteration spawn overhead (importing torch per worker per iter is slow).
    pool = mp.Pool(processes=cfg.num_workers) if cfg.num_workers > 1 else None

    # Checkpoint dir (includes run name for parallel experiments)
    ckpt_dir = Path(cfg.checkpoint_dir) / cfg.run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = ckpt_dir / "training_log.jsonl"

    print(f"[train] Run name: '{cfg.run_name}'")
    if cfg.opponent_mix_names:
        print(f"[train] Opponent mix: "
              f"{list(zip(cfg.opponent_mix_names, cfg.opponent_mix_weights))}")
    else:
        print(f"[train] Training IPPO against '{cfg.opponent_name}'")
    print(f"[train] Maps: {cfg.map_names}")
    print(f"[train] Games/batch: {cfg.games_per_batch}, "
          f"Iterations: {cfg.total_iterations}, Workers: {cfg.num_workers}")
    print(f"[train] Checkpoints: {ckpt_dir}")
    print()

    end_iter = cfg.total_iterations + 1

    for iteration in range(start_iter, end_iter):
        iter_start = time.time()

        # ---- Collect rollouts ----
        model.eval()
        all_transitions: List[Transition] = []
        batch_wins = 0

        if cfg.num_workers > 1:
            # Parallel collection
            all_transitions, batch_wins, batch_opponents = _collect_parallel(
                model, cfg, iteration, pool)
        else:
            # Sequential collection
            bridge.buffer.clear()
            batch_opponents = []
            for g in range(cfg.games_per_batch):
                game_start = len(bridge.buffer.transitions)
                save_replay = (cfg.replay_interval > 0
                               and iteration % cfg.replay_interval == 0
                               and g == 0)
                opp = sample_training_opponent(cfg)
                batch_opponents.append(opp)
                result = env.run_episode(
                    save_replay=save_replay, opponent_name=opp)
                if result["win"]:
                    batch_wins += 1
                total_games += 1
                # Offset robot IDs per game to prevent cross-game ID collisions
                offset = g * 100000
                for i in range(game_start, len(bridge.buffer.transitions)):
                    bridge.buffer.transitions[i].robot_id = (
                        offset + bridge.buffer.transitions[i].robot_id)
            all_transitions = list(bridge.buffer.transitions)

        if cfg.num_workers > 1:
            total_games += cfg.games_per_batch

        # Apply reward shaping
        game_meta = {"win": batch_wins > 0, "map": "", "n_rounds": 2000}
        reward_fn(all_transitions, game_meta, cfg)

        # Reward stats (for plotting learning progress when wr=0)
        total_batch_reward = 0.0
        for t in all_transitions:
            total_batch_reward = total_batch_reward + t.reward
        mean_reward_per_game = (total_batch_reward / cfg.games_per_batch
                                if cfg.games_per_batch > 0 else 0.0)

        batch_transitions = len(all_transitions)
        total_wins += batch_wins
        win_rate = batch_wins / cfg.games_per_batch

        # ---- PPO update ----
        model.train()
        if batch_transitions > 0:
            metrics = ppo.update(all_transitions)
        else:
            metrics = {"policy_loss": 0, "value_loss": 0, "entropy": 0}

        iter_time = time.time() - iter_start

        # ---- Logging ----
        if iteration % cfg.log_interval == 0 or iteration == start_iter:
            cum_wr = total_wins / total_games if total_games > 0 else 0
            mix_note = ""
            if cfg.opponent_mix_names:
                mix_note = f"  opp={_opponent_histogram(batch_opponents)}"
            print(f"[iter {iteration:4d}] "
                  f"wr={win_rate:.2f}  "
                  f"cum_wr={cum_wr:.2f}  "
                  f"trans={batch_transitions:,}  "
                  f"p_loss={metrics['policy_loss']:.4f}  "
                  f"v_loss={metrics['value_loss']:.4f}  "
                  f"ent={metrics['entropy']:.3f}  "
                  f"t={iter_time:.1f}s{mix_note}", flush=True)

        log_entry = {
            "iteration": iteration,
            "win_rate": win_rate,
            "cumulative_win_rate": total_wins / total_games if total_games > 0 else 0,
            "total_games": total_games,
            "transitions": batch_transitions,
            "mean_reward_per_game": mean_reward_per_game,
            "reward_fn": cfg.reward_name,
            "opponent_batch": _opponent_histogram(batch_opponents),
            **metrics,
            "time": iter_time,
        }
        with open(log_path, "a") as f:
            f.write(json.dumps(log_entry) + "\n")

        # ---- Checkpoint ----
        if iteration % cfg.save_interval == 0:
            _save_checkpoint(ckpt_dir, model, ppo, iteration,
                             total_games, total_wins, cfg)

    # Final save
    _save_checkpoint(ckpt_dir, model, ppo, iteration,
                     total_games, total_wins, cfg, name="model_final.pt")

    if pool is not None:
        pool.close()
        pool.join()

    print(f"\n[train] Training complete.")
    print(f"[train] Final cumulative win rate: {total_wins}/{total_games} "
          f"= {total_wins / max(total_games, 1):.3f}")


def _collect_parallel(model, cfg: Config, iteration: int, pool: mp.Pool):
    """Collect games in parallel using a persistent worker pool.

    The pool is created once in main() and reused across iterations to avoid
    the per-iteration cost of spawning (and re-importing torch in) 16 workers.
    """
    model_state = model.state_dict()

    # Save a replay for one game per replay_interval iterations (game 0 of the batch)
    save_this_iter = (cfg.replay_interval > 0 and iteration % cfg.replay_interval == 0)

    worker_args = []
    batch_opponents: List[str] = []
    for g in range(cfg.games_per_batch):
        map_name = random.choice(cfg.map_names)
        seed = cfg.seed + iteration * 1000 + g
        save_replay = save_this_iter and g == 0
        opp = sample_training_opponent(cfg)
        batch_opponents.append(opp)
        cd = asdict(cfg)
        cd["opponent_name"] = opp
        worker_args.append((model_state, cd, map_name, seed, save_replay))

    results = pool.map(_worker_run_game, worker_args)

    # Aggregate — offset robot_id by game index so IDs from different games
    # never collide in group_by_robot (different unit types can share the same
    # in-game robot_id across games, causing mixed-type trajectory corruption).
    all_transitions = []
    wins = 0
    for game_idx, r in enumerate(results):
        if r["result"]["win"]:
            wins += 1
        game_transitions = _deserialise_transitions(r["transitions"])
        offset = game_idx * 100000
        for t in game_transitions:
            t.robot_id = offset + t.robot_id
        all_transitions.extend(game_transitions)

    return all_transitions, wins, batch_opponents


def _save_checkpoint(ckpt_dir, model, ppo, iteration,
                     total_games, total_wins, cfg, name=None):
    if name is None:
        name = f"model_iter_{iteration}.pt"
    path = ckpt_dir / name
    torch.save({
        "iteration": iteration,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": ppo.optimizer.state_dict(),
        "total_games": total_games,
        "total_wins": total_wins,
        "reward_fn": cfg.reward_name,
        "config": {
            "opponent_name": cfg.opponent_name,
            "opponent_mix_names": cfg.opponent_mix_names,
            "opponent_mix_weights": cfg.opponent_mix_weights,
            "hidden_dim": cfg.hidden_dim,
            "lr": cfg.lr,
            "reward_name": cfg.reward_name,
            "dense_reward_weight": cfg.dense_reward_weight,
        },
    }, path)
    print(f"[train] Checkpoint saved: {path}")


def parse_args():
    p = argparse.ArgumentParser(description="Train IPPO on Battlecode 2025")
    p.add_argument("--opponent", type=str, default=None)
    p.add_argument("--maps", type=str, default=None,
                   help="Comma-separated map names")
    p.add_argument("--games-per-batch", type=int, default=None)
    p.add_argument("--total-iterations", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--hidden-dim", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--resume", type=str, default=None,
                   help="Path to checkpoint to resume from")
    p.add_argument("--reward", type=str, default=None,
                   help=f"Reward function name (see rl/rewards.py)")
    p.add_argument("--run-name", type=str, default=None,
                   help="Name for this run (used for checkpoint subdir)")
    p.add_argument("--workers", type=int, default=None,
                   help="Number of parallel game workers (default: 1 = sequential)")
    p.add_argument(
        "--opponent-mix",
        type=str,
        default=None,
        help='Sample P2 per game: "bot_a:0.6,bot_b:0.4" (weights renormalized)',
    )
    p.add_argument(
        "--dense-reward-weight",
        type=float,
        default=None,
        help="Scale for dense / shaped reward terms (default: config 0.05)",
    )
    p.add_argument(
        "--device",
        type=str,
        default=None,
        choices=("cpu", "cuda", "mps"),
        help="Policy/PPO device (default: config, usually cpu)",
    )
    p.add_argument(
        "--replay-interval",
        type=int,
        default=None,
        metavar="N",
        help="Keep one training replay every N iterations (0 = never). Default: config",
    )
    p.add_argument(
        "--save-interval",
        type=int,
        default=None,
        metavar="N",
        help="Save model_iter_N checkpoints every N iterations (default: config).",
    )
    p.add_argument(
        "--max-rounds",
        type=int,
        default=None,
        help="Per-game round cap override (default: config 2000). Lower for faster sanity runs.",
    )
    p.add_argument(
        "--log-interval",
        type=int,
        default=None,
        help="Print metrics every N iterations (default: config 10). Use 1 for live progress.",
    )
    p.add_argument(
        "--single-soldier",
        action="store_true",
        help="Towers spawn at most one soldier per team (rl_bridge + paint tower only)",
    )
    p.add_argument(
        "--single-splasher",
        action="store_true",
        help="Towers spawn at most one splasher per team (rl_bridge + paint tower only)",
    )
    p.add_argument(
        "--single-mopper",
        action="store_true",
        help="Towers spawn at most one mopper per team (rl_bridge + paint tower only)",
    )
    return p.parse_args()


def _parse_opponent_mix(s: str) -> Tuple[List[str], List[float]]:
    names: List[str] = []
    weights: List[float] = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"Invalid --opponent-mix fragment '{part}' (want name:weight)")
        name, w_str = part.rsplit(":", 1)
        names.append(name.strip())
        weights.append(float(w_str))
    if not names:
        raise ValueError("--opponent-mix: empty")
    return names, weights


def build_config(args) -> Config:
    cfg = Config()
    if args.opponent:
        cfg.opponent_name = args.opponent
    if args.opponent_mix:
        cfg.opponent_mix_names, cfg.opponent_mix_weights = _parse_opponent_mix(
            args.opponent_mix)
    if args.maps:
        cfg.map_names = args.maps.split(",")
    if args.games_per_batch:
        cfg.games_per_batch = args.games_per_batch
    if args.total_iterations:
        cfg.total_iterations = args.total_iterations
    if args.lr:
        cfg.lr = args.lr
    if args.hidden_dim:
        cfg.hidden_dim = args.hidden_dim
    if args.seed:
        cfg.seed = args.seed
    if args.reward:
        cfg.reward_name = args.reward
    if args.run_name:
        cfg.run_name = args.run_name
    else:
        cfg.run_name = cfg.reward_name
    if args.workers:
        cfg.num_workers = args.workers
    if args.dense_reward_weight is not None:
        cfg.dense_reward_weight = args.dense_reward_weight
    if args.device:
        cfg.device = args.device
    if args.replay_interval is not None:
        cfg.replay_interval = args.replay_interval
    if args.save_interval is not None:
        cfg.save_interval = args.save_interval
    if args.max_rounds is not None:
        cfg.max_rounds = args.max_rounds
    if args.log_interval is not None:
        cfg.log_interval = args.log_interval
    if args.single_soldier:
        cfg.single_soldier_mode = True
    if args.single_splasher:
        cfg.single_splasher_mode = True
    if args.single_mopper:
        cfg.single_mopper_mode = True
    # Splasher micro: 1 splasher per side vs justwokeup_port unless overridden.
    if cfg.reward_name == "splasher_paint_micro":
        cfg.single_splasher_mode = True
        if not args.opponent and not args.opponent_mix:
            cfg.opponent_name = "justwokeup_port"
            print("[train] splasher_paint_micro: opponent=justwokeup_port, single-splasher=ON "
                  "(override with --opponent or --opponent-mix)")
    # Mopper micro: 1 mopper per side vs justwokeup_port unless overridden.
    if cfg.reward_name == "mopper_clear_micro":
        cfg.single_mopper_mode = True
        if not args.opponent and not args.opponent_mix:
            cfg.opponent_name = "justwokeup_port"
            print("[train] mopper_clear_micro: opponent=justwokeup_port, single-mopper=ON "
                  "(override with --opponent or --opponent-mix)")
    # Soldier micro: one soldier per side vs port baseline unless overridden.
    if cfg.reward_name == "soldier_paint_micro":
        cfg.single_soldier_mode = True
        if not args.opponent and not args.opponent_mix:
            cfg.opponent_name = "justwokeup_port"
            print("[train] soldier_paint_micro: opponent=justwokeup_port, single-soldier=ON "
                  "(override with --opponent or --opponent-mix)")
    if not args.maps and cfg.reward_name in MOPPER_MICRO_REWARD_NAMES:
        cfg.map_names = list(MOPPER_MICRO_MAP_NAMES)
        print("[train] mopper micro: map pool favors larger / more contested maps -> "
              f"{cfg.map_names} (override with --maps)")
    return cfg


if __name__ == "__main__":
    main()
