"""
Multi-phase curriculum — sequential `rl.train` runs with chained checkpoints.

Phases are defined in `rl/curriculum_phases.py`.

From battlecode25-scaffold/python (PYTHONPATH = repo root):

  python -m rl.curriculum
  python -m rl.curriculum --preset desktop
  python -m rl.curriculum --start-phase 3 --end-phase 5
  python -m rl.curriculum --skip-to-checkpoint rl/checkpoints/curriculum_p2_expand/model_final.pt
  python -m rl.curriculum --dry-run

Defaults assume a CPU-rich machine (e.g. Adroit). Use `--preset desktop` for laptops.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

from rl.curriculum_phases import CURRICULUM_PHASES, CurriculumPhase, iterations_for_phase


def _run_train(
    phase: CurriculumPhase,
    preset: str,
    resume: Optional[str],
    games_per_batch: int,
    workers: int,
    dry_run: bool,
) -> str:
    iters = iterations_for_phase(phase, preset)
    ckpt_dir = Path("rl/checkpoints") / phase.key
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = ckpt_dir / "stdout.log"

    cmd: List[str] = [
        sys.executable,
        "-m",
        "rl.train",
        "--reward",
        phase.reward,
        "--run-name",
        phase.key,
        "--total-iterations",
        str(iters),
        "--games-per-batch",
        str(games_per_batch),
        "--maps",
        phase.maps,
        "--workers",
        str(workers),
        "--dense-reward-weight",
        str(phase.dense_reward_weight),
    ]
    if phase.single_soldier_mode:
        cmd += ["--single-soldier"]
    if phase.single_splasher_mode:
        cmd += ["--single-splasher"]
    if phase.single_mopper_mode:
        cmd += ["--single-mopper"]
    if phase.opponent_mix:
        cmd += ["--opponent-mix", phase.opponent_mix]
    else:
        cmd += ["--opponent", phase.opponent]
    if resume:
        cmd += ["--resume", resume]

    print(f"\n[curriculum] -- Phase {phase.index}: {phase.key} ----------------")
    print(f"  {phase.description}")
    print(f"  reward={phase.reward}  maps={phase.maps}  iters={iters}  "
          f"gpb={games_per_batch}  workers={workers}")
    print(f"  dense_w={phase.dense_reward_weight}")
    if phase.opponent_mix:
        print(f"  opponent_mix={phase.opponent_mix}")
    else:
        print(f"  opponent={phase.opponent}")
    if resume:
        print(f"  resume={resume}")
    print(f"  log -> {log_path}")
    print()

    if dry_run:
        print("[dry-run] ", " ".join(cmd))
        return str(ckpt_dir / "model_final.pt")

    with open(log_path, "a", encoding="utf-8") as log_file:
        log_file.write(f"\n\n### curriculum phase {phase.index} {phase.key} ###\n")
        log_file.flush()
        proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
        proc.wait()

    if proc.returncode != 0:
        print(f"[curriculum] ERROR: phase {phase.key} exit {proc.returncode}")
        sys.exit(proc.returncode)

    final = ckpt_dir / "model_final.pt"
    if not final.exists():
        print(f"[curriculum] ERROR: missing {final}")
        sys.exit(1)
    print(f"[curriculum] phase {phase.index} complete -> {final}")
    return str(final)


def main():
    n_phases = len(CURRICULUM_PHASES)
    p = argparse.ArgumentParser(description="Structured Battlecode RL curriculum")
    p.add_argument(
        "--preset",
        choices=("full", "desktop"),
        default="full",
        help="desktop uses ~10× fewer iterations per phase",
    )
    p.add_argument("--start-phase", type=int, default=1, help=f"1..{n_phases}")
    p.add_argument("--end-phase", type=int, default=n_phases, help=f"1..{n_phases}")
    p.add_argument(
        "--skip-to-checkpoint",
        type=str,
        default=None,
        metavar="PATH",
        help="Resume curriculum as if all prior phases finished (pass model_final.pt path)",
    )
    p.add_argument(
        "--games-per-batch",
        type=int,
        default=16,
        help="Parallel games per PPO update (lower on workstations)",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=16,
        help="Multiprocessing workers (match CPU cores when possible)",
    )
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    if not 1 <= args.start_phase <= n_phases or not 1 <= args.end_phase <= n_phases:
        print(f"[curriculum] start-phase and end-phase must be in 1..{n_phases}")
        sys.exit(2)
    if args.start_phase > args.end_phase:
        print("[curriculum] start-phase must be <= end-phase")
        sys.exit(2)

    if args.preset == "desktop":
        gpb = min(args.games_per_batch, 4)
        workers = min(args.workers, 4)
        if gpb != args.games_per_batch or workers != args.workers:
            print(f"[curriculum] desktop preset: capping games/batch={gpb}, workers={workers}")
    else:
        gpb = args.games_per_batch
        workers = args.workers

    phases = [ph for ph in CURRICULUM_PHASES
              if args.start_phase <= ph.index <= args.end_phase]

    print("[curriculum] =======================================================")
    print(f"[curriculum]  Phases {args.start_phase}-{args.end_phase}  preset={args.preset}")
    print("[curriculum] =======================================================")

    resume: Optional[str] = args.skip_to_checkpoint

    for ph in phases:
        # If user handed checkpoint from phase k and we're starting at phase > k, resume flows correctly.
        resume = _run_train(ph, args.preset, resume, gpb, workers, args.dry_run)

    print()
    print("[curriculum] All requested phases complete.")
    print(f"[curriculum] Last checkpoint: {resume}")


if __name__ == "__main__":
    main()
