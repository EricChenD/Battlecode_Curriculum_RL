#!/bin/bash
#SBATCH --job-name=c2m6h
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=%x-%j.out

set -euo pipefail

# -------- user config --------
REPO_ROOT="$HOME/MAE77FP"
PYTHON_BIN="${PYTHON_BIN:-$HOME/.conda/envs/bc25/bin/python}"
WORKERS="${WORKERS:-8}"
MAPS_SMALL="DefaultSmall"
MAPS_MIXED="DefaultSmall,DefaultMedium,FourCorners"
# -----------------------------

cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT"
export OMP_NUM_THREADS="$WORKERS"
export MKL_NUM_THREADS="$WORKERS"

echo "[c2m6h] repo: $REPO_ROOT"
echo "[c2m6h] python: $PYTHON_BIN"
echo "[c2m6h] workers: $WORKERS"

run_phase () {
  echo
  echo "===================="
  echo "[c2m6h] $1"
  echo "===================="
  shift
  "$PYTHON_BIN" -m rl.train "$@"
}

# A) 1v1 micro
run_phase "A1 soldier 1v1" \
  --run-name c2m6h_a1_soldier_1v1 \
  --reward soldier_paint_micro \
  --opponent soldier_micro \
  --single-soldier \
  --maps "$MAPS_SMALL" \
  --total-iterations 36 \
  --games-per-batch 8 \
  --workers "$WORKERS" \
  --dense-reward-weight 0.12 \
  --log-interval 1 \
  --replay-interval 0

run_phase "A2 mopper 1v1" \
  --run-name c2m6h_a2_mopper_1v1 \
  --reward mopper_clear_micro \
  --maps "$MAPS_SMALL" \
  --total-iterations 36 \
  --games-per-batch 8 \
  --workers "$WORKERS" \
  --dense-reward-weight 0.10 \
  --log-interval 1 \
  --replay-interval 0

run_phase "A3 splasher 1v1" \
  --run-name c2m6h_a3_splasher_1v1 \
  --reward splasher_paint_micro \
  --maps "$MAPS_SMALL" \
  --total-iterations 40 \
  --games-per-batch 8 \
  --workers "$WORKERS" \
  --dense-reward-weight 0.10 \
  --log-interval 1 \
  --replay-interval 0

# B) continuous spawn mirror combat (no --single flags)
run_phase "B1 soldier mirror combat" \
  --run-name c2m6h_b1_soldier_combat \
  --reward combat \
  --resume rl/checkpoints/c2m6h_a1_soldier_1v1/model_final.pt \
  --opponent soldier_micro \
  --maps "DefaultSmall,DefaultMedium" \
  --total-iterations 50 \
  --games-per-batch 8 \
  --workers "$WORKERS" \
  --dense-reward-weight 0.08 \
  --log-interval 1 \
  --replay-interval 0

run_phase "B2 mopper mirror combat" \
  --run-name c2m6h_b2_mopper_combat \
  --reward combat \
  --resume rl/checkpoints/c2m6h_a2_mopper_1v1/model_final.pt \
  --opponent mopper_micro \
  --maps "DefaultSmall,DefaultMedium" \
  --total-iterations 50 \
  --games-per-batch 8 \
  --workers "$WORKERS" \
  --dense-reward-weight 0.08 \
  --log-interval 1 \
  --replay-interval 0

run_phase "B3 splasher mirror combat" \
  --run-name c2m6h_b3_splasher_combat \
  --reward combat \
  --resume rl/checkpoints/c2m6h_a3_splasher_1v1/model_final.pt \
  --opponent splasher_micro \
  --maps "DefaultSmall,DefaultMedium" \
  --total-iterations 56 \
  --games-per-batch 8 \
  --workers "$WORKERS" \
  --dense-reward-weight 0.08 \
  --log-interval 1 \
  --replay-interval 0

# C) mixed bridge
run_phase "C mixed combat bridge" \
  --run-name c2m6h_c_mixed_bridge \
  --reward combat \
  --resume rl/checkpoints/c2m6h_b3_splasher_combat/model_final.pt \
  --opponent-mix soldier_micro:0.34,mopper_micro:0.33,splasher_micro:0.33 \
  --maps "$MAPS_MIXED" \
  --total-iterations 64 \
  --games-per-batch 8 \
  --workers "$WORKERS" \
  --dense-reward-weight 0.08 \
  --log-interval 1 \
  --replay-interval 20

# D) final MARL
run_phase "D final MARL" \
  --run-name c2m6h_d_marl_final \
  --reward combined_marl_curriculum \
  --resume rl/checkpoints/c2m6h_c_mixed_bridge/model_final.pt \
  --opponent-mix justwokeup_port:0.40,soldier_micro:0.20,mopper_micro:0.20,splasher_micro:0.20 \
  --maps "$MAPS_MIXED" \
  --total-iterations 96 \
  --games-per-batch 8 \
  --workers "$WORKERS" \
  --dense-reward-weight 0.07 \
  --log-interval 1 \
  --replay-interval 20

echo
echo "[c2m6h] Training complete."
echo "[c2m6h] Final checkpoint: rl/checkpoints/c2m6h_d_marl_final/model_final.pt"

# Produce one final replay immediately
"$PYTHON_BIN" -m rl.evaluate \
  --checkpoint rl/checkpoints/c2m6h_d_marl_final/model_final.pt \
  --opponent justwokeup_port \
  --maps DefaultSmall \
  --games 1 \
  --save-all-replays

echo "[c2m6h] Final replay generated in battlecode25-scaffold/python/matches/"
