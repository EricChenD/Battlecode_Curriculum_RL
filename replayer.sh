#!/usr/bin/env bash
# replayer.sh — copy checkpoints from Adroit, run inference, open replay
# Run from the repo root: bash replayer.sh

set -e
cd "$(dirname "$0")"

ADROIT="rj0924@adroit.princeton.edu"
REMOTE="~/MAE77FP/battlecode25-scaffold/python/rl/checkpoints"
SCAFFOLD="battlecode25-scaffold/python"
LOCAL_CKPT="./rl/checkpoints"   # repo root — always user-owned, no Docker permission issues
DOCKER="docker.exe"              # use docker.exe so WSL bash can find Docker Desktop

# ── 1. Optionally sync from Adroit ───────────────────────────────────────────
echo ""
read -rp "Sync checkpoints from Adroit? (y/N): " do_sync
if [[ "$do_sync" =~ ^[Yy]$ ]]; then
    echo "[replayer] Syncing (one password prompt for all files)..."
    # Open a shared SSH connection so scp only asks for password once
    SSH_CTL="/tmp/adroit_ctl_$$"
    ssh -nNf -o ControlMaster=yes -o ControlPath="$SSH_CTL" -o ControlPersist=60 "$ADROIT"
    SCP_OPTS="-o ControlMaster=no -o ControlPath=$SSH_CTL"
    for run in sparse territory stigmergic_build combat combined; do
        mkdir -p "${LOCAL_CKPT}/${run}"
        for file in model_final.pt training_log.jsonl stdout.log; do
            scp $SCP_OPTS "${ADROIT}:${REMOTE}/${run}/${file}" \
                "${LOCAL_CKPT}/${run}/${file}" 2>/dev/null \
                && echo "  ✓ ${run}/${file}" \
                || echo "  - ${run}/${file} not found, skipping"
        done
    done
    ssh -O exit -o ControlPath="$SSH_CTL" "$ADROIT" 2>/dev/null || true
    echo "[replayer] Sync done."
else
    echo "[replayer] Using local checkpoints."
fi

# ── 2. Pick which run to watch ───────────────────────────────────────────────
RUNS=()
for d in "${LOCAL_CKPT}"/*/; do
    [[ -d "$d" ]] && RUNS+=("$(basename "$d")")
done

if [ ${#RUNS[@]} -eq 0 ]; then
    echo "[replayer] No checkpoint folders found — did the job finish?"
    exit 1
fi

echo ""
echo "Available runs:"
for i in "${!RUNS[@]}"; do
    echo "  $((i+1))) ${RUNS[$i]}"
done
echo ""
read -rp "Pick a run (1-${#RUNS[@]}): " choice
RUN_NAME="${RUNS[$((choice-1))]}"

# ── 3. Find best available weights ──────────────────────────────────────────
CKPT_DIR="${LOCAL_CKPT}/${RUN_NAME}"
if [ -f "${CKPT_DIR}/model_final.pt" ]; then
    CKPT_FILENAME="${RUN_NAME}/model_final.pt"
    echo "[replayer] Using model_final.pt"
else
    LATEST=$(ls "${CKPT_DIR}"/model_iter_*.pt 2>/dev/null | sort -V | tail -1)
    if [ -z "$LATEST" ]; then
        echo "[replayer] No weights found in ${CKPT_DIR} — is training still running?"
        exit 1
    fi
    CKPT_FILENAME="${RUN_NAME}/$(basename "$LATEST")"
    echo "[replayer] model_final.pt not ready — using $(basename "$LATEST")"
fi

# ── 4. Run inference game + generate diagnostic plots ────────────────────────
# Mounts:
#   /rl_ckpts  — repo-root rl/checkpoints/ (read-only, avoids Docker permission issues)
#   /repo_figures — repo-root figures/ (writable, so PNG lands on the host)
echo "[replayer] Running 1 game: ${RUN_NAME} vs justwokeup_port on DefaultSmall..."
echo "           (generates replay + per-round diagnostic figure)"
ABS_CKPT="$(wslpath -w "$(pwd)/rl/checkpoints" 2>/dev/null || cygpath -w "$(pwd)/rl/checkpoints" 2>/dev/null || echo "$(pwd)/rl/checkpoints")"
ABS_FIGS="$(wslpath -w "$(pwd)/figures" 2>/dev/null || cygpath -w "$(pwd)/figures" 2>/dev/null || echo "$(pwd)/figures")"
mkdir -p figures
"$DOCKER" compose run --rm \
    -v "${ABS_CKPT}:/rl_ckpts:ro" \
    -v "${ABS_FIGS}:/repo_figures" \
    train python -m rl.plot_game \
        --checkpoint "/rl_ckpts/${CKPT_FILENAME}" \
        --opponent justwokeup_port \
        --maps DefaultSmall
echo "[replayer] Diagnostic figure → figures/game_diagnostics_${RUN_NAME}.png"

# ── 5. Find the replay that was just written ─────────────────────────────────
# rl.plot_game / rl.evaluate write under matches/eval_kept/ (training uses top-level only).
REPLAY=$(ls -t "${SCAFFOLD}/matches/eval_kept/"*.bc25 2>/dev/null | head -1)
if [ -z "$REPLAY" ]; then
    REPLAY=$(ls -t "${SCAFFOLD}/matches/"*.bc25 2>/dev/null | head -1)
fi
if [ -z "$REPLAY" ]; then
    echo "[replayer] No replay file found in ${SCAFFOLD}/matches/eval_kept/ or matches/"
    exit 1
fi

echo ""
echo "[replayer] Replay: ${REPLAY}"

# ── 6. Open the viewer ───────────────────────────────────────────────────────
VIEWER="${SCAFFOLD}/client/Battlecode Client.exe"
if [ -f "$VIEWER" ]; then
    WIN_REPLAY=$(cygpath -w "$REPLAY" 2>/dev/null || echo "$REPLAY")
    echo "[replayer] Opening viewer..."
    cmd.exe /c start "" "$VIEWER" 2>/dev/null || true
    echo ""
    echo "Viewer opened — use File → Open and select:"
    echo "  ${WIN_REPLAY}"
else
    echo "[replayer] Viewer not found. Download it first:"
    echo "  docker compose run --rm client-download win"
    echo "Then open: ${VIEWER}"
    echo "File → Open: ${REPLAY}"
fi
