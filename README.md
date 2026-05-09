# Battlecode 2025 RL Infrastructure

Final project for MAE577 and COS435.
---

## Quick start — watch a game

Requirements: Docker (Desktop on Windows/macOS, native `docker` + `docker compose` on Linux).

### 1. Build the image 

```bash
git clone <this-repo>
cd FP
docker compose build
```

Installs Python 3.12 + the Battlecode engine inside the container. 

### 2. Download the replay viewer 
```bash
docker compose run --rm client-download linux     # or: win, mac
```

Pass your host OS - The viewr lands in `battlecode25-scaffold/python/client/`.

### 3. Play a game

```bash
# Stronger port vs. the starter bot
docker compose run --rm game python run.py run --p1 justwokeup_full --p2 examplefuncsplayer

# MVP baseline port vs. starter
docker compose run --rm game python run.py run --p1 justwokeup_port --p2 examplefuncsplayer

# Head-to-head
docker compose run --rm game python run.py run --p1 justwokeup_full --p2 justwokeup_port
```

Can take up to a few min and writes a `.bc25` replay file to `battlecode25-scaffold/python/matches/`.

### 4. Open the replay in the viewer

- **Linux** — opens the most recent replay automatically:
  ```bash
  ./battlecode25-scaffold/python/client/battlecode-client_*.AppImage \
      "$(ls -t battlecode25-scaffold/python/matches/*.bc25 | head -1)" &
  ```
  The `&` backgrounds the GUI so your terminal stays usable. To pick a specific replay instead, `ls battlecode25-scaffold/python/matches/` to find its name, then pass that path in place of the `ls -t ... | head -1` expression.
- **Windows**: double-click the `battlecode-client.exe` in the `client/` folder, then **File → Open** the `.bc25`.
- **macOS**: open the `.app` bundle in the `client/` folder, then **File → Open** the `.bc25`.

If the Linux AppImage refuses a file argument, just run it with no argument and use **File → Open** inside the GUI.

## Running a different matchup

```bash
docker compose run --rm game python run.py run \
    --p1 mybot --p2 examplefuncsplayer \
    --maps DefaultSmall
```

`--p1` and `--p2` are directory names under `battlecode25-scaffold/python/src/`. Each bot is a foler with a `bot.py` defining `def turn():`. To see all runnr options: `docker compose run --rm game python run.py tasks`.


## Running RL training locally (Docker)

Build the training image once, or after Dockerfile changes:
```bash
docker compose build train
```

Open a shell (do this every session):
```bash
docker compose run --rm train bash
```

Inside the shell, use tmux so training survives if your terminal closes:
```bash
tmux new -s training
python -m rl.run_experiments \
    --rewards sparse,territory,stigmergic_build,combat,combined \
    --iterations 200 --games-per-batch 4 --workers 4
```

Detach: `Ctrl+B` then `D`. Reattach later: `tmux attach -t training`.

Evaluate a checkpoint:
```bash
python -m rl.evaluate --checkpoint rl/checkpoints/combined/model_final.pt --games 50
```

Plot training curves (PNGs saved to `figures/` in the repo root, visible on your host via the bind mount):
```bash
python -m rl.plot_training \
    --runs sparse,territory,stigmergic_build,combat,combined \
    --window 15
```

## Running RL training on Princeton Adroit (HPC)

Adroit gives you 72-hour jobs on real CPU cores. Jobs survive SSH disconnects — once submitted, they run on compute nodes completely independently of your terminal.

### 1. SSH in

```bash
ssh <netid>@adroit.princeton.edu
```

Use your Princeton netid and password (or set up SSH keys: `ssh-keygen` locally, then `ssh-copy-id <netid>@adroit.princeton.edu`).

### 2. Clone the repo

Generate Personal access tokne (PAT):

Settings → Developer settings → Personal access tokens → Tokens (classic) → Generate new token, check
  repo, copy the token.  

  replace <TOKEN> and also <GITHUB-USERNAME> below

```bash
cd ~
git clone https://<GITHUB-USERNMAE>:<TOKEN>@github.com/<REPO HERE>.git 
cd MAE77FP
```

### 3. Set up the Python environment (one-time)

Load Anaconda and create a conda environment:

```bash
module load anaconda3/2023.9
conda create -n bc25 python=3.12 -y
conda activate bc25
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install matplotlib
# Install the battlecode engine
cd battlecode25-scaffold/python
python run.py  # this auto-downloads and pip-installs the battlecode25 package (NOT NECESSARY?)
cd ~/MAE77FP
```

### 4. Back up old checkpoints before a new run

```bash
cd ~/MAE77FP/battlecode25-scaffold/python

# Rename old runs so the new ones don't overwrit them
mv rl/checkpoints/hybrid    rl/checkpoints/hybrid_500iter_bak    2>/dev/null || true
mv rl/checkpoints/stigmergic rl/checkpoints/stigmergic_500iter_bak 2>/dev/null || true
```

To copy the final weights to your local machine for offline inference:

```bash
# Run locally — pulls just the final model weights (~few MB each)
mkdir -p rl/checkpoints/hybrid_500iter_bak rl/checkpoints/stigmergic_500iter_bak
scp rj0924@adroit.princeton.edu:~/MAE77FP/battlecode25-scaffold/python/rl/checkpoints/hybrid_500iter_bak/model_final.pt \
    rl/checkpoints/hybrid_500iter_bak/model_final.pt
scp rj0924@adroit.princeton.edu:~/MAE77FP/battlecode25-scaffold/python/rl/checkpoints/stigmergic_500iter_bak/model_final.pt \
    rl/checkpoints/stigmergic_500iter_bak/model_final.pt
```

To run inference from a saved checkpoint (on Adroit or locally inside Docker):

```bash
# On Adroit
cd ~/MAE77FP/battlecode25-scaffold/python
export PYTHONPATH=~/MAE77FP
/home/rj0924/.conda/envs/bc25/bin/python -m rl.evaluate \
    --checkpoint rl/checkpoints/hybrid_500iter_bak/model_final.pt \
    --opponent justwokeup_port --maps DefaultSmall --games 5

# Locally (inside Docker container)
docker compose run --rm train bash -c "
  cd /scaffold && python -m rl.evaluate \
    --checkpoint rl/checkpoints/hybrid_500iter_bak/model_final.pt \
    --opponent justwokeup_port --maps DefaultSmall --games 5"
```

### 5. Create the SLURM job script

```bash
cat > ~/MAE77FP/train.sh << 'EOF'
#!/bin/bash
#SBATCH --job-name=bc_rl
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=32:00:00
#SBATCH --output=%x-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=rj0924@princeton.edu

# Copy src/ and maps/ to /tmp (local disk, not NFS) to avoid Stale file handle errors.
# The engine reads bot source files for every game — NFS reads with parallel workers
# cause [Errno 116] Stale file handle crashes. /tmp is node-local and reliable.
TMPDIR=/tmp/bc25_$$
mkdir -p $TMPDIR/matches
cp -r ~/MAE77FP/battlecode25-scaffold/python/src $TMPDIR/src
cp -r ~/MAE77FP/battlecode25/engine/src/main/battlecode/world/resources $TMPDIR/maps

# rl/ imports and checkpoints stay on home (read/written rarely vs per-game src reads)
export PYTHONPATH=~/MAE77FP
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

PYTHON=/home/rj0924/.conda/envs/bc25/bin/python
cd $TMPDIR  # scaffold_dir="." in Config — engine finds src/ and maps/ here

# Run both reward experiments in parallel (16 workers each, 64 games/batch).
for REWARD in territory combined; do
    $PYTHON -m rl.train \
        --reward $REWARD \
        --run-name $REWARD \
        --total-iterations 200 \
        --games-per-batch 64 \
        --workers 16 \
        --maps DefaultSmall &
done
wait   # block until both experiments finish

# Copy checkpoints to scratch (home quota is only 20 GB; scratch has 100 GB)
SCRATCH=/scratch/network/rj0924/MAE77FP/rl/checkpoints
mkdir -p $SCRATCH
cp -r $TMPDIR/rl/checkpoints/territory $SCRATCH/
cp -r $TMPDIR/rl/checkpoints/combined  $SCRATCH/

$PYTHON -m rl.plot_training \
    --runs territory,combined \
    --window 15 \
    --figures-dir $TMPDIR/figures

# Copy training curve figures to scratch so replayer.sh can pull them
mkdir -p /scratch/network/rj0924/MAE77FP/figures
cp -r $TMPDIR/figures/* /scratch/network/rj0924/MAE77FP/figures/ 2>/dev/null || true
EOF
sbatch train.sh
```

Replace `<your@princeton.edu>` with your actual email. SLURM will email you when the job starts, ends, or fails.

### 6. Submit the jobs

**Parallel ablation** (`train.sh`) — territory vs combined reward, same opponent:
```bash
cd ~/MAE77FP
sbatch train.sh
```

**Curriculum run** (`curriculum.sh`) — easy→hard opponent progression on a second node:
```bash
cat > ~/MAE77FP/curriculum.sh << 'EOF'
#!/bin/bash
#SBATCH --job-name=bc_curriculum
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=72:00:00
#SBATCH --output=%x-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=rj0924@princeton.edu

TMPDIR=/tmp/bc25_curriculum_$$
mkdir -p $TMPDIR/matches
cp -r ~/MAE77FP/battlecode25-scaffold/python/src $TMPDIR/src
cp -r ~/MAE77FP/battlecode25/engine/src/main/battlecode/world/resources $TMPDIR/maps

export PYTHONPATH=~/MAE77FP
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

PYTHON=/home/rj0924/.conda/envs/bc25/bin/python
cd $TMPDIR

# 2-stage curriculum: S1 vs examplefuncsplayer, S2 vs justwokeup_port (resume S1).
# games-per-batch=32 > workers=16 keeps stragglers from leaving cores idle.
$PYTHON -m rl.curriculum \
    --s1-iters 18 \
    --s2-iters 42 \
    --games-per-batch 32 \
    --workers 16 \
    --maps DefaultSmall

# Copy both stage checkpoints to scratch (home quota is only 20 GB)
SCRATCH=/scratch/network/rj0924/MAE77FP/rl/checkpoints
mkdir -p $SCRATCH
cp -r $TMPDIR/rl/checkpoints/curriculum_s1 $SCRATCH/
cp -r $TMPDIR/rl/checkpoints/curriculum_s2 $SCRATCH/

$PYTHON -m rl.plot_training \
    --runs curriculum_s1,curriculum_s2 \
    --window 15 \
    --figures-dir $TMPDIR/figures

# Copy training curve figures to scratch so replayer.sh can pull them
mkdir -p /scratch/network/rj0924/MAE77FP/figures
cp -r $TMPDIR/figures/* /scratch/network/rj0924/MAE77FP/figures/ 2>/dev/null || true
EOF
sbatch curriculum.sh
```

Both jobs run on separate nodes — no CPU contention. `train.sh` (~2 hr) finishes first and shows whether the new exploration bonuses help. `curriculum.sh` (~14 hr at ~50s/iter × 1000 iters) runs the full easy→hard progression and should produce the first policy that actually explores toward the enemy.

You'll see: `Submitted batch job 1234567`. That number is your job ID.

### 7. Monitor it

```bash
# See if it's queued/running
squeue --me

# or squeue -u <NETID>

# PD is pending
# R is running

# how to see other jobs in queue...
sinfo

# Watch live output (replace with your actual job ID)
tail -f bc_rl-1234567.out

# watch live training output (all experiments stream here)
cat ~/MAE77FP/bc_rl-$(squeue --me -h -o "%i").out

# Cancel if needed
scancel 1234567
```

Output file is named `bc_rl-<jobid>.out` in the directory where you ran `sbatch` (the `--output=%x-%j.out` line controls this, where `%x`=job name, `%j`=job ID).

### 8. Get results back

Run these on your **local machine** (not on Adroit).

```bash
# Copy training logs (lightweight — just the JSONL files, no model weights)
# Run each line separately (PowerShell-compatible)
scp rj0924@adroit.princeton.edu:~/MAE77FP/battlecode25-scaffold/python/rl/checkpoints/sparse/training_log.jsonl rl/checkpoints/sparse/training_log.jsonl
scp rj0924@adroit.princeton.edu:~/MAE77FP/battlecode25-scaffold/python/rl/checkpoints/territory/training_log.jsonl rl/checkpoints/territory/training_log.jsonl
scp rj0924@adroit.princeton.edu:~/MAE77FP/battlecode25-scaffold/python/rl/checkpoints/stigmergic_build/training_log.jsonl rl/checkpoints/stigmergic_build/training_log.jsonl
scp rj0924@adroit.princeton.edu:~/MAE77FP/battlecode25-scaffold/python/rl/checkpoints/combat/training_log.jsonl rl/checkpoints/combat/training_log.jsonl
scp rj0924@adroit.princeton.edu:~/MAE77FP/battlecode25-scaffold/python/rl/checkpoints/combined/training_log.jsonl rl/checkpoints/combined/training_log.jsonl

# Copy all checkpoints and plots (heavier)
scp -r rj0924@adroit.princeton.edu:~/MAE77FP/battlecode25-scaffold/python/rl/checkpoints ./rl/
scp -r rj0924@adroit.princeton.edu:~/MAE77FP/battlecode25-scaffold/python/figures ./

# Or use rsync for incremental syncs while the job is still running
rsync -avz rj0924@adroit.princeton.edu:~/MAE77FP/battlecode25-scaffold/python/rl/checkpoints/ ./rl/checkpoints/
```

Once logs are local, generate all plots:
```bash
python -m rl.plot_training \
    --runs sparse,territory,stigmergic_build,combat,combined \
    --window 15
```

This produces three figures in `figures/`:
- `training_curves.png` — smoothed win rate over iterations
- `final_winrates.png` — bar chart of final win rate per reward function
- `training_2x2.png` — entropy / v_loss / transitions / mean reward per game

### 9. Watch a trained model play (replay)

**Step 1 — on Adroit**, run one evaluation game to produce a replay file:

```bash
ssh rj0924@adroit.princeton.edu
cd ~/MAE77FP/battlecode25-scaffold/python
export PYTHONPATH=~/MAE77FP

# Run 1 game with the stigmergic final checkpoint, saves replay to matches/
/home/rj0924/.conda/envs/bc25/bin/python -m rl.evaluate \
    --checkpoint rl/checkpoints/hybrid/model_final.pt \
    --opponent justwokeup_port \
    --maps DefaultSmall \
    --games 1

# Find the replay file that was just created
ls -t matches/*.bc25 | head -1
```

**Step 2 — copy the replay to your local machine** (run on your local machine):

```bash
# Copy the most recent replay (replace <filename> with the name from the ls above)
scp rj0924@adroit.princeton.edu:~/MAE77FP/battlecode25-scaffold/python/matches/<filename>.bc25 ./battlecode25-scaffold/python/matches/
```

Or copy all replays at once:
```bash
scp -r rj0924@adroit.princeton.edu:~/MAE77FP/battlecode25-scaffold/python/matches/ ./battlecode25-scaffold/python/matches/
```

**Step 3 — open in the viewer:**
- **Windows**: double-click `battlecode-client.exe` in `battlecode25-scaffold/python/client/`, then **File → Open** the `.bc25` file
- **Mac**: open the `.app` bundle, then **File → Open**
