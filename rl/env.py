"""
BattlecodeEnv — runs games via the battlecode25 engine and collects rollouts.

Each call to run_episode():
  1. Resets the bridge (clears hidden states, marks game start)
  2. Calls run_game() with rl_bot vs opponent
  3. Determines who won by parsing stdout
  4. Finalizes the rollout buffer with +1/-1 reward
"""
import io
import os
import re
import sys
import uuid
import random
import contextlib
from pathlib import Path

from rl.config import Config
import rl.bridge as bridge


def _patch_engine_import():
    """Monkey-patch RobotRunner.import_call to allow `import rl_bridge` in bot code.

    The engine's restricted __import__ only allows modules in the bot's own code dict
    plus the hardcoded whitelist: random, math, enum.  Everything else raises ImportError.
    We intercept 'rl_bridge' and return the live bridge module so that bot.py can reach
    bridge.get_action() with the model and buffer already set by train.py.
    """
    try:
        from battlecode25.engine.container.runner import RobotRunner
    except ImportError:
        return

    if getattr(RobotRunner, '_rl_bridge_patched', False):
        return  # idempotent

    _original_import = RobotRunner.import_call

    def _patched_import(self, name, globals=None, locals=None,
                        fromlist=(), level=0, caller='robot'):
        if name == 'rl_bridge':
            return bridge   # return the live bridge module (model already set)
        return _original_import(self, name, globals, locals, fromlist, level, caller)

    RobotRunner.import_call = _patched_import
    RobotRunner._rl_bridge_patched = True


# Patch the engine import system on module load (before any game is run)
_patch_engine_import()


class BattlecodeEnv:
    def __init__(self, config: Config):
        self.config = config
        self.scaffold_dir = Path(config.scaffold_dir)
        self.src_dir = self.scaffold_dir / "src"
        self.match_dir = self.scaffold_dir / "matches"

        # Add scaffold src to path so the engine can find bot packages
        src_path = str(self.src_dir)
        if src_path not in sys.path:
            sys.path.insert(0, src_path)

    def run_episode(self, map_name: str = None, save_replay: bool = False,
                    opponent_name: str = None,
                    replay_subdir: str | None = None) -> dict:
        """Run one full game. Returns dict with win, reward, n_transitions, map.

        opponent_name: if set, use as player 2 package instead of config.opponent_name.

        replay_subdir: if set (e.g. \"eval_kept\"), replays go under matches/<subdir>/.
        Training uses the default (top-level matches/ only). Top-level *.bc25 files from
        training are deleted when save_replay=False; subdirs are never scanned by that
        cleanup, so eval/plot can keep files even while rl.train is running.

        save_replay=False (default): any new .bc25 written this episode is deleted
        afterward (training would otherwise fill disk). Pass save_replay=True to
        keep them; returned dict includes replay_paths (absolute paths, possibly empty).
        """
        cfg = self.config

        if map_name is None:
            map_name = random.choice(cfg.map_names)

        opp = opponent_name if opponent_name is not None else cfg.opponent_name

        # Reset per-game state
        bridge.reset()
        bridge.single_soldier_mode = getattr(cfg, "single_soldier_mode", False)
        bridge.single_splasher_mode = getattr(cfg, "single_splasher_mode", False)
        bridge.single_mopper_mode = getattr(cfg, "single_mopper_mode", False)
        bridge.buffer.mark_game_start()

        replay_root = (
            self.match_dir / replay_subdir if replay_subdir else self.match_dir
        )
        self.match_dir.mkdir(parents=True, exist_ok=True)
        replay_root.mkdir(parents=True, exist_ok=True)

        # Snapshot existing replays so we can delete only files touched this episode,
        # or report paths when save_replay=True.  Same-path overwrites must be detected
        # by mtime/size — otherwise after - before is empty and no .bc25 is "kept".
        replays_before_snap = self._replay_file_snapshots(replay_root)

        # Fixed replay basename per episode — matches engine behavior when out_name is set,
        # avoids "did anything save?" confusion vs timestamp-default names on rapid reruns.
        replay_fname = f"eval_{uuid.uuid4().hex}.bc25"

        # Build game args
        from battlecode25 import run_game, RunGameArgs
        game_args = RunGameArgs(
            player1_dir=str(self.src_dir / cfg.rl_bot_name),
            player2_dir=str(self.src_dir / opp),
            player1_name="rl_agent",
            player2_name=opp,
            map_dir=str(self.scaffold_dir / "maps"),
            map_names=map_name,
            out_dir=str(replay_root),
            out_name=replay_fname,
            show_indicators=False,
            debug=False,
            instrument=True,   # keep RestrictedPython on (stubs need this)
        )

        # Run game, capturing stdout to detect winner
        stdout_capture = io.StringIO()
        try:
            with contextlib.redirect_stdout(stdout_capture):
                run_game(game_args)
        except Exception as e:
            print(f"[env] Game crashed: {e}", file=sys.stderr)
            partial = stdout_capture.getvalue()
            if partial.strip():
                tail = partial[-12000:] if len(partial) > 12000 else partial
                print(f"[env] Engine stdout (tail) before exception:\n{tail}",
                      file=sys.stderr, flush=True)
            bridge.buffer.finalize_game(-1.0)
            self._finalize_replays(
                replays_before_snap,
                save_replay=False,
                expected_path=replay_root / replay_fname,
                replay_root=replay_root,
            )
            return {"win": False, "reward": -1.0,
                    "n_transitions": len(bridge.buffer), "map": map_name,
                    "opponent": opp,
                    "replay_paths": [],
                    "error": str(e)}

        output = stdout_capture.getvalue()
        # Surface robot/engine failures printed into captured stdout (runner logs tracebacks).
        _alarm = (
            "traceback", "exception", "error", "typeerror", "nonetype",
            "roboterror", "attributeerror", "valueerror", "indentationerror",
            "syntaxerror", "import error",
        )
        for line in output.splitlines():
            low = line.lower()
            if any(k in low for k in _alarm):
                print(f"[engine] {line}", file=sys.stderr, flush=True)
        win = self._parse_winner(output)
        reward = 1.0 if win else -1.0

        bridge.buffer.finalize_game(reward)
        replay_paths = self._finalize_replays(
            replays_before_snap,
            save_replay=save_replay,
            expected_path=replay_root / replay_fname,
            replay_root=replay_root,
        )

        return {"win": win, "reward": reward,
                "n_transitions": len(bridge.buffer), "map": map_name,
                "opponent": opp,
                "replay_paths": replay_paths}

    def _replay_file_snapshots(self, replay_root: Path) -> dict:
        """resolved_path -> (mtime_ns, size) for each *.bc25 under replay_root."""
        snap = {}
        for p in replay_root.glob("*.bc25"):
            try:
                st = p.stat()
                snap[p.resolve()] = (st.st_mtime_ns, st.st_size)
            except OSError:
                pass
        return snap

    def _replay_paths_touched_this_episode(self, before_snap: dict, replay_root: Path):
        """Paths that are new or changed since before_snap (handles overwrite)."""
        touched = []
        for p in replay_root.glob("*.bc25"):
            try:
                st = p.stat()
                key = p.resolve()
                sig = (st.st_mtime_ns, st.st_size)
            except OSError:
                continue
            if key not in before_snap or before_snap[key] != sig:
                touched.append(p)
        touched.sort(key=lambda x: x.name)
        return touched

    def _finalize_replays(self, replays_before_snap: dict, save_replay: bool,
                          expected_path: Path | None = None,
                          replay_root: Path | None = None):
        """Remove episode .bc25 files unless save_replay; return kept paths (absolute str).

        expected_path: when set, used as the canonical saved file for this episode
        (robust if mtime/signature diff detection misses the write).

        replay_root: directory that was snapshotted for this episode (default match_dir).
        """
        root = replay_root if replay_root is not None else self.match_dir
        episode_files = self._replay_paths_touched_this_episode(replays_before_snap,
                                                                  root)
        if save_replay:
            if expected_path is not None and expected_path.is_file():
                return [str(expected_path.resolve())]
            if episode_files:
                return [str(p.resolve()) for p in episode_files]
            print(
                f"[env] WARNING: save_replay=True but no .bc25 at {expected_path}",
                file=sys.stderr,
                flush=True,
            )
            return []
        for f in episode_files:
            try:
                f.unlink()
            except OSError:
                pass
        return []

    def _parse_winner(self, output: str) -> bool:
        """Determine if player 1 (rl_agent) won from engine output.

        The Python engine typically prints lines like:
          [server] rl_agent (A) wins!
          [server] rl_agent (A) wins by tiebreaker!
          [server] justwokeup_full (B) wins!

        Returns True if rl_agent / player 1 / Team A won.
        """
        # Try multiple patterns
        lines = output.lower()

        # Pattern: "rl_agent" or "(a) wins"
        if "rl_agent" in lines and "wins" in lines:
            # Check that rl_agent is the one winning, not losing
            for line in output.split("\n"):
                ll = line.lower()
                if "wins" in ll and "rl_agent" in ll:
                    return True
                if "wins" in ll and "rl_agent" not in ll:
                    return False

        # Pattern: "(a) wins" (player 1 is always team A)
        if "(a) wins" in lines:
            return True
        if "(b) wins" in lines:
            return False

        # Pattern: team a / team b
        if "team a wins" in lines or "team_a wins" in lines:
            return True
        if "team b wins" in lines or "team_b wins" in lines:
            return False

        # Fallback: look for winner = 1 (team A) in any format
        m = re.search(r"winner[:\s=]+(\d+)", lines)
        if m:
            return m.group(1) == "1"

        # If we can't determine winner, assume loss (conservative)
        print("[env] WARNING: could not determine winner from output. "
              "Assuming loss.", file=sys.stderr)
        return False
