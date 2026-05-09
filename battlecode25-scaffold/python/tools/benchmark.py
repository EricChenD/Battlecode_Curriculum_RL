"""
benchmark.py — Run justwokeup_port vs examplefuncsplayer multiple times across
several maps. Captures per-round territory coverage for ONE detailed game per
map and overall win/loss counts (with team-swap to balance side bias).

Run from inside the Docker container:
    docker compose run --rm game python tools/benchmark.py

Outputs JSON to tools/benchmark_results.json.
"""
import argparse
import importlib.resources
import json
import random
import sys
import time
from pathlib import Path

from battlecode25.engine.container.code_container import CodeContainer
from battlecode25.engine.game.game import Game
from battlecode25.engine.game.game_fb import GameFB
from battlecode25.engine.game.team import Team
from battlecode25.engine.game.map_fb import load_map_raw
from battlecode25 import RunGameArgs


def load_initial_map(map_name, scaffold_map_dir):
    fname = f"{map_name}.map25"
    builtin = importlib.resources.files("battlecode25.maps")
    candidates = [
        Path(scaffold_map_dir) / fname,
        Path(str(builtin / fname)),
    ]
    for c in candidates:
        try:
            return load_map_raw(str(c))
        except Exception:
            continue
    raise FileNotFoundError(f"Could not load map {map_name}")


def play_one_game(p1_dir, p2_dir, map_name, p1_team, p2_team,
                  scaffold_map_dir, capture_per_round=False, seed=None):
    """Returns dict with winner_team_label, rounds, optional per-round paint%.

    Game.__init__ seeds Python's `random` to a fixed engine constant. After
    constructing the Game we override that seed so different runs produce
    different bot decisions and engine tiebreakers.
    """
    container_a = CodeContainer.from_directory(Path(p1_dir), instrument=True)
    container_b = CodeContainer.from_directory(Path(p2_dir), instrument=True)

    args = RunGameArgs(
        player1_dir=Path(p1_dir),
        player2_dir=Path(p2_dir),
        player1_name=p1_team,
        player2_name=p2_team,
        map_dir=scaffold_map_dir,
        map_names=map_name,
        out_dir="matches",
        out_name=None,
        show_indicators=False,
        debug=False,
        instrument=True,
    )
    initial_map = load_initial_map(map_name, scaffold_map_dir)
    game_fb = GameFB(args)
    game_fb.make_game_header()
    game_fb.make_match_header(initial_map)
    game = Game([container_a, container_b], initial_map, game_fb, args)

    # Override the engine's fixed seed so runs vary
    if seed is not None:
        random.seed(seed)

    area = game.area_without_walls
    rounds_log = []
    paint_a_pct = []
    paint_b_pct = []

    while game.running:
        game.run_round()
        if capture_per_round:
            ta = game.team_info.get_tiles_painted(Team.A)
            tb = game.team_info.get_tiles_painted(Team.B)
            rounds_log.append(game.round)
            paint_a_pct.append(100.0 * ta / area if area else 0.0)
            paint_b_pct.append(100.0 * tb / area if area else 0.0)

    winner_team_label = p1_team if game.winner == Team.A else p2_team
    return {
        "winner_team": winner_team_label,
        "rounds": game.round,
        "area": area,
        "rounds_log": rounds_log,
        "paint_a_pct": paint_a_pct,
        "paint_b_pct": paint_b_pct,
        "p1_team": p1_team,
        "p2_team": p2_team,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", default="DefaultSmall,DefaultMedium,DefaultLarge,Bunny,Castle")
    ap.add_argument("--runs-per-map", type=int, default=4,
                    help="Number of games per map (split evenly between sides)")
    ap.add_argument("--port", default="justwokeup_port",
                    help="The bot we are evaluating")
    ap.add_argument("--baseline", default="examplefuncsplayer",
                    help="Opponent")
    ap.add_argument("--src-dir", default="src")
    ap.add_argument("--map-dir", default="maps")
    ap.add_argument("--out", default="tools/benchmark_results.json")
    ap.add_argument("--detail-map", default=None,
                    help="Map to capture per-round territory for. Defaults to "
                         "the first map.")
    ap.add_argument("--base-seed", type=int, default=20260506,
                    help="Base RNG seed; per-run seed is base + run index "
                         "+ map hash so each game varies independently.")
    args = ap.parse_args()

    maps = [m.strip() for m in args.maps.split(",") if m.strip()]
    detail_map = args.detail_map or maps[0]

    port_dir = str(Path(args.src_dir) / args.port)
    base_dir = str(Path(args.src_dir) / args.baseline)

    results = {
        "port_name": args.port,
        "baseline_name": args.baseline,
        "maps": maps,
        "runs_per_map": args.runs_per_map,
        "per_map": {},          # map_name -> {wins_port, wins_base, games:[...]}
        "detail_map": detail_map,
        "detail_run": None,     # one game with rounds_log + paint%
    }

    for map_name in maps:
        print(f"\n=== {map_name} ===", flush=True)
        per_map = {"wins_port": 0, "wins_base": 0, "games": []}
        for run_idx in range(args.runs_per_map):
            # Alternate sides to balance first-mover advantage
            if run_idx % 2 == 0:
                p1, p2 = (port_dir, base_dir)
                p1_team, p2_team = (args.port, args.baseline)
            else:
                p1, p2 = (base_dir, port_dir)
                p1_team, p2_team = (args.baseline, args.port)

            capture = (map_name == detail_map and results["detail_run"] is None
                       and p1_team == args.port)

            seed = args.base_seed + run_idx * 1009 + (hash(map_name) & 0xFFFF)
            t0 = time.time()
            try:
                res = play_one_game(p1, p2, map_name, p1_team, p2_team,
                                    args.map_dir, capture_per_round=capture,
                                    seed=seed)
            except Exception as e:
                print(f"  run {run_idx}: ERROR {e}", flush=True)
                continue
            dt = time.time() - t0

            won_port = (res["winner_team"] == args.port)
            if won_port:
                per_map["wins_port"] += 1
            else:
                per_map["wins_base"] += 1
            per_map["games"].append({
                "run": run_idx,
                "p1_team": p1_team,
                "p2_team": p2_team,
                "winner_team": res["winner_team"],
                "rounds": res["rounds"],
                "duration_s": round(dt, 1),
            })
            print(f"  run {run_idx}: {p1_team} vs {p2_team} -> "
                  f"{res['winner_team']} in {res['rounds']}r ({dt:.1f}s)",
                  flush=True)

            if capture and res["rounds_log"]:
                results["detail_run"] = {
                    "map": map_name,
                    "p1_team": p1_team,
                    "p2_team": p2_team,
                    "winner_team": res["winner_team"],
                    "rounds": res["rounds"],
                    "rounds_log": res["rounds_log"],
                    "paint_a_pct": res["paint_a_pct"],
                    "paint_b_pct": res["paint_b_pct"],
                }

        results["per_map"][map_name] = per_map

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
