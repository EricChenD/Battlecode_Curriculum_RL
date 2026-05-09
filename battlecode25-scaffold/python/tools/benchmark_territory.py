"""
benchmark_territory.py — Play one port-side game per map and capture per-round
territory coverage. Produces tools/territory_per_map.json for plotting a
mean-across-maps territory curve.

    docker compose run --rm game python tools/benchmark_territory.py
"""
import argparse
import json
import time
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent))
from benchmark import play_one_game


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps",
                    default="DefaultSmall,DefaultMedium,DefaultLarge,Bunny,Castle")
    ap.add_argument("--port", default="justwokeup_port")
    ap.add_argument("--baseline", default="examplefuncsplayer")
    ap.add_argument("--src-dir", default="src")
    ap.add_argument("--map-dir", default="maps")
    ap.add_argument("--out", default="tools/territory_per_map.json")
    ap.add_argument("--seed", type=int, default=20260506)
    args = ap.parse_args()

    maps = [m.strip() for m in args.maps.split(",") if m.strip()]
    port_dir = str(Path(args.src_dir) / args.port)
    base_dir = str(Path(args.src_dir) / args.baseline)

    runs = []
    for m in maps:
        print(f"\n=== {m} ===", flush=True)
        t0 = time.time()
        res = play_one_game(
            port_dir, base_dir, m,
            args.port, args.baseline,
            args.map_dir,
            capture_per_round=True,
            seed=args.seed,
        )
        dt = time.time() - t0
        print(f"  {args.port} vs {args.baseline} -> {res['winner_team']} "
              f"in {res['rounds']}r ({dt:.1f}s)", flush=True)
        runs.append({
            "map": m,
            "p1_team": res["p1_team"],
            "p2_team": res["p2_team"],
            "winner_team": res["winner_team"],
            "rounds": res["rounds"],
            "rounds_log": res["rounds_log"],
            "paint_a_pct": res["paint_a_pct"],   # port (p1)
            "paint_b_pct": res["paint_b_pct"],   # baseline (p2)
        })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "port_name": args.port,
        "baseline_name": args.baseline,
        "runs": runs,
    }, indent=2))
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
