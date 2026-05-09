"""
plot_benchmark.py — Render the two figures from benchmark_results.json:

  1. figures/territory_vs_rounds.png  — % map painted per round (one detail game)
  2. figures/winrate_per_map.png      — winrate of justwokeup_port across maps

Run on the host (matplotlib only):
    python tools/plot_benchmark.py
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_territory(detail, port_name, baseline_name, out_path):
    rounds = np.asarray(detail["rounds_log"], dtype=float)
    a_pct = np.asarray(detail["paint_a_pct"], dtype=float)
    b_pct = np.asarray(detail["paint_b_pct"], dtype=float)

    if detail["p1_team"] == port_name:
        port_pct, base_pct = a_pct, b_pct
    else:
        port_pct, base_pct = b_pct, a_pct

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(rounds, port_pct, color="#1f77b4", lw=2.2,
            label=f"{port_name} (port)")
    ax.plot(rounds, base_pct, color="#d62728", lw=2.2,
            label=baseline_name)
    ax.fill_between(rounds, port_pct, alpha=0.12, color="#1f77b4")
    ax.fill_between(rounds, base_pct, alpha=0.12, color="#d62728")

    ax.axhline(70, ls="--", color="gray", lw=1, alpha=0.6)
    ax.text(rounds[-1], 70, " 70% win threshold", fontsize=8,
            color="gray", va="center")

    ax.set_title(
        f"Territory Coverage per Round  —  {detail['map']}  "
        f"(winner: {detail['winner_team']}, {detail['rounds']} rounds)",
        fontsize=12, fontweight="bold",
    )
    ax.set_xlabel("Round")
    ax.set_ylabel("Map painted (% of paintable tiles)")
    ax.set_xlim(left=0)
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"  wrote {out_path}")


def plot_winrate(per_map, port_name, baseline_name, runs_per_map, out_path):
    maps = list(per_map.keys())
    winrates = []
    for m in maps:
        rec = per_map[m]
        n = rec["wins_port"] + rec["wins_base"]
        winrates.append(100.0 * rec["wins_port"] / n if n else 0.0)

    x = np.arange(len(maps))
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(x, winrates, color="#1f77b4", edgecolor="black", lw=0.5)

    for i, m in enumerate(maps):
        rec = per_map[m]
        n = rec["wins_port"] + rec["wins_base"]
        ax.text(
            i, winrates[i] + 1.5,
            f"{rec['wins_port']}/{n}",
            ha="center", va="bottom", fontsize=10, fontweight="bold",
        )

    ax.set_title(
        f"Winrate: {port_name}  vs  {baseline_name}  "
        f"({runs_per_map} runs per map, sides alternated)",
        fontsize=12, fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(maps, rotation=15)
    ax.set_ylabel(f"{port_name} winrate (%)")
    ax.set_ylim(0, 110)
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"  wrote {out_path}")


def plot_mean_territory(runs, port_name, baseline_name, out_path, n_bins=100):
    """Average per-round territory across all maps by normalizing each
    game's round axis to a 0-1 fraction (games have very different lengths).
    """
    port_grids = []
    base_grids = []
    map_names = []
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    for r in runs:
        rl = np.asarray(r["rounds_log"], dtype=float)
        if len(rl) < 2:
            continue
        frac = (rl - rl[0]) / (rl[-1] - rl[0])

        if r["p1_team"] == port_name:
            p_pct = np.asarray(r["paint_a_pct"], dtype=float)
            b_pct = np.asarray(r["paint_b_pct"], dtype=float)
        else:
            p_pct = np.asarray(r["paint_b_pct"], dtype=float)
            b_pct = np.asarray(r["paint_a_pct"], dtype=float)

        p_binned = np.interp(bin_centers, frac, p_pct)
        b_binned = np.interp(bin_centers, frac, b_pct)
        port_grids.append(p_binned)
        base_grids.append(b_binned)
        map_names.append(r["map"])

    if not port_grids:
        print("WARNING: no runs to average")
        return

    port_arr = np.vstack(port_grids)
    base_arr = np.vstack(base_grids)
    port_mean = port_arr.mean(axis=0)
    base_mean = base_arr.mean(axis=0)
    port_std = port_arr.std(axis=0)
    base_std = base_arr.std(axis=0)

    fig, ax = plt.subplots(figsize=(10, 6))

    for i, name in enumerate(map_names):
        ax.plot(bin_centers, port_arr[i], color="#1f77b4", lw=0.8, alpha=0.25)
        ax.plot(bin_centers, base_arr[i], color="#d62728", lw=0.8, alpha=0.25)

    ax.plot(bin_centers, port_mean, color="#1f77b4", lw=2.6,
            label=f"{port_name} mean")
    ax.fill_between(bin_centers, port_mean - port_std, port_mean + port_std,
                    color="#1f77b4", alpha=0.15)

    ax.plot(bin_centers, base_mean, color="#d62728", lw=2.6,
            label=baseline_name + " mean")
    ax.fill_between(bin_centers, base_mean - base_std, base_mean + base_std,
                    color="#d62728", alpha=0.15)

    ax.axhline(70, ls="--", color="gray", lw=1, alpha=0.6)
    ax.text(1.0, 70, " 70% win threshold", fontsize=8,
            color="gray", va="center")

    ax.set_title(
        f"Mean Territory Coverage Across {len(map_names)} Maps  "
        f"({port_name} vs {baseline_name})",
        fontsize=12, fontweight="bold",
    )
    ax.set_xlabel("Game progress (fraction of total rounds)")
    ax.set_ylabel("Map painted (% of paintable tiles)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"  wrote {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="tools/benchmark_results.json")
    ap.add_argument("--territory-input", default="tools/territory_per_map.json",
                    help="Optional: per-map detail runs for the mean curve")
    ap.add_argument("--out-dir", default="figures")
    args = ap.parse_args()

    data = json.loads(Path(args.input).read_text())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    port = data["port_name"]
    base = data["baseline_name"]

    if data.get("detail_run"):
        plot_territory(data["detail_run"], port, base,
                       out_dir / "territory_vs_rounds.png")
    else:
        print("WARNING: no detail_run in results; skipping territory plot")

    plot_winrate(data["per_map"], port, base, data["runs_per_map"],
                 out_dir / "winrate_per_map.png")

    terr_path = Path(args.territory_input)
    if terr_path.exists():
        terr = json.loads(terr_path.read_text())
        plot_mean_territory(terr["runs"], terr["port_name"], terr["baseline_name"],
                            out_dir / "territory_mean_across_maps.png")
    else:
        print(f"  (no {terr_path}, skipping mean-territory plot)")


if __name__ == "__main__":
    main()
