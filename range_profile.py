#!/usr/bin/env python3
"""Launch-condition profiles per missile: distribution (min / p5 / quartiles / median / p95 / max) of launch range,
shooter speed and target speed, plus the band with the highest raw hit rate.
Player vs player, team rosters as in compare_hits.py."""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

from compare_hits import load_all, MISSILES, COLORS

MIN_SHOTS = 8  # a band needs at least this many shots to count as "best"
BG, FG, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e5e4e0"
BEST = "#e9c46a"

SPECS = [
    dict(col="range_at_launch_nmi", bin=2.0, x_max=70.0, tick=5.0, xlabel="Launch range (nmi)",
         fmt=lambda v: f"{v:.1f}", band=lambda a, b: f"{a:g}–{b:g} nmi", maxfmt=lambda v: f"{v:.0f} nmi",
         title="Where each missile is fired from, and where it works best",
         what="Launch range", width="2 nmi", out="plots_compare/range_profile.png"),
    dict(col="launch_mach", bin=0.1, x_max=2.1, tick=0.1, xlabel="Shooter speed at launch (Mach)",
         fmt=lambda v: f"M{v:.2f}", band=lambda a, b: f"M{a:.1f}–{b:.1f}", maxfmt=lambda v: f"M{v:.2f}",
         title="How fast the shooter was going, and which launch speed works best",
         what="Shooter launch speed", width="Mach 0.1", out="plots_compare/shooter_speed_profile.png"),
    dict(col="target_speed_kt", bin=50.0, x_max=1200.0, tick=100.0, xlabel="Target speed at launch (kt)",
         fmt=lambda v: f"{v:.0f} kt", band=lambda a, b: f"{a:.0f}–{b:.0f} kt", maxfmt=lambda v: f"{v:.0f} kt",
         title="How fast the target was going, and which target speed is easiest",
         what="Target speed at launch", width="50 kt", out="plots_compare/target_speed_profile.png"),
]


def profile(d, col, width):
    v = d[col].dropna()
    q = v.quantile([0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0]).to_numpy()
    hit_med = d.loc[d["is_hit"], col].median()
    edges = np.round(np.arange(0, v.max() + width, width), 6)
    g = d.groupby(pd.cut(d[col], edges, right=False), observed=True)["is_hit"].agg(["size", "sum"])
    g = g[g["size"] >= MIN_SHOTS]
    g["pk"] = g["sum"] / g["size"]
    best = g["pk"].idxmax()
    return q, hit_med, (best.left, best.right, g.loc[best, "pk"], int(g.loc[best, "sum"]), int(g.loc[best, "size"])), len(v)


def chart(data, s):
    profs = {m: profile(data[m], s["col"], s["bin"]) for m in MISSILES}
    fmt, x_max = s["fmt"], s["x_max"]
    print(f"\n=== {s['what']} ===")
    print(f"{'':<15}{'n':>5}{'min':>9}{'p25':>9}{'median':>9}{'p75':>9}{'p95':>9}{'max':>9}{'hits med':>10}   best raw Pk (n>={MIN_SHOTS})")
    for m, (q, hm, b, n) in profs.items():
        print(f"{m:<15}{n:>5}" + "".join(f"{fmt(x):>9}" for x in (q[0], q[2], q[3], q[4], q[5], q[6])) +
              f"{fmt(hm):>10}   {b[2]*100:.0f}% at {s['band'](b[0], b[1])} ({b[3]}/{b[4]})")

    fig, ax = plt.subplots(figsize=(16, 8.5), facecolor=BG)
    ax.set_facecolor(BG)
    rows = list(reversed(MISSILES))
    for y, m in enumerate(rows):
        q, hm, (b0, b1, bpk, bh, bn), n = profs[m]
        c = COLORS[m]
        ax.add_patch(plt.Rectangle((b0, y - 0.36), b1 - b0, 0.72, color=BEST, alpha=0.55, zorder=1, linewidth=0))
        ax.plot([q[1], min(q[5], x_max)], [y, y], color=c, linewidth=2, zorder=2, solid_capstyle="round")
        ax.add_patch(plt.Rectangle((q[2], y - 0.2), q[4] - q[2], 0.4, facecolor=c, alpha=0.85, zorder=3,
                                   edgecolor=BG, linewidth=1.5))
        ax.plot([q[3], q[3]], [y - 0.2, y + 0.2], color=FG, linewidth=2.6, zorder=4)
        ax.scatter([hm], [y], marker="D", s=70, color=BG, edgecolor=FG, linewidth=1.4, zorder=5)
        ax.scatter([q[0]], [y], s=22, color=c, zorder=3)
        if q[6] <= x_max:
            ax.scatter([q[6]], [y], s=22, color=c, zorder=3)
        ax.annotate(f"median {fmt(q[3])}", xy=(q[3], y + 0.2), xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", color=FG, fontsize=9.5, fontweight="bold")
        ax.annotate(f"best {bpk*100:.0f}% at {s['band'](b0, b1)} ({bh}/{bn})", xy=(x_max, y), xytext=(10, 5),
                    textcoords="offset points", ha="left", va="bottom", color=FG, fontsize=10.5, fontweight="bold")
        ax.annotate(f"{n} shots  ·  max {s['maxfmt'](q[6])}" + (" (off chart)" if q[6] > x_max else ""),
                    xy=(x_max, y), xytext=(10, -3), textcoords="offset points",
                    ha="left", va="top", color=MUTED, fontsize=9.5)

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, color=FG, fontsize=12)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlim(0, x_max)
    ax.set_xticks(np.round(np.arange(0, x_max + 1e-9, s["tick"]), 6))
    ax.set_xlabel(s["xlabel"], color=FG, fontsize=11)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0, labelsize=10)
    ax.tick_params(axis="y", colors=FG)
    for sp in ax.spines.values():
        sp.set_visible(False)

    legend = [
        Patch(facecolor=MUTED, alpha=0.85, label="middle 50% of shots (p25–p75)"),
        Line2D([], [], color=MUTED, linewidth=2, label="p5–p95 (dots = min / max)"),
        Line2D([], [], color=FG, linewidth=2.6, label="median shot"),
        Line2D([], [], marker="D", linestyle="", markersize=8, markerfacecolor=BG, markeredgecolor=FG,
               label="median of hits"),
        Patch(facecolor=BEST, alpha=0.55, label=f"band with highest raw Pk (≥{MIN_SHOTS} shots)"),
    ]
    ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=5, frameon=False,
              fontsize=9.5, labelcolor=FG)

    fig.text(0.06, 0.94, s["title"], color=FG, fontsize=20, fontweight="bold")
    fig.text(0.06, 0.895, f"{s['what']} distribution per missile, player vs player on Blue Flag  ·  "
             f"yellow band = the {s['width']} band with the highest raw hit rate", color=MUTED, fontsize=11.5)
    fig.text(0.805, 0.86, "Highest raw Pk", color=MUTED, fontsize=10)
    fig.subplots_adjust(top=0.85, bottom=0.17, left=0.1, right=0.8)
    os.makedirs(os.path.dirname(s["out"]), exist_ok=True)
    fig.savefig(s["out"], facecolor=BG, dpi=150)
    plt.close(fig)
    print(f"wrote {s['out']}")


def main():
    data = load_all()
    for s in SPECS:
        chart(data, s)


if __name__ == "__main__":
    main()
