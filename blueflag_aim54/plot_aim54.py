"""Plot AIM-54 lethality (Pk) vs. launch parameters, from analyze_aim54.py's launches.csv.

Scoped to player-vs-player shots across teams, both directions (rosters below).
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

MISSILE_LABEL = "AIM-54"
ACCENT = "#1f9e6d"          # AIM-54 green, distinct from Super 530D orange / AIM-7 blue
ACCENT_DARK = "#115c3f"
BG = "#fcfcfb"
FG = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e5e4e0"
SURFACE = "#f3f1ec"

SEQ_CMAP = LinearSegmentedColormap.from_list("accent_seq", ["#e7f7ef", ACCENT, ACCENT_DARK])

RED = {"F-16C_50", "Su-27", "Su-33", "JF-17", "Mirage-F1EE", "M-2000C", "F-14A-135-GR", "F-14BU", "MiG-29A", "MiG-29 Fulcrum"}
BLUE = {"FA-18C_hornet", "F-15ESE", "F-15C", "F-14B"}


def load(csv_path="output/launches.csv"):
    df = pd.read_csv(csv_path)
    df = df[((df["shooter_name"].isin(BLUE) & df["target_name"].isin(RED))
             | (df["shooter_name"].isin(RED) & df["target_name"].isin(BLUE)))
            & (df["shooter_is_player"] == True) & (df["target_is_player"] == True)]
    df = df.reset_index(drop=True)
    df["is_hit"] = df["outcome"].str.startswith("HIT")
    return df


def _style_axes(ax):
    ax.set_facecolor(BG)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(colors=FG, length=0, labelsize=10)


def _title(fig, title, subtitle):
    fig.text(0.06, 0.93, title, color=FG, fontsize=20, fontweight="bold")
    fig.text(0.06, 0.875, subtitle, color=MUTED, fontsize=12)
    fig.text(0.97, 0.93, MISSILE_LABEL, ha="right", color=ACCENT, fontsize=20, fontweight="bold")


def bucket_pk(df, col, bins, labels):
    cut = pd.cut(df[col], bins=bins, labels=labels, right=False)
    g = df.groupby(cut, observed=False)["is_hit"]
    out = pd.DataFrame({"n": g.size(), "hits": g.sum()})
    out["pk"] = out["hits"] / out["n"] * 100
    return out.reindex(labels)


def plot_pk_bar(df, col, bins, labels, title, subtitle, xlabel, out_path, min_n=5):
    stats = bucket_pk(df, col, bins, labels)

    fig, ax = plt.subplots(figsize=(10, 6), facecolor=BG)
    x = np.arange(len(labels))
    colors = [ACCENT if n >= min_n else "#d8d6cf" for n in stats["n"].fillna(0)]
    bars = ax.bar(x, stats["pk"].fillna(0), color=colors, width=0.62, zorder=3)

    overall = df["is_hit"].mean() * 100
    ax.axhline(overall, color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)), zorder=2)
    ax.annotate(f"overall {overall:.0f}%", xy=(len(labels) - 1, overall),
                xytext=(0, 6), textcoords="offset points", ha="right",
                color=MUTED, fontsize=10)

    for i, (pk, n) in enumerate(zip(stats["pk"], stats["n"])):
        if pd.isna(pk):
            continue
        ax.annotate(f"{pk:.0f}%", xy=(i, pk), xytext=(0, 6),
                    textcoords="offset points", ha="center",
                    color=FG, fontsize=11, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{l}\nn={int(n) if pd.notna(n) else 0}" for l, n in zip(labels, stats["n"])],
                       color=FG, fontsize=10)
    ax.set_ylabel("Hit rate (%)", color=FG, fontsize=11)
    ax.set_xlabel(xlabel, color=FG, fontsize=11)
    ax.set_ylim(0, max(60, stats["pk"].fillna(0).max() + 15))
    _style_axes(ax)

    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.08, right=0.97)
    _title(fig, title, subtitle)
    fig.savefig(out_path, facecolor=BG, dpi=150)
    plt.close(fig)


def plot_aspect_range_heatmap(df, out_path):
    range_bins = [0, 5, 10, 15, 20, 25, 999]
    range_labels = ["0-5", "5-10", "10-15", "15-20", "20-25", "25+"]
    aspect_bins = [0, 45, 90, 135, 181]
    aspect_labels = ["tail\n(0-45)", "tail-flank\n(45-90)", "nose-flank\n(90-135)", "head-on\n(135-180)"]

    d = df.copy()
    d["range_b"] = pd.cut(d["range_at_launch_nmi"], bins=range_bins, labels=range_labels, right=False)
    d["aspect_b"] = pd.cut(d["target_aspect_deg"], bins=aspect_bins, labels=aspect_labels, right=False)

    def pivot(values, aggfunc):
        p = d.pivot_table(index="range_b", columns="aspect_b", values=values, aggfunc=aggfunc, observed=False)
        return p.reindex(index=range_labels, columns=aspect_labels)

    pivot_n = pivot("is_hit", "size")
    pivot_h = pivot("is_hit", "sum")
    pivot_pk = (pivot_h / pivot_n * 100)
    med = {c: pivot(c, "median") for c in
           ["launch_alt_ft", "launch_speed_kt", "target_alt_ft", "target_speed_kt"]}

    fig, ax = plt.subplots(figsize=(13, 10), facecolor=BG)
    ax.set_facecolor(BG)

    data = pivot_pk.to_numpy(dtype=float)
    im = ax.imshow(np.nan_to_num(data, nan=-1), cmap=SEQ_CMAP, vmin=0, vmax=50, aspect="auto")
    im.cmap.set_under(SURFACE)

    def alt_spd(alt, spd):
        a = f"{alt / 1000:.0f}k ft" if pd.notna(alt) else "?"
        s = f"{spd:.0f} kt" if pd.notna(spd) else "?"
        return f"{a} · {s}"

    for i in range(len(range_labels)):
        for j in range(len(aspect_labels)):
            n = pivot_n.iloc[i, j]
            pk = pivot_pk.iloc[i, j]
            if pd.isna(n) or n == 0:
                ax.text(j, i, "n/a", ha="center", va="center", color=MUTED, fontsize=10)
                continue
            txt_color = FG if pk < 32 else "#fff8f3"
            low_n = n < 5
            alpha = 0.6 if low_n else 1.0
            head = f"{pk:.0f}%  n={int(n)}" if not low_n else f"({pk:.0f}%)  n={int(n)}"
            ax.text(j, i - 0.22, head, ha="center", va="center", color=txt_color, alpha=alpha,
                    fontsize=12, fontweight="bold" if not low_n else "normal")
            ax.text(j, i + 0.08, "S " + alt_spd(med["launch_alt_ft"].iloc[i, j], med["launch_speed_kt"].iloc[i, j]),
                    ha="center", va="center", color=txt_color, alpha=alpha, fontsize=8.5)
            ax.text(j, i + 0.30, "T " + alt_spd(med["target_alt_ft"].iloc[i, j], med["target_speed_kt"].iloc[i, j]),
                    ha="center", va="center", color=txt_color, alpha=alpha, fontsize=8.5)

    ax.set_xticks(range(len(aspect_labels)))
    ax.set_xticklabels(aspect_labels, color=FG, fontsize=10)
    ax.set_yticks(range(len(range_labels)))
    ax.set_yticklabels([f"{l} nmi" for l in range_labels], color=FG, fontsize=10)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("Target aspect at launch  (0=tail chase, 180=head-on)", color=FG, fontsize=11, labelpad=10)
    ax.set_ylabel("Range at launch", color=FG, fontsize=11)

    fig.subplots_adjust(top=0.83, bottom=0.10, left=0.11, right=0.97)
    _title(fig, "Pk by shot geometry",
           "Hit rate (%) by target aspect x range at launch  ·  S = shooter, T = target: median altitude · speed at launch  ·  "
           "faint = n<5")
    fig.savefig(out_path, facecolor=BG, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    df = load()
    n = len(df)
    out_dir = "plots_aim54"
    os.makedirs(out_dir, exist_ok=True)

    plot_pk_bar(df, "flight_time_s", [0, 15, 25, 35, 45, 999],
                ["0-15s", "15-25s", "25-35s", "35-45s", "45s+"],
                "Pk collapses the longer the missile is in the air",
                f"Hit rate by missile flight time  ·  {n} AIM-54 launches, both teams, player vs player (Blue Flag)",
                "Flight time (s)", f"{out_dir}/pk_by_flight_time.png")

    plot_pk_bar(df, "time_to_peak_s", [0, 5, 8, 11, 14, 999],
                ["0-5s", "5-8s", "8-11s", "11-14s", "14s+"],
                "Shots that reach peak energy fast connect more often",
                f"Hit rate by time to missile's peak speed  ·  {n} launches",
                "Time to peak speed (s)", f"{out_dir}/pk_by_time_to_peak.png")

    plot_pk_bar(df, "launch_mach", [0, 0.8, 1.0, 1.2, 1.4, 1.6, 99],
                ["<0.8", "0.8-1.0", "1.0-1.2", "1.2-1.4", "1.4-1.6", "1.6+"],
                "Hit rate by shooter Mach at launch",
                f"Hit rate by shooter Mach at launch  ·  {n} launches",
                "Shooter launch Mach", f"{out_dir}/pk_by_launch_mach.png")

    plot_aspect_range_heatmap(df, f"{out_dir}/pk_aspect_range_heatmap.png")

    print(f"wrote plots to {os.path.abspath(out_dir)}/")
