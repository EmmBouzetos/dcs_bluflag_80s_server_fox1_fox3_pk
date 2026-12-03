#!/usr/bin/env python3
"""Launch conditions of confirmed hits vs misses for every missile matchup (player vs player)."""
import pandas as pd

# Team rosters (player fighters). MiG-29 kept on red: it flies there as an R-27 shooter and as a target.
RED = {"F-16C_50", "Su-27", "Su-33", "JF-17", "Mirage-F1EE", "M-2000C", "F-14A-135-GR", "F-14BU",
       "MiG-29A", "MiG-29 Fulcrum"}
BLUE = {"FA-18C_hornet", "F-15ESE", "F-15C", "F-14B"}
RED_TO_BLUE, BLUE_TO_RED = (RED, BLUE), (BLUE, RED)
# missile: (csv, [(shooter types, target types), ...]) -- a shot counts if it matches any direction
MATCHUPS = {
    "Super 530D": ("blueflag_530/output/launches.csv", [RED_TO_BLUE]),
    "R-27R": ("blueflag_r27r/output/launches.csv", [RED_TO_BLUE]),
    "R-27T": ("blueflag_r27t/output/launches.csv", [RED_TO_BLUE]),
    "AIM-7": ("blueflag_aim7/output/launches.csv", [BLUE_TO_RED, RED_TO_BLUE]),
    "AIM-54 (blue)": ("blueflag_aim54/output/launches.csv", [BLUE_TO_RED]),
    "AIM-54 (red)": ("blueflag_aim54/output/launches.csv", [RED_TO_BLUE]),
}
MISSILES = list(MATCHUPS)
COLORS = {"Super 530D": "#eb6834", "R-27R": "#c2185b", "R-27T": "#8d6e63",
          "AIM-7": "#2d6cdf", "AIM-54 (blue)": "#1f9e6d", "AIM-54 (red)": "#0b5d3b"}

METRICS = [
    ("launch_alt_ft", "Shooter altitude (ft)", "{:,.0f}"),
    ("launch_speed_kt", "Shooter speed (kt)", "{:.0f}"),
    ("launch_mach", "Shooter Mach", "{:.2f}"),
    ("target_alt_ft", "Target altitude (ft)", "{:,.0f}"),
    ("target_speed_kt", "Target speed (kt)", "{:.0f}"),
    ("alt_delta_ft", "Shooter above target (ft)", "{:,.0f}"),
    ("range_at_launch_nmi", "Range (nmi)", "{:.1f}"),
    ("target_aspect_deg", "Aspect (deg, 180=head-on)", "{:.0f}"),
    ("flight_time_s", "Missile flight time (s)", "{:.1f}"),
]


def load(path, directions):
    df = pd.read_csv(path)
    side = pd.Series(False, index=df.index)
    for shooters, targets in directions:
        side |= df["shooter_name"].isin(shooters) & df["target_name"].isin(targets)
    df = df[side & (df["shooter_is_player"] == True) & (df["target_is_player"] == True)].copy()
    df["is_hit"] = df["outcome"].str.startswith("HIT")
    df["alt_delta_ft"] = df["launch_alt_ft"] - df["target_alt_ft"]
    return df


def load_all():
    return {name: load(*args) for name, args in MATCHUPS.items()}


def plot_hit_conditions(data, out_path):
    import os
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    BG, FG, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e5e4e0"
    panels = [
        ("launch_alt_ft", "Shooter altitude", "ft", "{:,.0f}"),
        ("target_alt_ft", "Target altitude", "ft", "{:,.0f}"),
        ("alt_delta_ft", "Shooter above target", "ft", "{:+,.0f}"),
        ("range_at_launch_nmi", "Range at launch", "nmi", "{:.1f}"),
        ("launch_speed_kt", "Shooter speed", "kt", "{:.0f}"),
        ("target_speed_kt", "Target speed", "kt", "{:.0f}"),
        ("target_aspect_deg", "Target aspect (180 = head-on)", "deg", "{:.0f}°"),
        ("flight_time_s", "Missile flight time", "s", "{:.0f} s"),
    ]
    names = list(data)

    fig, axes = plt.subplots(2, 4, figsize=(18, 11.5), facecolor=BG)
    for ax, (col, title, unit, fmt) in zip(axes.flat, panels):
        ax.set_facecolor(BG)
        for y, name in enumerate(reversed(names)):
            df = data[name]
            hv = df.loc[df["is_hit"], col].median()
            mv = df.loc[~df["is_hit"], col].median()
            c = COLORS[name]
            ax.plot([hv, mv], [y, y], color=GRID, linewidth=3, zorder=1, solid_capstyle="round")
            ax.scatter(mv, y, s=90, facecolor=BG, edgecolor=MUTED, linewidth=1.8, zorder=2)
            ax.scatter(hv, y, s=130, color=c, edgecolor=BG, linewidth=2, zorder=3)
            ax.annotate(fmt.format(hv), xy=(hv, y), xytext=(0, 11), textcoords="offset points",
                        ha="center", color=FG, fontsize=10, fontweight="bold")
        if col == "alt_delta_ft":
            ax.axvline(0, color=MUTED, linewidth=1, linestyle=(0, (3, 3)), zorder=0)
            ax.annotate("co-altitude", xy=(0, len(names) - 0.45), ha="center", color=MUTED, fontsize=8.5)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(list(reversed(names)), color=FG, fontsize=10.5)
        ax.set_ylim(-0.6, len(names) - 0.3)
        lo, hi = ax.get_xlim()
        pad = (hi - lo) * 0.12
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_title(f"{title}  ({unit})", color=FG, fontsize=12, loc="left", pad=10)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0, labelsize=9)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    for ax in axes[:, 1:].flat:
        ax.set_yticklabels([])

    counts = "  ·  ".join(f"{n} {int(d['is_hit'].sum())}/{len(d)}" for n, d in data.items())
    fig.text(0.04, 0.955, "What a hit looks like", color=FG, fontsize=20, fontweight="bold")
    fig.text(0.04, 0.925, "Median launch conditions of hits vs misses, player vs player on Blue Flag",
             color=MUTED, fontsize=11.5)
    fig.text(0.04, 0.902, f"Hits/shots: {counts}", color=MUTED, fontsize=11.5)
    legend = [Line2D([], [], marker="o", linestyle="", markersize=10, color=MUTED, label="Hits (median), coloured by missile"),
              Line2D([], [], marker="o", linestyle="", markersize=9, markerfacecolor=BG,
                     markeredgecolor=MUTED, markeredgewidth=1.8, label="Misses (median)")]
    fig.legend(handles=legend, loc="upper right", bbox_to_anchor=(0.985, 0.975), frameon=False,
               fontsize=10.5, labelcolor=FG, ncol=2)
    fig.subplots_adjust(top=0.84, bottom=0.05, left=0.085, right=0.985, hspace=0.3, wspace=0.12)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, facecolor=BG, dpi=150)
    plt.close(fig)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    data = load_all()

    print("Sample sizes (player vs player)")
    for name, df in data.items():
        h = int(df["is_hit"].sum())
        strict = int((df["outcome"] == "HIT").sum())
        print(f"  {name:<11} {h:3d} hits / {len(df):3d} shots  ({h/len(df)*100:.1f}%)   "
              f"[{strict} within hit radius, {h - strict} destroyed just beyond it]")

    for stat in ("mean", "median"):
        print(f"\n=== {stat.upper()} launch conditions: HITS (misses in brackets) ===")
        header = f"{'':<28}" + "".join(f"{n:>24}" for n in data)
        print(header)
        for col, label, fmt in METRICS:
            row = f"{label:<28}"
            for df in data.values():
                hv = getattr(df.loc[df["is_hit"], col], stat)()
                mv = getattr(df.loc[~df["is_hit"], col], stat)()
                cell = f"{fmt.format(hv)} ({fmt.format(mv)})"
                row += f"{cell:>24}"
            print(row)

    plot_hit_conditions(data, "plots_compare/hit_conditions.png")
