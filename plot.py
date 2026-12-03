"""Plot missile energy (Mach vs. time since launch) for the Super 530D and AIM-7MH."""

import glob
import os
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SLUG_TO_MISSILE = {"530d": "Super 530D", "7mh": "AIM-7MH"}
ENERGY_COLORS = {"Super 530D": "#eb6834", "AIM-7MH": "#2a78d6"}
ENERGY_COLORS_DARK = {"Super 530D": "#d95926", "AIM-7MH": "#3987e5"}
ENERGY_NAMES = {"Super 530D": "Matra Super 530D", "AIM-7MH": "AIM-7MH"}
MISSILE_ORDER = ["Super 530D", "AIM-7MH"]

RUN_DIR_RE = re.compile(r"^(\d+)ft_m(\d+)_([a-z0-9]+)_run(\d+)$")


def discover_conditions(data_dir="data"):
    """Group data/<alt>ft_m<mach>_<missile>_run<n>/ dirs by altitude+mach."""
    conditions = {}
    for dirname in sorted(os.listdir(data_dir)):
        m = RUN_DIR_RE.match(dirname)
        if not m:
            continue
        alt, mach_code, mslug, run_n = m.groups()
        missile = SLUG_TO_MISSILE.get(mslug)
        if missile is None:
            continue
        csvs = glob.glob(os.path.join(data_dir, dirname, "missile*_*.csv"))
        if not csvs:
            continue
        key = f"{alt}ft_m{mach_code}"
        cond = conditions.setdefault(key, {
            "altitude_ft": int(alt),
            "nominal_mach": f"{int(mach_code) / 10:.1f}",
            "runs": [],
        })
        cond["runs"].append((csvs[0], missile, int(run_n)))
    return conditions


def load_run(path):
    """Read a missile CSV and add a cumulative-distance-since-launch column (nmi)."""
    df = pd.read_csv(path)
    t = df["time_since_launch_s"].to_numpy()
    v = df["speed_m_s"].to_numpy()
    dist_m = np.concatenate([[0.0], np.cumsum(np.diff(t) * (v[:-1] + v[1:]) / 2)])
    df["distance_nmi"] = dist_m / 1852
    return df


def mean_curve(paths, col="mach_isa", step=0.25):
    """Average `col` over 2+ runs on a common time grid, up to the shortest run."""
    dfs = [load_run(p) for p in paths]
    end = min(d["time_since_launch_s"].max() for d in dfs)
    grid = np.linspace(0, end, int(end / step) + 1)
    stacked = np.array([np.interp(grid, d["time_since_launch_s"], d[col]) for d in dfs])
    return grid, stacked.mean(axis=0)


def make_energy_plot(cond: dict, dark: bool, out_path: str) -> None:
    by_missile = {}
    for path, missile, _run in cond["runs"]:
        by_missile.setdefault(missile, []).append(path)

    bg = "#1a1a19" if dark else "#fcfcfb"
    fg = "#f0efec" if dark else "#0b0b0b"
    muted = "#c3c2b7" if dark else "#52514e"
    grid_c = "#383835" if dark else "#e5e4e0"
    colors = ENERGY_COLORS_DARK if dark else ENERGY_COLORS

    n_launches = len(cond["runs"])

    fig, ax = plt.subplots(figsize=(11, 6.5), facecolor=bg)
    ax.set_facecolor(bg)

    ends = []
    for missile in MISSILE_ORDER:
        paths = by_missile[missile]
        color = colors[missile]
        for p in paths:
            df = load_run(p)
            ax.plot(df["time_since_launch_s"], df["mach_isa"],
                    color=color, linewidth=1, alpha=0.35, zorder=2)

        grid, mean_mach = mean_curve(paths, "mach_isa")
        ax.plot(grid, mean_mach, color=color, linewidth=2.5,
                label=f"{ENERGY_NAMES[missile]}  ({len(paths)} runs)", zorder=3)

        peak_i = int(np.argmax(mean_mach))
        ax.scatter([grid[peak_i]], [mean_mach[peak_i]], color=color, s=40, zorder=4)
        ax.annotate(f"peak M{mean_mach[peak_i]:.2f} at +{round(grid[peak_i])}s",
                    xy=(grid[peak_i], mean_mach[peak_i]), xytext=(8, 8),
                    textcoords="offset points", color=fg, fontsize=11)

        ends.append((missile, grid[-1], mean_mach[-1]))

    ends.sort(key=lambda e: -e[2])
    for rank, (missile, t_end, m_end) in enumerate(ends):
        dy = 10 - rank * 34
        ax.annotate(ENERGY_NAMES[missile], xy=(t_end, m_end), xytext=(10, dy),
                    textcoords="offset points", color=fg, fontsize=12,
                    fontweight="bold", va="center")
        ax.annotate(f"M{m_end:.2f} at +{round(t_end)}s", xy=(t_end, m_end),
                    xytext=(10, dy - 16), textcoords="offset points",
                    color=muted, fontsize=10, va="center")

    # keep ~20% of the axis blank on the right for the trailing end-of-track
    # labels, regardless of how long the flight tracks run
    right = max(e[1] for e in ends) / 0.80
    ax.set_xlim(-1.5, right)
    top = max(mean_curve(by_missile[m], "mach_isa")[1].max() for m in MISSILE_ORDER)
    bottom = min(e[2] for e in ends) - 0.42
    ax.set_ylim(bottom=bottom, top=top + 0.3)

    ax.set_xlabel("Seconds since launch", color=fg, fontsize=11)
    ax.set_ylabel("Mach (ISA)", color=fg, fontsize=11)
    ax.grid(axis="y", color=grid_c, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(colors=fg, length=0, labelsize=10)

    ax.legend(loc="upper right", frameon=False, fontsize=12, labelcolor=fg)

    fig.subplots_adjust(top=0.84, bottom=0.09, left=0.07, right=0.97)
    fig.text(0.07, 0.96, "Missile energy after launch",
              color=fg, fontsize=20, fontweight="bold")
    fig.text(0.07, 0.905,
              f"Launched at ~{cond['altitude_ft']} ft and M{cond['nominal_mach']}  ·  {n_launches} launches",
              color=muted, fontsize=12)

    fig.savefig(out_path, facecolor=bg, dpi=150)
    plt.close(fig)


def make_distance_plot(cond: dict, dark: bool, out_path: str) -> None:
    by_missile = {}
    for path, missile, _run in cond["runs"]:
        by_missile.setdefault(missile, []).append(path)

    bg = "#1a1a19" if dark else "#fcfcfb"
    fg = "#f0efec" if dark else "#0b0b0b"
    muted = "#c3c2b7" if dark else "#52514e"
    grid_c = "#383835" if dark else "#e5e4e0"
    colors = ENERGY_COLORS_DARK if dark else ENERGY_COLORS

    n_launches = len(cond["runs"])

    fig, ax = plt.subplots(figsize=(11, 6.5), facecolor=bg)
    ax.set_facecolor(bg)

    ends = []
    for missile in MISSILE_ORDER:
        paths = by_missile[missile]
        color = colors[missile]
        for p in paths:
            df = load_run(p)
            ax.plot(df["time_since_launch_s"], df["distance_nmi"],
                    color=color, linewidth=1, alpha=0.35, zorder=2)

        grid, mean_dist = mean_curve(paths, "distance_nmi")
        ax.plot(grid, mean_dist, color=color, linewidth=2.5,
                label=f"{ENERGY_NAMES[missile]}  ({len(paths)} runs)", zorder=3)

        ends.append((missile, grid[-1], mean_dist[-1]))

    ends.sort(key=lambda e: -e[2])
    for rank, (missile, t_end, d_end) in enumerate(ends):
        dy = 10 - rank * 34
        ax.annotate(ENERGY_NAMES[missile], xy=(t_end, d_end), xytext=(10, dy),
                    textcoords="offset points", color=fg, fontsize=12,
                    fontweight="bold", va="center")
        ax.annotate(f"{d_end:.1f} nmi at +{round(t_end)}s", xy=(t_end, d_end),
                    xytext=(10, dy - 16), textcoords="offset points",
                    color=muted, fontsize=10, va="center")

    # keep ~20% of the axis blank on the right for the trailing end-of-track
    # labels, regardless of how long the flight tracks run
    right = max(e[1] for e in ends) / 0.80
    ax.set_xlim(-1.5, right)
    ax.set_ylim(bottom=0)

    ax.set_xlabel("Seconds since launch", color=fg, fontsize=11)
    ax.set_ylabel("Distance traveled (nmi)", color=fg, fontsize=11)
    ax.grid(axis="y", color=grid_c, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(colors=fg, length=0, labelsize=10)

    ax.legend(loc="upper left", frameon=False, fontsize=12, labelcolor=fg)

    fig.subplots_adjust(top=0.84, bottom=0.09, left=0.07, right=0.97)
    fig.text(0.07, 0.96, "Missile distance traveled after launch",
              color=fg, fontsize=20, fontweight="bold")
    fig.text(0.07, 0.905,
              f"Launched at ~{cond['altitude_ft']} ft and M{cond['nominal_mach']}  ·  {n_launches} launches",
              color=muted, fontsize=12)

    fig.savefig(out_path, facecolor=bg, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs("plots", exist_ok=True)
    for key, cond in discover_conditions().items():
        make_energy_plot(cond, dark=True, out_path=f"plots/{key}_mach_dark.png")
        make_distance_plot(cond, dark=False, out_path=f"plots/{key}_distance.png")
