#!/usr/bin/env python3
"""How targets reacted to each missile, and Pk by reaction. Player vs player, same filters as compare_hits.py."""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from compare_hits import load_all, MISSILES, COLORS

CLASSES = ["no reaction", "turned hot", "running (already cold)", "chaff only",
           "beam/notch", "drag (cold)", "dive", "other maneuver"]
EVADING = {"chaff only", "beam/notch", "drag (cold)", "dive", "other maneuver"}
BG, FG, MUTED, GRID, SURFACE = "#fcfcfb", "#0b0b0b", "#52514e", "#e5e4e0", "#f3f1ec"
SEQ = LinearSegmentedColormap.from_list("pk", ["#f4f1fb", "#8f7fd6", "#3b2a8a"])


def prep(df):
    df = df.copy()
    df["shared"] = df["is_hit"] & (df["other_missiles_near_kill"].fillna("").astype(str).str.len() > 0)
    df["guns_near"] = df["is_hit"] & (pd.to_numeric(df["shells_near_kill"], errors="coerce").fillna(0) > 0)
    df["evading"] = df["evasion_class"].isin(EVADING)
    df["chaffed"] = pd.to_numeric(df["chaff_count"], errors="coerce").fillna(0) > 0
    return df


def pk_str(sub):
    n, h = len(sub), int(sub["is_hit"].sum())
    return f"{h:3d}/{n:<4d} {h / n * 100:5.1f}%" if n else "      -       "


def main():
    data = {m: prep(df) for m, df in load_all().items()}

    print("=== Shared kills (another missile ended on the same target within 1.5 s / 500 m) ===")
    for m, d in data.items():
        h = int(d["is_hit"].sum())
        s, g = int(d["shared"].sum()), int(d["guns_near"].sum())
        clean = d[~d["shared"]]
        print(f"  {m:<11} {s:3d} of {h} hits shared with another missile, {g} with gun shells nearby  |  "
              f"Pk with shared kills dropped: {pk_str(clean)}")

    print("\n=== Pk by target reaction ===")
    print(f"{'':<24}" + "".join(f"{m:>22}" for m in MISSILES))
    for c in CLASSES + ["unknown"]:
        print(f"{c:<24}" + "".join(f"{pk_str(data[m][data[m]['evasion_class'] == c]):>22}" for m in MISSILES))
    print()
    for label, mask in [("evading", lambda d: d["evading"]), ("not evading", lambda d: ~d["evading"] & (d["evasion_class"] != "unknown"))]:
        print(f"{label:<24}" + "".join(f"{pk_str(data[m][mask(data[m])]):>22}" for m in MISSILES))
    for label, mask in [("target used chaff", lambda d: d["chaffed"]), ("no chaff", lambda d: ~d["chaffed"])]:
        print(f"{label:<24}" + "".join(f"{pk_str(data[m][mask(data[m])]):>22}" for m in MISSILES))

    print("\n=== Share of shots where the target evaded, and reaction time (median s after launch) ===")
    for m, d in data.items():
        known = d[d["evasion_class"] != "unknown"]
        rt = pd.to_numeric(d["reaction_time_s"], errors="coerce")
        print(f"  {m:<11} evaded {known['evading'].mean() * 100:4.0f}% of {len(known)} shots  |  "
              f"reaction time: hits {rt[d['is_hit']].median():.1f} s, misses {rt[~d['is_hit']].median():.1f} s  |  "
              f"no reaction at all: {d['reaction_time_s'].isna().mean() * 100:.0f}%")

    plot(data, "plots_compare/evasion_pk.png")


def plot(data, out_path):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(19, 8.5), facecolor=BG,
                                  gridspec_kw={"width_ratios": [1.35, 1]})
    pk = np.full((len(CLASSES), len(MISSILES)), np.nan)
    ns = np.zeros_like(pk)
    hs = np.zeros_like(pk)
    for j, m in enumerate(MISSILES):
        for i, c in enumerate(CLASSES):
            sub = data[m][data[m]["evasion_class"] == c]
            ns[i, j], hs[i, j] = len(sub), sub["is_hit"].sum()
            if len(sub):
                pk[i, j] = hs[i, j] / ns[i, j] * 100

    ax.set_facecolor(BG)
    im = ax.imshow(np.nan_to_num(pk, nan=-1), cmap=SEQ, vmin=0, vmax=60, aspect="auto")
    im.cmap.set_under(SURFACE)
    for i in range(len(CLASSES)):
        for j in range(len(MISSILES)):
            n = int(ns[i, j])
            if n == 0:
                ax.text(j, i, "n/a", ha="center", va="center", color=MUTED, fontsize=10)
                continue
            v = pk[i, j]
            color = FG if v < 38 else "#ffffff"
            alpha = 0.55 if n < 5 else 1.0
            ax.text(j, i - 0.12, f"{v:.0f}%", ha="center", va="center", color=color, alpha=alpha,
                    fontsize=13, fontweight="bold" if n >= 5 else "normal")
            ax.text(j, i + 0.22, f"{int(hs[i, j])}/{n}", ha="center", va="center", color=color,
                    alpha=alpha, fontsize=9)
    ax.set_xticks(range(len(MISSILES)))
    ax.set_xticklabels(MISSILES, color=FG, fontsize=11.5)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(CLASSES)))
    ax.set_yticklabels([("◆ " if c in EVADING else "") + c for c in CLASSES], color=FG, fontsize=10.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Pk by what the target did   (◆ = evasive)", color=FG, fontsize=13, loc="left", pad=34)

    ax2.set_facecolor(BG)
    y = np.arange(len(MISSILES))[::-1]
    left = np.zeros(len(MISSILES))
    shades = {"not evading": "#cfccc4", "evading": "#6b5bb8", "unknown": "#ece9e2"}
    for label in ["evading", "not evading", "unknown"]:
        vals = []
        for m in MISSILES:
            d = data[m]
            if label == "evading":
                v = d["evading"].mean()
            elif label == "unknown":
                v = (d["evasion_class"] == "unknown").mean()
            else:
                v = (~d["evading"] & (d["evasion_class"] != "unknown")).mean()
            vals.append(v * 100)
        vals = np.array(vals)
        ax2.barh(y, vals, left=left, color=shades[label], edgecolor=BG, linewidth=2, height=0.55, label=label)
        for yy, l, v in zip(y, left, vals):
            if v >= 7:
                ax2.text(l + v / 2, yy, f"{v:.0f}%", ha="center", va="center",
                         color="#ffffff" if label == "evading" else FG, fontsize=10.5, fontweight="bold")
        left += vals
    ax2.set_yticks(y)
    ax2.set_yticklabels(MISSILES, color=FG, fontsize=11.5)
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Share of shots (%)", color=FG, fontsize=10.5)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False, fontsize=10, labelcolor=FG)
    ax2.set_title("How often the target evaded", color=FG, fontsize=13, loc="left", pad=34)
    ax2.tick_params(colors=MUTED, length=0)
    for s in ax2.spines.values():
        s.set_visible(False)

    fig.text(0.03, 0.955, "Does evasion beat the missile?", color=FG, fontsize=20, fontweight="bold")
    fig.text(0.03, 0.915, "Target reaction while the missile was a threat, player vs player on Blue Flag  ·  "
             "faint = n<5  ·  reaction measured until the missile's closest approach, excluding the last 2 s",
             color=MUTED, fontsize=11)
    fig.subplots_adjust(top=0.80, bottom=0.12, left=0.13, right=0.97, wspace=0.35)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, facecolor=BG, dpi=150)
    plt.close(fig)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
