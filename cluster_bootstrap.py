#!/usr/bin/env python3
"""Do the adjusted-Pk confidence intervals hold up when correlated shots are resampled together?

Same model as adjusted_pk.py ("as fired" and "conditioned reaction"). Three bootstrap schemes, each stratified by
missile and refitting the whole model every time:
  shot        - every shot resampled independently (what adjusted_pk.py does)
  engagement  - all shots by one pilot at one target in one recording move together (salvos, repeat shots)
  pilot       - all of a shooting pilot's shots with that missile move together
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from adjusted_pk import pooled_frame, design, fit_logit, adjusted_pk, make_centers, RANGE_COL
from compare_hits import MISSILES, COLORS

N_BOOT = 1000
SEED = 11
RANGES_CHECK = (5, 10, 15)
SCHEMES = ["shot", "engagement", "pilot"]
BG, FG, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e5e4e0"
SCHEME_STYLE = {"shot": ("#b9b6ae", "by shot"), "engagement": ("#7d7a73", "by engagement"),
                "pilot": ("#2b2a27", "by pilot")}


def pk_at_range(beta, df, centers, m, r):
    d = df.copy()
    d[RANGE_COL] = r
    X = design(d, centers, False, m)
    return float(np.mean(1 / (1 + np.exp(-(X @ beta)))))


def main():
    df, _ = pooled_frame()
    df["shooter_pilot"] = df["shooter_pilot"].fillna("?")
    df["engagement"] = (df["missile"] + "|" + df["file"] + "|" + df["shooter_pilot"] + "|" + df["target_oid"].astype(str))
    df["pilot"] = df["missile"] + "|" + df["shooter_pilot"]
    y = df["is_hit"].astype(float).to_numpy()
    centers = make_centers(df)

    print(f"{'':<15}{'shots':>7}{'engagements':>13}{'pilots':>8}{'shots by top-3 pilots':>24}")
    for m in MISSILES:
        s = df[df["missile"] == m]
        top3 = s["shooter_pilot"].value_counts().head(3).sum()
        print(f"{m:<15}{len(s):>7}{s['engagement'].nunique():>13}{s['shooter_pilot'].nunique():>8}"
              f"{top3:>14} ({top3 / len(s) * 100:.0f}%)")

    beta = {ev: fit_logit(design(df, centers, ev), y) for ev in (False, True)}
    point = {ev: adjusted_pk(beta[ev], df, centers, ev) for ev in (False, True)}
    point_r = {(m, r): pk_at_range(beta[False], df, centers, m, r) for m in MISSILES for r in RANGES_CHECK}

    rng = np.random.default_rng(SEED)
    res = {}
    for scheme in SCHEMES:
        key = {"shot": None, "engagement": "engagement", "pilot": "pilot"}[scheme]
        groups = {}
        for m in MISSILES:
            idx_m = np.flatnonzero(df["missile"].to_numpy() == m)
            if key is None:
                groups[m] = [np.array([i]) for i in idx_m]
            else:
                groups[m] = [idx_m[pos] for pos in df.iloc[idx_m].groupby(key).indices.values()]
        adj = {ev: {m: [] for m in MISSILES} for ev in (False, True)}
        at_r = {(m, r): [] for m in MISSILES for r in RANGES_CHECK}
        for _ in range(N_BOOT):
            parts = []
            for m in MISSILES:
                g = groups[m]
                pick = rng.integers(0, len(g), len(g))
                parts.extend(g[i] for i in pick)
            idx = np.concatenate(parts)
            b = df.iloc[idx].reset_index(drop=True)
            yb = b["is_hit"].astype(float).to_numpy()
            for ev in (False, True):
                bb = fit_logit(design(b, centers, ev), yb)
                for m, v in adjusted_pk(bb, b, centers, ev).items():
                    adj[ev][m].append(v)
                if not ev:
                    for m in MISSILES:
                        for r in RANGES_CHECK:
                            at_r[(m, r)].append(pk_at_range(bb, df, centers, m, r))
        res[scheme] = (adj, at_r)
        print(f"  {scheme} bootstrap done")

    def ci(v):
        return np.percentile(v, [2.5, 97.5])

    print("\n=== Adjusted Pk, 'as fired': 95% interval by resampling scheme ===")
    print(f"{'':<15}{'point':>7}" + "".join(f"{s:>20}" for s in SCHEMES) + f"{'width pilot/shot':>18}")
    for m in MISSILES:
        cells = [ci(res[s][0][False][m]) for s in SCHEMES]
        print(f"{m:<15}{point[False][m]*100:6.1f}%" + "".join(f"{lo*100:12.1f}–{hi*100:4.1f}%" for lo, hi in cells)
              + f"{(cells[2][1]-cells[2][0]) / (cells[0][1]-cells[0][0]):>15.2f}×")

    print("\n=== Adjusted Pk, conditioned reaction ===")
    for m in MISSILES:
        cells = [ci(res[s][0][True][m]) for s in SCHEMES]
        print(f"{m:<15}{point[True][m]*100:6.1f}%" + "".join(f"{lo*100:12.1f}–{hi*100:4.1f}%" for lo, hi in cells))

    for r in RANGES_CHECK:
        print(f"\n=== Predicted Pk at {r} nmi ('as fired') ===")
        for m in MISSILES:
            cells = [ci(res[s][1][(m, r)]) for s in SCHEMES]
            print(f"{m:<15}{point_r[(m, r)]*100:6.1f}%" + "".join(f"{lo*100:12.1f}–{hi*100:4.1f}%" for lo, hi in cells))

    print("\n=== Do the main conclusions survive? Share of bootstrap replicates where the statement holds ===")
    tests = [
        ("AIM-7 adjusted Pk < Super 530D", lambda a, r: a["AIM-7"] < a["Super 530D"]),
        ("AIM-7 adjusted Pk < R-27R", lambda a, r: a["AIM-7"] < a["R-27R"]),
        ("AIM-7 adjusted Pk < AIM-54 (blue)", lambda a, r: a["AIM-7"] < a["AIM-54 (blue)"]),
        ("AIM-54 (blue) > Super 530D at 15 nmi", lambda a, r: r[("AIM-54 (blue)", 15)] > r[("Super 530D", 15)]),
        ("AIM-54 (red) > Super 530D at 15 nmi", lambda a, r: r[("AIM-54 (red)", 15)] > r[("Super 530D", 15)]),
        ("Super 530D > AIM-54 (blue) at 5 nmi", lambda a, r: r[("Super 530D", 5)] > r[("AIM-54 (blue)", 5)]),
        ("AIM-54 (blue) > Super 530D adjusted", lambda a, r: a["AIM-54 (blue)"] > a["Super 530D"]),
    ]
    print(f"{'':<42}" + "".join(f"{s:>13}" for s in SCHEMES))
    for label, f in tests:
        shares = []
        for s in SCHEMES:
            adj, at_r = res[s]
            ok = [f({m: adj[False][m][i] for m in MISSILES}, {k: v[i] for k, v in at_r.items()}) for i in range(N_BOOT)]
            shares.append(np.mean(ok))
        print(f"{label:<42}" + "".join(f"{v*100:12.0f}%" for v in shares))

    plot(point, point_r, res, "plots_compare/cluster_bootstrap.png")


def plot(point, point_r, res, out):
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), facecolor=BG)
    panels = [("Adjusted Pk, as fired", lambda s, m: res[s][0][False][m], lambda m: point[False][m]),
              ("Predicted Pk at 15 nmi", lambda s, m: res[s][1][(m, 15)], lambda m: point_r[(m, 15)])]
    for ax, (title, get, pt) in zip(axes, panels):
        ax.set_facecolor(BG)
        rows = list(reversed(MISSILES))
        for y, m in enumerate(rows):
            for k, s in enumerate(SCHEMES):
                lo, hi = np.percentile(get(s, m), [2.5, 97.5])
                yy = y + 0.22 - k * 0.22
                color, _ = SCHEME_STYLE[s]
                ax.plot([lo * 100, hi * 100], [yy, yy], color=color, linewidth=4, solid_capstyle="round")
            ax.scatter(pt(m) * 100, y, s=120, color=COLORS[m], edgecolor=BG, linewidth=2, zorder=3)
            ax.annotate(f"{pt(m)*100:.0f}%", xy=(pt(m) * 100, y + 0.33), ha="center", color=FG, fontsize=9.5,
                        fontweight="bold")
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(rows, color=FG, fontsize=11.5)
        ax.set_ylim(-0.6, len(rows) - 0.3)
        ax.set_xlim(0, None)
        ax.set_xlabel("Hit rate (%)", color=FG, fontsize=10.5)
        ax.set_title(title, color=FG, fontsize=13, loc="left", pad=10)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0, labelsize=10)
        ax.tick_params(axis="y", colors=FG)
        for sp in ax.spines.values():
            sp.set_visible(False)
    handles = [plt.Line2D([], [], color=SCHEME_STYLE[s][0], linewidth=4, label=f"95% interval, resampled {SCHEME_STYLE[s][1]}")
               for s in SCHEMES]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=10.5, labelcolor=FG)
    fig.text(0.05, 0.95, "How much do correlated shots widen the uncertainty?", color=FG, fontsize=20, fontweight="bold")
    fig.text(0.05, 0.91, "Same model and point estimates; only the bootstrap changes  ·  engagement = one pilot's shots at one "
             "target in one recording  ·  pilot = all of one shooter's shots with that missile", color=MUTED, fontsize=11)
    fig.subplots_adjust(top=0.84, bottom=0.12, left=0.1, right=0.97, wspace=0.3)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, facecolor=BG, dpi=150)
    plt.close(fig)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
