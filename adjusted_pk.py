#!/usr/bin/env python3
"""Pk per missile corrected for shot conditions, and optionally for how the target reacted.

Two pooled logistic regressions over the same player-vs-player shots:
  "as fired":             hit ~ missile + missile:aspect + missile:range + alt_delta + target_alt + target_speed
                                + shooter Mach
  "conditioned reaction": the above + target evaded + target used chaff
The conditioned-reaction number is the predicted Pk under standardised *observed* reactions. Evasion is partly caused by
the missile (warning time) and partly by unobserved things (awareness, skill), so it is not an "intrinsic" Pk.
Adjusted Pk = average prediction if that missile had fired every pooled shot.
Overlap Pk = the same, but only over shots inside every missile's own 5-95% range on every condition (no\nextrapolation). This is the headline number (adjusted_pk.png); the all-shots number is printed as a cross-check.
95% intervals: bootstrap stratified by missile (see cluster_bootstrap.py for pilot-clustered intervals).
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from compare_hits import load_all, MISSILES, COLORS
from evasion_pk import EVADING

RIDGE = 3.0  # chosen by cross-validation (validate_models.py): best log loss, calibration slope ~0.95
N_BOOT = 1000
SEED = 7

BG, FG, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e5e4e0"
EVADE_COLOR = "#6b5bb8"

# column, scale (one "unit" in the reported odds ratio), label
RANGE_COL, RANGE_SCALE = "range_at_launch_nmi", 5.0  # own slope per missile: they lose Pk with range very differently
SHARED = [
    ("alt_delta_ft", 5000.0, "Shooter above target  +5,000 ft"),
    ("target_alt_ft", 10000.0, "Target altitude  +10,000 ft"),
    ("target_speed_kt", 100.0, "Target speed  +100 kt"),
    ("launch_mach", 0.2, "Shooter speed at launch  +M0.2"),
]
EVASION = [("evading", "Target evaded (beam/drag/dive/chaff/maneuver)"), ("chaffed", "Target used chaff")]
ASPECT_SCALE = 45.0  # odds ratio per 45 deg toward head-on


def pooled_frame():
    frames = []
    for name, df in load_all().items():
        d = df[["is_hit", "target_aspect_deg", RANGE_COL, "evasion_class", "chaff_count",
                "file", "shooter_pilot", "target_oid"] + [c for c, _, _ in SHARED]].copy()
        d["missile"] = name
        frames.append(d)
    pooled = pd.concat(frames, ignore_index=True)
    n0 = len(pooled)
    pooled = pooled.dropna(subset=["target_aspect_deg", RANGE_COL] + [c for c, _, _ in SHARED])
    pooled = pooled[pooled["evasion_class"].notna() & (pooled["evasion_class"] != "unknown")]
    pooled = pooled.reset_index(drop=True)
    pooled["evading"] = pooled["evasion_class"].isin(EVADING).astype(float)
    pooled["chaffed"] = (pd.to_numeric(pooled["chaff_count"], errors="coerce").fillna(0) > 0).astype(float)
    return pooled, n0 - len(pooled)


def common_support(df):
    """Shots whose conditions lie inside every missile's own 5th-95th percentile range, on every condition."""
    cols = [RANGE_COL, "target_aspect_deg"] + [c for c, _, _ in SHARED]
    bounds = {}
    mask = np.ones(len(df), dtype=bool)
    for c in cols:
        q = df.groupby("missile")[c].quantile([0.05, 0.95]).unstack()
        lo, hi = q[0.05].max(), q[0.95].min()
        bounds[c] = (lo, hi)
        mask &= df[c].between(lo, hi).to_numpy()
    return mask, bounds


def make_centers(df):
    """Centring values, plus 1st-99th percentile caps so a few impossible readings (90 nmi R-27 shots,
    1,100+ kt targets) can't drive extreme predictions."""
    cols = [RANGE_COL] + [c for c, _, _ in SHARED]
    centers = {"aspect": 90.0, **{c: df[c].mean() for c in cols}}
    centers["bounds"] = {c: tuple(df[c].quantile([0.01, 0.99])) for c in cols}
    return centers


def design(df, centers, with_evasion, missile_override=None):
    miss = np.full(len(df), missile_override) if missile_override else df["missile"].to_numpy()

    def z(c, scale):
        return (np.clip(df[c].to_numpy(), *centers["bounds"][c]) - centers[c]) / scale

    cols = [(miss == m).astype(float) for m in MISSILES]
    asp = (df["target_aspect_deg"].to_numpy() - centers["aspect"]) / ASPECT_SCALE
    cols += [asp * (miss == m) for m in MISSILES]
    rng = z(RANGE_COL, RANGE_SCALE)
    cols += [rng * (miss == m) for m in MISSILES]
    cols += [z(c, scale) for c, scale, _ in SHARED]
    if with_evasion:
        cols += [df[c].to_numpy() for c, _ in EVASION]
    return np.column_stack(cols)


def fit_logit(X, y, ridge=RIDGE, iters=50):
    beta = np.zeros(X.shape[1])
    pen = np.full(X.shape[1], ridge)
    pen[:len(MISSILES)] = 0.0  # don't shrink the per-missile intercepts
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ beta)))
        w = p * (1 - p) + 1e-9
        grad = X.T @ (y - p) - pen * beta
        hess = (X * w[:, None]).T @ X + np.diag(pen)
        step = np.linalg.solve(hess, grad)
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return beta


def adjusted_pk(beta, df, centers, with_evasion):
    return {m: float(np.mean(1 / (1 + np.exp(-(design(df, centers, with_evasion, m) @ beta)))))
            for m in MISSILES}


def wilson(h, n, z=1.96):
    p = h / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half


def main():
    df, dropped = pooled_frame()
    y = df["is_hit"].astype(float).to_numpy()
    centers = make_centers(df)

    betas = {ev: fit_logit(design(df, centers, ev), y) for ev in (False, True)}
    adj = {ev: adjusted_pk(betas[ev], df, centers, ev) for ev in (False, True)}
    mask, bounds = common_support(df)
    ov = df[mask].reset_index(drop=True)
    adj_ov = adjusted_pk(betas[False], ov, centers, False)

    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(df["missile"].to_numpy() == m) for m in MISSILES]
    boot_adj = {ev: {m: [] for m in MISSILES} for ev in (False, True)}
    boot_ov = {m: [] for m in MISSILES}
    boot_beta, boot_beta_fired = [], []
    for _ in range(N_BOOT):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        b = df.iloc[idx].reset_index(drop=True)
        yb = b["is_hit"].astype(float).to_numpy()
        for ev in (False, True):
            bb = fit_logit(design(b, centers, ev), yb)
            (boot_beta if ev else boot_beta_fired).append(bb)
            for m, v in adjusted_pk(bb, b, centers, ev).items():
                boot_adj[ev][m].append(v)
            if not ev:
                for m, v in adjusted_pk(bb, ov, centers, False).items():
                    boot_ov[m].append(v)
    boot_beta = np.array(boot_beta)

    print("Common support (inside every missile's own 5-95% range):")
    for c, (lo, hi) in bounds.items():
        print(f"  {c:<22} {lo:>9.2f} to {hi:<9.2f}")
    print(f"  -> {len(ov)} of {len(df)} pooled shots ({len(ov)/len(df)*100:.0f}%); per missile: "
          + ", ".join(f"{m} {int((ov['missile'] == m).sum())}" for m in MISSILES) + "\n")

    curves = pk_vs_range(betas[False], boot_beta_fired, df, centers)

    print(f"Pooled shots used: {len(df)}  ({dropped} dropped for missing launch data or unknown target reaction)\n")
    print(f"{'':<15}{'raw Pk':>24}{'adjusted, as fired':>26}{'overlap, as fired':>26}{'conditioned reaction':>26}")
    rows = []
    for m in MISSILES:
        sub = df[df["missile"] == m]
        h, n = int(sub["is_hit"].sum()), len(sub)
        r_lo, r_hi = wilson(h, n)
        a1 = (adj[False][m], *np.percentile(boot_adj[False][m], [2.5, 97.5]))
        a2 = (adj[True][m], *np.percentile(boot_adj[True][m], [2.5, 97.5]))
        a3 = (adj_ov[m], *np.percentile(boot_ov[m], [2.5, 97.5]))
        rows.append((m, h, n, (h / n, r_lo, r_hi), a1, a3, a2))
        print(f"{m:<15}{h:>4}/{n:<4}{h/n*100:5.1f}% [{r_lo*100:4.1f}-{r_hi*100:4.1f}]"
              + "".join(f"{a[0]*100:12.1f}% [{a[1]*100:4.1f}-{a[2]*100:4.1f}]" for a in (a1, a3, a2)))

    k = len(MISSILES)
    effects = [(f"Aspect +45° toward head-on ({m})", k + i, COLORS[m]) for i, m in enumerate(MISSILES)]
    effects += [(f"Range +5 nmi ({m})", 2 * k + i, COLORS[m]) for i, m in enumerate(MISSILES)]
    effects += [(label, 3 * k + j, MUTED) for j, (_, _, label) in enumerate(SHARED)]
    effects += [(label, 3 * k + len(SHARED) + j, EVADE_COLOR) for j, (_, label) in enumerate(EVASION)]
    print("\nOdds ratios, conditioned-reaction model (1 = no effect, >1 = raises Pk)")
    eff_rows = []
    for label, col, color in effects:
        orr = np.exp(betas[True][col])
        lo, hi = np.exp(np.percentile(boot_beta[:, col], [2.5, 97.5]))
        eff_rows.append((label, orr, lo, hi, color))
        print(f"  {label:<48} {orr:5.2f}  [{lo:4.2f}-{hi:4.2f}]")

    print("\nShare of pooled shots fired from beyond each missile's own 95th-percentile range (extrapolation):")
    for m in MISSILES:
        p95 = df.loc[df["missile"] == m, "range_at_launch_nmi"].quantile(0.95)
        share = (df["range_at_launch_nmi"] > p95).mean()
        print(f"  {m:<12} p95 range {p95:4.1f} nmi  ->  {share*100:4.1f}% of pooled shots beyond it")

    plot(rows, ov, "plots_compare/adjusted_pk.png")
    plot_drivers(eff_rows, "plots_compare/pk_drivers.png")
    plot_range_curves(curves, df, "plots_compare/pk_vs_range.png")


RANGES = np.arange(1, 31)


def pk_vs_range(beta, boot_betas, df, centers):
    """Predicted Pk ('as fired' model) if every pooled shot were fired from range r, per missile."""
    out = {}
    for m in MISSILES:
        X_by_r = []
        for r in RANGES:
            d = df.copy()
            d[RANGE_COL] = r
            X_by_r.append(design(d, centers, False, m))
        point = np.array([np.mean(1 / (1 + np.exp(-(X @ beta)))) for X in X_by_r])
        boot = np.array([[np.mean(1 / (1 + np.exp(-(X @ bb)))) for X in X_by_r] for bb in boot_betas])
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        p95 = df.loc[df["missile"] == m, RANGE_COL].quantile(0.95)
        out[m] = (point, lo, hi, p95)
    print("\nPredicted Pk by launch range, 'as fired' (everything else as in the pooled shots):")
    print(f"{'nmi':>6}" + "".join(f"{m:>22}" for m in MISSILES))
    for r in (3, 5, 10, 15, 20, 25):
        i = int(np.flatnonzero(RANGES == r)[0])
        print(f"{r:>6}" + "".join(f"{out[m][0][i]*100:8.0f}% [{out[m][1][i]*100:3.0f}-{out[m][2][i]*100:3.0f}]"
                                   + ("*" if r > out[m][3] else " ") + "  " for m in MISSILES))
    print("  * = beyond that missile's own 95th-percentile launch range (extrapolated)")
    return out


def plot_range_curves(curves, df, out_path):
    fig, ax = plt.subplots(figsize=(13, 7.5), facecolor=BG)
    ax.set_facecolor(BG)
    bins = [0, 5, 10, 15, 20, 30]
    for m in MISSILES:
        point, lo, hi, p95 = curves[m]
        c = COLORS[m]
        inside = RANGES <= p95
        ax.fill_between(RANGES[inside], lo[inside] * 100, hi[inside] * 100, color=c, alpha=0.13, linewidth=0)
        ax.plot(RANGES[inside], point[inside] * 100, color=c, linewidth=2.6, solid_capstyle="round")
        sub = df[df["missile"] == m]
        g = sub.groupby(pd.cut(sub[RANGE_COL], bins, right=False), observed=False)["is_hit"]
        for (iv, n), h in zip(g.size().items(), g.sum()):
            if n >= 5:
                mid = (iv.left + min(iv.right, 30)) / 2
                ax.scatter(mid, h / n * 100, s=40 + n * 1.2, facecolor=BG, edgecolor=c, linewidth=1.6, zorder=3)
        last = int(np.flatnonzero(inside)[-1])
        ax.annotate(m, xy=(RANGES[last], point[last] * 100), xytext=(8, 0), textcoords="offset points",
                    va="center", color=c, fontsize=12, fontweight="bold")
    ax.set_xlim(0, 33)
    ax.set_ylim(0, 92)
    ax.set_xlabel("Launch range (nmi)", color=FG, fontsize=11)
    ax.set_ylabel("Hit rate (%)", color=FG, fontsize=11)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0, labelsize=10)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text(0.06, 0.95, "Pk by launch range", color=FG, fontsize=20, fontweight="bold")
    fig.text(0.06, 0.905, "Line = model prediction with all other shot conditions held equal, band = 95% interval, "
             "drawn out to each missile's usual (95th-percentile) launch range", color=MUTED, fontsize=10.5)
    fig.text(0.06, 0.875, "Circles = raw hit rate per 5 nmi band (size = number of shots)  ·  player vs player on Blue Flag",
             color=MUTED, fontsize=10.5)
    fig.subplots_adjust(top=0.83, bottom=0.1, left=0.07, right=0.93)
    fig.savefig(out_path, facecolor=BG, dpi=150)
    plt.close(fig)
    print(f"wrote {out_path}")


def plot(rows, ov, out_path):
    """Main chart: overlap Pk (like-for-like, no extrapolation) with raw Pk for reference."""
    fig, ax = plt.subplots(figsize=(13, 8), facecolor=BG)
    ax.set_facecolor(BG)
    for y, (m, h, n, raw, _, a3, _) in enumerate(reversed(rows)):
        c = COLORS[m]
        own = int((ov["missile"] == m).sum())
        ax.plot([raw[1] * 100, raw[2] * 100], [y - 0.17] * 2, color=MUTED, linewidth=1.4, alpha=0.5,
                solid_capstyle="round")
        ax.scatter(raw[0] * 100, y - 0.17, s=70, facecolor=BG, edgecolor=MUTED, linewidth=1.6, zorder=3)
        ax.plot([a3[1] * 100, a3[2] * 100], [y + 0.1] * 2, color=c, linewidth=3.4, solid_capstyle="round")
        ax.scatter(a3[0] * 100, y + 0.1, s=180, color=c, edgecolor=BG, linewidth=2, zorder=3)
        ax.text(1.02, y + 0.1, f"{a3[0]*100:.0f}%", transform=ax.get_yaxis_transform(), va="center",
                color=c, fontsize=16, fontweight="bold")
        ax.text(1.12, y + 0.1, f"raw {raw[0]*100:.0f}%  ({h}/{n})", transform=ax.get_yaxis_transform(),
                va="center", color=MUTED, fontsize=10.5)
        ax.text(1.12, y - 0.17, f"{own} of its shots in the zone", transform=ax.get_yaxis_transform(),
                va="center", color=MUTED if own >= 20 else "#b5402a", fontsize=10)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in reversed(rows)], color=FG, fontsize=12.5)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(0, 60)
    ax.set_xlabel("Hit rate (%)  ·  bars = 95% interval", color=FG, fontsize=10.5)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0, labelsize=10)
    ax.tick_params(axis="y", colors=FG)
    for sp in ax.spines.values():
        sp.set_visible(False)
    handles = [plt.Line2D([], [], marker="o", color=MUTED, markersize=11, linewidth=3.4,
                          label="like-for-like Pk (same shots for every missile)"),
               plt.Line2D([], [], marker="o", markerfacecolor=BG, markeredgecolor=MUTED, markeredgewidth=1.6,
                          color=MUTED, alpha=0.6, markersize=8, linewidth=1.4, label="raw Pk (each missile's own shots)")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.55, -0.1), ncol=2, frameon=False,
              fontsize=10.5, labelcolor=FG)
    fig.text(0.04, 0.95, "Pk per missile, like for like", color=FG, fontsize=20, fontweight="bold")
    fig.text(0.04, 0.905, f"Predicted hit rate if every missile fired the same {len(ov)} shots: the ones inside every missile's "
             "normal envelope (3–12 nmi, ordinary speeds and altitudes)", color=MUTED, fontsize=11)
    fig.text(0.04, 0.875, "No extrapolation to shots a missile never takes  ·  for longer ranges see pk_vs_range.png  ·  "
             "player vs player on Blue Flag", color=MUTED, fontsize=11)
    fig.subplots_adjust(top=0.82, bottom=0.15, left=0.13, right=0.72)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, facecolor=BG, dpi=150)
    plt.close(fig)
    print(f"\nwrote {out_path}")


def plot_drivers(eff_rows, out_path):
    fig, ax = plt.subplots(figsize=(12, 9), facecolor=BG)
    ax.set_facecolor(BG)
    for y, (label, orr, lo, hi, color) in enumerate(reversed(eff_rows)):
        ax.plot([lo, hi], [y, y], color=color, linewidth=2.4, solid_capstyle="round", alpha=0.9)
        ax.scatter(orr, y, s=110, color=color, edgecolor=BG, linewidth=2, zorder=3)
        ax.annotate(f"×{orr:.2f}", xy=(hi, y), xytext=(6, 0), textcoords="offset points",
                    va="center", color=FG, fontsize=9.5)
    ax.axvline(1, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
    ax.set_xscale("log")
    ax.set_yticks(range(len(eff_rows)))
    ax.set_yticklabels([e[0] for e in reversed(eff_rows)], color=FG, fontsize=10)
    ticks = [0.1, 0.25, 0.5, 1, 2, 4]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlim(min(0.5, min(e[2] for e in eff_rows) * 0.8), max(2, max(e[3] for e in eff_rows) * 1.8))
    ax.set_xlabel("Odds ratio for a hit  (1 = no effect, left = lowers Pk, right = raises it)", color=FG, fontsize=10.5)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0, labelsize=9.5)
    ax.tick_params(axis="y", colors=FG)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.text(0.04, 0.955, "What raises or lowers the chance of a hit", color=FG, fontsize=20, fontweight="bold")
    fig.text(0.04, 0.92, "Odds ratios from the conditioned-reaction model (includes target evasion and chaff)  ·  "
             "bars = 95% interval", color=MUTED, fontsize=11)
    fig.subplots_adjust(top=0.88, bottom=0.08, left=0.34, right=0.95)
    fig.savefig(out_path, facecolor=BG, dpi=150)
    plt.close(fig)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
