#!/usr/bin/env python3
"""Logistic GAM for Pk: nonlinear (penalised spline) effects for range, altitude and speed.

hit ~ missile + missile:aspect (linear)
      + s(range) per missile
      + s(target altitude) + s(shooter-above-target) + s(target speed) + s(shooter Mach)   [shared]
      (+ target evaded + target used chaff, in the "conditioned reaction" version)

Splines are cubic P-splines (B-spline basis + second-difference penalty, Eilers & Marx), fitted by penalised
IRLS in numpy. Two smoothing parameters (range smooths, other smooths) are chosen by 5-fold cross-validated
log loss. The same model with straight lines in place of the splines is scored the same way, to check whether
the curves actually predict better. Adjusted Pk = average prediction if a missile fired every pooled shot.
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from compare_hits import load_all, MISSILES, COLORS
from evasion_pk import EVADING

SEED = 7
N_BOOT = 500
N_SEG, DEG = 5, 3                  # 8 basis functions per smooth
RIDGE_LIN, RIDGE_SMOOTH = 1.0, 1e-4
LAMBDA_GRID = [0.3, 3, 30, 300]
BG, FG, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e5e4e0"

RANGE = "range_at_launch_nmi"
SHARED = [  # column, label, unit
    ("target_alt_ft", "Target altitude", "ft"),
    ("alt_delta_ft", "Shooter above target", "ft"),
    ("target_speed_kt", "Target speed", "kt"),
    ("launch_mach", "Shooter speed at launch", "Mach"),
]


def pooled_frame():
    frames = []
    for name, df in load_all().items():
        cols = ["is_hit", "target_aspect_deg", RANGE, "evasion_class", "chaff_count"] + [c for c, _, _ in SHARED]
        d = df[cols].copy()
        d["missile"] = name
        frames.append(d)
    p = pd.concat(frames, ignore_index=True)
    n0 = len(p)
    p = p.dropna(subset=["target_aspect_deg", RANGE] + [c for c, _, _ in SHARED])
    p = p[p["evasion_class"].notna() & (p["evasion_class"] != "unknown")].reset_index(drop=True)
    p["evading"] = p["evasion_class"].isin(EVADING).astype(float)
    p["chaffed"] = (pd.to_numeric(p["chaff_count"], errors="coerce").fillna(0) > 0).astype(float)
    return p, n0 - len(p)


def bspline(x, lo, hi):
    x = np.clip(np.asarray(x, dtype=float), lo, hi)
    dx = (hi - lo) / N_SEG
    t = lo + dx * np.arange(-DEG, N_SEG + DEG + 1)
    B = ((x[:, None] >= t[None, :-1]) & (x[:, None] < t[None, 1:])).astype(float)
    for d in range(1, DEG + 1):
        left = (x[:, None] - t[None, :-(d + 1)]) / (t[d:-1] - t[:-(d + 1)])
        right = (t[None, d + 1:] - x[:, None]) / (t[d + 1:] - t[1:-d])
        B = left * B[:, :-1] + right * B[:, 1:]
    return B  # N_SEG + DEG columns


class Spec:
    """Fixed basis bounds and scaling, computed once on the full pooled data."""

    def __init__(self, df):
        self.bounds = {RANGE: (0.0, 40.0)}
        for c, _, _ in SHARED:
            lo, hi = df[c].quantile([0.01, 0.99])
            self.bounds[c] = (float(lo), float(hi))
        self.center = {c: df[c].median() for c in [RANGE] + [c for c, _, _ in SHARED]}
        self.scale = {c: (self.bounds[c][1] - self.bounds[c][0]) / 4 for c in self.bounds}


def design(df, spec, linear, with_evasion, missile_override=None):
    """Returns X and a list of penalty blocks (start, stop, kind) where kind is 'range', 'other' or 'lin'."""
    miss = np.full(len(df), missile_override) if missile_override else df["missile"].to_numpy()
    cols, blocks = [], []

    def add(mat, kind):
        start = sum(c.shape[1] for c in cols)
        cols.append(mat)
        blocks.append((start, start + mat.shape[1], kind))

    add(np.column_stack([(miss == m).astype(float) for m in MISSILES]), "free")
    asp = (df["target_aspect_deg"].to_numpy() - 90.0) / 45.0
    add(np.column_stack([asp * (miss == m) for m in MISSILES]), "lin")

    def term(c):
        if linear:
            v = np.clip(df[c].to_numpy(), *spec.bounds[c])
            return ((v - spec.center[c]) / spec.scale[c])[:, None]
        return bspline(df[c].to_numpy(), *spec.bounds[c])

    r = term(RANGE)
    for m in MISSILES:
        add(r * (miss == m)[:, None], "lin" if linear else "range")
    for c, _, _ in SHARED:
        add(term(c), "lin" if linear else "other")
    if with_evasion:
        add(df[["evading", "chaffed"]].to_numpy(), "lin")
    return np.hstack(cols), blocks


def penalty(blocks, p, lam_range, lam_other):
    S = np.zeros((p, p))
    for a, b, kind in blocks:
        k = b - a
        if kind == "lin":
            S[a:b, a:b] = np.eye(k) * RIDGE_LIN
        elif kind in ("range", "other"):
            D = np.diff(np.eye(k), 2, axis=0)
            lam = lam_range if kind == "range" else lam_other
            S[a:b, a:b] = lam * D.T @ D + np.eye(k) * RIDGE_SMOOTH
    return S


def fit(X, y, S, iters=60):
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))
        w = p * (1 - p) + 1e-9
        H = (X * w[:, None]).T @ X + S
        step = np.linalg.solve(H, X.T @ (y - p) - S @ beta)
        beta += step
        if np.max(np.abs(step)) < 1e-7:
            break
    return beta, H


def predict(beta, X):
    return 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))


def cv_logloss(df, spec, linear, with_evasion, lam_r, lam_o, folds=5):
    rng = np.random.default_rng(SEED)
    fold = rng.integers(0, folds, len(df))
    y = df["is_hit"].astype(float).to_numpy()
    X, blocks = design(df, spec, linear, with_evasion)
    S = penalty(blocks, X.shape[1], lam_r, lam_o)
    ll, brier = [], []
    for f in range(folds):
        tr, te = fold != f, fold == f
        beta, _ = fit(X[tr], y[tr], S)
        p = np.clip(predict(beta, X[te]), 1e-6, 1 - 1e-6)
        ll.append(-np.mean(y[te] * np.log(p) + (1 - y[te]) * np.log(1 - p)))
        brier.append(np.mean((p - y[te]) ** 2))
    return float(np.mean(ll)), float(np.mean(brier))


def adjusted(beta, df, spec, linear, with_evasion):
    return {m: float(predict(beta, design(df, spec, linear, with_evasion, m)[0]).mean()) for m in MISSILES}


def main():
    df, dropped = pooled_frame()
    spec = Spec(df)
    y = df["is_hit"].astype(float).to_numpy()
    print(f"Pooled shots: {len(df)}  ({dropped} dropped for missing launch data or unknown target reaction)")

    best = min(((lr, lo) for lr in LAMBDA_GRID for lo in LAMBDA_GRID),
               key=lambda l: cv_logloss(df, spec, False, False, *l)[0])
    print(f"Smoothing chosen by 5-fold CV: lambda_range={best[0]}, lambda_other={best[1]}")

    base_ll = -np.mean(y * np.log(y.mean()) + (1 - y) * np.log(1 - y.mean()))
    print(f"\nCross-validated fit (lower = better; predicting every shot at the overall rate gives log loss {base_ll:.4f})")
    scores = {}
    for name, linear in [("straight lines", True), ("GAM (curves)", False)]:
        for ev in (False, True):
            ll, br = cv_logloss(df, spec, linear, ev, *best)
            scores[(linear, ev)] = ll
            print(f"  {name:<15} {'cond. reaction' if ev else 'as fired':<14} log loss {ll:.4f}   Brier {br:.4f}")

    fits = {}
    for ev in (False, True):
        X, blocks = design(df, spec, False, ev)
        S = penalty(blocks, X.shape[1], *best)
        beta, H = fit(X, y, S)
        w = predict(beta, X) * (1 - predict(beta, X))
        F = np.linalg.solve(H, (X * w[:, None]).T @ X)
        fits[ev] = (beta, blocks, F)
    beta0, blocks0, F0 = fits[False]
    edf = {}
    names = ["missile"] + ["aspect"] + [f"s(range) {m}" for m in MISSILES] + [f"s({c})" for c, _, _ in SHARED]
    for (a, b, _), nm in zip(blocks0, names):
        edf[nm] = float(np.trace(F0[a:b, a:b]))
    print("\nEffective degrees of freedom per smooth (1 ≈ straight line, more = more bend):")
    for nm, v in edf.items():
        if nm.startswith("s("):
            print(f"  {nm:<32} {v:4.1f}")

    lin_fit = {ev: fit(*(lambda Xb: (Xb[0], y, penalty(Xb[1], Xb[0].shape[1], *best)))(design(df, spec, True, ev)))[0]
               for ev in (False, True)}

    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(df["missile"].to_numpy() == m) for m in MISSILES]
    boot = {ev: {m: [] for m in MISSILES} for ev in (False, True)}
    ranges = np.arange(1, 31)
    curve_boot = {m: [] for m in MISSILES}
    xs = {c: np.linspace(*spec.bounds[c], 60) for c, _, _ in SHARED}
    eff_boot = {c: [] for c, _, _ in SHARED}

    def range_curve(beta, d, m):
        out = []
        for r in ranges:
            dd = d.copy()
            dd[RANGE] = r
            out.append(predict(beta, design(dd, spec, False, False, m)[0]).mean())
        return np.array(out)

    def shared_effect(beta, blocks, c):
        i = 2 + len(MISSILES) + [s[0] for s in SHARED].index(c)
        a, b, _ = blocks[i]
        f = bspline(xs[c], *spec.bounds[c]) @ beta[a:b]
        f0 = bspline(np.array([spec.center[c]]), *spec.bounds[c]) @ beta[a:b]
        return np.exp(f - f0)

    for _ in range(N_BOOT):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        b = df.iloc[idx].reset_index(drop=True)
        yb = b["is_hit"].astype(float).to_numpy()
        for ev in (False, True):
            Xb, bl = design(b, spec, False, ev)
            bb, _ = fit(Xb, yb, penalty(bl, Xb.shape[1], *best))
            for m, v in adjusted(bb, b, spec, False, ev).items():
                boot[ev][m].append(v)
            if not ev:
                for m in MISSILES:
                    curve_boot[m].append(range_curve(bb, df, m))
                for c, _, _ in SHARED:
                    eff_boot[c].append(shared_effect(bb, bl, c))

    print(f"\n{'':<15}{'raw':>16}{'linear, as fired':>20}{'GAM, as fired':>26}{'GAM, cond. reaction':>26}")
    rows = []
    for m in MISSILES:
        sub = df[df["missile"] == m]
        h, n = int(sub["is_hit"].sum()), len(sub)
        lin = adjusted(lin_fit[False], df, spec, True, False)[m]
        g1 = (adjusted(fits[False][0], df, spec, False, False)[m], *np.percentile(boot[False][m], [2.5, 97.5]))
        g2 = (adjusted(fits[True][0], df, spec, False, True)[m], *np.percentile(boot[True][m], [2.5, 97.5]))
        rows.append((m, h, n, lin, g1, g2))
        print(f"{m:<15}{h:>5}/{n:<4} {h/n*100:5.1f}%{lin*100:14.1f}%{g1[0]*100:14.1f}% [{g1[1]*100:4.1f}-{g1[2]*100:4.1f}]"
              f"{g2[0]*100:14.1f}% [{g2[1]*100:4.1f}-{g2[2]*100:4.1f}]")

    curves = {}
    print("\nGAM predicted Pk by launch range ('as fired', everything else as in the pooled shots); * = beyond that missile's p95 range")
    print(f"{'nmi':>5}" + "".join(f"{m:>16}" for m in MISSILES))
    for m in MISSILES:
        point = range_curve(fits[False][0], df, m)
        lo, hi = np.percentile(np.array(curve_boot[m]), [2.5, 97.5], axis=0)
        curves[m] = (point, lo, hi, df.loc[df["missile"] == m, RANGE].quantile(0.95))
    for r in (3, 5, 10, 15, 20, 25):
        i = r - 1
        print(f"{r:>5}" + "".join(f"{curves[m][0][i]*100:13.0f}%" + ("*" if r > curves[m][3] else " ") + "  " for m in MISSILES))

    effects = {}
    for c, label, unit in SHARED:
        point = shared_effect(fits[False][0], fits[False][1], c)
        lo, hi = np.percentile(np.array(eff_boot[c]), [2.5, 97.5], axis=0)
        effects[c] = (point, lo, hi)

    plot_summary(rows, scores, best, len(df), "plots_compare/gam_pk.png")
    plot_range(curves, ranges, df, "plots_compare/gam_pk_vs_range.png")
    plot_effects(effects, xs, df, spec, "plots_compare/gam_effects.png")


def style(ax):
    ax.set_facecolor(BG)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0, labelsize=10)
    for s in ax.spines.values():
        s.set_visible(False)


def plot_summary(rows, scores, best, n, out):
    fig, ax = plt.subplots(figsize=(13, 8), facecolor=BG)
    style(ax)
    ax.grid(axis="y", visible=False)
    for y, (m, h, k, lin, g1, g2) in enumerate(reversed(rows)):
        c = COLORS[m]
        ax.scatter(h / k * 100, y + 0.22, s=80, facecolor=BG, edgecolor=MUTED, linewidth=1.6, zorder=3)
        ax.annotate(f"raw {h/k*100:.0f}%", xy=(h / k * 100, y + 0.22), xytext=(8, 0), textcoords="offset points",
                    va="center", color=MUTED, fontsize=9.5)
        ax.scatter(lin * 100, y, s=80, marker="s", facecolor=BG, edgecolor=c, linewidth=1.8, zorder=3)
        ax.annotate(f"straight-line model {lin*100:.0f}%", xy=(lin * 100, y), xytext=(8, 0), textcoords="offset points",
                    va="center", color=FG, fontsize=9.5)
        ax.plot([g1[1] * 100, g1[2] * 100], [y - 0.22] * 2, color=c, linewidth=2.6, solid_capstyle="round")
        ax.scatter(g1[0] * 100, y - 0.22, s=130, color=c, edgecolor=BG, linewidth=2, zorder=3)
        ax.annotate(f"GAM {g1[0]*100:.0f}%  (conditioned reaction {g2[0]*100:.0f}%)", xy=(g1[2] * 100, y - 0.22),
                    xytext=(8, 0), textcoords="offset points", va="center", color=FG, fontsize=10, fontweight="bold")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in reversed(rows)], color=FG, fontsize=12)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(0, 75)
    ax.set_xlabel("Hit rate (%)  ·  bar = 95% interval of the GAM, 'as fired'", color=FG, fontsize=10.5)
    gain = scores[(True, False)] - scores[(False, False)]
    fig.text(0.06, 0.94, "Adjusted Pk with nonlinear effects (GAM)", color=FG, fontsize=20, fontweight="bold")
    fig.text(0.06, 0.9, f"Predicted hit rate if each missile had fired all {n} pooled player-vs-player shots  ·  curves for range "
             "(per missile), altitudes and speeds", color=MUTED, fontsize=11)
    fig.text(0.06, 0.87, f"Cross-validated log loss: GAM {scores[(False, False)]:.4f} vs straight lines {scores[(True, False)]:.4f} "
             f"({'GAM better' if gain > 0 else 'straight lines better'} by {abs(gain):.4f})  ·  smoothing λ = {best[0]} (range), {best[1]} (others)",
             color=MUTED, fontsize=11)
    fig.subplots_adjust(top=0.83, bottom=0.09, left=0.11, right=0.97)
    fig.savefig(out, facecolor=BG, dpi=150)
    plt.close(fig)
    print(f"\nwrote {out}")


def plot_range(curves, ranges, df, out):
    fig, ax = plt.subplots(figsize=(13, 7.5), facecolor=BG)
    style(ax)
    bins = [0, 5, 10, 15, 20, 30]
    ends = {}
    for m in MISSILES:
        point, _, _, p95 = curves[m]
        last = int(np.flatnonzero(ranges <= p95)[-1])
        ends[m] = [ranges[last], point[last] * 100]
    order = sorted(MISSILES, key=lambda m: ends[m][1])
    for a, b in zip(order, order[1:]):  # keep end labels at least 3.5 points apart when they end near each other
        if abs(ends[a][0] - ends[b][0]) < 6 and ends[b][1] - ends[a][1] < 3.5:
            ends[b][1] = ends[a][1] + 3.5
    for m in MISSILES:
        point, lo, hi, p95 = curves[m]
        c = COLORS[m]
        inside = ranges <= p95
        ax.fill_between(ranges[inside], lo[inside] * 100, hi[inside] * 100, color=c, alpha=0.13, linewidth=0)
        ax.plot(ranges[inside], point[inside] * 100, color=c, linewidth=2.6)
        sub = df[df["missile"] == m]
        g = sub.groupby(pd.cut(sub[RANGE], bins, right=False), observed=False)["is_hit"]
        for (iv, n), h in zip(g.size().items(), g.sum()):
            if n >= 5:
                ax.scatter((iv.left + min(iv.right, 30)) / 2, h / n * 100, s=40 + n * 1.2, facecolor=BG,
                           edgecolor=c, linewidth=1.6, zorder=3)
        ax.annotate(m, xy=tuple(ends[m]), xytext=(8, 0), textcoords="offset points",
                    va="center", color=c, fontsize=11.5, fontweight="bold")
    ax.set_xlim(0, 36)
    ax.set_ylim(0, 92)
    ax.set_xlabel("Launch range (nmi)", color=FG, fontsize=11)
    ax.set_ylabel("Hit rate (%)", color=FG, fontsize=11)
    fig.text(0.06, 0.95, "Pk by launch range — GAM", color=FG, fontsize=20, fontweight="bold")
    fig.text(0.06, 0.905, "Line = GAM prediction (curved range effect per missile), everything else held equal, band = 95% interval, "
             "drawn to each missile's 95th-percentile range", color=MUTED, fontsize=10.5)
    fig.text(0.06, 0.875, "Circles = raw hit rate per 5 nmi band (size = shots)  ·  player vs player on Blue Flag",
             color=MUTED, fontsize=10.5)
    fig.subplots_adjust(top=0.83, bottom=0.1, left=0.07, right=0.93)
    fig.savefig(out, facecolor=BG, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def plot_effects(effects, xs, df, spec, out):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), facecolor=BG)
    for ax, (c, label, unit) in zip(axes.flat, SHARED):
        style(ax)
        point, lo, hi = effects[c]
        x = xs[c]
        ax.fill_between(x, lo, hi, color="#6b5bb8", alpha=0.15, linewidth=0)
        ax.plot(x, point, color="#6b5bb8", linewidth=2.6)
        ax.axhline(1, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
        v = df[c].clip(*spec.bounds[c])
        ax.plot(v, np.full(len(v), 0.0), "|", color=MUTED, alpha=0.25, markersize=10, transform=ax.get_xaxis_transform())
        ax.set_yscale("log")
        ticks = [0.25, 0.5, 1, 2, 4]
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"×{t:g}" for t in ticks])
        ax.yaxis.set_minor_locator(plt.NullLocator())
        ax.set_ylim(0.2, 5)
        if unit == "Mach":
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda t, _: f"M{t:.1f}"))
        else:
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda t, _: f"{t:,.0f}"))
        ax.set_title(f"{label}  ({unit})", color=FG, fontsize=12.5, loc="left", pad=8)
        ax.set_ylabel("odds of a hit vs typical", color=MUTED, fontsize=9.5)
    fig.text(0.05, 0.955, "How altitude and speed change the odds of a hit (GAM)", color=FG, fontsize=19, fontweight="bold")
    fig.text(0.05, 0.92, "Shared curve for all missiles, relative to the median shot (×1 = no change)  ·  band = 95% interval  ·  "
             "ticks along the bottom = where the shots are", color=MUTED, fontsize=11)
    fig.subplots_adjust(top=0.86, bottom=0.07, left=0.07, right=0.97, hspace=0.38, wspace=0.18)
    fig.savefig(out, facecolor=BG, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
