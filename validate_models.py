#!/usr/bin/env python3
"""Out-of-sample validation of the Pk models: log loss, Brier score, AUC and calibration.

Models (all "as fired", same pooled player-vs-player shots):
  old model      the earlier adjusted_pk.py model: missile + per-missile range & aspect + linear alt difference,
                 target alt, target speed (no shooter speed)
  main model     adjusted_pk.py now: the same + straight-line shooter launch speed
  interactions   + range x aspect, range x target speed, range x alt difference, target alt x target speed
  GAM            gam_pk.py: per-missile range curves, curves for altitude/speed terms (smoothing as chosen there)
Two cross-validation schemes: random 5-fold (x5 repeats) and grouped by shooting pilot (whole pilots held out).
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import adjusted_pk as ap
import gam_pk as gp
from compare_hits import load_all, MISSILES

SEED = 3
FOLDS, REPEATS = 5, 5
GAM_LAMBDA = (3, 300)
BG, FG, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e5e4e0"
MODEL_COLORS = {"old model": "#8a8f86", "main model": "#2d6cdf", "interactions": "#c2185b", "GAM": "#1f9e6d"}


def frame():
    cols = ["is_hit", "target_aspect_deg", ap.RANGE_COL, "shooter_pilot"] + [c for c, _, _ in gp.SHARED]
    parts = []
    for name, df in load_all().items():
        d = df[cols].copy()
        d["missile"] = name
        parts.append(d)
    df = pd.concat(parts, ignore_index=True).dropna(subset=[c for c in cols if c != "shooter_pilot"])
    df["shooter_pilot"] = df["shooter_pilot"].fillna("?")
    df["pilot"] = df["missile"] + "|" + df["shooter_pilot"]
    return df.reset_index(drop=True)


class Models:
    def __init__(self, df):
        self.spec = gp.Spec(df)
        self.centers = ap.make_centers(df)

    def _linear_extra(self, d, interactions):
        X, blocks = gp.design(d, self.spec, True, False)
        if not interactions:
            return X, blocks
        z = {c: (np.clip(d[c].to_numpy(), *self.spec.bounds[c]) - self.spec.center[c]) / self.spec.scale[c]
             for c in [ap.RANGE_COL, "target_alt_ft", "alt_delta_ft", "target_speed_kt"]}
        asp = (d["target_aspect_deg"].to_numpy() - 90.0) / 45.0
        extra = np.column_stack([z[ap.RANGE_COL] * asp, z[ap.RANGE_COL] * z["target_speed_kt"],
                                 z[ap.RANGE_COL] * z["alt_delta_ft"], z["target_alt_ft"] * z["target_speed_kt"]])
        blocks = blocks + [(X.shape[1], X.shape[1] + extra.shape[1], "lin")]
        return np.hstack([X, extra]), blocks

    def fit_predict(self, name, tr, te):
        ytr = tr["is_hit"].astype(float).to_numpy()
        if name in ("old model", "main model"):
            if name == "old model":  # shooter speed held at its mean = that column drops out
                tr = tr.assign(launch_mach=self.centers["launch_mach"])
                te = te.assign(launch_mach=self.centers["launch_mach"])
            beta = ap.fit_logit(ap.design(tr, self.centers, False), ytr)
            return gp.predict(beta, ap.design(te, self.centers, False))
        if name == "GAM":
            Xtr, bl = gp.design(tr, self.spec, False, False)
            beta, _ = gp.fit(Xtr, ytr, gp.penalty(bl, Xtr.shape[1], *GAM_LAMBDA))
            return gp.predict(beta, gp.design(te, self.spec, False, False)[0])
        inter = name == "interactions"
        Xtr, bl = self._linear_extra(tr, inter)
        beta, _ = gp.fit(Xtr, ytr, gp.penalty(bl, Xtr.shape[1], *GAM_LAMBDA))
        return gp.predict(beta, self._linear_extra(te, inter)[0])


def auc(y, p):
    r = pd.Series(p).rank(method="average").to_numpy()
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def calib_slope(y, p):
    """Logistic recalibration y ~ a + b*logit(p): slope 1 and intercept 0 mean well calibrated."""
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    X = np.column_stack([np.ones_like(lp), lp])
    beta, _ = gp.fit(X, y, np.zeros((2, 2)))
    return float(beta[1]), float(beta[0])


def scores(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    ll = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    slope, inter = calib_slope(y, p)
    return {"log loss": ll, "Brier": float(np.mean((p - y) ** 2)), "AUC": auc(y, p), "slope": slope, "intercept": inter}


def cross_val(df, models, names, grouped):
    rng = np.random.default_rng(SEED)
    y = df["is_hit"].astype(float).to_numpy()
    oof = {n: np.zeros((REPEATS, len(df))) for n in names}
    for rep in range(REPEATS):
        if grouped:
            pilots = df["pilot"].unique()
            pf = dict(zip(pilots, rng.integers(0, FOLDS, len(pilots))))
            fold = df["pilot"].map(pf).to_numpy()
        else:
            fold = rng.integers(0, FOLDS, len(df))
        for f in range(FOLDS):
            tr, te = df[fold != f], df[fold == f]
            if te.empty:
                continue
            for n in names:
                oof[n][rep, fold == f] = models.fit_predict(n, tr, te)
    per_rep = {n: [scores(y, oof[n][r]) for r in range(REPEATS)] for n in names}
    mean = {n: {k: float(np.mean([s[k] for s in per_rep[n]])) for k in per_rep[n][0]} for n in names}
    return mean, {n: oof[n].mean(axis=0) for n in names}


def main():
    df = frame()
    y = df["is_hit"].astype(float).to_numpy()
    models = Models(df)
    names = list(MODEL_COLORS)
    base_rate = y.mean()
    base = scores(y, np.full(len(y), base_rate))
    miss_rate = df.groupby("missile")["is_hit"].transform("mean").to_numpy()
    base_m = scores(y, miss_rate)
    print(f"{len(df)} shots, {int(y.sum())} hits, {df['pilot'].nunique()} pilot-missile groups\n")

    results = {}
    for grouped in (False, True):
        label = "grouped by pilot (unseen pilots)" if grouped else "random 5-fold x5"
        mean, oof = cross_val(df, models, names, grouped)
        results[grouped] = (mean, oof)
        print(f"=== Cross-validation, {label} ===")
        print(f"{'':<18}{'log loss':>10}{'Brier':>9}{'AUC':>8}{'calib slope':>13}{'calib intercept':>17}")
        print(f"{'(overall rate)':<18}{base['log loss']:>10.4f}{base['Brier']:>9.4f}{'0.500':>8}")
        print(f"{'(missile rate)':<18}{base_m['log loss']:>10.4f}{base_m['Brier']:>9.4f}{base_m['AUC']:>8.3f}   (in-sample, optimistic)")
        for n in names:
            s = mean[n]
            print(f"{n:<18}{s['log loss']:>10.4f}{s['Brier']:>9.4f}{s['AUC']:>8.3f}{s['slope']:>13.2f}{s['intercept']:>17.2f}")
        print()

    oof = results[False][1]
    print("=== Per-missile check (random CV): actual hit rate vs average predicted ===")
    print(f"{'':<15}{'shots':>6}{'actual':>9}" + "".join(f"{n:>17}" for n in names))
    for m in MISSILES:
        mask = (df["missile"] == m).to_numpy()
        print(f"{m:<15}{mask.sum():>6}{y[mask].mean()*100:>8.1f}%" + "".join(f"{oof[n][mask].mean()*100:>16.1f}%" for n in names))

    plot_calibration(df, y, results, names, "plots_compare/model_calibration.png")


def plot_calibration(df, y, results, names, out):
    fig, axes = plt.subplots(2, 2, figsize=(13, 12), facecolor=BG)
    mean_r, oof_r = results[False]
    mean_g, _ = results[True]
    edges = np.array([0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0])
    for ax, n in zip(axes.flat, names):
        ax.set_facecolor(BG)
        p = oof_r[n]
        c = MODEL_COLORS[n]
        ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
        idx = np.clip(np.digitize(p, edges) - 1, 0, len(edges) - 2)
        for b in range(len(edges) - 1):
            sel = idx == b
            k = int(sel.sum())
            if k < 5:
                continue
            obs, pred = y[sel].mean(), p[sel].mean()
            z = 1.96
            den = 1 + z * z / k
            mid = (obs + z * z / (2 * k)) / den
            half = z * np.sqrt(obs * (1 - obs) / k + z * z / (4 * k * k)) / den
            ax.plot([pred, pred], [(mid - half), (mid + half)], color=c, linewidth=1.8, alpha=0.7)
            ax.scatter(pred, obs, s=25 + k * 0.5, color=c, edgecolor=BG, linewidth=1.5, zorder=3)
            if pred >= 0.1:
                ax.annotate(f"n={k}", xy=(pred, obs), xytext=(7, -3), textcoords="offset points", color=MUTED, fontsize=8)
        ax.set_xlim(0, 0.9)
        ax.set_ylim(0, 0.9)
        ax.set_aspect("equal")
        ax.set_xlabel("Predicted hit probability", color=FG, fontsize=10)
        ax.set_ylabel("Actual hit rate", color=FG, fontsize=10)
        s, g = mean_r[n], mean_g[n]
        ax.set_title(n, color=c, fontsize=14, fontweight="bold", loc="left", pad=8)
        ax.text(0.02, 0.97, f"random CV:   Brier {s['Brier']:.4f}   AUC {s['AUC']:.3f}   slope {s['slope']:.2f}\n"
                f"unseen pilots: Brier {g['Brier']:.4f}   AUC {g['AUC']:.3f}   slope {g['slope']:.2f}",
                transform=ax.transAxes, va="top", color=FG, fontsize=9.5, family="monospace")
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0, labelsize=9)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v*100:.0f}%"))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v*100:.0f}%"))
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.text(0.05, 0.965, "Do the models' predicted hit chances come true?", color=FG, fontsize=20, fontweight="bold")
    fig.text(0.05, 0.942, "Out-of-sample predictions (random 5-fold CV, averaged over 5 repeats), grouped by predicted probability",
             color=MUTED, fontsize=10.5)
    fig.text(0.05, 0.925, "On the dashed line = predictions match reality  ·  bars = 95% interval  ·  slope < 1 = predictions too extreme",
             color=MUTED, fontsize=10.5)
    fig.subplots_adjust(top=0.885, bottom=0.05, left=0.07, right=0.97, hspace=0.25, wspace=0.18)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, facecolor=BG, dpi=150)
    plt.close(fig)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
