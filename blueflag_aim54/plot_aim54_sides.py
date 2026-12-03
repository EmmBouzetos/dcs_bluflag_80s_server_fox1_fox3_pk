"""All AIM-54 launches split by the side that fired them (missile colour in Tacview)."""
import os

import pandas as pd
import matplotlib.pyplot as plt

BG, FG, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e5e4e0"
ACCENT = "#1f9e6d"
SIDES = [("Blue", "#2d6cdf"), ("Red", "#c8414b"), ("Green", "#8a8f86")]

df = pd.read_csv("output/launches.csv")
counts = df["shot_color"].value_counts()
total = len(df)

fig, ax = plt.subplots(figsize=(12, 3.6), facecolor=BG)
ax.set_facecolor(BG)
left = 0.0
for side, color in SIDES:
    if side not in counts:
        continue
    v = int(counts[side])
    pct = v / total * 100
    ax.barh(0, pct, left=left, color=color, height=0.6, edgecolor=BG, linewidth=2)
    label = f"{side}\n{v}  ({pct:.0f}%)"
    if pct >= 8:
        ax.text(left + pct / 2, 0, label, ha="center", va="center", color="#ffffff", fontsize=13, fontweight="bold")
    else:
        ax.annotate(label, xy=(left + pct, 0.3), xytext=(0, 8), textcoords="offset points",
                    ha="right", va="bottom", color=FG, fontsize=11, fontweight="bold")
    left += pct
ax.set_xlim(0, 100)
ax.set_ylim(-0.5, 0.75)
ax.set_yticks([])
ax.set_xticks(range(0, 101, 10))
ax.set_xticklabels([f"{t}%" for t in range(0, 101, 10)])
ax.tick_params(colors=MUTED, length=0, labelsize=10)
for s in ax.spines.values():
    s.set_visible(False)

fig.text(0.04, 0.88, "AIM-54 launches by side", color=FG, fontsize=20, fontweight="bold")
fig.text(0.97, 0.88, "AIM-54", ha="right", color=ACCENT, fontsize=20, fontweight="bold")
fig.text(0.04, 0.76, f"All {total} launches in the Blue Flag recordings, any target  ·  side = coalition that fired it",
         color=MUTED, fontsize=11.5)
fig.subplots_adjust(top=0.68, bottom=0.12, left=0.04, right=0.97)
os.makedirs("plots_aim54", exist_ok=True)
fig.savefig("plots_aim54/launches_by_side.png", facecolor=BG, dpi=150)
print("wrote plots_aim54/launches_by_side.png")
