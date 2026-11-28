"""
plot_fig1_configs_geometry.py

Figure 1 — Experimental design: four planting configurations.
Layout: 2 columns × 2 rows.
  Row 1: Config A (col 1), Config B (col 2)
  Row 2: Config C (col 1), Config D (col 2)

Tube geometry (longitudinal section + azimuth cross-section) is in
plot_figS1_tube_geometry.py → Figure S1.

Run from project root:
  python3 publication/scripts/plot_fig1_configs_geometry.py
Output: publication/figures/fig1_configs_geometry.png
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT       = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
FIG_OUT    = os.path.join(ROOT, "publication", "figures", "fig1_configs_geometry.png")
SBI_CFG    = os.path.join(ROOT, "sbi", "configs")

CONFIGS = ["A", "B2", "C", "D2"]
CONFIG_LABELS = {
    "A":  "Config A\n(32 plants, within-row spacing 12.5 cm)",
    "B2": "Config B\n(32 plants, within-row spacing 6.25 cm)",
    "C":  "Config C\n(40 plants, within-row spacing 8.0 cm)",
    "D2": "Config D\n(50 plants, within-row spacing 4.0 cm)",
}

TUBE_C  = "#CC2222"
SURF_C  = "#5A8C5A"
BOX_BG  = "#F7F5F0"
PLANT_C = "#22AA22"
PBC_X_C = "#4488CC"
PBC_Y_C = "#CC8833"
sqrt2   = np.sqrt(2)

def load_env(cfg):
    with open(os.path.join(SBI_CFG, f"Parameter_SBI_env_{cfg}.json")) as f:
        return json.load(f)

envs = {cfg: load_env(cfg) for cfg in CONFIGS}

# ── Figure layout: 2 cols × 3 rows ────────────────────────────────────────────

fig = plt.figure(figsize=(14, 13))

gs_plans = fig.add_gridspec(2, 2,
    left=0.09, right=0.96,
    top=0.96, bottom=0.06,
    wspace=0.32, hspace=0.45)

plan_positions = [(0, 0), (0, 1), (1, 0), (1, 1)]
axes_top = [fig.add_subplot(gs_plans[r, c]) for r, c in plan_positions]

# ── Shared plan-view function ─────────────────────────────────────────────────

def draw_plan_view(ax, env):
    plants   = env["planting"]["plants"]
    tube     = env["minirhizotron"]
    D_actual = env["rhizobox"]["D"]
    D_disp   = D_actual
    W        = 100.0

    tube_x   = tube["tube_origin_cm"][0]
    tube_y0  = tube["tube_origin_cm"][1]
    tube_len = tube["tube_length_cm"]
    stations = tube["station_positions_cm"]
    tube_y1  = tube_y0 + tube_len / sqrt2

    ax.set_xlim(0, W)
    ax.set_ylim(0, D_disp)
    ax.set_aspect("equal")
    ax.set_facecolor("white")

    for xb in [0, W]:
        ax.axvline(xb, color=PBC_X_C, lw=0.9, ls="--", alpha=0.65, zorder=1)
    for yb in [0, D_disp]:
        ax.axhline(yb, color=PBC_Y_C, lw=0.9, ls="--", alpha=0.65, zorder=1)

    xs = [p["pos_cm"][0] for p in plants]
    ys = [p["pos_cm"][1] for p in plants]
    ax.plot(xs, ys, "o", ms=8, color=PLANT_C, zorder=3,
            markeredgewidth=0.5, markeredgecolor="#1A5A1A", linestyle="None")

    ax.plot([tube_x, tube_x], [tube_y0, tube_y1], color=TUBE_C, lw=2.0, zorder=4)
    for dx in [-3.0, 3.0]:
        ax.plot([tube_x + dx, tube_x + dx], [tube_y0, tube_y1],
                color=TUBE_C, lw=0.8, ls="--", alpha=0.45, zorder=3)
    ax.annotate("", xy=(tube_x, tube_y0 + 16), xytext=(tube_x, tube_y0 + 2),
                arrowprops=dict(arrowstyle="-|>", color=TUBE_C, lw=1.5,
                                mutation_scale=11))

    for s_cm in stations:
        sy = tube_y0 + s_cm / sqrt2
        if 0 <= sy <= D_disp:
            ax.plot([tube_x - 2.2, tube_x + 2.2], [sy, sy],
                    color=TUBE_C, lw=1.0, zorder=5)

    left_cols = [p["pos_cm"][0] for p in plants if p["pos_cm"][0] < tube_x]
    if left_cols:
        nearest_x = max(left_cols)
        dist = tube_x - nearest_x
        mid_y = tube_y0 + 8
        ax.annotate("", xy=(tube_x, mid_y), xytext=(nearest_x, mid_y),
                    arrowprops=dict(arrowstyle="<->", color="#555555", lw=0.8))
        ax.text((nearest_x + tube_x) / 2, mid_y + 2.2,
                f"{dist:.1f} cm", ha="center", va="bottom",
                fontsize=13, color="#444444")

    ax.set_xlabel("x — cross-row (cm)", fontsize=17, labelpad=4)
    ax.set_ylabel("y — along-row (cm)", fontsize=17, labelpad=4)
    ax.tick_params(labelsize=15)
    ax.set_xticks([0, 25, 50, 75, 100])
    step = 20 if D_disp <= 80 else 25
    ax.set_yticks(list(range(0, int(D_disp) + 1, step)))
    for sp in ax.spines.values():
        sp.set_linewidth(0.8)

# ── Rows 1–2: plan views ──────────────────────────────────────────────────────

for ax, cfg in zip(axes_top, CONFIGS):
    draw_plan_view(ax, envs[cfg])
    ax.set_title(CONFIG_LABELS[cfg], fontsize=17, fontweight="bold", pad=14)

# ── Save ─────────────────────────────────────────────────────────────────────

os.makedirs(os.path.dirname(FIG_OUT), exist_ok=True)
fig.savefig(FIG_OUT, dpi=180, bbox_inches="tight", facecolor="white")
print(f"Saved → {FIG_OUT}")
