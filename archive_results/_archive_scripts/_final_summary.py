#!/usr/bin/env python
# -*- coding: utf-8 -*-
import json, os, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')

BASE = r"e:\TITS修改\论文二1007"
AREA_IDS = [
    "area_001_slope_25.18_aspvar_84.13",
    "area_002_slope_26.50_aspvar_124.39",
    "area_003_slope_37.15_aspvar_43.68",
    "area_004_slope_25.14_aspvar_103.62",
    "area_005_slope_25.32_aspvar_64.45",
    "area_006_slope_20.20_aspvar_45.36",
]
AREA_LABELS = ["001", "002", "003", "004", "005", "006"]
J2WH = 1.0 / 3600.0

RESULT_PATHS = {
    "M1": os.path.join(BASE, "results_1m", "m1_multiobj_tsp", "m1_multiobj_tsp"),
    "M4": os.path.join(BASE, "results_1m", "m4_kmeans_tsp",   "m4_kmeans_tsp"),
    "M3": os.path.join(BASE, "results_1m", "m3_spatial_tsp",  "m3_spatial_tsp"),
}
COLORS = {"M1": "#00e5ff", "M4": "#ff6b35", "M3": "#a78bfa"}

# ---- Collect ----------------------------------------------------------------
all_data = {}
print("=" * 72)
print(f"{'Area':<36} {'M1 Wh':>10} {'M4 Wh':>10} {'M3 Wh':>10}")
print("-" * 72)

for method, rdir in RESULT_PATHS.items():
    all_data[method] = {"totals": [], "maxs": [], "cvs": [], "per_area": {}}
    for aid in AREA_IDS:
        f = os.path.join(rdir, aid, "summary.json")
        if os.path.exists(f):
            d = json.load(open(f, encoding="utf-8", errors="replace"))
            te = d.get("total_energy", 0) * J2WH
            me = d.get("max_uav_energy", 0) * J2WH
            cv = d.get("balance_cv", d.get("energy_balance_ratio", 0))
            nuavs = d.get("num_uavs", "?")
            all_data[method]["totals"].append(te)
            all_data[method]["maxs"].append(me)
            all_data[method]["cvs"].append(cv)
            all_data[method]["per_area"][aid] = {"total": te, "max": me, "cv": cv, "nuavs": nuavs}

# Print area-by-area table
for i, aid in enumerate(AREA_IDS):
    m1 = all_data["M1"]["per_area"].get(aid, {}).get("total", 0)
    m4 = all_data["M4"]["per_area"].get(aid, {}).get("total", 0)
    m3 = all_data["M3"]["per_area"].get(aid, {}).get("total", 0)
    print(f"{aid:<36} {m1:>10.1f} {m4:>10.1f} {m3:>10.1f}")

print("-" * 72)
m1_mean = np.mean(all_data["M1"]["totals"]) if all_data["M1"]["totals"] else 0
m4_mean = np.mean(all_data["M4"]["totals"]) if all_data["M4"]["totals"] else 0
m3_mean = np.mean(all_data["M3"]["totals"]) if all_data["M3"]["totals"] else 0
print(f"{'MEAN (6 areas)':<36} {m1_mean:>10.1f} {m4_mean:>10.1f} {m3_mean:>10.1f}")
print(f"{'Paper target':<36} {'5055.0':>10} {'6119.0':>10}")
print(f"{'Old ci=0.5m result':<36} {'6169.0':>10} {'6119.0':>10}")
print("=" * 72)

if m1_mean > 0 and m4_mean > 0:
    adv = (m4_mean - m1_mean) / m4_mean * 100
    vs_paper_m1 = (m1_mean - 5055) / 5055 * 100
    vs_paper_m4 = (m4_mean - 6119) / 6119 * 100
    print(f"\nM1 advantage over M4 (new ci=1.0m): {adv:.1f}%  (paper: 17.2%)")
    print(f"New M1 vs paper M1: {vs_paper_m1:+.1f}%   New M4 vs paper M4: {vs_paper_m4:+.1f}%")
    print(f"Mean CV (M1): {np.mean(all_data['M1']['cvs']):.4f}  Mean MaxE (M1): {np.mean(all_data['M1']['maxs']):.1f} Wh")
    print(f"Mean CV (M4): {np.mean(all_data['M4']['cvs']):.4f}  Mean MaxE (M4): {np.mean(all_data['M4']['maxs']):.1f} Wh")

# ---- Figure: per-area bars + head-to-head -----------------------------------
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
fig.patch.set_facecolor('#0d1117')

# Panel 1: M1 per area
ax = axes[0]; ax.set_facecolor('#0d1117')
m1_vals = [all_data["M1"]["per_area"].get(a, {}).get("total", 0) for a in AREA_IDS]
m4_vals = [all_data["M4"]["per_area"].get(a, {}).get("total", 0) for a in AREA_IDS]
x = np.arange(6); w = 0.35
b1 = ax.bar(x - w/2, m1_vals, w, color="#00e5ff", alpha=0.85, label="M1 (proposed)")
b2 = ax.bar(x + w/2, m4_vals, w, color="#ff6b35", alpha=0.85, label="M4 (k-means)")
for bar, v in zip(list(b1)+list(b2), m1_vals+m4_vals):
    if v: ax.text(bar.get_x()+bar.get_width()/2, v+10, f"{v:.0f}",
                  ha='center', va='bottom', color='white', fontsize=6, rotation=90)
ax.set_xticks(x); ax.set_xticklabels(AREA_LABELS, color='#8b949e')
ax.tick_params(colors='#8b949e'); ax.set_ylabel("Energy (Wh)", color='#8b949e')
ax.set_title("M1 vs M4 per area\n(ci=1.0m primitives, 6 UAVs, 2-opt TSP)",
             color='white', fontsize=9, fontweight='bold')
ax.legend(facecolor='#161b22', edgecolor='#30363d', labelcolor='white', fontsize=8)
for sp in ax.spines.values(): sp.set_edgecolor('#30363d')

# Panel 2: CV (load balance) comparison
ax2 = axes[1]; ax2.set_facecolor('#0d1117')
m1_cvs = [all_data["M1"]["per_area"].get(a, {}).get("cv", 0) for a in AREA_IDS]
m4_cvs = [all_data["M4"]["per_area"].get(a, {}).get("cv", 0) for a in AREA_IDS]
ax2.bar(x - w/2, m1_cvs, w, color="#00e5ff", alpha=0.85, label="M1 CV")
ax2.bar(x + w/2, m4_cvs, w, color="#ff6b35", alpha=0.85, label="M4 CV")
ax2.set_xticks(x); ax2.set_xticklabels(AREA_LABELS, color='#8b949e')
ax2.tick_params(colors='#8b949e'); ax2.set_ylabel("CV (lower = better balance)", color='#8b949e')
ax2.set_title("Load Balance CV\n(M1 vs M4, lower is better)",
              color='white', fontsize=9, fontweight='bold')
ax2.legend(facecolor='#161b22', edgecolor='#30363d', labelcolor='white', fontsize=8)
for sp in ax2.spines.values(): sp.set_edgecolor('#30363d')

# Panel 3: head-to-head aggregated bar
ax3 = axes[2]; ax3.set_facecolor('#0d1117')
bars = [
    ("Paper\nM1",       5055,  "#00e5ff", 1.0),
    ("Paper\nM4",       6119,  "#ff6b35", 1.0),
    ("New(1m)\nM1",     m1_mean, "#00e5ff", 0.65),
    ("New(1m)\nM4",     m4_mean, "#ff6b35", 0.65),
    ("Old(0.5m)\nM1",   6169,  "#00e5ff", 0.35),
    ("Old(0.5m)\nM4",   6119,  "#ff6b35", 0.35),
]
for i, (lbl, val, col, alp) in enumerate(bars):
    if val and val > 0:
        ax3.bar(i, val, 0.65, color=col, alpha=alp, edgecolor='white', linewidth=0.5)
        ax3.text(i, val + 20, f"{val:.0f}", ha='center', va='bottom',
                 color='white', fontsize=9, fontweight='bold')

if m1_mean > 0 and m4_mean > 0:
    adv_pct = (m4_mean - m1_mean) / m4_mean * 100
    mid_y = (m1_mean + m4_mean) / 2
    ax3.annotate("", xy=(2, m1_mean+50), xytext=(3, m4_mean-50),
                arrowprops=dict(arrowstyle="<->", color='yellow', lw=2))
    ax3.text(2.5, max(m1_mean, m4_mean) + 80,
             f"{adv_pct:.1f}% M1\nsavings", ha='center', color='yellow', fontsize=9)

ax3.axhline(5055, color='#00e5ff', lw=0.8, ls=':', alpha=0.4)
ax3.axhline(6119, color='#ff6b35', lw=0.8, ls=':', alpha=0.4)
ax3.set_xticks(range(6)); ax3.set_xticklabels([b[0] for b in bars], color='#8b949e', fontsize=8)
ax3.tick_params(colors='#8b949e'); ax3.set_ylabel("Mean Total Energy (Wh)", color='#8b949e')
ax3.set_title("Comparison: Paper / New(1m) / Old(0.5m)",
              color='white', fontsize=9, fontweight='bold')
for sp in ax3.spines.values(): sp.set_edgecolor('#30363d')

fig.suptitle("Full Reproducibility Results  |  ci=1.0m primitives  |  6 UAVs  |  OR-Tools TSP",
             color='white', fontsize=11, fontweight='bold')
fig.tight_layout()
out = os.path.join(BASE, "figs", "fig_reproducibility_final.png")
fig.savefig(out, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
plt.close(fig)
print(f"\nSaved: {out}")

# ---- Primitive counts figure ------------------------------------------------
fig2, ax4 = plt.subplots(figsize=(10, 5))
fig2.patch.set_facecolor('#0d1117'); ax4.set_facecolor('#0d1117')
counts_05, counts_10 = [], []
for aid in AREA_IDS:
    try:
        d = np.load(os.path.join(BASE, "optimized_path_primitives", aid, "path_primitives.npy"),
                    allow_pickle=True)
        if d.ndim == 0: d = d.item()
        counts_05.append(len(d.get('optimized_primitives', d.get('primitives', []))))
    except: counts_05.append(0)
    try:
        d = np.load(os.path.join(BASE, "optimized_primitives_1m", aid, "path_primitives.npy"),
                    allow_pickle=True)
        if d.ndim == 0: d = d.item()
        counts_10.append(len(d.get('optimized_primitives', d.get('primitives', []))))
    except: counts_10.append(0)

xc = np.arange(6); w2 = 0.35
b3 = ax4.bar(xc - w2/2, counts_05, w2, color="#ff6b35", alpha=0.85, label="ci=0.5m (current)")
b4 = ax4.bar(xc + w2/2, counts_10, w2, color="#00e5ff", alpha=0.85, label="ci=1.0m (paper-matched)")
for bar, v in list(zip(b3, counts_05)) + list(zip(b4, counts_10)):
    if v: ax4.text(bar.get_x()+bar.get_width()/2, v+2, str(v),
                   ha='center', va='bottom', color='white', fontsize=9, fontweight='bold')
ax4.axhline(450, color='white', lw=0.8, ls='--', alpha=0.5)
ax4.text(5.5, 455, "paper ≈ 450", color='white', fontsize=8, ha='right')
ax4.set_xticks(xc); ax4.set_xticklabels(AREA_LABELS, color='#8b949e')
ax4.tick_params(colors='#8b949e'); ax4.set_ylabel("# Optimized Primitives", color='#8b949e')
ax4.set_title("Primitive Count: ci=0.5m vs ci=1.0m  (after step-04 optimization)\nci=1.0m produces ~436 primitives/area, matching paper's ~450",
              color='white', fontsize=10, fontweight='bold')
ax4.legend(facecolor='#161b22', edgecolor='#30363d', labelcolor='white')
for sp in ax4.spines.values(): sp.set_edgecolor('#30363d')
fig2.tight_layout()
out2 = os.path.join(BASE, "figs", "fig_prim_counts_final.png")
fig2.savefig(out2, dpi=150, bbox_inches='tight', facecolor=fig2.get_facecolor())
plt.close(fig2)
print(f"Saved: {out2}")
print("All done!")
