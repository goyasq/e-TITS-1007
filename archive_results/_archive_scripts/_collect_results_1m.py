#!/usr/bin/env python
# -*- coding: utf-8 -*-
import json, os
import numpy as np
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

RESULT_PATHS = {
    "m1": os.path.join(BASE, "results_1m", "m1_multiobj_tsp", "m1_multiobj_tsp"),
    "m4": os.path.join(BASE, "results_1m", "m4_kmeans_tsp",   "m4_kmeans_tsp"),
    "m3": os.path.join(BASE, "results_1m", "m3_spatial_tsp",  "m3_spatial_tsp"),
}
METHOD_LABELS = {"m1": "M1 Proposed", "m4": "M4 K-Means", "m3": "M3 Spatial"}
METHOD_COLORS = {"m1": "#00e5ff", "m4": "#ff6b35", "m3": "#a78bfa"}

# ---- Collect ----------------------------------------------------------------
all_results = {}
print(f"{'Method':<18} {'MeanTotal':>10} {'MeanMax':>10} {'MeanCV':>8}  Areas")
print("-" * 55)
for tag, rdir in RESULT_PATHS.items():
    totals, maxs, cvs = [], [], []
    area_r = {}
    for aid in AREA_IDS:
        f = os.path.join(rdir, aid, "summary.json")
        if os.path.exists(f):
            d = json.load(open(f, encoding="utf-8", errors="replace"))
            te = d.get("total_energy_wh", d.get("total_energy", 0))
            me = d.get("max_uav_energy_wh", d.get("max_uav_energy", 0))
            cv = d.get("cv_balance", d.get("energy_cv", 0))
            totals.append(te); maxs.append(me); cvs.append(cv)
            area_r[aid] = {"total": te, "max": me, "cv": cv}
    all_results[tag] = {
        "mean_total": float(np.mean(totals)) if totals else None,
        "mean_max":   float(np.mean(maxs)) if maxs else None,
        "mean_cv":    float(np.mean(cvs)) if cvs else None,
        "n_areas":    len(totals),
        "areas":      area_r,
    }
    mt = all_results[tag]["mean_total"]
    mm = all_results[tag]["mean_max"]
    mc = all_results[tag]["mean_cv"]
    print(f"{METHOD_LABELS[tag]:<18} {mt:>10.1f} {mm:>10.1f} {mc:>8.4f}  ({len(totals)}/6 areas)")

print()
print("--- Reference ---")
print(f"{'Paper M1':<18} {'5055.0':>10}  (total, 6 areas mean)")
print(f"{'Paper M4':<18} {'6119.0':>10}  (total, 6 areas mean)")
print(f"{'Old(0.5m) M1':<18} {'6169.0':>10}")
print(f"{'Old(0.5m) M4':<18} {'6119.0':>10}")

m1_new = all_results["m1"]["mean_total"]
m4_new = all_results["m4"]["mean_total"]
if m1_new and m4_new:
    print()
    print(f"M1 advantage over M4 (new): {(m4_new-m1_new)/m4_new*100:.1f}%  (paper: 17.2%)")
    print(f"New M1 vs paper M1:  {(m1_new-5055)/5055*100:+.1f}%  (paper: 5055)")
    print(f"New M4 vs paper M4:  {(m4_new-6119)/6119*100:+.1f}%  (paper: 6119)")

# Save to JSON
with open(os.path.join(BASE, "results_1m", "collected_results.json"), "w") as f:
    json.dump(all_results, f, indent=2)

# ============================================================
# FIG 1: Per-area energy bars (M1 vs M4)
# ============================================================
fig1, axes = plt.subplots(1, 2, figsize=(14, 6))
fig1.patch.set_facecolor('#0d1117')

for ax, tag, color in [(axes[0], "m1", "#00e5ff"), (axes[1], "m4", "#ff6b35")]:
    ax.set_facecolor('#0d1117')
    areas_data = all_results[tag]["areas"]
    if not areas_data:
        ax.set_title(f"{METHOD_LABELS[tag]}: No data", color='white')
        continue

    totals_per_area = [areas_data.get(a, {}).get("total", 0) for a in AREA_IDS]
    maxs_per_area   = [areas_data.get(a, {}).get("max", 0) for a in AREA_IDS]
    cvs_per_area    = [areas_data.get(a, {}).get("cv", 0) for a in AREA_IDS]

    x = np.arange(len(AREA_LABELS))
    w = 0.35
    b1 = ax.bar(x - w/2, totals_per_area, w, color=color, alpha=0.85, label="Total E (Wh)")
    b2 = ax.bar(x + w/2, maxs_per_area,   w, color=color, alpha=0.45, label="Max UAV E (Wh)")

    for bar, v in zip(b1, totals_per_area):
        if v: ax.text(bar.get_x()+bar.get_width()/2, v+20, f"{v:.0f}",
                      ha='center', va='bottom', color=color, fontsize=6.5, rotation=90)

    mean_t = np.mean([v for v in totals_per_area if v])
    ax.set_title(f"{METHOD_LABELS[tag]}  (ci=1.0m)\nmean total = {mean_t:.0f} Wh",
                 color='white', fontsize=10, fontweight='bold')
    ax.set_xticks(x); ax.set_xticklabels(AREA_LABELS, color='#8b949e')
    ax.tick_params(colors='#8b949e'); ax.set_ylabel("Energy (Wh)", color='#8b949e')
    ax.legend(facecolor='#161b22', edgecolor='#30363d', labelcolor='white', fontsize=8)
    for sp in ax.spines.values(): sp.set_edgecolor('#30363d')

    # Secondary axis: CV
    ax2 = ax.twinx()
    ax2.plot(x, cvs_per_area, 'o--', color='white', linewidth=1.5, markersize=5,
             alpha=0.8, label="CV balance")
    ax2.set_ylabel("CV (lower=better balance)", color='white', fontsize=8)
    ax2.tick_params(colors='white')
    ax2.legend(loc='upper left', facecolor='#161b22', edgecolor='#30363d',
               labelcolor='white', fontsize=7)

fig1.suptitle("Energy Results per Area  |  ci=1.0m primitives  |  2-opt TSP",
              color='white', fontsize=11, fontweight='bold')
fig1.tight_layout()
fig1.savefig(os.path.join(BASE, "figs", "fig_energy_per_area_1m.png"),
             dpi=150, bbox_inches='tight', facecolor=fig1.get_facecolor())
plt.close(fig1)
print(f"\nSaved: figs/fig_energy_per_area_1m.png")

# ============================================================
# FIG 2: Head-to-head bar chart M1 vs M4 across datasets
# ============================================================
fig2, ax = plt.subplots(figsize=(10, 6))
fig2.patch.set_facecolor('#0d1117')
ax.set_facecolor('#0d1117')

bar_defs = [
    ("Paper\nM1",     5055,  "#00e5ff", 1.0),
    ("Paper\nM4",     6119,  "#ff6b35", 1.0),
    ("New 1m\nM1",    m1_new or 0, "#00e5ff", 0.65),
    ("New 1m\nM4",    m4_new or 0, "#ff6b35", 0.65),
    ("Old 0.5m\nM1",  6169,  "#00e5ff", 0.35),
    ("Old 0.5m\nM4",  6119,  "#ff6b35", 0.35),
]

for i, (lbl, val, col, alp) in enumerate(bar_defs):
    xi = i + (0.5 if i >= 4 else (0.25 if i >= 2 else 0))
    if val and val > 0:
        ax.bar(i, val, 0.65, color=col, alpha=alp, edgecolor='white', linewidth=0.5)
        ax.text(i, val + 30, f"{val:.0f}", ha='center', va='bottom',
                color='white', fontsize=9, fontweight='bold')

# Advantage arrows
if m1_new and m4_new:
    adv_pct = (m4_new - m1_new) / m4_new * 100
    ax.annotate("", xy=(2, m1_new), xytext=(3, m4_new),
                arrowprops=dict(arrowstyle="<->", color='yellow', lw=2))
    ax.text(2.5, max(m1_new, m4_new) + 50,
            f"{adv_pct:.1f}% savings", ha='center', color='yellow', fontsize=9)

ax.axhline(5055, color='#00e5ff', lw=1.0, ls=':', alpha=0.4)
ax.axhline(6119, color='#ff6b35', lw=1.0, ls=':', alpha=0.4)

labels = [b[0] for b in bar_defs]
ax.set_xticks(range(6)); ax.set_xticklabels(labels, color='#8b949e', fontsize=9)
ax.tick_params(colors='#8b949e'); ax.set_ylabel("Mean Total Energy (Wh)", color='#8b949e')
ax.set_title("M1 vs M4: Paper / ci=1.0m / ci=0.5m\n"
             "(verification that M1 shows >10% advantage over M4 with matched primitives)",
             color='white', fontsize=10, fontweight='bold')

leg = [mpatches.Patch(facecolor='#00e5ff', label='M1 (proposed)'),
       mpatches.Patch(facecolor='#ff6b35', label='M4 (k-means)')]
ax.legend(handles=leg, facecolor='#161b22', edgecolor='#30363d', labelcolor='white')
for sp in ax.spines.values(): sp.set_edgecolor('#30363d')
fig2.tight_layout()
fig2.savefig(os.path.join(BASE, "figs", "fig_m1_m4_final.png"),
             dpi=150, bbox_inches='tight', facecolor=fig2.get_facecolor())
plt.close(fig2)
print(f"Saved: figs/fig_m1_m4_final.png")

# ============================================================
# FIG 3: Primitive count comparison
# ============================================================
counts_05 = []
counts_10 = []
for aid in AREA_IDS:
    f05 = os.path.join(BASE, "optimized_path_primitives", aid, "path_primitives.npy")
    try:
        d = np.load(f05, allow_pickle=True)
        if d.ndim == 0: d = d.item()
        prims = d.get('optimized_primitives', d.get('primitives', []))
        counts_05.append(len(prims))
    except: counts_05.append(0)

    f10 = os.path.join(BASE, "optimized_primitives_1m", aid, "path_primitives.npy")
    try:
        d = np.load(f10, allow_pickle=True)
        if d.ndim == 0: d = d.item()
        prims = d.get('optimized_primitives', d.get('primitives', []))
        counts_10.append(len(prims))
    except: counts_10.append(0)

fig3, ax3 = plt.subplots(figsize=(10, 5))
fig3.patch.set_facecolor('#0d1117'); ax3.set_facecolor('#0d1117')
x = np.arange(6); w = 0.35
b1 = ax3.bar(x - w/2, counts_05, w, color='#ff6b35', alpha=0.85, label='ci=0.5m (current code)')
b2 = ax3.bar(x + w/2, counts_10, w, color='#00e5ff', alpha=0.85, label='ci=1.0m (paper-matched)')

for bar, v in zip(b1, counts_05):
    if v: ax3.text(bar.get_x()+bar.get_width()/2, v+3, str(v),
                   ha='center', va='bottom', color='#ff6b35', fontsize=9, fontweight='bold')
for bar, v in zip(b2, counts_10):
    if v: ax3.text(bar.get_x()+bar.get_width()/2, v+3, str(v),
                   ha='center', va='bottom', color='#00e5ff', fontsize=9, fontweight='bold')

ax3.axhline(450, color='white', lw=0.8, ls='--', alpha=0.5)
ax3.text(5.5, 455, 'paper ≈ 450', color='white', fontsize=8, ha='right')
ax3.set_xticks(x); ax3.set_xticklabels(AREA_LABELS, color='#8b949e')
ax3.tick_params(colors='#8b949e'); ax3.set_ylabel('# Optimized Primitives', color='#8b949e')
ax3.set_title('Primitive Count Comparison: ci=0.5m vs ci=1.0m  (after step 04 optimization)',
              color='white', fontweight='bold', fontsize=11)
ax3.legend(facecolor='#161b22', edgecolor='#30363d', labelcolor='white', fontsize=9)
for sp in ax3.spines.values(): sp.set_edgecolor('#30363d')
fig3.tight_layout()
fig3.savefig(os.path.join(BASE, "figs", "fig_prim_counts_final.png"),
             dpi=150, bbox_inches='tight', facecolor=fig3.get_facecolor())
plt.close(fig3)
print(f"Saved: figs/fig_prim_counts_final.png")
print("All done.")
