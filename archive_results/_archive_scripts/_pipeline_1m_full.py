#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Full reproducibility pipeline with ci=1.0m contour interval.
Steps:
  A. 03_generate_path_primitives  →  path_primitives_results_1m/
  B. 04_optimize_path_primitives  →  optimized_primitives_1m/
  C. 05 M1 clustering             →  optimized_primitives_1m/{id}/clustering/
  D. 07 M3 clustering             →  optimized_primitives_1m/{id}/m3_spatial_clustering/
  E. 08 M4 clustering             →  optimized_primitives_1m/{id}/kmeans_clustering/
  F. 09 TSP (2-opt, fast)         →  results_1m/{method}_tsp/
  G. Visualization + comparison table

Results saved to new dirs, OLD results/ untouched.
"""
import subprocess, sys, os, time, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings('ignore')

BASE = r"e:\TITS修改\论文二1007"
os.chdir(BASE)

AREA_IDS = [
    "area_001_slope_25.18_aspvar_84.13",
    "area_002_slope_26.50_aspvar_124.39",
    "area_003_slope_37.15_aspvar_43.68",
    "area_004_slope_25.14_aspvar_103.62",
    "area_005_slope_25.32_aspvar_64.45",
    "area_006_slope_20.20_aspvar_45.36",
]

OUT_PRIM   = "path_primitives_results_1m"
OUT_OPT    = "optimized_primitives_1m"
OUT_RESULT = "results_1m"

LOG = os.path.join(BASE, "pipeline_1m.log")

def log(msg):
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")

def run(cmd, desc, timeout=3600):
    log(f"START  {desc}")
    log(f"  CMD: {' '.join(cmd)}")
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True,
                       encoding='utf-8', errors='replace', timeout=timeout)
    elapsed = time.time() - t0
    if r.returncode != 0:
        log(f"  ERROR ({elapsed:.0f}s) exit={r.returncode}")
        log(f"  STDERR: {r.stderr[-500:]}")
        return False, elapsed
    log(f"  OK    ({elapsed:.0f}s)")
    # Show last 3 lines of stdout
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    for l in lines[-3:]:
        log(f"    {l}")
    return True, elapsed


# ============================================================
# STEP A: Generate path primitives (1.0m contour interval)
# ============================================================
log("=" * 60)
log("STEP A: Generate path primitives (ci=1.0m) → " + OUT_PRIM)
ok, t = run([
    sys.executable, "03_generate_path_primitives.py",
    "--input-dir", "task_areas",
    "--output-dir", OUT_PRIM,
    "--no-visualization",
    "--no-cache",
], "Step 03 all 6 areas", timeout=7200)

if not ok:
    log("Step A FAILED — check pipeline_1m.log")
    sys.exit(1)

# Count primitives per area
log("Primitive counts after Step A:")
for aid in AREA_IDS:
    f = os.path.join(BASE, OUT_PRIM, aid, "path_primitives.npy")
    if os.path.exists(f):
        d = np.load(f, allow_pickle=True).item()
        n = len(d.get('primitives', []))
        log(f"  {aid[:8]}... : {n} primitives")


# ============================================================
# STEP B: Optimize primitives
# ============================================================
log("=" * 60)
log("STEP B: Optimize primitives → " + OUT_OPT)
ok, t = run([
    sys.executable, "04_optimize_path_primitives.py",
    "--input-dir", OUT_PRIM,
    "--output-dir", OUT_OPT,
], "Step 04 all 6 areas", timeout=3600)

if not ok:
    log("Step B FAILED — check pipeline_1m.log")
    sys.exit(1)

log("Optimized primitive counts after Step B:")
for aid in AREA_IDS:
    f = os.path.join(BASE, OUT_OPT, aid, "path_primitives.npy")
    if os.path.exists(f):
        try:
            d = np.load(f, allow_pickle=True)
            if d.ndim == 0:
                d = d.item()
            if isinstance(d, dict):
                n = len(d.get('optimized_primitives', d.get('primitives', [])))
            else:
                n = len(d)
            log(f"  {aid[:8]}... : {n} optimized primitives")
        except Exception as e:
            log(f"  {aid[:8]}... : ERROR reading {e}")


# ============================================================
# STEP C: M1 Multi-objective Clustering (all areas)
# ============================================================
log("=" * 60)
log("STEP C: M1 Multi-objective Clustering")
m1_ok = {}
for aid in AREA_IDS:
    ok, t = run([
        sys.executable, "05_clustering_m1_multiobj.py",
        "--task_id", aid,
        "--base_dir", OUT_OPT,
        "--time_limit", "120",
        "--max_iterations", "500",
        "--incremental",
        "--num_uavs", "6",
    ], f"M1 {aid[:12]}", timeout=600)
    m1_ok[aid] = ok


# ============================================================
# STEP D: M3 Spatial Strip Clustering (all areas)
# ============================================================
log("=" * 60)
log("STEP D: M3 Spatial Strip Clustering")
for aid in AREA_IDS:
    run([
        sys.executable, "07_clustering_m3_spatial.py",
        "--task_id", aid,
        "--base_dir", OUT_OPT,
        "--num_uavs", "6",
    ], f"M3 {aid[:12]}", timeout=120)


# ============================================================
# STEP E: M4 K-Means Clustering (all areas)
# ============================================================
log("=" * 60)
log("STEP E: M4 K-Means Clustering")
for aid in AREA_IDS:
    run([
        sys.executable, "08_clustering_m4_kmeans.py",
        "--task_id", aid,
        "--base_dir", OUT_OPT,
        "--num_uavs", "6",
    ], f"M4 {aid[:12]}", timeout=120)


# ============================================================
# STEP F: TSP 2-opt for all methods
# ============================================================
log("=" * 60)
log("STEP F: TSP (2-opt, fast) for M1, M3, M4")
for method in ["m1_multiobj", "m3_spatial", "m4_kmeans"]:
    run([
        sys.executable, "09_run_primitive_tsp.py",
        "--clustering_method", method,
        "--primitives_dir", OUT_OPT,
        "--output_dir", os.path.join(OUT_RESULT, f"{method}_tsp"),
        "--time_limit", "5",   # 2-opt fast
    ], f"TSP {method}", timeout=1800)


# ============================================================
# STEP G: Collect results and visualize
# ============================================================
log("=" * 60)
log("STEP G: Collecting results and generating visualization")

# --- Collect summary JSON files from TSP output ---
METHODS_LABEL = {
    "m1_multiobj": "M1 (proposed)",
    "m3_spatial":  "M3 (spatial)",
    "m4_kmeans":   "M4 (k-means)",
}
PAPER_VALUES = {
    "m1_multiobj": {"total_energy_wh": 5055, "max_uav_energy_wh": None},
    "m4_kmeans":   {"total_energy_wh": 6119, "max_uav_energy_wh": None},
}
OLD_VALUES = {   # current results/ with 668-prim (ci=0.5m)
    "m1_multiobj": {"total_energy_wh": 6169},
    "m4_kmeans":   {"total_energy_wh": 6119},
}

results_summary = {}
for method in METHODS_LABEL:
    results_summary[method] = {"areas": {}, "mean_total_wh": None, "mean_max_wh": None}
    all_total, all_max, all_cv = [], [], []
    for aid in AREA_IDS:
        tsp_dir = os.path.join(BASE, OUT_RESULT, f"{method}_tsp", aid)
        summary_file = os.path.join(tsp_dir, "summary.json")
        if os.path.exists(summary_file):
            with open(summary_file) as f:
                d = json.load(f)
            total  = d.get("total_energy_wh", d.get("total_energy", 0))
            maxe   = d.get("max_uav_energy_wh", d.get("max_uav_energy", 0))
            cv     = d.get("cv_balance", d.get("energy_cv", 0))
            results_summary[method]["areas"][aid] = {
                "total": total, "max": maxe, "cv": cv}
            all_total.append(total); all_max.append(maxe); all_cv.append(cv)
        else:
            log(f"  Missing summary: {summary_file}")
    if all_total:
        results_summary[method]["mean_total_wh"] = np.mean(all_total)
        results_summary[method]["mean_max_wh"]   = np.mean(all_max)
        results_summary[method]["mean_cv"]        = np.mean(all_cv)

# Print comparison table
log("")
log("=" * 70)
log("RESULTS COMPARISON TABLE")
log(f"{'Method':<18} {'New (1.0m)':<14} {'Old (0.5m)':<14} {'Paper':<12} {'vs Paper'}")
log("-" * 70)
for method, label in METHODS_LABEL.items():
    new_e  = results_summary[method].get("mean_total_wh")
    old_e  = OLD_VALUES.get(method, {}).get("total_energy_wh")
    paper  = PAPER_VALUES.get(method, {}).get("total_energy_wh")
    new_s  = f"{new_e:.0f} Wh" if new_e else "N/A"
    old_s  = f"{old_e:.0f} Wh" if old_e else "N/A"
    paper_s= f"{paper:.0f} Wh" if paper else "N/A"
    diff_s = ""
    if new_e and paper:
        diff = (new_e - paper) / paper * 100
        diff_s = f"{diff:+.1f}%"
    log(f"{label:<18} {new_s:<14} {old_s:<14} {paper_s:<12} {diff_s}")
log("=" * 70)

# --- Save results JSON ---
os.makedirs(os.path.join(BASE, OUT_RESULT), exist_ok=True)
with open(os.path.join(BASE, OUT_RESULT, "summary_1m.json"), "w") as f:
    json.dump(results_summary, f, indent=2)
log(f"Results saved: {OUT_RESULT}/summary_1m.json")

# ============================================================
# VISUALIZATION 1: Primitive counts comparison (0.5m vs 1.0m)
# ============================================================
fig1, ax1 = plt.subplots(figsize=(10, 5))
fig1.patch.set_facecolor('#0d1117'); ax1.set_facecolor('#0d1117')

area_labels = [a.split('_')[1] for a in AREA_IDS]   # area_001 → 001 etc.
counts_05   = []   # current 668-prim set
counts_10   = []   # new 1.0m set

for aid in AREA_IDS:
    # 0.5m counts
    f05 = os.path.join(BASE, "optimized_path_primitives", aid, "path_primitives.npy")
    try:
        d = np.load(f05, allow_pickle=True)
        if d.ndim == 0: d = d.item()
        n = len(d.get('optimized_primitives', d.get('primitives', d if hasattr(d,'__len__') else [])))
    except:
        n = 0
    counts_05.append(n)

    # 1.0m counts
    f10 = os.path.join(BASE, OUT_OPT, aid, "path_primitives.npy")
    try:
        d = np.load(f10, allow_pickle=True)
        if d.ndim == 0: d = d.item()
        n = len(d.get('optimized_primitives', d.get('primitives', d if hasattr(d,'__len__') else [])))
    except:
        n = 0
    counts_10.append(n)

x = np.arange(len(AREA_IDS))
w = 0.35
b1 = ax1.bar(x - w/2, counts_05, w, label='ci=0.5m (current)',
             color='#ff6b35', alpha=0.85, edgecolor='none')
b2 = ax1.bar(x + w/2, counts_10, w, label='ci=1.0m (paper-era)',
             color='#00e5ff', alpha=0.85, edgecolor='none')

for bar, v in zip(b1, counts_05):
    if v: ax1.text(bar.get_x()+bar.get_width()/2, v+3, str(v),
                   ha='center', va='bottom', color='#ff6b35', fontsize=8)
for bar, v in zip(b2, counts_10):
    if v: ax1.text(bar.get_x()+bar.get_width()/2, v+3, str(v),
                   ha='center', va='bottom', color='#00e5ff', fontsize=8)

ax1.set_xticks(x); ax1.set_xticklabels(area_labels, color='#8b949e')
ax1.tick_params(colors='#8b949e'); ax1.set_ylabel('# Optimized Primitives', color='#8b949e')
ax1.set_title('Primitive Count: ci=0.5m vs ci=1.0m  (per area after step 04)',
              color='white', fontweight='bold')
ax1.legend(facecolor='#161b22', edgecolor='#30363d', labelcolor='white')
ax1.axhline(450, color='white', lw=0.8, ls='--', alpha=0.5)
ax1.text(5.5, 455, 'paper ≈ 450', color='white', fontsize=7, alpha=0.7)
for sp in ax1.spines.values(): sp.set_edgecolor('#30363d')
fig1.tight_layout()
fig1.savefig(os.path.join(BASE, "figs", "fig_prim_counts_comparison.png"),
             dpi=150, bbox_inches='tight', facecolor=fig1.get_facecolor())
plt.close(fig1)
log("Saved: figs/fig_prim_counts_comparison.png")

# ============================================================
# VISUALIZATION 2: Energy comparison per area
# ============================================================
fig2, axes = plt.subplots(1, 3, figsize=(16, 5))
fig2.patch.set_facecolor('#0d1117')
COLORS_M = {'m1_multiobj': '#00e5ff', 'm3_spatial': '#a78bfa', 'm4_kmeans': '#ff6b35'}

for ax, method in zip(axes, ["m1_multiobj", "m3_spatial", "m4_kmeans"]):
    ax.set_facecolor('#0d1117')
    areas_with_data = [(a, results_summary[method]["areas"].get(a)) 
                       for a in AREA_IDS if results_summary[method]["areas"].get(a)]
    if not areas_with_data:
        ax.set_title(f'{METHODS_LABEL[method]}\nNo data', color='white')
        continue

    labels = [a[0].split('_')[1] for a in areas_with_data]  # 001, 002...
    totals = [a[1]['total'] for a in areas_with_data]
    maxs   = [a[1]['max']   for a in areas_with_data]

    x = np.arange(len(labels))
    w = 0.35
    color = COLORS_M[method]
    ax.bar(x - w/2, totals, w, color=color, alpha=0.85, label='Total E (Wh)')
    ax.bar(x + w/2, maxs,   w, color=color, alpha=0.50, label='Max UAV E (Wh)')

    # Paper reference lines
    if method in PAPER_VALUES and PAPER_VALUES[method].get("total_energy_wh"):
        paper_mean = PAPER_VALUES[method]["total_energy_wh"] / 6  # per area approx
        ax.axhline(paper_mean, color='yellow', lw=1.2, ls='--', alpha=0.7,
                   label=f'Paper avg={paper_mean:.0f}')

    mean_total = np.mean(totals) if totals else 0
    ax.set_title(f'{METHODS_LABEL[method]}\nmean total={mean_total:.0f} Wh',
                 color='white', fontsize=9, fontweight='bold')
    ax.set_xticks(x); ax.set_xticklabels(labels, color='#8b949e', fontsize=8)
    ax.tick_params(colors='#8b949e'); ax.set_ylabel('Energy (Wh)', color='#8b949e')
    ax.legend(facecolor='#161b22', edgecolor='#30363d', labelcolor='white', fontsize=7)
    for sp in ax.spines.values(): sp.set_edgecolor('#30363d')

fig2.suptitle('Energy Results with ci=1.0m Primitives  (new run)',
              color='white', fontsize=12, fontweight='bold')
fig2.tight_layout()
fig2.savefig(os.path.join(BASE, "figs", "fig_energy_results_1m.png"),
             dpi=150, bbox_inches='tight', facecolor=fig2.get_facecolor())
plt.close(fig2)
log("Saved: figs/fig_energy_results_1m.png")

# ============================================================
# VISUALIZATION 3: M1 vs M4 head-to-head (paper replication check)
# ============================================================
fig3, ax3 = plt.subplots(figsize=(9, 6))
fig3.patch.set_facecolor('#0d1117'); ax3.set_facecolor('#0d1117')

m1_new = results_summary["m1_multiobj"]["mean_total_wh"]
m4_new = results_summary["m4_kmeans"]["mean_total_wh"]

bars_data = [
    ("Paper\nM1",  5055,  '#00e5ff', 0.95),
    ("Paper\nM4",  6119,  '#ff6b35', 0.95),
    ("New(1m)\nM1", m1_new or 0, '#00e5ff', 0.65),
    ("New(1m)\nM4", m4_new or 0, '#ff6b35', 0.65),
    ("Old(0.5m)\nM1", 6169, '#00e5ff', 0.35),
    ("Old(0.5m)\nM4", 6119, '#ff6b35', 0.35),
]

x_pos  = [0, 1, 2.5, 3.5, 5, 6]
colors = [b[2] for b in bars_data]
alphas = [b[3] for b in bars_data]
vals   = [b[1] for b in bars_data]
labels = [b[0] for b in bars_data]

for xi, val, col, alp, lbl in zip(x_pos, vals, colors, alphas, labels):
    if val and val > 0:
        ax3.bar(xi, val, 0.7, color=col, alpha=alp, edgecolor='white', linewidth=0.5)
        ax3.text(xi, val+30, f'{val:.0f}', ha='center', va='bottom',
                 color='white', fontsize=9, fontweight='bold')

ax3.set_xticks(x_pos); ax3.set_xticklabels(labels, color='#8b949e', fontsize=9)
ax3.tick_params(colors='#8b949e')
ax3.set_ylabel('Mean Total Energy (Wh, all 6 areas)', color='#8b949e')
ax3.set_title('M1 vs M4: Paper / New(ci=1.0m) / Old(ci=0.5m)\n'
              '(Goal: New M1 ≈ 5055 Wh, showing M1 saves ~17% over M4)',
              color='white', fontsize=10, fontweight='bold')

from matplotlib.patches import Patch
leg = [Patch(facecolor='#00e5ff', label='M1 (proposed)'),
       Patch(facecolor='#ff6b35', label='M4 (k-means)')]
ax3.legend(handles=leg, facecolor='#161b22', edgecolor='#30363d', labelcolor='white')
ax3.axhline(5055, color='#00e5ff', lw=1, ls=':', alpha=0.5)
ax3.axhline(6119, color='#ff6b35', lw=1, ls=':', alpha=0.5)
for sp in ax3.spines.values(): sp.set_edgecolor('#30363d')

fig3.tight_layout()
fig3.savefig(os.path.join(BASE, "figs", "fig_m1_m4_comparison.png"),
             dpi=150, bbox_inches='tight', facecolor=fig3.get_facecolor())
plt.close(fig3)
log("Saved: figs/fig_m1_m4_comparison.png")

log("")
log("=" * 60)
log("PIPELINE COMPLETE")
log("New results: " + OUT_RESULT + "/")
log("Old results: results/  (untouched)")
log("Figures: figs/fig_prim_counts_comparison.png")
log("         figs/fig_energy_results_1m.png")
log("         figs/fig_m1_m4_comparison.png")
