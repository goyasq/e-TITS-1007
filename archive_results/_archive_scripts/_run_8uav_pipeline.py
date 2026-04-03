#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
8-UAV full pipeline: M1(best params) + M4 + M3 + TSP for all 6 areas.

Uses base_dir = optimized_primitives_1m (will update clustering sub-dirs).
6-UAV TSP results are safe in results_1m/ - only clustering .npy files change.
Output TSP results saved to results_1m_8uav/ (separate from results_1m/).
"""
import os, sys, subprocess, time, json
import numpy as np

BASE = r"e:\TITS修改\论文二1007"
PRIM_DIR = "optimized_primitives_1m"
OUT_ROOT = "results_1m_8uav"
NUM_UAVS = 8
# Best params from sensitivity analysis (lowest mean CV: a1b1g0.5)
ALPHA, BETA, GAMMA = 1.0, 1.0, 0.5

AREAS = [
    "area_001_slope_25.18_aspvar_84.13",
    "area_002_slope_26.50_aspvar_124.39",
    "area_003_slope_37.15_aspvar_43.68",
    "area_004_slope_25.14_aspvar_103.62",
    "area_005_slope_25.32_aspvar_64.45",
    "area_006_slope_20.20_aspvar_45.36",
]

J2WH = 1 / 3600.0
os.chdir(BASE)
os.makedirs(OUT_ROOT, exist_ok=True)

def run(cmd, label="", timeout=600):
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                       encoding='utf-8', errors='replace')
    t = time.time() - t0
    ok = r.returncode == 0
    sym = "✓" if ok else "✗"
    print(f"    {sym} {label}  ({t:.0f}s)")
    if not ok:
        lines = (r.stderr or r.stdout or "")[-400:].strip()
        if lines:
            print(f"      stderr: {lines}")
    return ok, t

timing = {}

print("=" * 70)
print(f"8-UAV Pipeline  alpha={ALPHA} beta={BETA} gamma={GAMMA}")
print(f"Primitives:  {PRIM_DIR}/")
print(f"TSP output:  {OUT_ROOT}/")
print("=" * 70)

# ══════════════════════════════════════════════════════════════════
# STEP A: M1 clustering (8 UAVs, best params)
# Saves to PRIM_DIR/{area}/clustering/
# ══════════════════════════════════════════════════════════════════
print("\n── M1 Multi-objective Clustering (8 UAVs) ──")
for aid in AREAS:
    print(f"  {aid[:20]}...")
    ok, t = run([
        sys.executable, "05_clustering_m1_multiobj.py",
        "--task_id", aid,
        "--base_dir", PRIM_DIR,
        "--num_uavs", str(NUM_UAVS),
        "--alpha", str(ALPHA), "--beta", str(BETA), "--gamma", str(GAMMA),
        "--time_limit", "120",
        "--max_iterations", "500",
        "--incremental",
    ], f"M1 {aid[:12]}", timeout=600)
    timing.setdefault(aid, {})["m1_cluster_s"] = t
    timing[aid]["m1_ok"] = ok

# ══════════════════════════════════════════════════════════════════
# STEP B: M3 Spatial Strip (8 UAVs)
# Saves to PRIM_DIR/{area}/spatial_strip_x/
# ══════════════════════════════════════════════════════════════════
print("\n── M3 Spatial Strip Clustering (8 UAVs) ──")
for aid in AREAS:
    ok, t = run([
        sys.executable, "07_clustering_m3_spatial.py",
        "--task_id", aid,
        "--base_dir", PRIM_DIR,
        "--num_uavs", str(NUM_UAVS),
    ], f"M3 {aid[:12]}", timeout=120)
    timing[aid]["m3_cluster_s"] = t

# ══════════════════════════════════════════════════════════════════
# STEP C: M4 K-Means (8 UAVs)
# Saves to PRIM_DIR/{area}/kmeans_clustering/
# ══════════════════════════════════════════════════════════════════
print("\n── M4 K-Means Clustering (8 UAVs) ──")
for aid in AREAS:
    ok, t = run([
        sys.executable, "_run_m4_numpy.py",
        "--task_id", aid,
        "--base_dir", PRIM_DIR,
        "--num_uavs", str(NUM_UAVS),
    ], f"M4 {aid[:12]}", timeout=120)
    timing[aid]["m4_cluster_s"] = t

# ══════════════════════════════════════════════════════════════════
# STEP C.5: Fix M3 directory name for TSP compatibility
# M3 saves to  spatial_strip_x/  but TSP looks for m3_spatial_clustering/
# Copy cluster_assignments to the name TSP expects.
# ══════════════════════════════════════════════════════════════════
import shutil
print("\n── Fix M3 directory name for TSP ──")
for aid in AREAS:
    src = os.path.join(BASE, PRIM_DIR, aid, "spatial_strip_x")
    dst = os.path.join(BASE, PRIM_DIR, aid, "m3_spatial_clustering")
    if os.path.exists(src):
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        print(f"  Copied {aid[:12]}: spatial_strip_x → m3_spatial_clustering")
    else:
        print(f"  WARN {aid[:12]}: spatial_strip_x not found")

# ══════════════════════════════════════════════════════════════════
# STEP D: TSP for all methods
# Reads cluster_assignments from PRIM_DIR (just updated)
# Saves energy/routes to OUT_ROOT/{method}_tsp/
# ══════════════════════════════════════════════════════════════════
print("\n── TSP (2-opt, 60s limit) ──")
for method in ["m1_multiobj", "m3_spatial", "m4_kmeans"]:
    print(f"  TSP for {method}...")
    ok, t = run([
        sys.executable, "09_run_primitive_tsp.py",
        "--clustering_method", method,
        "--primitives_dir", PRIM_DIR,
        "--output_dir", os.path.join(OUT_ROOT, f"{method}_tsp"),
        "--time_limit", "60",
    ], f"TSP {method}", timeout=3600)
    for aid in AREAS:
        timing[aid][f"{method}_tsp_s"] = t / len(AREAS)

# ══════════════════════════════════════════════════════════════════
# STEP E: Collect & print results
# ══════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("RESULTS  (8 UAVs, α=1 β=1 γ=0.5)")
print(f"  {'Area':<15} {'M1 Wh':>8} {'CV(M1)':>7} {'M4 Wh':>8} {'M3 Wh':>8}")
print(f"  {'-'*15} {'-'*8} {'-'*7} {'-'*8} {'-'*8}")

vals = {m: [] for m in ["m1_multiobj","m3_spatial","m4_kmeans"]}
cvs  = {m: [] for m in ["m1_multiobj","m3_spatial","m4_kmeans"]}

def load(method, area):
    # TSP saves to OUT_ROOT/{method}_tsp/{method}_tsp/{area}/summary.json  OR
    #              OUT_ROOT/{method}_tsp/{area}/summary.json
    for p in [
        os.path.join(BASE, OUT_ROOT, f"{method}_tsp", f"{method}_tsp", area, "summary.json"),
        os.path.join(BASE, OUT_ROOT, f"{method}_tsp", area, "summary.json"),
    ]:
        if os.path.exists(p):
            return json.load(open(p, encoding='utf-8', errors='replace'))
    return None

for aid in AREAS:
    short = aid[5:12]  # e.g. "001_slo"
    row = [f"  {short:<15}"]
    d1 = load("m1_multiobj", aid)
    d4 = load("m4_kmeans", aid)
    d3 = load("m3_spatial", aid)
    for d, m in [(d1,"m1_multiobj"),(d4,"m4_kmeans"),(d3,"m3_spatial")]:
        if d:
            e = d.get("total_energy",0)*J2WH
            cv = d.get("balance_cv",0)
            vals[m].append(e); cvs[m].append(cv)
    row.append(f"{d1.get('total_energy',0)*J2WH:>8.0f}" if d1 else f"{'N/A':>8}")
    row.append(f"{d1.get('balance_cv',0):>7.3f}" if d1 else f"{'N/A':>7}")
    row.append(f"{d4.get('total_energy',0)*J2WH:>8.0f}" if d4 else f"{'N/A':>8}")
    row.append(f"{d3.get('total_energy',0)*J2WH:>8.0f}" if d3 else f"{'N/A':>8}")
    print("".join(row))

print(f"  {'─'*50}")
row_mean = [f"  {'MEAN':<15}"]
m1_mean = np.mean(vals["m1_multiobj"]) if vals["m1_multiobj"] else 0
m4_mean = np.mean(vals["m4_kmeans"])   if vals["m4_kmeans"]   else 0
m3_mean = np.mean(vals["m3_spatial"])  if vals["m3_spatial"]  else 0
cv1_mean = np.mean(cvs["m1_multiobj"]) if cvs["m1_multiobj"] else 0
row_mean += [f"{m1_mean:>8.0f}", f"{cv1_mean:>7.3f}", f"{m4_mean:>8.0f}", f"{m3_mean:>8.0f}"]
print("".join(row_mean))

if m4_mean > 0:
    sav = (m4_mean - m1_mean) / m4_mean * 100
    print(f"\n  M1 vs M4 savings: {sav:.1f}%   (paper: 17.2%)")
print(f"  Paper: M1=5055 Wh, M4=6119 Wh, M3=~5800 Wh")
print(f"  Ours:  M1={m1_mean:.0f} Wh, M4={m4_mean:.0f} Wh, M3={m3_mean:.0f} Wh")

# ── Save timing CSV ───────────────────────────────────────────────
import csv
tf = os.path.join(BASE, OUT_ROOT, "timing_8uav.csv")
with open(tf, 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(["area","m1_cluster_s","m3_cluster_s","m4_cluster_s"])
    for aid in AREAS:
        t = timing.get(aid, {})
        w.writerow([aid, t.get("m1_cluster_s",""), t.get("m3_cluster_s",""), t.get("m4_cluster_s","")])
print(f"\n  Timing → {tf}")
print("Done.")
