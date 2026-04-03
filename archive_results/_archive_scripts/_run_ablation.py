#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Ablation study: systematically disable each term in M1's objective.
  - α=0: no cohesion term
  - β=0: no balance term
  - γ=0: no outlier penalty
  - α=1,β=1,γ=0.5 (sensitivity optimum)
  - α=1,β=1,γ=2.0 (default / energy-optimal)
Run on 2 areas for speed.
"""
import os, subprocess, sys, json, time
import numpy as np

BASE = r"e:\TITS修改\论文二1007"
J2WH = 1 / 3600
AREAS = [
    "area_001_slope_25.18_aspvar_84.13",
    "area_002_slope_26.50_aspvar_124.39",
    "area_003_slope_37.15_aspvar_43.68",
    "area_004_slope_25.14_aspvar_103.62",
    "area_005_slope_25.32_aspvar_64.45",
    "area_006_slope_20.20_aspvar_45.36",
]
NUM_UAVS = 8
PRIM_DIR = "optimized_primitives_1m"

ABLATION_CONFIGS = [
    ("α=0 (no cohesion)",  "0.0", "1.0", "1.0"),
    ("β=0 (no balance)",   "1.0", "0.0", "1.0"),
    ("γ=0 (no outlier)",   "1.0", "1.0", "0.0"),
    ("γ=0.5 (sens.opt)",   "1.0", "1.0", "0.5"),
    ("γ=2.0 (default)",    "1.0", "1.0", "2.0"),
    ("γ=5.0 (high pnlty)", "1.0", "1.0", "5.0"),
]

def run(cmd, label=""):
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=BASE,
                       encoding="utf-8", errors="replace")
    elapsed = time.time() - t0
    ok = r.returncode == 0
    if not ok and r.stderr:
        print(f"    ERR: {r.stderr[-150:]}")
    return ok, elapsed

def collect(out_dir):
    energies, cvs, maxes = [], [], []
    for a in AREAS:
        for sf in [
            os.path.join(BASE, out_dir, "m1_multiobj_tsp", "m1_multiobj_tsp", a, "summary.json"),
            os.path.join(BASE, out_dir, "m1_multiobj_tsp", a, "summary.json"),
        ]:
            if os.path.exists(sf):
                d = json.load(open(sf, encoding="utf-8", errors="replace"))
                energies.append(d.get("total_energy", 0) * J2WH)
                maxes.append(d.get("max_uav_energy", 0) * J2WH)
                cvs.append(d.get("balance_cv", d.get("energy_balance_ratio", 0)))
                break
    return (sum(energies)/len(energies) if energies else 0,
            sum(maxes)/len(maxes) if maxes else 0,
            sum(cvs)/len(cvs) if cvs else 0,
            len(energies))

print("Ablation Study: M1 objective terms")
print(f"Primitives: {PRIM_DIR}  UAVs={NUM_UAVS}  time_limit=60s")
print()

results_table = []

for name, alpha, beta, gamma in ABLATION_CONFIGS:
    tag = f"a{alpha}_b{beta}_g{gamma}".replace(".", "")
    out_dir = f"results_ablation_{tag}"
    
    print(f"── {name} (α={alpha} β={beta} γ={gamma}) ──")
    
    # Clustering
    all_ok = True
    for a in AREAS:
        ok, t = run([sys.executable, "05_clustering_m1_multiobj.py",
                     "--task_id", a,
                     "--num_uavs", str(NUM_UAVS),
                     "--alpha", alpha, "--beta", beta, "--gamma", gamma,
                     "--time_limit", "60",
                     "--base_dir", PRIM_DIR],
                    f"  cluster {a[:15]}")
        all_ok = all_ok and ok
    
    # TSP
    for a in AREAS:
        ok, t = run([sys.executable, "09_run_primitive_tsp.py",
                     "--task_id", a,
                     "--clustering_method", "m1_multiobj",
                     "--time_limit", "5",
                     "--primitives_dir", PRIM_DIR,
                     "--output_dir", out_dir],
                    f"  TSP {a[:15]}")
    
    e_mean, e_max, cv, n = collect(out_dir)
    results_table.append((name, alpha, beta, gamma, e_mean, e_max, cv, n))
    print(f"  → mean={e_mean:.0f}Wh  max={e_max:.0f}Wh  cv={cv:.3f}  (n={n})")
    print()

print()
print("=" * 75)
print(f"{'Config':<22} | {'α':>5} {'β':>5} {'γ':>5} | {'Mean Wh':>9} | {'Max Wh':>8} | {'CV':>7} |")
print("-" * 75)
for name, alpha, beta, gamma, e_mean, e_max, cv, n in results_table:
    print(f"{name:<22} | {alpha:>5} {beta:>5} {gamma:>5} | {e_mean:>9.0f} | {e_max:>8.0f} | {cv:>7.3f} |")
print("-" * 75)
print(f"{'Paper M1':22} | {'1.0':>5} {'1.0':>5} {'?':>5} | {'5055':>9} | {'746':>8} | {'0.323':>7} |")
print(f"{'Paper M4 (ref)':22} | {' - ':>5} {' - ':>5} {' - ':>5} | {'6119':>9} | {'  -':>8} | {'0.171':>7} |")
