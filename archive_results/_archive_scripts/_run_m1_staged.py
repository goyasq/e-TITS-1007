#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Run M1 with STAGED schedule + long time limit using ORIGINAL primitives
(optimized_path_primitives - same as backup).
This is the closest to the original paper configuration.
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
# Use the original primitives (same as backup)
PRIM_DIR = "optimized_path_primitives"
OUT_DIR = "results_staged_300s"

def run(cmd, label=""):
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=BASE,
                       encoding="utf-8", errors="replace")
    elapsed = time.time() - t0
    if r.returncode != 0:
        print(f"  [FAIL] {label} ({elapsed:.0f}s)")
        if r.stderr: print("  ERR:", r.stderr[-200:])
    else:
        print(f"  [OK]   {label} ({elapsed:.0f}s)")
    return r.returncode == 0

print("Running M1 with STAGED schedule (γ1=1.0 → γ2=3.0), time_limit=300s")
print(f"Primitives: {PRIM_DIR}  UAVs={NUM_UAVS}")
print()

# Step 1: M1 clustering with staged schedule + 300s
print("── M1 Staged clustering ──")
for a in AREAS:
    run([sys.executable, "05_clustering_m1_multiobj.py",
         "--task_id", a,
         "--num_uavs", str(NUM_UAVS),
         "--alpha", "1.0", "--beta", "1.0", "--gamma", "1.0",
         "--staged",
         "--alpha2", "1.0", "--beta2", "0.8", "--gamma2", "3.0",
         "--time_limit", "300",
         "--base_dir", PRIM_DIR],
        f"M1-staged {a[:20]}")

# Step 2: TSP
print("\n── TSP (5s/cluster) ──")
for a in AREAS:
    run([sys.executable, "09_run_primitive_tsp.py",
         "--task_id", a,
         "--clustering_method", "m1_multiobj",
         "--time_limit", "5",
         "--primitives_dir", PRIM_DIR,
         "--output_dir", OUT_DIR],
        f"TSP {a[:20]}")

# Step 3: Collect results
print()
print("=" * 65)
print("RESULTS: M1-staged-300s vs paper claims")
print("=" * 65)

J2WH = 1/3600
energies, maxes, cvs = [], [], []
for a in AREAS:
    tsp_name = "m1_multiobj_tsp"
    # Try both path formats
    for sf_path in [
        os.path.join(BASE, OUT_DIR, tsp_name, tsp_name, a, "summary.json"),
        os.path.join(BASE, OUT_DIR, tsp_name, a, "summary.json"),
    ]:
        if os.path.exists(sf_path):
            d = json.load(open(sf_path, encoding="utf-8", errors="replace"))
            e = d.get("total_energy", 0) * J2WH
            mx = d.get("max_uav_energy", 0) * J2WH
            cv = d.get("balance_cv", d.get("energy_balance_ratio", 0))
            energies.append(e)
            maxes.append(mx)
            cvs.append(cv)
            print(f"  {a[:20]}: {e:.0f}Wh  max={mx:.0f}Wh  cv={cv:.3f}")
            break

if energies:
    print(f"\n  Mean: {sum(energies)/len(energies):.0f} Wh  (paper M1: 5055 Wh, our 8uav M1: 6274 Wh)")
    print(f"  Max:  {sum(maxes)/len(maxes):.0f} Wh  (paper: 746 Wh)")
    print(f"  CV:   {sum(cvs)/len(cvs):.3f}  (paper: 0.323)")
