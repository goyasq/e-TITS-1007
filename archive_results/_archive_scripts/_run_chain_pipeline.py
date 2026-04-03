#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run M1 + M4 clustering and TSP on chain-generated primitives, compare with baseline."""
import os, subprocess, sys, json, time
import numpy as np

BASE = r"e:\TITS修改\论文二1007"
AREAS = [
    "area_001_slope_25.18_aspvar_84.13",
    "area_002_slope_26.50_aspvar_124.39",
    "area_003_slope_37.15_aspvar_43.68",
    "area_004_slope_25.14_aspvar_103.62",
    "area_005_slope_25.32_aspvar_64.45",
    "area_006_slope_20.20_aspvar_45.36",
]
J2WH = 1 / 3600
NUM_UAVS = 8
CHAIN_PRIM_DIR = "chain_primitives_120m"
BASE_PRIM_DIR  = "optimized_primitives_1m"
CHAIN_OUT_DIR  = "results_chain_8uav"
BASE_OUT_DIR   = "results_1m_8uav"

def run(cmd, label=""):
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=BASE,
                       encoding="utf-8", errors="replace")
    elapsed = time.time() - t0
    if r.returncode != 0:
        print(f"  [FAIL] {label} ({elapsed:.0f}s)")
        print("  STDERR:", r.stderr[-300:] if r.stderr else "")
    else:
        print(f"  [OK]   {label} ({elapsed:.0f}s)")
    return r.returncode == 0

def collect_results(result_dir, method):
    """Read TSP summary results. Structure: result_dir/{method}_tsp/{method}_tsp/{area}/summary.json"""
    energies, maxes, cvs = [], [], []
    tsp_name = f"{method}_tsp"
    for a in AREAS:
        # Primary path format from 09_run_primitive_tsp.py
        sf = os.path.join(BASE, result_dir, tsp_name, tsp_name, a, "summary.json")
        if not os.path.exists(sf):
            # Alternative: direct under result_dir/tsp_name/area/
            sf = os.path.join(BASE, result_dir, tsp_name, a, "summary.json")
        if os.path.exists(sf):
            d = json.load(open(sf, encoding="utf-8", errors="replace"))
            energies.append(d.get("total_energy", 0) * J2WH)
            maxes.append(d.get("max_uav_energy", 0) * J2WH)
            cvs.append(d.get("balance_cv", d.get("energy_balance_ratio", 0)))
    return energies, maxes, cvs


print("=" * 70)
print("Chain-Generated Primitives: Full Pipeline")
print("=" * 70)

# ── Step 1: Run M4 K-Means on chain primitives ──
print("\n── M4 K-Means clustering on CHAIN primitives ──")
for a in AREAS:
    ok = run([sys.executable, "_run_m4_numpy.py",
              "--task_id", a,
              "--num_uavs", str(NUM_UAVS),
              "--base_dir", CHAIN_PRIM_DIR],
             f"M4 chain {a[:20]}")

# ── Step 2: Run M4 TSP on chain primitives ──
print("\n── M4 TSP on CHAIN primitives ──")
os.makedirs(CHAIN_OUT_DIR, exist_ok=True)
for a in AREAS:
    ok = run([sys.executable, "09_run_primitive_tsp.py",
              "--task_id", a,
              "--clustering_method", "m4_kmeans",
              "--time_limit", "5",
              "--primitives_dir", CHAIN_PRIM_DIR,
              "--output_dir", CHAIN_OUT_DIR],
             f"TSP M4 chain {a[:20]}")

# ── Step 3: Run M1 on chain primitives ──
print("\n── M1 Multi-Obj clustering on CHAIN primitives ──")
for a in AREAS:
    ok = run([sys.executable, "05_clustering_m1_multiobj.py",
              "--task_id", a,
              "--num_uavs", str(NUM_UAVS),
              "--alpha", "1.0", "--beta", "1.0", "--gamma", "0.5",
              "--time_limit", "60",
              "--base_dir", CHAIN_PRIM_DIR],
             f"M1 chain {a[:20]}")

# ── Step 4: Run M1 TSP on chain primitives ──
print("\n── M1 TSP on CHAIN primitives ──")
for a in AREAS:
    ok = run([sys.executable, "09_run_primitive_tsp.py",
              "--task_id", a,
              "--clustering_method", "m1_multiobj",
              "--time_limit", "5",
              "--primitives_dir", CHAIN_PRIM_DIR,
              "--output_dir", CHAIN_OUT_DIR],
             f"TSP M1 chain {a[:20]}")

# ── Results Summary ──
print("\n" + "=" * 70)
print("RESULTS COMPARISON")
print("=" * 70)
print(f"{'Method':<25} | {'Mean Total Wh':>13} | {'Mean Max Wh':>11} | {'Mean CV':>8}")
print("-" * 70)

def print_row(label, result_dir, method):
    energies, maxes, cvs = collect_results(result_dir, method)
    if energies:
        print(f"{label:<25} | {sum(energies)/len(energies):>13.0f} | {sum(maxes)/len(maxes):>11.0f} | {sum(cvs)/len(cvs):>8.3f}")
    else:
        print(f"{label:<25} | {'NO DATA':>13} | {'':>11} | {'':>8}")

print_row("Baseline M4 (1m prim)", BASE_OUT_DIR, "m4_kmeans")
print_row("Chain M4 (120m chain)", CHAIN_OUT_DIR, "m4_kmeans")
print_row("Baseline M1 (1m prim)", BASE_OUT_DIR, "m1_multiobj")
print_row("Chain M1 (120m chain)", CHAIN_OUT_DIR, "m1_multiobj")
print("-" * 70)
print("Paper: M1=5055 Wh   M4=6119 Wh")
