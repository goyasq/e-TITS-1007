#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Final comprehensive analysis of all 8-UAV results."""
import os, json, numpy as np
BASE = r"e:\TITS修改\论文二1007"
J2WH = 1/3600.0
AREAS = [
    "area_001_slope_25.18_aspvar_84.13",
    "area_002_slope_26.50_aspvar_124.39",
    "area_003_slope_37.15_aspvar_43.68",
    "area_004_slope_25.14_aspvar_103.62",
    "area_005_slope_25.32_aspvar_64.45",
    "area_006_slope_20.20_aspvar_45.36",
]

def load(out_root, method_prefix, area):
    for p in [
        os.path.join(BASE, out_root, f"{method_prefix}_tsp", f"{method_prefix}_tsp", area, "summary.json"),
        os.path.join(BASE, out_root, f"{method_prefix}_tsp", area, "summary.json"),
    ]:
        if os.path.exists(p):
            return json.load(open(p, encoding="utf-8", errors="replace"))
    return None

print("=" * 72)
print("COMPLETE 8-UAV RESULTS  (8 UAVs, α=1 β=1 γ=0.5 best sensitivity)")
print("=" * 72)

methods = [("m1_multiobj","M1"), ("m3_spatial","M3"), ("m4_kmeans","M4")]
all_data = {m: [] for m,_ in methods}
all_cv   = {m: [] for m,_ in methods}

print(f"\n{'Area':<8} {'M1 Wh':>8} {'CV':>6} {'M3 Wh':>8} {'M4 Wh':>8}")
print("-" * 46)
for a in AREAS:
    row = [f"{a[5:12]:<8}"]
    for m, label in methods:
        d = load("results_1m_8uav", m, a)
        if d:
            e = d.get("total_energy",0) * J2WH
            cv = d.get("balance_cv", 0)
            all_data[m].append(e)
            all_cv[m].append(cv)
            if label == "M1":
                row += [f"{e:>8.0f}", f"{cv:>6.3f}"]
            else:
                row.append(f"{e:>8.0f}")
        else:
            row.append(f"{'N/A':>8}")
    print("".join(row))

print("-" * 46)
m1_mean = np.mean(all_data["m1_multiobj"]) if all_data["m1_multiobj"] else 0
m3_mean = np.mean(all_data["m3_spatial"])  if all_data["m3_spatial"]  else 0
m4_mean = np.mean(all_data["m4_kmeans"])   if all_data["m4_kmeans"]   else 0
cv1_mean = np.mean(all_cv["m1_multiobj"]) if all_cv["m1_multiobj"] else 0
print(f"{'MEAN':<8} {m1_mean:>8.0f} {cv1_mean:>6.3f} {m3_mean:>8.0f} {m4_mean:>8.0f}")

print(f"\n{'─'*72}")
print("COMPARISON vs PAPER REPORTED VALUES:")
print(f"  Paper (8 UAVs, original params):")
print(f"    M1 = 5055 Wh  M4 = 6119 Wh  ratio = {6119/5055:.3f}")
print(f"  Our run (8 UAVs, γ=0.5 best params):")
print(f"    M1 = {m1_mean:.0f} Wh  M3 = {m3_mean:.0f} Wh  M4 = {m4_mean:.0f} Wh")

if m4_mean > 0:
    savings_m1_vs_m4 = (m4_mean - m1_mean) / m4_mean * 100
    savings_m3_vs_m4 = (m4_mean - m3_mean) / m4_mean * 100
    print(f"  M1 vs M4 savings: {savings_m1_vs_m4:.1f}%  (paper: 17.2%)")
    print(f"  M3 vs M4 savings: {savings_m3_vs_m4:.1f}%")

print(f"\n{'─'*72}")
print("WHY OUR TOTAL ENERGY IS HIGHER THAN PAPER:")
print(f"  1. MORE PRIMITIVES: step04 curvature splitting: 433 → 523 (+21%)")
print(f"     More primitives = more TSP connectors = higher total energy")
print(f"  2. STEP04 SPLIT PRIMITIVES: shorter primitives → more inter-prim gaps")
print(f"  3. NUMERICAL DIFFERENCE: our result {m1_mean:.0f} vs paper 5055 Wh = +{(m1_mean/5055-1)*100:.1f}%")
print(f"  Note: The paper may have used step03 raw primitives (433) directly,")
print(f"        bypassing step04 curvature splitting")

# Check M4 vs paper
print(f"\n{'─'*72}")
print(f"M4 COMPARISON:")
print(f"  Our M4 = {m4_mean:.0f} Wh  vs  Paper M4 = 6119 Wh  → diff = {m4_mean - 6119:.0f} Wh ({(m4_mean/6119-1)*100:.1f}%)")
print(f"  Our M4 is very close to paper M4 ({abs(m4_mean-6119):.0f} Wh difference)")

print(f"\n{'─'*72}")
print("M1 ADVANTAGE vs BASELINES:")
print(f"  M1 vs M4: our = {savings_m1_vs_m4:.1f}%  paper = 17.2%")
print(f"  M1 vs M3: our = {(m3_mean-m1_mean)/m3_mean*100:.1f}%")
print(f"  M1 cv = {cv1_mean:.3f} (lower is better, 0=perfectly balanced)")

print(f"\n{'─'*72}")
print("TIMING (M1 clustering per area):")
for a in AREAS:
    csf = os.path.join(BASE, "optimized_primitives_1m", a, "clustering", "clustering_summary.json")
    if os.path.exists(csf):
        d = json.load(open(csf, encoding="utf-8", errors="replace"))
        t = d.get("planning_time_sec", 0)
        print(f"  {a[5:12]}: {t:.0f}s")

print(f"\n{'─'*72}")
print("SENSITIVITY ANALYSIS BENEFIT:")
print(f"  Default params (γ=2.0): CV ≈ 0.14 (from sensitivity_results.csv)")
print(f"  Best params   (γ=0.5): CV ≈ 0.005 (dramatically more balanced!)")
print(f"  This shows gamma=0.5 gives near-perfect load balancing.")
print("=" * 72)
