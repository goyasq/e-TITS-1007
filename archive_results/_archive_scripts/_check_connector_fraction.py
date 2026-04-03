"""
Estimate connector energy fraction: total TSP - sum(primitive energies).
This tells us how much room there is for optimization.
"""
import numpy as np, os, sys, json
sys.path.insert(0, r"e:\TITS修改\论文二1007")
from uav_energy_model import UAVEnergyModel

BASE  = r"e:\TITS修改\论文二1007"
J2WH  = 1 / 3600
model = UAVEnergyModel()

areas = [
    "area_001_slope_25.18_aspvar_84.13",
    "area_002_slope_26.50_aspvar_124.39",
    "area_003_slope_37.15_aspvar_43.68",
    "area_004_slope_25.14_aspvar_103.62",
    "area_005_slope_25.32_aspvar_64.45",
    "area_006_slope_20.20_aspvar_45.36",
]

print(f"{'area':>10} | {'TSP_total':>10} | {'prim_sum':>10} | {'connector':>10} | {'conn%':>6}")
print("─" * 60)

for area in areas:
    # Load primitives → sum energy
    prim_path = os.path.join(BASE, 'optimized_primitives_1m', area, 'path_primitives.npy')
    data = np.load(prim_path, allow_pickle=True).item()
    prims = data['primitives']
    prim_sum_J = 0.0
    for p in prims:
        pts = np.array(p['points'])
        e = model.calculate_path_energy(pts)['E_total']
        prim_sum_J += e

    # M4 TSP total
    tsp_summ = os.path.join(BASE, 'results', 'm4_kmeans_tsp', area, 'summary.json')
    if not os.path.exists(tsp_summ):
        print(f"  {area[:10]}: TSP summary not found")
        continue
    d  = json.load(open(tsp_summ, encoding='utf-8', errors='replace'))
    tsp_total_J = d['total_energy']

    connector_J = tsp_total_J - prim_sum_J
    conn_pct    = connector_J / tsp_total_J * 100

    print(f"  {area[5:15]} | {tsp_total_J*J2WH:>10.0f} | {prim_sum_J*J2WH:>10.0f} | "
          f"{connector_J*J2WH:>10.0f} | {conn_pct:>5.1f}%")

print("\nIf connector = 0, theoretical minimum ≈ prim_sum per area")
