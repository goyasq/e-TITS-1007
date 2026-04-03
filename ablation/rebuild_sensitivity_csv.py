#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rebuild sensitivity_results.csv from stored clustering_sens_* directories."""
import os, json, csv

PRIMITIVES_DIR = 'optimized_path_primitives'
AREAS = [
    'area_001_slope_25.18_aspvar_84.13',
    'area_002_slope_26.50_aspvar_124.39',
    'area_003_slope_37.15_aspvar_43.68',
]
CSV_FIELDNAMES = [
    'task_id','alpha','beta','gamma','num_uavs','param_tag',
    'clustering_total_energy','clustering_max_uav_energy','clustering_min_uav_energy',
    'clustering_energy_std','clustering_balance_cv','clustering_balance_maxmin',
    'clustering_planning_time_sec',
    'tsp_total_energy','tsp_max_uav_energy','tsp_min_uav_energy',
    'tsp_energy_std','tsp_balance_cv','tsp_balance_maxmin','tsp_planning_time_sec',
    'tsp_num_clusters_solved','tsp_num_clusters_failed'
]

rows = []
for area in AREAS:
    area_dir = os.path.join(PRIMITIVES_DIR, area)
    if not os.path.isdir(area_dir):
        continue
    for d in sorted(os.listdir(area_dir)):
        if not d.startswith('clustering_sens_'):
            continue
        tag = d.replace('clustering_sens_', '')
        summary_path = os.path.join(area_dir, d, 'clustering_summary.json')
        if not os.path.exists(summary_path):
            continue
        with open(summary_path, encoding='utf-8') as f:
            cs = json.load(f)
        # Parse params from tag: a1p00_b1p00_g2p00
        parts = tag.split('_')
        alpha = beta = gamma = ''
        for p in parts:
            if p.startswith('a'):
                alpha = p[1:].replace('p', '.')
            elif p.startswith('b'):
                beta = p[1:].replace('p', '.')
            elif p.startswith('g'):
                gamma = p[1:].replace('p', '.')
        row = {
            'task_id': area,
            'alpha': alpha,
            'beta': beta,
            'gamma': gamma,
            'num_uavs': cs.get('num_uavs', 8),
            'param_tag': tag,
            'clustering_total_energy': cs.get('total_energy', ''),
            'clustering_max_uav_energy': cs.get('max_uav_energy', ''),
            'clustering_min_uav_energy': cs.get('min_uav_energy', ''),
            'clustering_energy_std': cs.get('energy_std', ''),
            'clustering_balance_cv': cs.get('balance_cv', ''),
            'clustering_balance_maxmin': cs.get('balance_maxmin', ''),
            'clustering_planning_time_sec': cs.get('planning_time_sec', ''),
            'tsp_total_energy': '',
            'tsp_max_uav_energy': '',
            'tsp_min_uav_energy': '',
            'tsp_energy_std': '',
            'tsp_balance_cv': '',
            'tsp_balance_maxmin': '',
            'tsp_planning_time_sec': '',
            'tsp_num_clusters_solved': '',
            'tsp_num_clusters_failed': '',
        }
        rows.append(row)

print(f'Recovered {len(rows)} rows')
gammas = sorted(set(float(r['gamma']) for r in rows))
alphas = sorted(set(float(r['alpha']) for r in rows))
betas = sorted(set(float(r['beta']) for r in rows))
print(f'Gammas: {gammas}')
print(f'Alphas: {alphas}')
print(f'Betas:  {betas}')

# Sort by area, alpha, beta, gamma
rows.sort(key=lambda r: (r['task_id'], float(r['alpha']), float(r['beta']), float(r['gamma'])))

with open('sensitivity_results.csv', 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES, extrasaction='ignore')
    writer.writeheader()
    writer.writerows(rows)
print('CSV rebuilt: sensitivity_results.csv')
print('\nSample rows:')
for r in rows[:6]:
    print(f"  a={r['alpha']}, b={r['beta']}, g={r['gamma']}, cv={r['clustering_balance_cv']}")
