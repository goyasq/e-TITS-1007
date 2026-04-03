#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import csv

rows = []
with open('sensitivity_results.csv', encoding='utf-8') as f:
    for r in csv.DictReader(f):
        rows.append(r)

print("=== Gamma sensitivity (alpha=1.0, beta=1.0) ===")
print(f"  {'gamma':<8} {'area':<14} {'balance_cv':<14} {'max_uav_MJ'}")
for r in sorted(rows, key=lambda x: (x['task_id'][:10], float(x['gamma']))):
    if abs(float(r['alpha'])-1.0) < 0.01 and abs(float(r['beta'])-1.0) < 0.01:
        cv = float(r['clustering_balance_cv']) if r['clustering_balance_cv'] else 0
        maxe = float(r['clustering_max_uav_energy']) / 1e6 if r['clustering_max_uav_energy'] else 0
        print(f"  g={float(r['gamma']):<6.1f}  {r['task_id'][:12]:<14} {cv:<14.4f} {maxe:.3f}MJ")

print()
print("=== Alpha sensitivity (beta=1.0, gamma=2.0) ===")
print(f"  {'alpha':<8} {'area':<14} {'balance_cv':<14} {'max_uav_MJ'}")
for r in sorted(rows, key=lambda x: (x['task_id'][:10], float(x['alpha']))):
    if abs(float(r['beta'])-1.0) < 0.01 and abs(float(r['gamma'])-2.0) < 0.01:
        cv = float(r['clustering_balance_cv']) if r['clustering_balance_cv'] else 0
        maxe = float(r['clustering_max_uav_energy']) / 1e6 if r['clustering_max_uav_energy'] else 0
        print(f"  a={float(r['alpha']):<6.1f}  {r['task_id'][:12]:<14} {cv:<14.4f} {maxe:.3f}MJ")

print()
print("=== Beta sensitivity (alpha=1.0, gamma=2.0) ===")
print(f"  {'beta':<8} {'area':<14} {'balance_cv':<14} {'max_uav_MJ'}")
for r in sorted(rows, key=lambda x: (x['task_id'][:10], float(x['beta']))):
    if abs(float(r['alpha'])-1.0) < 0.01 and abs(float(r['gamma'])-2.0) < 0.01:
        cv = float(r['clustering_balance_cv']) if r['clustering_balance_cv'] else 0
        maxe = float(r['clustering_max_uav_energy']) / 1e6 if r['clustering_max_uav_energy'] else 0
        print(f"  b={float(r['beta']):<6.1f}  {r['task_id'][:12]:<14} {cv:<14.4f} {maxe:.3f}MJ")
