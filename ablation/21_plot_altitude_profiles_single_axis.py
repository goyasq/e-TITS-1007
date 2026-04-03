#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
21_plot_altitude_profiles_single_axis.py

为所有方法（包括M4_kmeans和B3）生成单轴高度剖面图
"""

import os
import json
import glob
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator
import matplotlib

matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
matplotlib.rcParams['axes.unicode_minus'] = False
plt.rcParams.update({'font.size': 14})

UAV_COLORS = [
    '#D32F2F', '#1976D2', '#388E3C', '#7B1FA2',
    '#F57C00', '#5D4037', '#00796B', '#C2185B'
]

FLIGHT_AGL = 50.0  # m


def plot_single_axis_profile(method, task_id, task_areas_dir='task_areas', result_dir='results'):
    """Generate single-axis altitude profile for one method on one task area."""
    
    print(f"  Processing {method} - {task_id}...")

    # Load terrain tile
    dem_file = os.path.join(task_areas_dir, f'{task_id}_dem.npy')
    x_file = os.path.join(task_areas_dir, f'{task_id}_x_meters.npy')
    y_file = os.path.join(task_areas_dir, f'{task_id}_y_meters.npy')

    if not os.path.exists(dem_file):
        print(f"    [SKIP] DEM file not found: {dem_file}")
        return

    dem_data = np.load(dem_file)
    x_meters = np.load(x_file)
    y_meters = np.load(y_file)

    # Load method result summary to know num_uavs
    result_path = os.path.join(result_dir, method, task_id)
    summary_file = os.path.join(result_path, 'summary.json')
    
    if not os.path.exists(summary_file):
        print(f"    [SKIP] Summary file not found: {summary_file}")
        return
        
    with open(summary_file, 'r', encoding='utf-8') as f:
        summary = json.load(f)
    num_uavs = summary.get('num_uavs', summary.get('num_clusters', 8))

    # Prepare terrain interpolator
    x_coords = x_meters[0, :]
    y_coords = y_meters[:, 0]
    dem_interp = dem_data.copy()

    if x_coords[0] > x_coords[-1]:
        x_coords = x_coords[::-1]
        dem_interp = dem_interp[:, ::-1]

    if y_coords[0] > y_coords[-1]:
        y_coords = y_coords[::-1]
        dem_interp = dem_interp[::-1, :]

    interp_terrain = RegularGridInterpolator(
        (y_coords, x_coords), dem_interp,
        method='linear', bounds_error=False, fill_value=None
    )

    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)

    max_dist_km = 0.0
    min_alt, max_alt = float('inf'), float('-inf')
    plotted_count = 0

    for uav_id in range(num_uavs):
        # Try to find the cluster path file (multiple naming conventions)
        path_candidates = [
            os.path.join(result_path, f'cluster_{uav_id+1}_path.npy'),
            os.path.join(result_path, f'cluster_{uav_id}_path.npy'),
            os.path.join(result_path, f'cluster_{uav_id+1}', 'complete_path.npy'),
        ]

        path_file = None
        for cand in path_candidates:
            if os.path.exists(cand):
                path_file = cand
                break

        if path_file is None:
            continue

        try:
            path = np.load(path_file)
            if len(path) == 0:
                continue

            # Distance along path
            distances = np.zeros(len(path))
            for i in range(1, len(path)):
                dx = path[i, 0] - path[i-1, 0]
                dy = path[i, 1] - path[i-1, 1]
                distances[i] = distances[i-1] + np.sqrt(dx*dx + dy*dy)
            distances_km = distances / 1000.0

            # Terrain elevation at path points
            terrain_elev = interp_terrain(path[:, [1, 0]])
            flight_alt = terrain_elev + FLIGHT_AGL

            color = UAV_COLORS[uav_id % len(UAV_COLORS)]
            ax.plot(distances_km, flight_alt, color=color,
                    linewidth=2.0, label=f'UAV {uav_id+1}')

            max_dist_km = max(max_dist_km, distances_km[-1])
            min_alt = min(min_alt, np.min(flight_alt))
            max_alt = max(max_alt, np.max(flight_alt))
            plotted_count += 1
            
        except Exception as e:
            print(f"    [WARN] Error loading path for UAV {uav_id+1}: {e}")
            continue

    if plotted_count == 0:
        print(f"    [SKIP] No valid paths found")
        plt.close(fig)
        return

    # Only show first half of the path
    if max_dist_km > 0:
        ax.set_xlim(0, max_dist_km * 0.5)
        
    if np.isfinite(min_alt) and np.isfinite(max_alt):
        pad = 0.05 * (max_alt - min_alt if max_alt > min_alt else 10.0)
        ax.set_ylim(min_alt - pad, max_alt + pad)

    ax.set_xlabel('Distance along path (km)', fontsize=18, fontweight='bold')
    ax.set_ylabel('Flight altitude (m ASL)', fontsize=18, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    # No legend (as requested by user)
    ax.tick_params(axis='both', which='major', labelsize=15)

    plt.tight_layout()

    out_name = f'altitude_profile_singleaxis_{method}_{task_id}.png'
    out_path = os.path.join('results', out_name)
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"    [OK] Saved to {out_path}")


def main():
    """Batch generate altitude profiles for all methods and all task areas."""
    
    print("="*70)
    print("Batch generating single-axis altitude profiles (including M4 and B3)")
    print("="*70)
    
    # Define all methods (updated to include M4_kmeans and B3)
    methods = [
        'm1_multiobj_tsp',
        'm2_altitude_tsp',
        'm3_spatial_tsp',
        'm4_kmeans_tsp',
        'm5_random_tsp',
        'b1_lawnmower',
        'b2_grid_altitude',
        'b3_grid_kmeans'
    ]
    
    task_areas_dir = 'task_areas'
    result_dir = 'results'
    
    # Get all task IDs from DEM files
    dem_files = glob.glob(os.path.join(task_areas_dir, '*_dem.npy'))
    task_ids = []
    for dem_file in dem_files:
        basename = os.path.basename(dem_file)
        task_id = basename.replace('_dem.npy', '')
        if 'simulated' not in task_id.lower():
            task_ids.append(task_id)
    
    task_ids = sorted(task_ids)
    
    print(f"\nFound {len(task_ids)} task areas")
    print(f"Will process {len(methods)} methods")
    print(f"Total plots to generate: {len(methods) * len(task_ids)}\n")
    
    count_success = 0
    count_skip = 0
    
    for method in methods:
        print(f"[{methods.index(method)+1}/{len(methods)}] Method: {method}")
        for task_id in task_ids:
            try:
                plot_single_axis_profile(method, task_id, task_areas_dir, result_dir)
                count_success += 1
            except Exception as e:
                print(f"    [ERROR] {task_id}: {e}")
                count_skip += 1
        print()
    
    print("="*70)
    print(f"DONE: Generated {count_success} plots, skipped {count_skip}")
    print("="*70)


if __name__ == '__main__':
    main()

