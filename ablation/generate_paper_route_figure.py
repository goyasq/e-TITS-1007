#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
generate_paper_route_figure_v2.py - New visualization with better path visibility
Key improvements:
1. Higher contrast colors
2. Thicker lines with edge outlines
3. Better alpha blending
4. Reverse drawing order (sparse areas drawn last, on top)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import argparse
import json

# Use Times New Roman fonts
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 16
plt.rcParams['axes.titlesize'] = 18
plt.rcParams['axes.labelsize'] = 16
plt.rcParams['legend.fontsize'] = 14

parser = argparse.ArgumentParser(description='Generate paper-quality route visualization (v2)')
parser.add_argument('--task_id', type=str, required=True)
parser.add_argument('--method', type=str, default='m1_multiobj_tsp')
parser.add_argument('--output_name', type=str, default='paper_routes_m1')
args = parser.parse_args()

print(f"[V2] Generating paper figure for {args.task_id} using {args.method}")

# Load terrain
task_areas_dir = 'task_areas'
dem_file = os.path.join(task_areas_dir, f'{args.task_id}_dem.npy')
x_file = os.path.join(task_areas_dir, f'{args.task_id}_x_meters.npy')
y_file = os.path.join(task_areas_dir, f'{args.task_id}_y_meters.npy')

dem_data = np.load(dem_file)
x_meters = np.load(x_file)
y_meters = np.load(y_file)

# Load results
result_dir = os.path.join('results', args.method, args.task_id)
summary_file = os.path.join(result_dir, 'summary.json')

with open(summary_file, 'r') as f:
    summary = json.load(f)

# Create figure
fig, ax = plt.subplots(1, 1, figsize=(9, 7.5), dpi=300)

# Terrain colormap - use more muted colors so paths stand out
terrain_colors = [
    (0.85, 0.90, 0.85),  # Very light gray-green (low elevation)
    (0.80, 0.85, 0.75),  # Light tan
    (0.75, 0.78, 0.70),  # Light olive
    (0.70, 0.72, 0.65),  # Medium gray-green
    (0.65, 0.65, 0.60),  # Gray
    (0.60, 0.58, 0.55),  # Dark gray
    (0.55, 0.53, 0.50),  # Very dark gray (high elevation)
]
terrain_cmap = LinearSegmentedColormap.from_list('terrain', terrain_colors, N=256)

extent = [x_meters.min(), x_meters.max(), y_meters.min(), y_meters.max()]
ax.imshow(dem_data, cmap=terrain_cmap, extent=extent, origin='lower', alpha=0.6)

# High-contrast colors for UAVs (vivid and distinct)
uav_colors = [
    '#E91E63',  # Pink/Magenta - UAV 1
    '#2196F3',  # Blue - UAV 2
    '#4CAF50',  # Green - UAV 3
    '#9C27B0',  # Deep Purple - UAV 4
    '#FF9800',  # Orange - UAV 5
    '#795548',  # Brown - UAV 6
    '#00BCD4',  # Cyan - UAV 7
    '#F44336',  # Red - UAV 8
]

# Load all paths first and calculate their densities
num_clusters = summary.get('num_uavs', summary.get('num_clusters', 8))
paths_data = []

for cluster_id in range(num_clusters):
    # Try different path file locations
    path_file_candidates = [
        os.path.join(result_dir, f'cluster_{cluster_id}_path.npy'),    # Standard format
        os.path.join(result_dir, f'cluster_{cluster_id+1}_path.npy'),  # B2 format (1-indexed)
        os.path.join(result_dir, f'cluster_{cluster_id+1}', 'complete_path.npy'),  # B1 format
    ]
    
    path_file = None
    for candidate in path_file_candidates:
        if os.path.exists(candidate):
            path_file = candidate
            break
    
    if path_file is None:
        continue
    
    path = np.load(path_file)
    
    if len(path) > 1:
        # Calculate path density (points per area)
        x_range = path[:, 0].max() - path[:, 0].min()
        y_range = path[:, 1].max() - path[:, 1].min()
        area = max(x_range * y_range, 1)  # Avoid division by zero
        density = len(path) / area
        
        paths_data.append({
            'cluster_id': cluster_id,
            'path': path,
            'density': density
        })

# Sort by density - draw dense paths first, sparse paths last (on top)
paths_data.sort(key=lambda x: x['density'], reverse=True)

print(f"[V2] Drawing {len(paths_data)} UAV paths (sparse areas will be drawn last)...")

depot_point = None

for data in paths_data:
    cluster_id = data['cluster_id']
    path = data['path']
    color = uav_colors[cluster_id % len(uav_colors)]
    
    # Save depot point from first path
    if depot_point is None and len(path) > 0:
        depot_point = path[0]
    
    # Draw path with BLACK outline first (for visibility)
    ax.plot(path[:, 0], path[:, 1], color='black', linewidth=4.5, 
           alpha=1.0, zorder=10, solid_capstyle='round')
    
    # Then draw the colored path on top
    ax.plot(path[:, 0], path[:, 1], color=color, linewidth=3.2, 
           alpha=1.0, zorder=11, solid_capstyle='round',
           label=f'UAV {cluster_id+1}')
    
    print(f"  UAV {cluster_id+1}: {len(path)} points, density={data['density']:.2e}")

# Mark depot with larger marker
if depot_point is not None:
    ax.scatter(depot_point[0], depot_point[1], color='yellow', s=400, marker='*',
              edgecolors='black', linewidths=3, zorder=20, label='Depot')

# Legend
legend = ax.legend(
    loc='center left',
    bbox_to_anchor=(1.02, 0.5),
    fontsize=14,
    framealpha=0.98,
    edgecolor='black',
    fancybox=False,
)

# Title and labels
method_names = {
    'm1_multiobj_tsp': 'M1 Multi-Objective',
    'm2_altitude_tsp': 'M2 Altitude-Based',
    'm3_spatial_tsp': 'M3 Spatial Strip',
    'm4_random_tsp': 'M4 Random',
    'b1_lawnmower': 'B1 Lawnmower',
    'b2_grid_altitude': 'B2 Grid-Altitude'
}
method_display = method_names.get(args.method, args.method)
total_energy_mj = summary.get('total_energy_MJ', summary.get('total_energy_J', 0) / 1e6)
balance_ratio = summary.get('energy_balance_ratio', summary.get('cv', 0))

title = f'Multi-UAV Coverage Paths: {method_display}\n'
title += f'Total Energy: {total_energy_mj:.2f}MJ, Balance Ratio: {balance_ratio:.3f}'
ax.set_title(title, fontsize=18, fontweight='bold', pad=18)
ax.set_xlabel('X (meters)', fontsize=16, fontweight='bold')
ax.set_ylabel('Y (meters)', fontsize=16, fontweight='bold')

ax.tick_params(axis='both', which='major', labelsize=14)
ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)

plt.subplots_adjust(right=0.78, top=0.9, left=0.12, bottom=0.1)

# Save
output_file = f'results/{args.output_name}.pdf'
plt.savefig(output_file, dpi=300, bbox_inches='tight')
plt.savefig(output_file.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
plt.close()

print(f"[V2] Saved: {output_file}")
print(f"[V2] Saved: {output_file.replace('.pdf', '.png')}")

