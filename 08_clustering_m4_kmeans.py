#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
08_clustering_m4_kmeans.py: M4 (CAPG+K-Means) -- standard 2D K-Means clustering baseline.
Applies scikit-learn K-Means on primitive 2D centroids to partition the primitive
set into K spatially compact clusters. Same routing framework as M1 but with
standard K-Means clustering instead of multi-objective optimization.
See README.md for overall project structure and pipeline execution order.
"""

"""
08_clustering_m4_kmeans.py: M4 K-means clustering - Applies standard K-means algorithm on the 2D centroids of primitives with K = number of UAVs. This is a conventional spatial clustering baseline that ignores terrain altitude and energy costs.

See README.md for overall project structure and pipeline execution order.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree
import time
import argparse
import json
import pickle

parser = argparse.ArgumentParser(description='M4: K-means Spatial Clustering (Primitive-based)')
parser.add_argument('--task_id', type=str, required=True)
parser.add_argument('--num_uavs', type=int, default=8)
parser.add_argument('--base_dir', type=str, default='optimized_path_primitives')
parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
args = parser.parse_args()

print("="*80)
print("M4: K-means Spatial Clustering (Primitive-based)")
print("="*80)
print(f"Task: {args.task_id}")
print(f"UAVs: {args.num_uavs}")
print(f"Random seed: {args.seed}")
print("="*80)


def kmeans_spatial_clustering(primitive_endpoints, num_uavs, seed=42):
    """K-means clustering on 2D centroids of primitives
    
    This is a standard spatial clustering baseline that:
    - Computes the 2D centroid (x, y) of each primitive from its endpoints
    - Applies K-means clustering with K = num_uavs
    - Returns cluster assignments
    
    Args:
        primitive_endpoints: List of (start, end) tuples for each primitive
        num_uavs: Number of clusters (UAVs)
        seed: Random seed for K-means initialization
    
    Returns:
        labels: Array of cluster assignments (0 to num_uavs-1)
    """
    n_primitives = len(primitive_endpoints)
    
    # Compute 2D centroid for each primitive
    centroids = []
    for start, end in primitive_endpoints:
        # Only use x, y coordinates (ignore z)
        centroid_2d = (start[:2] + end[:2]) / 2.0
        centroids.append(centroid_2d)
    
    centroids = np.array(centroids)
    
    print(f"   Computing K-means on {n_primitives} primitive centroids...")
    
    # Apply K-means clustering
    kmeans = KMeans(
        n_clusters=num_uavs,
        random_state=seed,
        n_init=10,  # Multiple initializations for robustness
        max_iter=300
    )
    labels = kmeans.fit_predict(centroids)
    
    print(f"   K-means converged in {kmeans.n_iter_} iterations")
    print(f"   Inertia (sum of squared distances): {kmeans.inertia_:.0f}")
    
    return labels


def compute_cluster_cohesion(endpoints):
    """Compute MST length of endpoints"""
    if len(endpoints) <= 1:
        return 0.0
    
    dist_matrix = cdist(endpoints, endpoints, metric='euclidean')
    mst = minimum_spanning_tree(dist_matrix)
    return mst.sum()


def compute_objective(assignments, primitive_endpoints, primitive_energies, num_uavs, alpha, beta, gamma=0.0,
                      outlier_mode: str = 'soft_radius', radius_threshold: float = None):
    """Compute objective function with outlier penalty
    
    outlier_mode:
      - 'percentile': sum of top 10% farthest endpoint distances to centroid
      - 'soft_radius': sum of max(0, d - radius_threshold) for all endpoints
    """
    total_cohesion = 0.0
    total_outlier_penalty = 0.0
    cluster_energies = []
    
    for c in range(num_uavs):
        cluster_indices = np.where(assignments == c)[0]
        
        if len(cluster_indices) > 0:
            # Collect endpoints
            endpoints = []
            for idx in cluster_indices:
                start, end = primitive_endpoints[idx]
                endpoints.append(start[:2])
                endpoints.append(end[:2])
            endpoints = np.array(endpoints)
            
            # Cohesion (MST)
            cohesion = compute_cluster_cohesion(endpoints)
            total_cohesion += cohesion
            
            # Outlier penalty
            if len(endpoints) > 1:
                centroid = endpoints.mean(axis=0)
                distances = np.sqrt(np.sum((endpoints - centroid)**2, axis=1))
                if outlier_mode == 'percentile':
                    # Take top 10% farthest points (at least 1)
                    num_outliers = max(1, int(len(distances) * 0.1))
                    top_distances = np.partition(distances, -num_outliers)[-num_outliers:]
                    total_outlier_penalty += top_distances.sum()
                elif outlier_mode == 'soft_radius':
                    if radius_threshold is None:
                        # fallback: use 10% percentile as threshold if not provided
                        r0 = np.percentile(distances, 90.0)
                    else:
                        r0 = radius_threshold
                    over = distances - r0
                    over[over < 0] = 0.0
                    total_outlier_penalty += over.sum()
                else:
                    # default to percentile
                    num_outliers = max(1, int(len(distances) * 0.1))
                    top_distances = np.partition(distances, -num_outliers)[-num_outliers:]
                    total_outlier_penalty += top_distances.sum()
            
            # Energy
            energy = primitive_energies[cluster_indices].sum()
            cluster_energies.append(energy)
        else:
            cluster_energies.append(0.0)
    
    cluster_energies = np.array(cluster_energies)
    
    # Balance: standard deviation
    energy_balance = np.std(cluster_energies) if cluster_energies.sum() > 0 else 0.0
    
    # Normalize
    avg_energy = primitive_energies.mean()
    avg_distance = 100.0
    n_primitives = len(primitive_energies)
    
    cohesion_normalized = total_cohesion / (n_primitives * avg_distance)
    balance_normalized = energy_balance / avg_energy
    outlier_normalized = total_outlier_penalty / (num_uavs * avg_distance)
    
    objective = alpha * cohesion_normalized + beta * balance_normalized + gamma * outlier_normalized
    
    return objective, total_cohesion, energy_balance, cluster_energies, total_outlier_penalty


def main():
    task_id = args.task_id
    clustering_start_time = time.time()
    
    # Load primitives (optimized path primitives format: path_primitives.npy as dict with 'primitives')
    primitives_npy = os.path.join(args.base_dir, task_id, 'path_primitives.npy')
    if not os.path.exists(primitives_npy):
        print(f"Primitives file not found: {primitives_npy}")
        return

    data = np.load(primitives_npy, allow_pickle=True).item()
    primitives = data['primitives']
    # terrain context for visualization
    dem_data = data.get('dem_data')
    x_meters = data.get('x_meters')
    y_meters = data.get('y_meters')
    
    print(f"\nLoaded {len(primitives)} primitives")
    
    # Extract data
    primitive_endpoints = []
    primitive_points = []  # full polylines per primitive
    primitive_energies = []
    
    def estimate_primitive_energy(points):
        """Estimate energy from path geometry"""
        if len(points) < 2:
            return 100.0
        
        total_length = 0.0
        total_climb = 0.0
        
        for i in range(len(points) - 1):
            dx = points[i+1][0] - points[i][0]
            dy = points[i+1][1] - points[i][1]
            dz = points[i+1][2] - points[i][2]
            
            horizontal_dist = np.sqrt(dx**2 + dy**2)
            total_length += horizontal_dist
            
            if dz > 0:
                total_climb += dz
        
        # Simplified energy model: horizontal 150J/m + climb 500J/m
        energy = total_length * 150 + total_climb * 500
        return max(energy, 100.0)
    
    for prim in primitives:
        points = prim['points']
        primitive_points.append(points)
        primitive_endpoints.append((points[0], points[-1]))
        
        # Calculate energy if not present
        if 'energy' in prim:
            energy = prim['energy']
        else:
            # Estimate energy from path geometry
            energy = estimate_primitive_energy(points)
        
        primitive_energies.append(energy)
    
    primitive_energies = np.array(primitive_energies)
    
    print(f"   Total energy: {primitive_energies.sum():.0f}J")
    print(f"   Average energy: {primitive_energies.mean():.0f}J")
    print(f"   Energy range: [{primitive_energies.min():.0f}, {primitive_energies.max():.0f}]J")
    
    # K-means spatial clustering
    print(f"\nK-means spatial clustering with seed={args.seed}...")
    final_assignments = kmeans_spatial_clustering(primitive_endpoints, args.num_uavs, args.seed)
    
    # Calculate final energies and metrics
    final_energies = []
    for c in range(args.num_uavs):
        cluster_indices = np.where(final_assignments == c)[0]
        energy = primitive_energies[cluster_indices].sum()
        final_energies.append(energy)
    final_energies = np.array(final_energies)
    
    # Compute cohesion and other metrics
    _, cohesion, balance, _, outlier = compute_objective(
        final_assignments, primitive_endpoints, primitive_energies, 
        args.num_uavs, alpha=1.0, beta=1.0, gamma=1.0,
        outlier_mode='soft_radius', radius_threshold=None
    )
    
    print(f"\n{'='*60}")
    print(f"K-means Clustering Results:")
    print(f"{'='*60}")
    print(f"   Cluster energies: {final_energies}")
    print(f"   Energy std: {np.std(final_energies):.0f}J")
    print(f"   Balance ratio (CV): {np.std(final_energies) / np.mean(final_energies):.3f}")
    print(f"   Spatial cohesion (MST): {cohesion:.1f}m")
    print(f"   Outlier penalty: {outlier:.1f}m")
    print(f"{'='*60}")
    
    # Save results to kmeans_clustering subdirectory within optimized_path_primitives
    clustering_dir = os.path.join(args.base_dir, task_id, 'kmeans_clustering')
    os.makedirs(clustering_dir, exist_ok=True)
    
    results = {
        'cluster_assignments': final_assignments,
        'cluster_energies': final_energies,
        'num_uavs': args.num_uavs,
        'method': 'kmeans_spatial_clustering',
        'seed': args.seed,
        'cohesion': float(cohesion),
        'balance': float(balance),
        'outlier_penalty': float(outlier)
    }
    
    # Save cluster assignments
    np.save(os.path.join(clustering_dir, 'cluster_assignments.npy'), final_assignments)
    
    # Save summary as JSON
    clustering_runtime_sec = time.time() - clustering_start_time
    _fe = final_energies
    _max_e = float(max(_fe)) if len(_fe) > 0 else 0.0
    _min_e = float(min(_fe)) if len(_fe) > 0 else 0.0
    _mean_e = float(np.mean(_fe)) if len(_fe) > 0 else 0.0
    _std_e = float(np.std(_fe)) if len(_fe) > 0 else 0.0
    summary = {
        'task_id': task_id,
        'method': 'm4_kmeans',
        'source_stage': 'clustering',
        'num_uavs': args.num_uavs,
        'num_primitives': len(primitive_energies),
        'total_energy': float(primitive_energies.sum()),
        'max_uav_energy': _max_e,
        'min_uav_energy': _min_e,
        'energy_std': _std_e,
        'balance_cv': _std_e / _mean_e if _mean_e > 0 else 0.0,
        'balance_maxmin': _max_e / _min_e if _min_e > 0 else 0.0,
        'energy_balance_ratio': (_max_e - _min_e) / _max_e if _max_e > 0 else 0.0,
        'cluster_energies': [float(e) for e in _fe],
        'planning_time_sec': clustering_runtime_sec,
        'spatial_cohesion_mst': float(cohesion),
        'outlier_penalty': float(outlier),
        'parameters': {
            'seed': args.seed,
            'clustering_method': 'K-means on 2D primitive centroids'
        }
    }
    
    with open(os.path.join(clustering_dir, 'clustering_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    
    # Also save pickle for backward compatibility
    with open(os.path.join(clustering_dir, 'results.pkl'), 'wb') as f:
        pickle.dump(results, f)
    
    print(f"\nResults saved to: {clustering_dir}")
    
    # Visualize (optimized comparison style, right subplot colored by cluster)
    print("\nGenerating visualization...")
    visualize_results(final_assignments, primitive_endpoints, primitive_points, final_energies, 
                     args.num_uavs, task_id, clustering_dir, dem_data, x_meters, y_meters, args.base_dir, '')


def visualize_results(assignments, primitive_endpoints, primitive_points, cluster_energies, 
                     num_uavs, task_id, output_dir, dem_data, x_meters, y_meters, base_dir, viz_suffix=''):
    """Visualize clustering results - single plot with deep colored clusters."""

    # Single figure
    fig, ax = plt.subplots(1, 1, figsize=(12, 10), dpi=200)

    # Satellite-style terrain colormap
    satellite_colors = [
        (0.1, 0.3, 0.8), (0.0, 0.5, 0.0), (0.2, 0.7, 0.2),
        (0.5, 0.8, 0.3), (0.8, 0.7, 0.4), (0.7, 0.5, 0.3), (0.9, 0.9, 0.9)
    ]
    satellite_cmap = LinearSegmentedColormap.from_list('satellite_enhanced', satellite_colors, N=256)

    extent = [x_meters.min(), x_meters.max(), y_meters.min(), y_meters.max()]

    # Show terrain with low opacity
    ax.imshow(dem_data, cmap=satellite_cmap, extent=extent, origin='lower', alpha=0.3)
    ax.set_title(f'K-means Spatial Clustering: {task_id}\n{num_uavs} UAVs, Energy Std: {np.std(cluster_energies):.0f}J', 
                fontsize=14, fontweight='bold')
    ax.set_xlabel('X (meters)', fontsize=12)
    ax.set_ylabel('Y (meters)', fontsize=12)
    ax.grid(True, alpha=0.3)

    # Deep, vivid colors with high contrast against terrain
    deep_colors = [
        '#8B0000',  # Dark red
        '#00008B',  # Dark blue
        '#006400',  # Dark green
        '#4B0082',  # Indigo
        '#FF4500',  # Orange red
        '#8B4513',  # Saddle brown
        '#2F4F4F',  # Dark slate gray
        '#FF1493',  # Deep pink
        '#8B008B',  # Dark magenta
        '#DC143C'   # Crimson
    ]

    # Draw each primitive polyline colored by its cluster
    for idx in range(len(primitive_points)):
        poly = primitive_points[idx]
        if poly is None or len(poly) == 0:
            continue
        
        c = int(assignments[idx]) % len(deep_colors)
        color = deep_colors[c]
        
        # Handle single-point primitives
        if len(poly) == 1:
            ax.scatter(poly[0, 0], poly[0, 1], color=color, s=100, 
                      marker='o', alpha=0.95, edgecolors='black', linewidth=2, zorder=10)
        else:
            ax.plot(poly[:, 0], poly[:, 1], color=color, linewidth=3.5, 
                   alpha=0.95, zorder=10, solid_capstyle='round')
            # Mark endpoints
            ax.scatter(poly[0, 0], poly[0, 1], color=color, s=80, marker='o', 
                      alpha=1.0, edgecolors='black', linewidth=1.5, zorder=11)
            ax.scatter(poly[-1, 0], poly[-1, 1], color=color, s=80, marker='s', 
                      alpha=1.0, edgecolors='black', linewidth=1.5, zorder=11)

    # Add legend
    legend_elements = [plt.Line2D([0], [0], color=deep_colors[i % len(deep_colors)], linewidth=3, 
                                 label=f'UAV {i+1} ({np.sum(assignments == i)} prims, {cluster_energies[i]:.0f}J)')
                      for i in range(num_uavs)]
    ax.legend(handles=legend_elements, loc='best', fontsize=9)

    plt.tight_layout()

    # Save to clustering directory
    suffix = f'_{viz_suffix}' if viz_suffix else ''
    out_path = os.path.join(output_dir, f'clustering_visualization{suffix}.png')
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()

    print(f"   Visualization saved: {out_path}")


if __name__ == '__main__':
    main()

