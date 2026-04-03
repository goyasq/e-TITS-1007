#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
07_clustering_m3_spatial.py: M3 (CAPG+Spatial Strip) -- spatial-strip clustering baseline.
Partitions primitives by horizontal spatial strips (sorted by y-coordinate).
Each strip is assigned to one UAV. Simple spatial heuristic ignoring energy.
See README.md for overall project structure and pipeline execution order.
"""

"""
07_clustering_m3_spatial.py: M3 spatial strip clustering - Divides primitives into K horizontal (or vertical) strips along the X-axis (or Y-axis) based on their centroid positions. Each strip is assigned to one UAV. This is a simple spatial baseline that ignores altitude and terrain complexity.

See README.md for overall project structure and pipeline execution order.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import time
import argparse
import json
import pickle

parser = argparse.ArgumentParser(description='Spatial Strip Clustering Baseline')
parser.add_argument('--task_id', type=str, required=True)
parser.add_argument('--num_uavs', type=int, default=8)
parser.add_argument('--base_dir', type=str, default='optimized_path_primitives')
parser.add_argument('--axis', type=str, default='x', choices=['x', 'y'], 
                    help='Axis for strip division (x or y)')
args = parser.parse_args()

print("="*80)
print("Spatial Strip Clustering Baseline")
print("="*80)
print(f"Task: {args.task_id}")
print(f"UAVs: {args.num_uavs}")
print(f"Strip axis: {args.axis.upper()}")
print("="*80)


def spatial_strip_clustering(primitive_centers, num_uavs, axis='x'):
    """Simple spatial strip clustering: divide along X or Y axis"""
    n = len(primitive_centers)
    
    # Extract coordinate along chosen axis
    if axis == 'x':
        coords = primitive_centers[:, 0]
    else:  # 'y'
        coords = primitive_centers[:, 1]
    
    # Sort by coordinate
    sorted_indices = np.argsort(coords)
    
    # Divide into equal strips
    primitives_per_strip = n // num_uavs
    remainder = n % num_uavs
    
    labels = np.zeros(n, dtype=int)
    
    start_idx = 0
    for strip_id in range(num_uavs):
        # Some strips get one extra primitive
        strip_size = primitives_per_strip + (1 if strip_id < remainder else 0)
        end_idx = start_idx + strip_size
        
        # Assign primitives to this strip
        indices_in_strip = sorted_indices[start_idx:end_idx]
        labels[indices_in_strip] = strip_id
        
        start_idx = end_idx
    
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


def local_search(assignments, primitive_endpoints, primitive_energies, num_uavs, 
                alpha, beta, gamma, max_iterations, time_limit,
                outlier_mode: str, radius_threshold: float,
                staged: bool, stage_split: float, alpha2: float, beta2: float, gamma2: float):
    """Local search optimization"""
    print(f"\nLocal search (max {max_iterations} iterations)...")
    
    start_time = time.time()
    best_assignments = assignments.copy()

    def get_weights(iteration_idx: int, elapsed_ratio: float):
        if not staged:
            return alpha, beta, gamma
        # decide by iteration ratio or elapsed time ratio
        progress = max(elapsed_ratio, iteration_idx / max(1, max_iterations))
        if progress <= stage_split:
            return alpha, beta, gamma
        return alpha2, beta2, gamma2

    # initial weights
    init_alpha, init_beta, init_gamma = get_weights(0, 0.0)
    best_obj, _, _, _, _ = compute_objective(best_assignments, primitive_endpoints, 
                                             primitive_energies, num_uavs, init_alpha, init_beta, init_gamma,
                                             outlier_mode=outlier_mode, radius_threshold=radius_threshold)
    
    n_primitives = len(primitive_energies)
    no_improve_count = 0
    max_no_improve = 100  # Increased from 50 to allow more exploration
    
    for iteration in range(max_iterations):
        if time.time() - start_time > time_limit * 0.8:
            print(f"   Time limit reached, stopping")
            break
        
        improved = False
        
        # Move primitives - try more primitives per iteration
        num_to_try = min(100, n_primitives)  # Increased from 50 to 100
        for i in np.random.permutation(n_primitives)[:num_to_try]:
            current_cluster = assignments[i]
            
            for new_cluster in range(num_uavs):
                if new_cluster == current_cluster:
                    continue
                
                cur_alpha, cur_beta, cur_gamma = get_weights(iteration, (time.time() - start_time) / max(1e-6, time_limit * 0.8))
                assignments[i] = new_cluster
                new_obj, _, _, _, _ = compute_objective(assignments, primitive_endpoints, 
                                                        primitive_energies, num_uavs, cur_alpha, cur_beta, cur_gamma,
                                                        outlier_mode=outlier_mode, radius_threshold=radius_threshold)
                
                if new_obj < best_obj:
                    best_obj = new_obj
                    best_assignments = assignments.copy()
                    improved = True
                else:
                    assignments[i] = current_cluster
        
        # Swap between high and low load clusters
        cur_alpha, cur_beta, cur_gamma = get_weights(iteration, (time.time() - start_time) / max(1e-6, time_limit * 0.8))
        _, _, _, cluster_energies, _ = compute_objective(assignments, primitive_endpoints, 
                                                         primitive_energies, num_uavs, cur_alpha, cur_beta, cur_gamma,
                                                         outlier_mode=outlier_mode, radius_threshold=radius_threshold)
        sorted_clusters = np.argsort(cluster_energies)
        
        high_cluster = sorted_clusters[-1]
        low_cluster = sorted_clusters[0]
        
        high_indices = np.where(assignments == high_cluster)[0]
        low_indices = np.where(assignments == low_cluster)[0]
        
        if len(high_indices) > 0 and len(low_indices) > 0:
            # Try more swaps per iteration
            num_swaps = min(20, len(high_indices), len(low_indices))  # Increased from 10 to 20
            for _ in range(num_swaps):
                i = np.random.choice(high_indices)
                j = np.random.choice(low_indices)
                
                assignments[i], assignments[j] = assignments[j], assignments[i]
                new_obj, _, _, _, _ = compute_objective(assignments, primitive_endpoints, 
                                                        primitive_energies, num_uavs, cur_alpha, cur_beta, cur_gamma,
                                                        outlier_mode=outlier_mode, radius_threshold=radius_threshold)
                
                if new_obj < best_obj:
                    best_obj = new_obj
                    best_assignments = assignments.copy()
                    improved = True
                else:
                    assignments[i], assignments[j] = assignments[j], assignments[i]
        
        # Special operation: force reassign outliers every 10 iterations
        if iteration % 10 == 0:
            for c in range(num_uavs):
                cluster_indices = np.where(assignments == c)[0]
                if len(cluster_indices) > 2:
                    # Find cluster centroid
                    centers = []
                    for idx in cluster_indices:
                        start, end = primitive_endpoints[idx]
                        centers.append((start[:2] + end[:2]) / 2)
                    centers = np.array(centers)
                    centroid = centers.mean(axis=0)
                    
                    # Find farthest primitive
                    distances = np.sqrt(np.sum((centers - centroid)**2, axis=1))
                    farthest_local_idx = np.argmax(distances)
                    farthest_idx = cluster_indices[farthest_local_idx]
                    
                    # Try moving to nearest cluster by centroid distance
                    farthest_center = centers[farthest_local_idx]
                    
                    best_new_cluster = None
                    best_new_obj = best_obj
                    
                    for new_c in range(num_uavs):
                        if new_c == c:
                            continue
                        
                        assignments[farthest_idx] = new_c
                        cur_alpha, cur_beta, cur_gamma = get_weights(iteration, (time.time() - start_time) / max(1e-6, time_limit * 0.8))
                        new_obj, _, _, _, _ = compute_objective(assignments, primitive_endpoints, 
                                                                primitive_energies, num_uavs, cur_alpha, cur_beta, cur_gamma,
                                                                outlier_mode=outlier_mode, radius_threshold=radius_threshold)
                        
                        if new_obj < best_new_obj:
                            best_new_obj = new_obj
                            best_new_cluster = new_c
                    
                    if best_new_cluster is not None:
                        assignments[farthest_idx] = best_new_cluster
                        best_obj = best_new_obj
                        best_assignments = assignments.copy()
                        improved = True
                    else:
                        assignments[farthest_idx] = c  # Restore
        
        # Print every iteration
        # Logging with current weights
        log_alpha, log_beta, log_gamma = get_weights(iteration, (time.time() - start_time) / max(1e-6, time_limit * 0.8))
        _, cohesion, balance, energies, outlier = compute_objective(best_assignments, primitive_endpoints, 
                                                                     primitive_energies, num_uavs, log_alpha, log_beta, log_gamma,
                                                                     outlier_mode=outlier_mode, radius_threshold=radius_threshold)
        if improved:
            no_improve_count = 0
            print(f"   Iter {iteration}: obj={best_obj:.4f}, cohesion={cohesion:.1f}m, std={balance:.0f}J, outlier={outlier:.1f}m [IMPROVED] (a={log_alpha}, b={log_beta}, g={log_gamma})")
        else:
            no_improve_count += 1
            print(f"   Iter {iteration}: obj={best_obj:.4f}, cohesion={cohesion:.1f}m, std={balance:.0f}J, outlier={outlier:.1f}m (no improve: {no_improve_count}) (a={log_alpha}, b={log_beta}, g={log_gamma})")
            
            if no_improve_count >= max_no_improve:
                print(f"   No improvement for {max_no_improve} iterations, stopping")
                break
    
    # Final evaluation with stage 2 weights (or current)
    final_alpha, final_beta, final_gamma = get_weights(max_iterations, 1.0)
    final_obj, final_cohesion, final_balance, final_energies, final_outlier = compute_objective(
        best_assignments, primitive_endpoints, primitive_energies, num_uavs, final_alpha, final_beta, final_gamma,
        outlier_mode=outlier_mode, radius_threshold=radius_threshold)
    
    print(f"\nLocal search completed")
    print(f"   Final objective: {final_obj:.4f}")
    print(f"   Final cohesion: {final_cohesion:.1f}m")
    print(f"   Final energy std: {final_balance:.0f}J")
    print(f"   Final outlier penalty: {final_outlier:.1f}m")
    print(f"   Cluster energies: {final_energies}")
    
    return best_assignments, final_energies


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
    
    # Spatial strip clustering
    print(f"\nSpatial strip clustering along {args.axis.upper()}-axis...")
    centers = []
    for i in range(len(primitives)):
        start, end = primitive_endpoints[i]
        center = (start[:2] + end[:2]) / 2
        centers.append(center)
    centers = np.array(centers)
    
    final_assignments = spatial_strip_clustering(centers, args.num_uavs, args.axis)
    
    # Calculate final energies
    final_energies = []
    for c in range(args.num_uavs):
        cluster_indices = np.where(final_assignments == c)[0]
        energy = primitive_energies[cluster_indices].sum()
        final_energies.append(energy)
    final_energies = np.array(final_energies)
    
    print(f"   Cluster energies: {final_energies}")
    print(f"   Energy std: {np.std(final_energies):.0f}J")
    print(f"   Balance ratio: {(max(final_energies) - min(final_energies)) / max(final_energies):.3f}")
    
    # Save results to spatial_strip subdirectory within optimized_path_primitives
    clustering_dir = os.path.join(args.base_dir, task_id, f'spatial_strip_{args.axis}')
    os.makedirs(clustering_dir, exist_ok=True)
    
    results = {
        'cluster_assignments': final_assignments,
        'cluster_energies': final_energies,
        'num_uavs': args.num_uavs,
        'method': 'spatial_strip',
        'axis': args.axis
    }
    
    # Save cluster assignments
    np.save(os.path.join(clustering_dir, 'cluster_assignments.npy'), final_assignments)
    
    # Save summary as JSON
    import json
    clustering_runtime_sec = time.time() - clustering_start_time
    _fe = final_energies
    _max_e = float(max(_fe)) if len(_fe) > 0 else 0.0
    _min_e = float(min(_fe)) if len(_fe) > 0 else 0.0
    _mean_e = float(np.mean(_fe)) if len(_fe) > 0 else 0.0
    _std_e = float(np.std(_fe)) if len(_fe) > 0 else 0.0
    summary = {
        'task_id': task_id,
        'method': 'm3_spatial',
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
        'parameters': {
            'axis': args.axis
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
    ax.set_title(f'Clustered Path Primitives: {task_id}\n{num_uavs} UAVs, Energy Std: {np.std(cluster_energies):.0f}J', 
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

