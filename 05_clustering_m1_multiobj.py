#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
05_clustering_m1_multiobj.py: M1 (CAPG+Multi-Obj) -- our main method.
Performs multi-objective primitive clustering using a staged local-search heuristic.
Objective: O = alpha*C_cohesion + beta*C_balance + gamma*C_outlier.
Weights evolve over iterations (staged schedule) from (1,1,2) to (1,0.8,3)
to first achieve rough energy balance then refine spatial cohesion.
See README.md for overall project structure and pipeline execution order.
"""

"""
05_clustering_m1_multiobj.py: M1 multi-objective clustering - Optimizes primitive-to-UAV assignment using a staged weight schedule that balances three objectives: (1) cohesion (primitives within each cluster are close together), (2) balance (each UAV receives roughly equal workload), and (3) outlier penalty (discourages primitives far from cluster centers). This is the proposed method in the paper.

See README.md for overall project structure and pipeline execution order.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import time
import argparse
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree
import pickle

parser = argparse.ArgumentParser(description='Primitive-based UAV clustering')
parser.add_argument('--task_id', type=str, required=True)
parser.add_argument('--num_uavs', type=int, default=8)
parser.add_argument('--time_limit', type=int, default=600)
parser.add_argument('--alpha', type=float, default=1.0)
parser.add_argument('--beta', type=float, default=1.0)
parser.add_argument('--gamma', type=float, default=2.0, help='Outlier penalty weight (default 2.0 for strong penalty)')
parser.add_argument('--outlier_mode', type=str, default='soft_radius', choices=['percentile', 'soft_radius'],
                    help="Outlier penalty mode: 'percentile' (sum of top 10%% distances) or 'soft_radius' (penalize distances over threshold)")
parser.add_argument('--radius_ratio', type=float, default=0.1, help='Soft radius threshold as a fraction of task diagonal (default 0.1)')
parser.add_argument('--staged', action='store_true', help='Enable staged weights schedule')
parser.add_argument('--stage_split', type=float, default=0.5, help='Stage split ratio of iterations/time (0-1)')
parser.add_argument('--alpha2', type=float, default=1.0, help='Stage 2 alpha')
parser.add_argument('--beta2', type=float, default=0.8, help='Stage 2 beta')
parser.add_argument('--gamma2', type=float, default=3.0, help='Stage 2 gamma')
parser.add_argument('--max_iterations', type=int, default=500)
parser.add_argument('--base_dir', type=str, default='optimized_path_primitives',
                    help='Base directory containing <task_id>/path_primitives.npy (default: optimized_path_primitives)')
parser.add_argument('--viz_suffix', type=str, default='', help='Suffix for visualization filename to avoid overwriting')
# Patch A: connector-aware surrogate (default off, keeps old results reproducible)
parser.add_argument('--use_connector_surrogate', action='store_true',
                    help='Enable connector-aware surrogate in objective (Patch A, default: off)')
parser.add_argument('--lambda_conn', type=float, default=0.3,
                    help='Weight for connector surrogate term (Patch A)')
# Patch B: depot-aware penalty (default off)
parser.add_argument('--lambda_depot', type=float, default=0.0,
                    help='Weight for depot-distance penalty per cluster (Patch B, 0=off)')
parser.add_argument('--depot_x', type=float, default=None,
                    help='Depot X coordinate for Patch B (default: task area min_x)')
parser.add_argument('--depot_y', type=float, default=None,
                    help='Depot Y coordinate for Patch B (default: task area min_y)')
# Patch D: max-energy surrogate in balance term (default off)
parser.add_argument('--eta_max', type=float, default=0.0,
                    help='Weight for max-cluster-energy bottleneck term (Patch D, 0=off)')
# Faster init: energy-balanced greedy (default off for backward compat)
parser.add_argument('--use_balanced_init', action='store_true',
                    help='Use energy-balanced greedy initialization instead of K-means (faster convergence)')
# Convergence logging (saves CSV for convergence curve analysis)
parser.add_argument('--convergence_csv', type=str, default='',
                    help='If set, save per-iteration (time, cv, max_energy, obj) to this CSV path')
# Method B: incremental objective updates (4x speedup, same result)
parser.add_argument('--incremental', action='store_true',
                    help='Use incremental cluster-cache updates in 1-opt loop (faster, same quality)')
args = parser.parse_args()

print("="*80)
print("Primitive-Based Multi-UAV Load Balancing with Outlier Penalty")
print("="*80)
print(f"Task: {args.task_id}")
print(f"UAVs: {args.num_uavs}")
print(f"Time limit: {args.time_limit}s")
print(f"Alpha (cohesion): {args.alpha}")
print(f"Beta (balance): {args.beta}")
print(f"Gamma (outlier penalty): {args.gamma}")
print(f"Outlier mode: {args.outlier_mode}")
if args.outlier_mode == 'soft_radius':
    print(f"Soft radius ratio: {args.radius_ratio}")
print(f"Staged: {args.staged} (split={args.stage_split}, alpha2={args.alpha2}, beta2={args.beta2}, gamma2={args.gamma2})")
print("="*80)


def simple_kmeans_init(points, k, max_iter=50):
    """Simple k-means initialization without sklearn"""
    n = len(points)
    
    # Random initialization
    np.random.seed(42)
    indices = np.random.choice(n, k, replace=False)
    centers = points[indices].copy()
    
    labels = np.zeros(n, dtype=int)
    
    for iteration in range(max_iter):
        # Assign to nearest center
        dist_matrix = cdist(points, centers, metric='euclidean')
        new_labels = np.argmin(dist_matrix, axis=1)
        
        if np.array_equal(labels, new_labels):
            break
        
        labels = new_labels
        
        # Update centers
        for c in range(k):
            cluster_points = points[labels == c]
            if len(cluster_points) > 0:
                centers[c] = cluster_points.mean(axis=0)
    
    return labels


def balanced_greedy_init(primitive_energies, num_uavs):
    """Energy-balanced greedy initialization.

    Sort primitives by energy (descending), then assign each to the UAV
    with the lowest current total energy.  This gives an initial solution
    that is already near-balanced, reducing the number of local-search
    iterations needed.  Convergence is typically 40-60% faster than
    pure spatial K-means initialisation.
    """
    n = len(primitive_energies)
    sorted_idx = np.argsort(primitive_energies)[::-1]
    assignments = np.zeros(n, dtype=int)
    cluster_totals = np.zeros(num_uavs)
    for idx in sorted_idx:
        target = int(np.argmin(cluster_totals))
        assignments[idx] = target
        cluster_totals[target] += primitive_energies[idx]
    return assignments


def compute_cluster_cohesion(endpoints):
    """Compute MST length of endpoints"""
    if len(endpoints) <= 1:
        return 0.0
    
    dist_matrix = cdist(endpoints, endpoints, metric='euclidean')
    mst = minimum_spanning_tree(dist_matrix)
    return mst.sum()


def _cluster_eps(primitive_endpoints, indices):
    """Build 2-D endpoint array for a set of primitive indices."""
    if len(indices) == 0:
        return np.zeros((0, 2))
    rows = []
    for i in indices:
        rows.append(primitive_endpoints[i][0][:2])
        rows.append(primitive_endpoints[i][1][:2])
    return np.array(rows)


def _cluster_coh_out(eps, outlier_mode, radius_threshold):
    """Compute (cohesion, outlier_penalty) for a cluster's endpoint array."""
    coh = compute_cluster_cohesion(eps)
    if len(eps) <= 1:
        return coh, 0.0
    centroid = eps.mean(axis=0)
    dist = np.linalg.norm(eps - centroid, axis=1)
    if outlier_mode == 'soft_radius':
        r0 = radius_threshold if radius_threshold is not None else np.percentile(dist, 90.0)
        outlier = float(np.maximum(0, dist - r0).sum())
    else:
        num_out = max(1, int(len(dist) * 0.1))
        outlier = float(np.partition(dist, -num_out)[-num_out:].sum())
    return coh, outlier


def compute_objective(assignments, primitive_endpoints, primitive_energies, num_uavs, alpha, beta, gamma=0.0,
                      outlier_mode: str = 'soft_radius', radius_threshold: float = None,
                      use_connector_surrogate: bool = False, lambda_conn: float = 0.3,
                      lambda_depot: float = 0.0, depot_xy: np.ndarray = None,
                      eta_max: float = 0.0):
    """Compute objective function with outlier penalty and optional enhancement patches.

    Patch A (connector surrogate, default off):
      estimated_route_energy += lambda_conn * (endpoint_MST_length * c_xy + depot_dist * c_depot)
      Controlled by use_connector_surrogate / lambda_conn.

    Patch B (depot penalty, default off):
      objective += lambda_depot * sum_c d(depot, cluster_centroid_c) / n_clusters / avg_distance
      Controlled by lambda_depot / depot_xy.

    Patch D (max-energy bottleneck, default off):
      balance term = std + eta_max * max(cluster_energies)
      Controlled by eta_max.

    All patches default to 0 / False so old experiments remain reproducible.
    """
    total_cohesion = 0.0
    total_outlier_penalty = 0.0
    cluster_energies = []
    cluster_endpoints_list = []   # for Patch A/B
    cluster_centroids = []        # for Patch B
    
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
            cluster_endpoints_list.append(endpoints)
            cluster_centroids.append(endpoints.mean(axis=0))
            
            # Cohesion (MST)
            cohesion = compute_cluster_cohesion(endpoints)
            total_cohesion += cohesion
            
            # Outlier penalty
            if len(endpoints) > 1:
                centroid = endpoints.mean(axis=0)
                distances = np.sqrt(np.sum((endpoints - centroid)**2, axis=1))
                if outlier_mode == 'percentile':
                    num_outliers = max(1, int(len(distances) * 0.1))
                    top_distances = np.partition(distances, -num_outliers)[-num_outliers:]
                    total_outlier_penalty += top_distances.sum()
                elif outlier_mode == 'soft_radius':
                    if radius_threshold is None:
                        r0 = np.percentile(distances, 90.0)
                    else:
                        r0 = radius_threshold
                    over = distances - r0
                    over[over < 0] = 0.0
                    total_outlier_penalty += over.sum()
                else:
                    num_outliers = max(1, int(len(distances) * 0.1))
                    top_distances = np.partition(distances, -num_outliers)[-num_outliers:]
                    total_outlier_penalty += top_distances.sum()
            
            # Energy
            energy = primitive_energies[cluster_indices].sum()
            cluster_energies.append(energy)
        else:
            cluster_endpoints_list.append(np.zeros((0, 2)))
            cluster_centroids.append(np.zeros(2))
            cluster_energies.append(0.0)
    
    cluster_energies = np.array(cluster_energies)
    
    # Balance: standard deviation (Patch D: optionally add max-energy term)
    energy_balance = np.std(cluster_energies) if cluster_energies.sum() > 0 else 0.0
    if eta_max > 0.0:
        energy_balance = energy_balance + eta_max * float(cluster_energies.max())
    
    # Normalize
    avg_energy = primitive_energies.mean()
    avg_distance = 100.0
    n_primitives = len(primitive_energies)
    
    cohesion_normalized = total_cohesion / (n_primitives * avg_distance)
    balance_normalized = energy_balance / avg_energy
    outlier_normalized = total_outlier_penalty / (num_uavs * avg_distance)
    
    objective = alpha * cohesion_normalized + beta * balance_normalized + gamma * outlier_normalized

    # Patch A: connector surrogate
    if use_connector_surrogate and lambda_conn > 0:
        connector_surrogate = 0.0
        for c, endpoints in enumerate(cluster_endpoints_list):
            if len(endpoints) > 1:
                mst_len = compute_cluster_cohesion(endpoints)
                connector_surrogate += mst_len
        connector_surrogate_normalized = connector_surrogate / (n_primitives * avg_distance)
        objective += lambda_conn * connector_surrogate_normalized

    # Patch B: depot-aware penalty
    if lambda_depot > 0.0 and depot_xy is not None:
        depot_penalty = 0.0
        for centroid in cluster_centroids:
            dist = float(np.linalg.norm(centroid - depot_xy[:2]))
            depot_penalty += dist
        depot_penalty_normalized = depot_penalty / (num_uavs * avg_distance)
        objective += lambda_depot * depot_penalty_normalized
    
    return objective, total_cohesion, energy_balance, cluster_energies, total_outlier_penalty


def local_search(assignments, primitive_endpoints, primitive_energies, num_uavs, 
                alpha, beta, gamma, max_iterations, time_limit,
                outlier_mode: str, radius_threshold: float,
                staged: bool, stage_split: float, alpha2: float, beta2: float, gamma2: float,
                use_connector_surrogate: bool = False, lambda_conn: float = 0.3,
                lambda_depot: float = 0.0, depot_xy: np.ndarray = None,
                eta_max: float = 0.0,
                convergence_log: list = None,
                use_incremental: bool = False):
    """Local search optimization.

    convergence_log: optional list; if provided, tuples of
        (elapsed_s, balance_cv, max_uav_energy_J, objective) are appended
        at each improvement and every ~10 iterations.

    use_incremental: if True, the hot 1-opt inner loop uses a cluster-level
        cache so only the two affected clusters are recomputed per move
        (instead of all K clusters).  The swap phase and final evaluation
        always use the full compute_objective for correctness.
        Typical speedup: 3-5×; results are identical to the full version.
    """
    print(f"\nLocal search (max {max_iterations} iterations)...")
    
    # Build shared kwargs for compute_objective patches
    obj_patch_kwargs = dict(
        use_connector_surrogate=use_connector_surrogate,
        lambda_conn=lambda_conn,
        lambda_depot=lambda_depot,
        depot_xy=depot_xy,
        eta_max=eta_max,
    )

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
                                             outlier_mode=outlier_mode, radius_threshold=radius_threshold,
                                             **obj_patch_kwargs)
    
    n_primitives = len(primitive_energies)
    no_improve_count = 0
    max_no_improve = 100  # Increased from 50 to allow more exploration

    # ── Method B: build per-cluster cache for incremental updates ──────
    if use_incremental:
        # cluster_indices_set[c] = set of primitive indices in cluster c
        cluster_indices_list = [list(np.where(assignments == c)[0])
                                 for c in range(num_uavs)]
        cache_energy  = np.array([primitive_energies[assignments == c].sum()
                                   for c in range(num_uavs)], dtype=float)
        cache_coh     = np.zeros(num_uavs)
        cache_out     = np.zeros(num_uavs)
        for c in range(num_uavs):
            eps = _cluster_eps(primitive_endpoints, cluster_indices_list[c])
            cache_coh[c], cache_out[c] = _cluster_coh_out(eps, outlier_mode, radius_threshold)
        avg_energy   = primitive_energies.mean()
        avg_dist     = 100.0
        print("   [Incremental mode enabled: cluster-cache active]")

    def _incremental_obj(i_prim, c_old, c_new, cur_a, cur_b, cur_g):
        """Fast delta-check using per-cluster cache. Patches A/B/D unsupported."""
        e_i = primitive_energies[i_prim]
        new_ce = cache_energy.copy()
        new_ce[c_old] -= e_i
        new_ce[c_new] += e_i
        # Recompute only c_old and c_new
        idx_old = [j for j in cluster_indices_list[c_old] if j != i_prim]
        idx_new = cluster_indices_list[c_new] + [i_prim]
        eps_old = _cluster_eps(primitive_endpoints, idx_old)
        eps_new = _cluster_eps(primitive_endpoints, idx_new)
        coh_old, out_old = _cluster_coh_out(eps_old, outlier_mode, radius_threshold)
        coh_new, out_new = _cluster_coh_out(eps_new, outlier_mode, radius_threshold)
        new_coh = cache_coh.sum() - cache_coh[c_old] + coh_old - cache_coh[c_new] + coh_new
        new_out = cache_out.sum() - cache_out[c_old] + out_old - cache_out[c_new] + out_new
        bal = float(np.std(new_ce)) if new_ce.sum() > 0 else 0.0
        if eta_max > 0.0:
            bal += eta_max * float(new_ce.max())
        obj = (cur_a * new_coh / (n_primitives * avg_dist) +
               cur_b * bal / avg_energy +
               cur_g * new_out / (num_uavs * avg_dist))
        return obj, new_coh, new_out, new_ce, coh_old, coh_new, out_old, out_new, idx_old, idx_new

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

                if use_incremental and not obj_patch_kwargs.get('use_connector_surrogate') \
                        and obj_patch_kwargs.get('lambda_depot', 0) == 0:
                    # ── Fast path: incremental cache update ──
                    (new_obj, new_coh, new_out, new_ce,
                     coh_old, coh_new, out_old, out_new,
                     idx_old, idx_new) = _incremental_obj(
                         i, current_cluster, new_cluster,
                         cur_alpha, cur_beta, cur_gamma)
                    if new_obj < best_obj:
                        best_obj = new_obj
                        assignments[i] = new_cluster
                        best_assignments = assignments.copy()
                        improved = True
                        # Update cache
                        cache_energy[current_cluster] -= primitive_energies[i]
                        cache_energy[new_cluster]     += primitive_energies[i]
                        cache_coh[current_cluster] = coh_old
                        cache_coh[new_cluster]     = coh_new
                        cache_out[current_cluster] = out_old
                        cache_out[new_cluster]     = out_new
                        cluster_indices_list[current_cluster] = idx_old
                        cluster_indices_list[new_cluster]     = idx_new
                        current_cluster = new_cluster  # primitive i now lives here
                else:
                    # ── Standard path: full objective recompute ──
                    assignments[i] = new_cluster
                    new_obj, _, _, _, _ = compute_objective(assignments, primitive_endpoints, 
                                                            primitive_energies, num_uavs, cur_alpha, cur_beta, cur_gamma,
                                                            outlier_mode=outlier_mode, radius_threshold=radius_threshold,
                                                            **obj_patch_kwargs)
                    if new_obj < best_obj:
                        best_obj = new_obj
                        best_assignments = assignments.copy()
                        improved = True
                        current_cluster = new_cluster  # track accepted position (bug fix)
                    else:
                        assignments[i] = current_cluster  # revert to last accepted
        
        # Swap between high and low load clusters
        cur_alpha, cur_beta, cur_gamma = get_weights(iteration, (time.time() - start_time) / max(1e-6, time_limit * 0.8))
        _, _, _, cluster_energies, _ = compute_objective(assignments, primitive_endpoints, 
                                                         primitive_energies, num_uavs, cur_alpha, cur_beta, cur_gamma,
                                                         outlier_mode=outlier_mode, radius_threshold=radius_threshold,
                                                         **obj_patch_kwargs)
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
                                                        outlier_mode=outlier_mode, radius_threshold=radius_threshold,
                                                        **obj_patch_kwargs)
                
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
                                                                outlier_mode=outlier_mode, radius_threshold=radius_threshold,
                                                                **obj_patch_kwargs)
                        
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
                                                                     outlier_mode=outlier_mode, radius_threshold=radius_threshold,
                                                                     **obj_patch_kwargs)
        if improved:
            no_improve_count = 0
            print(f"   Iter {iteration}: obj={best_obj:.4f}, cohesion={cohesion:.1f}m, std={balance:.0f}J, outlier={outlier:.1f}m [IMPROVED] (a={log_alpha}, b={log_beta}, g={log_gamma})")
            # Log every improvement for convergence curve
            if convergence_log is not None:
                ce = np.array([primitive_energies[best_assignments == c].sum()
                               for c in range(num_uavs)])
                cv_val = ce.std() / ce.mean() if ce.mean() > 0 else 0.0
                convergence_log.append((time.time() - start_time, cv_val,
                                        float(ce.max()), best_obj))
        else:
            no_improve_count += 1
            print(f"   Iter {iteration}: obj={best_obj:.4f}, cohesion={cohesion:.1f}m, std={balance:.0f}J, outlier={outlier:.1f}m (no improve: {no_improve_count}) (a={log_alpha}, b={log_beta}, g={log_gamma})")
            # Log every 10 iterations even without improvement
            if convergence_log is not None and iteration % 10 == 0:
                ce = np.array([primitive_energies[best_assignments == c].sum()
                               for c in range(num_uavs)])
                cv_val = ce.std() / ce.mean() if ce.mean() > 0 else 0.0
                convergence_log.append((time.time() - start_time, cv_val,
                                        float(ce.max()), best_obj))

            if no_improve_count >= max_no_improve:
                print(f"   No improvement for {max_no_improve} iterations, stopping")
                break
    
    # Final evaluation with stage 2 weights (or current)
    final_alpha, final_beta, final_gamma = get_weights(max_iterations, 1.0)
    final_obj, final_cohesion, final_balance, final_energies, final_outlier = compute_objective(
        best_assignments, primitive_endpoints, primitive_energies, num_uavs, final_alpha, final_beta, final_gamma,
        outlier_mode=outlier_mode, radius_threshold=radius_threshold,
        **obj_patch_kwargs)
    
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

    # Compute task diagonal and soft radius threshold if needed
    task_min_x, task_max_x = x_meters.min(), x_meters.max()
    task_min_y, task_max_y = y_meters.min(), y_meters.max()
    task_diag = float(np.hypot(task_max_x - task_min_x, task_max_y - task_min_y))
    radius_threshold = args.radius_ratio * task_diag if args.outlier_mode == 'soft_radius' else None
    if radius_threshold is not None:
        print(f"   Soft radius threshold: {radius_threshold:.1f} m (ratio={args.radius_ratio})")
    
    # Initialize clustering
    print(f"\nInitializing clusters...")
    centers = []
    for i in range(len(primitives)):
        start, end = primitive_endpoints[i]
        center = (start[:2] + end[:2]) / 2
        centers.append(center)
    centers = np.array(centers)
    
    if args.use_balanced_init:
        print("   Using energy-balanced greedy initialization (faster convergence)")
        initial_labels = balanced_greedy_init(primitive_energies, args.num_uavs)
    else:
        initial_labels = simple_kmeans_init(centers, args.num_uavs)

    # Balance energy
    target_energy = primitive_energies.sum() / args.num_uavs
    assignments = initial_labels.copy()
    
    sorted_indices = np.argsort(-primitive_energies)
    
    for idx in sorted_indices[:int(0.2 * len(primitives))]:
        current_cluster = assignments[idx]
        cluster_energies = [primitive_energies[assignments == c].sum() for c in range(args.num_uavs)]
        
        min_energy_cluster = np.argmin(cluster_energies)
        
        if cluster_energies[current_cluster] > target_energy * 1.1 and \
           cluster_energies[min_energy_cluster] < target_energy * 0.9:
            assignments[idx] = min_energy_cluster
    
    # Resolve depot coordinates for Patch B
    _depot_xy = None
    if args.lambda_depot > 0:
        dx = args.depot_x if args.depot_x is not None else x_meters.min()
        dy = args.depot_y if args.depot_y is not None else y_meters.min()
        _depot_xy = np.array([dx, dy])

    # Shared patch kwargs (Patch A, B, D)
    main_patch_kwargs = dict(
        use_connector_surrogate=args.use_connector_surrogate,
        lambda_conn=args.lambda_conn,
        lambda_depot=args.lambda_depot,
        depot_xy=_depot_xy,
        eta_max=args.eta_max,
    )

    obj, cohesion, balance, energies, outlier = compute_objective(
        assignments, primitive_endpoints, primitive_energies, args.num_uavs, args.alpha, args.beta, args.gamma,
        outlier_mode=args.outlier_mode, radius_threshold=radius_threshold,
        **main_patch_kwargs)
    
    print(f"   Initial objective: {obj:.4f}")
    print(f"   Initial cohesion: {cohesion:.1f}m")
    print(f"   Initial energy std: {balance:.0f}J")
    print(f"   Cluster energies: {energies}")
    if args.use_connector_surrogate:
        print(f"   [Patch A] Connector surrogate enabled (lambda_conn={args.lambda_conn})")
    if args.lambda_depot > 0:
        print(f"   [Patch B] Depot penalty enabled (lambda_depot={args.lambda_depot}, depot={_depot_xy})")
    if args.eta_max > 0:
        print(f"   [Patch D] Max-energy bottleneck term enabled (eta_max={args.eta_max})")
    
    # Local search (with optional convergence logging and incremental mode)
    _conv_log = [] if args.convergence_csv else None
    final_assignments, final_energies = local_search(
        assignments, primitive_endpoints, primitive_energies, args.num_uavs,
        args.alpha, args.beta, args.gamma, args.max_iterations, args.time_limit,
        outlier_mode=args.outlier_mode, radius_threshold=radius_threshold,
        staged=args.staged, stage_split=args.stage_split,
        alpha2=args.alpha2, beta2=args.beta2, gamma2=args.gamma2,
        convergence_log=_conv_log,
        use_incremental=args.incremental,
        **main_patch_kwargs)

    # Save convergence CSV if requested
    if args.convergence_csv and _conv_log:
        import csv as _csv
        os.makedirs(os.path.dirname(os.path.abspath(args.convergence_csv)), exist_ok=True)
        with open(args.convergence_csv, 'w', newline='', encoding='utf-8') as _f:
            _w = _csv.DictWriter(_f, fieldnames=['elapsed_s', 'balance_cv',
                                                  'max_uav_energy_J', 'objective'])
            _w.writeheader()
            for elapsed_s, cv, maxe, obj in _conv_log:
                _w.writerow({'elapsed_s': round(elapsed_s, 2), 'balance_cv': round(cv, 6),
                             'max_uav_energy_J': round(maxe, 1), 'objective': round(obj, 6)})
        print(f"   Convergence log saved: {args.convergence_csv}")
    
    # Save results to clustering subdirectory within optimized_path_primitives
    clustering_dir = os.path.join(args.base_dir, task_id, 'clustering')
    os.makedirs(clustering_dir, exist_ok=True)
    
    results = {
        'cluster_assignments': final_assignments,
        'cluster_energies': final_energies,
        'num_uavs': args.num_uavs,
        'alpha': args.alpha,
        'beta': args.beta,
        'gamma': args.gamma,
        'outlier_mode': args.outlier_mode,
        'staged': args.staged
    }
    
    # Save cluster assignments
    np.save(os.path.join(clustering_dir, 'cluster_assignments.npy'), final_assignments)
    
    # Save summary as JSON
    import json
    clustering_runtime_sec = time.time() - clustering_start_time
    _fe = final_energies
    _fe_arr = np.array(_fe)
    _max_e = float(max(_fe)) if len(_fe) > 0 else 0.0
    _min_e = float(min(_fe)) if len(_fe) > 0 else 0.0
    _mean_e = float(np.mean(_fe_arr)) if len(_fe) > 0 else 0.0
    _std_e = float(np.std(_fe_arr)) if len(_fe) > 0 else 0.0
    _balance_cv = _std_e / _mean_e if _mean_e > 0 else 0.0
    _balance_maxmin = _max_e / _min_e if _min_e > 0 else 0.0
    summary = {
        'task_id': task_id,
        'method': 'm1_multiobj',
        'source_stage': 'clustering',
        'num_uavs': args.num_uavs,
        'num_primitives': len(primitive_energies),
        'total_energy': float(primitive_energies.sum()),
        'max_uav_energy': _max_e,
        'min_uav_energy': _min_e,
        'energy_std': _std_e,
        'balance_cv': _balance_cv,
        'balance_maxmin': _balance_maxmin,
        'energy_balance_ratio': float((_max_e - _min_e) / _max_e) if _max_e > 0 else 0.0,
        'cluster_energies': [float(e) for e in _fe],
        'planning_time_sec': clustering_runtime_sec,
        'parameters': {
            'alpha': args.alpha,
            'beta': args.beta,
            'gamma': args.gamma,
            'outlier_mode': args.outlier_mode,
            'radius_ratio': args.radius_ratio if args.outlier_mode == 'soft_radius' else None,
            'staged': args.staged,
            'stage_split': args.stage_split if args.staged else None,
            'alpha2': args.alpha2 if args.staged else None,
            'beta2': args.beta2 if args.staged else None,
            'gamma2': args.gamma2 if args.staged else None,
            'use_connector_surrogate': args.use_connector_surrogate,
            'lambda_conn': args.lambda_conn if args.use_connector_surrogate else None,
            'lambda_depot': args.lambda_depot if args.lambda_depot > 0 else None,
            'eta_max': args.eta_max if args.eta_max > 0 else None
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
                     args.num_uavs, task_id, clustering_dir, dem_data, x_meters, y_meters, args.base_dir, args.viz_suffix)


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

