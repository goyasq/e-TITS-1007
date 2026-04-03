#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
09_run_primitive_tsp.py: Energy-aware per-cluster TSP routing using OR-Tools.
For each UAV cluster, constructs a directed graph with depot + primitive endpoints
as nodes and energy (connector + traversal) as edge costs. Solves the generalized
TSP with OR-Tools CP-SAT + Guided Local Search (300s time limit per cluster).
Connector energy uses terrain-sampled altitude profiles (10m step, 5m z-tol).
See README.md for overall project structure and pipeline execution order.
"""

"""
09_run_primitive_tsp.py: Energy-aware TSP solver for clustered primitives using OR-Tools. Computes inter-primitive connection costs using terrain-sampled energy consumption (horizontal flight, vertical ascent/descent) and finds the optimal visiting order within each UAV cluster. This generates complete 3D flight routes for each UAV.

See README.md for overall project structure and pipeline execution order.
"""

import os
import sys
import numpy as np
import argparse
import json
import time
from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp
from uav_energy_model import UAVEnergyModel

# Script constants
INTER_PRIMITIVE_SAMPLE_STEP = 10.0
EFFECTIVE_DELTA_Z_TOL = 5.0
RELATIVE_FLIGHT_HEIGHT = 50.0
LARGE_PENALTY = np.iinfo(np.int64).max // 1000

# Parse arguments
parser = argparse.ArgumentParser(description='Run TSP on clustered primitives')
parser.add_argument('--task_id', type=str, default=None, help='Single task ID (optional, processes all if not specified)')
parser.add_argument('--clustering_method', type=str, required=True,
                    choices=['m1_multiobj', 'm2_altitude', 'm3_spatial', 'm4_kmeans', 'm5_random', 'm6_chain_split'],
                    help='Clustering method name (m4_kmeans=primitive K-means, m5_random=random ablation)')
parser.add_argument('--time_limit', type=int, default=300, help='Time limit per cluster TSP (seconds)')
parser.add_argument('--primitives_dir', type=str, default='optimized_path_primitives')
parser.add_argument('--task_areas_dir', type=str, default='task_areas')
parser.add_argument('--output_dir', type=str, default='results')
args = parser.parse_args()

print("="*80)
print("Primitive-Based TSP Solver")
print("="*80)
print(f"Clustering method: {args.clustering_method}")
print(f"Time limit per cluster: {args.time_limit}s")
print(f"Primitives dir: {args.primitives_dir}")
print(f"Output dir: {args.output_dir}")
print("="*80)

energy_model = UAVEnergyModel()

def get_all_task_ids(task_areas_dir):
    """Get all task IDs from task_areas directory"""
    task_ids = []
    if not os.path.exists(task_areas_dir):
        return task_ids
    
    for file in os.listdir(task_areas_dir):
        if file.endswith('_dem.npy'):
            task_id = file.replace('_dem.npy', '')
            task_ids.append(task_id)
    
    return sorted(task_ids)

def generate_tsp_nodes_from_primitives(physical_primitives, energy_model, depot_3d_location):
    """Generate TSP nodes with forward/backward directions for each primitive"""
    print("  Generating TSP nodes from primitives...")
    tsp_nodes = []
    
    # Add depot node
    tsp_nodes.append({
        'id': 0,
        'type': 'depot',
        'physical_primitive_id': -1,
        'direction': None,
        'entry_point_3d': depot_3d_location,
        'exit_point_3d': depot_3d_location,
        'internal_points_3d_ordered': np.array([depot_3d_location]),
        'traversal_energy': 0.0
    })
    
    tsp_node_idx = 1
    for prim_idx, p_prim in enumerate(physical_primitives):
        points = p_prim['points']
        if len(points) < 1:
            continue
        
        # Get primitive ID (may be stored as 'id' or use index)
        prim_id = p_prim.get('id', prim_idx)
        
        # Forward direction
        points_fwd = points.copy()
        trav_energy_fwd = energy_model.calculate_path_energy(points_fwd)['E_total'] if len(points_fwd) > 1 else 0
        tsp_nodes.append({
            'id': tsp_node_idx,
            'type': 'primitive',
            'physical_primitive_id': prim_id,
            'direction': 'forward',
            'entry_point_3d': points_fwd[0],
            'exit_point_3d': points_fwd[-1],
            'internal_points_3d_ordered': points_fwd,
            'traversal_energy': trav_energy_fwd
        })
        tsp_node_idx += 1
        
        # Backward direction
        points_bwd = points[::-1].copy()
        trav_energy_bwd = energy_model.calculate_path_energy(points_bwd)['E_total'] if len(points_bwd) > 1 else 0
        tsp_nodes.append({
            'id': tsp_node_idx,
            'type': 'primitive',
            'physical_primitive_id': prim_id,
            'direction': 'backward',
            'entry_point_3d': points_bwd[0],
            'exit_point_3d': points_bwd[-1],
            'internal_points_3d_ordered': points_bwd,
            'traversal_energy': trav_energy_bwd
        })
        tsp_node_idx += 1
    
    print(f"    Generated {len(tsp_nodes)} TSP nodes (1 depot + {len(tsp_nodes)-1} directed primitive nodes)")
    return tsp_nodes

def calculate_inter_primitive_connection_path(ep1_3d, ep2_3d, dem_data, x_m, y_m, sample_step, tol):
    """Calculate connection path between primitives with terrain sampling"""
    p1_2d = ep1_3d[:2]
    p2_2d = ep2_3d[:2]
    dist_2d = np.linalg.norm(p2_2d - p1_2d)
    
    if dist_2d < 1e-3:
        return np.array([ep1_3d])
    
    num_samples = max(2, int(np.ceil(dist_2d / sample_step)) + 1)
    path_points = []
    
    for i in range(num_samples):
        ratio = i / (num_samples - 1)
        x = p1_2d[0] + ratio * (p2_2d[0] - p1_2d[0])
        y = p1_2d[1] + ratio * (p2_2d[1] - p1_2d[1])
        
        idx_r = np.argmin(np.abs(y_m[:, 0] - y))
        idx_c = np.argmin(np.abs(x_m[0, :] - x))
        terrain_z = dem_data[idx_r, idx_c]
        
        if np.isnan(terrain_z):
            z = ep1_3d[2] + ratio * (ep2_3d[2] - ep1_3d[2])
        else:
            z = np.round(terrain_z / tol) * tol
        
        path_points.append([x, y, z])
    
    return np.array(path_points)

def solve_tsp_with_disjunctions(tsp_nodes, energy_model, dem_data, x_m, y_m, time_limit_s=300):
    """Solve TSP with direction choice constraints"""
    num_nodes = len(tsp_nodes)
    print(f"  Building energy matrix for {num_nodes} TSP nodes...")
    
    # Build energy cost matrix
    energy_matrix = np.zeros((num_nodes, num_nodes))
    
    for i in range(num_nodes):
        node_i = tsp_nodes[i]
        exit_i = node_i['exit_point_3d']
        trav_E_i = node_i['traversal_energy']
        
        for j in range(num_nodes):
            if i == j:
                energy_matrix[i, j] = 0 if node_i['type'] == 'depot' else np.inf
                continue
            
            node_j = tsp_nodes[j]
            entry_j = node_j['entry_point_3d']
            trav_E_j = node_j['traversal_energy']
            
            # Connection energy
            conn_path = calculate_inter_primitive_connection_path(
                exit_i, entry_j, dem_data, x_m, y_m, 
                INTER_PRIMITIVE_SAMPLE_STEP, EFFECTIVE_DELTA_Z_TOL
            )
            conn_energy = energy_model.calculate_path_energy(conn_path)['E_total']
            
            # Total cost = connection + traversal
            energy_matrix[i, j] = conn_energy + trav_E_j
    
    # Scale to integer (handle inf/nan first)
    scale_factor = 100.0
    
    # Replace inf with large value before scaling
    max_finite = np.max(energy_matrix[np.isfinite(energy_matrix)])
    large_value = max_finite * 1000
    energy_matrix_clean = energy_matrix.copy()
    energy_matrix_clean[np.isinf(energy_matrix_clean)] = large_value
    energy_matrix_clean[np.isnan(energy_matrix_clean)] = large_value
    
    energy_matrix_int = (energy_matrix_clean * scale_factor).astype(np.int64)
    
    # Create routing model
    manager = pywrapcp.RoutingIndexManager(num_nodes, 1, 0)
    routing = pywrapcp.RoutingModel(manager)
    
    def energy_callback(from_index, to_index):
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return int(energy_matrix_int[from_node, to_node])
    
    transit_callback_index = routing.RegisterTransitCallback(energy_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)
    
    # Add direction choice constraints (disjunctions)
    phys_prim_to_nodes = {}
    for nd in tsp_nodes:
        if nd['type'] == 'primitive':
            phys_id = nd['physical_primitive_id']
            phys_prim_to_nodes.setdefault(phys_id, []).append(nd['id'])
    
    print(f"  Adding direction choice constraints for {len(phys_prim_to_nodes)} physical primitives...")
    
    for phys_id, node_ids in phys_prim_to_nodes.items():
        if len(node_ids) == 2:
            indices = [manager.NodeToIndex(nid) for nid in node_ids]
            routing.AddDisjunction(indices, LARGE_PENALTY)
    
    # Search parameters
    search_params = pywrapcp.DefaultRoutingSearchParameters()
    search_params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    search_params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    
    try:
        from google.protobuf import duration_pb2
        search_params.time_limit.CopyFrom(duration_pb2.Duration(seconds=time_limit_s))
    except:
        search_params.time_limit_ms = time_limit_s * 1000
    
    print(f"  Solving TSP with OR-Tools (time limit: {time_limit_s}s)...")
    solution = routing.SolveWithParameters(search_params)
    
    if solution:
        # Extract solution
        index = routing.Start(0)
        route_indices = []
        
        while not routing.IsEnd(index):
            node_index = manager.IndexToNode(index)
            route_indices.append(node_index)
            index = solution.Value(routing.NextVar(index))
        
        # Add final depot
        route_indices.append(0)
        
        print(f"  TSP solved! Route: {route_indices}")
        return route_indices
    else:
        print("  TSP solution not found")
        return None

def reconstruct_full_path_from_tsp_solution(ordered_indices, tsp_nodes, dem_data, x_m, y_m, energy_model):
    """Reconstruct full flight path from TSP solution"""
    print(f"  Reconstructing full path from {len(ordered_indices)} TSP nodes...")
    full_path_segments = []
    
    if len(ordered_indices) < 2:
        return np.array([])
    
    for k in range(len(ordered_indices) - 1):
        idx_i = ordered_indices[k]
        idx_j = ordered_indices[k + 1]
        
        node_i = tsp_nodes[idx_i]
        node_j = tsp_nodes[idx_j]
        
        # Add primitive internal path
        if node_i['type'] == 'depot' and k == 0:
            full_path_segments.append(np.array([node_i['exit_point_3d']]))
        elif node_i['type'] == 'primitive':
            prim_points = node_i['internal_points_3d_ordered']
            if full_path_segments and np.allclose(full_path_segments[-1][-1], prim_points[0]):
                if len(prim_points) > 1:
                    full_path_segments.append(prim_points[1:])
            else:
                full_path_segments.append(prim_points)
        
        # Add connection
        exit_i = node_i['exit_point_3d']
        entry_j = node_j['entry_point_3d']
        
        conn_path = calculate_inter_primitive_connection_path(
            exit_i, entry_j, dem_data, x_m, y_m,
            INTER_PRIMITIVE_SAMPLE_STEP, EFFECTIVE_DELTA_Z_TOL
        )
        
        if len(conn_path) > 0:
            if full_path_segments and np.allclose(full_path_segments[-1][-1], conn_path[0]):
                if len(conn_path) > 1:
                    full_path_segments.append(conn_path[1:])
            else:
                full_path_segments.append(conn_path)
    
    if not full_path_segments:
        return np.array([])
    
    final_path = np.concatenate(full_path_segments, axis=0)
    
    # Keep all points for accurate visualization (don't remove duplicates)
    # The slight overlap at segment boundaries is fine and ensures smooth paths
    
    return final_path

def process_single_task(task_id, primitives_dir, clustering_method, task_areas_dir, output_dir, time_limit):
    """Process TSP for a single task"""
    print(f"\n{'='*80}")
    print(f"Processing: {task_id}")
    print(f"{'='*80}")
    tsp_total_start_time = time.time()
    
    # Load terrain
    dem_file = os.path.join(task_areas_dir, f'{task_id}_dem.npy')
    x_file = os.path.join(task_areas_dir, f'{task_id}_x_meters.npy')
    y_file = os.path.join(task_areas_dir, f'{task_id}_y_meters.npy')
    
    if not all(os.path.exists(f) for f in [dem_file, x_file, y_file]):
        print(f"   [ERR] Terrain files not found")
        return None
    
    dem_data = np.load(dem_file)
    x_meters = np.load(x_file)
    y_meters = np.load(y_file)
    
    # Get depot location
    # For fair comparison with baselines (B1/B2), we place depot at the
    # lower-left corner of the task area, consistent with lawnmower/grid baselines.
    task_min_x, task_max_x = x_meters.min(), x_meters.max()
    task_min_y, task_max_y = y_meters.min(), y_meters.max()
    depot_x, depot_y = task_min_x, task_min_y
    i_idx = np.argmin(np.abs(y_meters[:, 0] - depot_y))
    j_idx = np.argmin(np.abs(x_meters[0, :] - depot_x))
    terrain_z = dem_data[i_idx, j_idx]
    if np.isnan(terrain_z):
        terrain_z = np.nanmean(dem_data)
    depot_z = terrain_z + RELATIVE_FLIGHT_HEIGHT
    depot_3d = np.array([depot_x, depot_y, depot_z])
    
    # Load primitives
    primitives_file = os.path.join(primitives_dir, task_id, 'path_primitives.npy')
    if not os.path.exists(primitives_file):
        print(f"   [ERR] Primitives file not found: {primitives_file}")
        return None
    
    primitives_data = np.load(primitives_file, allow_pickle=True).item()
    primitives = primitives_data['primitives']
    
    # Load clustering - try multiple possible directory names
    # IMPORTANT: Try results directory FIRST to ensure correct clustering is used
    clustering_dir_candidates = [
        # Try results directory first (most specific)
        os.path.join(output_dir, f'{clustering_method}_clustering', task_id),
        os.path.join(output_dir, clustering_method, task_id),
        # Then try primitives directory
        os.path.join(primitives_dir, task_id, f'{clustering_method}_clustering'),
        os.path.join(primitives_dir, task_id, 'clustering'),
        os.path.join(primitives_dir, task_id, clustering_method)
    ]
    
    # Special handling for m4_kmeans -> kmeans_clustering directory name
    if clustering_method == 'm4_kmeans':
        clustering_dir_candidates.insert(2, os.path.join(primitives_dir, task_id, 'kmeans_clustering'))
    
    assignments_file = None
    clustering_dir_path = None
    
    for candidate_dir in clustering_dir_candidates:
        candidate_file = os.path.join(candidate_dir, 'cluster_assignments.npy')
        if os.path.exists(candidate_file):
            assignments_file = candidate_file
            clustering_dir_path = candidate_dir
            break
    
    if assignments_file is None:
        print(f"   [WARN] Clustering not found for this task")
        print(f"       Tried locations:")
        for cand in clustering_dir_candidates:
            print(f"         - {cand}")
        print(f"       Run clustering first: python clustering_{clustering_method}.py --task_id {task_id}")
        return None
    
    cluster_assignments = np.load(assignments_file)
    
    # Load clustering summary
    summary_file = os.path.join(clustering_dir_path, 'clustering_summary.json')
    clustering_summary = None
    if os.path.exists(summary_file):
        with open(summary_file, 'r') as f:
            clustering_summary = json.load(f)
    
    num_clusters = len(set(cluster_assignments))
    print(f"   Loaded {len(primitives)} primitives in {num_clusters} clusters")
    
    # Process each cluster
    cluster_results = []
    total_energy = 0
    cluster_tsp_runtimes = []
    num_clusters_failed = 0
    
    for cluster_id in range(num_clusters):
        cluster_indices = np.where(cluster_assignments == cluster_id)[0]
        print(f"\n Cluster {cluster_id}: {len(cluster_indices)} primitives")
        
        if len(cluster_indices) == 0:
            continue
        
        # Get cluster primitives
        cluster_primitives = [primitives[idx] for idx in cluster_indices]
        
        # Generate TSP nodes
        tsp_nodes = generate_tsp_nodes_from_primitives(cluster_primitives, energy_model, depot_3d)
        
        if len(tsp_nodes) <= 1:
            print(f"    Insufficient TSP nodes, skipping")
            num_clusters_failed += 1
            continue
        
        # Solve TSP (with timing)
        cluster_tsp_start = time.time()
        tsp_solution = solve_tsp_with_disjunctions(tsp_nodes, energy_model, dem_data, x_meters, y_meters, time_limit)
        cluster_tsp_elapsed = time.time() - cluster_tsp_start
        
        if not tsp_solution:
            print(f"    TSP failed")
            num_clusters_failed += 1
            continue
        
        # Reconstruct full path
        full_path = reconstruct_full_path_from_tsp_solution(tsp_solution, tsp_nodes, dem_data, x_meters, y_meters, energy_model)
        
        if len(full_path) == 0:
            print(f"    Path reconstruction failed")
            num_clusters_failed += 1
            continue
        
        # Calculate energy
        cluster_energy = energy_model.calculate_path_energy(full_path)['E_total']
        
        cluster_results.append({
            'cluster_id': cluster_id,
            'path': full_path,
            'energy': cluster_energy,
            'num_primitives': len(cluster_indices),
            'tsp_runtime_sec': cluster_tsp_elapsed
        })
        cluster_tsp_runtimes.append(cluster_tsp_elapsed)
        
        total_energy += cluster_energy
        print(f"    [OK] Path: {len(full_path)} points, Energy: {cluster_energy/1e6:.2f}MJ, TSP time: {cluster_tsp_elapsed:.1f}s")
    
    # Save results
    method_suffix = '_tsp'
    output_path = os.path.join(output_dir, f'{clustering_method}{method_suffix}', task_id)
    os.makedirs(output_path, exist_ok=True)
    
    # Save individual cluster paths
    for result in cluster_results:
        cluster_id = result['cluster_id']
        path_file = os.path.join(output_path, f'cluster_{cluster_id}_path.npy')
        np.save(path_file, result['path'])
    
    # Save summary
    cluster_energies = [r['energy'] for r in cluster_results]
    num_clusters_solved = len(cluster_energies)
    _max_e = max(cluster_energies) if cluster_energies else 0
    _min_e = min(cluster_energies) if cluster_energies else 0
    _mean_e = float(np.mean(cluster_energies)) if cluster_energies else 0
    energy_std = float(np.std(cluster_energies)) if len(cluster_energies) > 0 else 0
    balance_cv = energy_std / _mean_e if _mean_e > 0 else 0
    balance_maxmin = _max_e / _min_e if _min_e > 0 else 0
    balance_ratio = energy_std / _mean_e if _mean_e > 0 else 0
    total_tsp_runtime = time.time() - tsp_total_start_time
    mean_cluster_tsp_runtime = float(np.mean(cluster_tsp_runtimes)) if cluster_tsp_runtimes else 0.0
    max_cluster_tsp_runtime = float(max(cluster_tsp_runtimes)) if cluster_tsp_runtimes else 0.0
    
    summary = {
        'task_id': task_id,
        'method': clustering_method + method_suffix,
        'source_stage': 'tsp',
        'num_uavs': num_clusters,
        'total_energy': total_energy,
        'total_energy_MJ': total_energy / 1e6,
        'max_uav_energy': _max_e,
        'max_uav_energy_MJ': _max_e / 1e6,
        'min_uav_energy': _min_e,
        'energy_std': energy_std,
        'balance_cv': balance_cv,
        'balance_maxmin': balance_maxmin,
        'energy_balance_ratio': balance_ratio,
        'cluster_energies': cluster_energies,
        'planning_time_sec': total_tsp_runtime,
        'total_tsp_runtime_sec': total_tsp_runtime,
        'mean_cluster_tsp_runtime_sec': mean_cluster_tsp_runtime,
        'max_cluster_tsp_runtime_sec': max_cluster_tsp_runtime,
        'num_clusters_solved': num_clusters_solved,
        'num_clusters_failed': num_clusters_failed,
        'clustering_summary': clustering_summary
    }
    
    summary_file = os.path.join(output_path, 'summary.json')
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n   [OK] Results saved to: {output_path}")
    print(f"   Total energy: {total_energy/1e6:.2f}MJ, Balance CV: {balance_cv:.3f}, MaxMin: {balance_maxmin:.3f}")
    print(f"   TSP runtimes: total={total_tsp_runtime:.1f}s, mean={mean_cluster_tsp_runtime:.1f}s/cluster, max={max_cluster_tsp_runtime:.1f}s")
    print(f"   Clusters solved: {num_clusters_solved}, failed: {num_clusters_failed}")
    
    return summary

# Main execution
if args.task_id:
    task_ids = [args.task_id]
else:
    task_ids = get_all_task_ids(args.task_areas_dir)

print(f"\nProcessing {len(task_ids)} task(s)...")

success_count = 0
for task_id in task_ids:
    try:
        result = process_single_task(
            task_id, args.primitives_dir, args.clustering_method,
            args.task_areas_dir, args.output_dir, args.time_limit
        )
        if result:
            success_count += 1
    except Exception as e:
        print(f"\n[ERR] Error processing {task_id}: {e}")
        import traceback
        traceback.print_exc()

print(f"\n{'='*80}")
print(f"TSP Processing Complete")
print(f"{'='*80}")
print(f"Success: {success_count}/{len(task_ids)} tasks")
print(f"Results saved to: {args.output_dir}/{args.clustering_method}_tsp/")
print(f"{'='*80}")

