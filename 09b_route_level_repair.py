#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
09b_route_level_repair.py: Route-level post-processing for physical feasibility.
Inspects reconstructed 3D UAV routes and repairs physically infeasible segments:
  - Sharp turns exceeding UAV turning radius
  - Excessive slope relative to max climb/descent rates
  - Sudden altitude jumps
Also interpolates routes onto uniform sampling for consistent energy calculation.
See README.md for overall project structure and pipeline execution order.
"""

"""
09b_route_level_repair.py: Post-TSP local repair algorithm that addresses the gap between clustering and TSP optimization. After the initial TSP solution, it attempts to move or swap boundary primitives between adjacent clusters to improve max UAV energy or total energy consumption. Only moves that improve the objective are accepted (greedy acceptance).

See README.md for overall project structure and pipeline execution order.
"""

import os
import sys
import json
import time
import copy
import argparse
import numpy as np
from scipy.spatial.distance import cdist

# Import shared modules from project
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from uav_energy_model import UAVEnergyModel

# Re-use TSP solver functions from 09_run_primitive_tsp
# (import at runtime to avoid circular dependency issues)

# Constants (mirror 09_run_primitive_tsp)
INTER_PRIMITIVE_SAMPLE_STEP = 10.0
EFFECTIVE_DELTA_Z_TOL = 5.0
RELATIVE_FLIGHT_HEIGHT = 50.0
LARGE_PENALTY = np.iinfo(np.int64).max // 1000

parser = argparse.ArgumentParser(description='Route-level local repair for multi-UAV TSP results')
parser.add_argument('--task_id', type=str, required=True)
parser.add_argument('--clustering_method', type=str, default='m1_multiobj',
                    choices=['m1_multiobj', 'm2_altitude', 'm3_spatial', 'm4_kmeans', 'm5_random'])
parser.add_argument('--results_dir', type=str, default='results',
                    help='Directory containing TSP results from 09')
parser.add_argument('--primitives_dir', type=str, default='optimized_path_primitives')
parser.add_argument('--task_areas_dir', type=str, default='task_areas')
parser.add_argument('--repair_rounds', type=int, default=3,
                    help='Max repair rounds (each round tries move+swap for top-2 clusters)')
parser.add_argument('--boundary_k', type=int, default=5,
                    help='Number of boundary primitives to try per round')
parser.add_argument('--tsp_time_limit', type=int, default=60,
                    help='TSP time limit per cluster re-solve (s)')
parser.add_argument('--accept_criterion', type=str, default='max_energy',
                    choices=['max_energy', 'total_energy'],
                    help='Acceptance criterion: improve max_uav_energy (default) or total_energy')
parser.add_argument('--output_suffix', type=str, default='_repaired',
                    help='Suffix added to output directory name')
args = parser.parse_args()


energy_model = UAVEnergyModel()


# ──────────────────────────────────────────────────────────────────────────────
# Helpers (duplicated from 09 to avoid import side-effects)
# ──────────────────────────────────────────────────────────────────────────────

def calculate_inter_primitive_connection_path(ep1_3d, ep2_3d, dem_data, x_m, y_m,
                                              sample_step=INTER_PRIMITIVE_SAMPLE_STEP,
                                              tol=EFFECTIVE_DELTA_Z_TOL):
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


def quick_tsp_for_cluster(cluster_primitives, dem_data, x_m, y_m, depot_3d, time_limit):
    """Run TSP for a subset of primitives. Returns (full_path, energy) or (None, inf)."""
    try:
        from ortools.constraint_solver import routing_enums_pb2, pywrapcp

        # Build TSP nodes
        tsp_nodes = []
        tsp_nodes.append({
            'id': 0, 'type': 'depot',
            'physical_primitive_id': -1, 'direction': None,
            'entry_point_3d': depot_3d, 'exit_point_3d': depot_3d,
            'internal_points_3d_ordered': np.array([depot_3d]),
            'traversal_energy': 0.0
        })
        tsp_node_idx = 1
        for prim_idx, p_prim in enumerate(cluster_primitives):
            points = p_prim['points']
            if len(points) < 1:
                continue
            prim_id = p_prim.get('id', prim_idx)
            for direction, pts in [('forward', points), ('backward', points[::-1])]:
                trav_e = energy_model.calculate_path_energy(pts)['E_total'] if len(pts) > 1 else 0
                tsp_nodes.append({
                    'id': tsp_node_idx, 'type': 'primitive',
                    'physical_primitive_id': prim_id, 'direction': direction,
                    'entry_point_3d': pts[0], 'exit_point_3d': pts[-1],
                    'internal_points_3d_ordered': pts,
                    'traversal_energy': trav_e
                })
                tsp_node_idx += 1

        if len(tsp_nodes) <= 1:
            return None, float('inf')

        num_nodes = len(tsp_nodes)
        energy_matrix = np.zeros((num_nodes, num_nodes))
        for i in range(num_nodes):
            ni = tsp_nodes[i]
            for j in range(num_nodes):
                if i == j:
                    energy_matrix[i, j] = 0 if ni['type'] == 'depot' else np.inf
                    continue
                nj = tsp_nodes[j]
                conn_path = calculate_inter_primitive_connection_path(
                    ni['exit_point_3d'], nj['entry_point_3d'], dem_data, x_m, y_m)
                conn_e = energy_model.calculate_path_energy(conn_path)['E_total']
                energy_matrix[i, j] = conn_e + nj['traversal_energy']

        scale = 100.0
        max_fin = np.max(energy_matrix[np.isfinite(energy_matrix)]) if np.any(np.isfinite(energy_matrix)) else 1e9
        em_clean = energy_matrix.copy()
        em_clean[~np.isfinite(em_clean)] = max_fin * 1000
        em_int = (em_clean * scale).astype(np.int64)

        manager = pywrapcp.RoutingIndexManager(num_nodes, 1, 0)
        routing = pywrapcp.RoutingModel(manager)

        def cb(fi, ti):
            return int(em_int[manager.IndexToNode(fi)][manager.IndexToNode(ti)])

        transit_cb = routing.RegisterTransitCallback(cb)
        routing.SetArcCostEvaluatorOfAllVehicles(transit_cb)

        phys_to_nodes = {}
        for nd in tsp_nodes:
            if nd['type'] == 'primitive':
                phys_to_nodes.setdefault(nd['physical_primitive_id'], []).append(nd['id'])
        for phys_id, node_ids in phys_to_nodes.items():
            if len(node_ids) == 2:
                indices = [manager.NodeToIndex(nid) for nid in node_ids]
                routing.AddDisjunction(indices, LARGE_PENALTY)

        sp = pywrapcp.DefaultRoutingSearchParameters()
        sp.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
        sp.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
        try:
            from google.protobuf import duration_pb2
            sp.time_limit.CopyFrom(duration_pb2.Duration(seconds=time_limit))
        except Exception:
            sp.time_limit_ms = time_limit * 1000

        solution = routing.SolveWithParameters(sp)
        if not solution:
            return None, float('inf')

        # Reconstruct path
        idx = routing.Start(0)
        full_path = []
        while not routing.IsEnd(idx):
            node = manager.IndexToNode(routing.Value(routing.NextVar(idx)))
            nd = tsp_nodes[node] if node < len(tsp_nodes) else None
            if nd and nd['type'] == 'primitive':
                full_path.extend(nd['internal_points_3d_ordered'].tolist())
            idx = routing.Value(routing.NextVar(idx))

        if not full_path:
            return None, float('inf')

        full_path = np.array(full_path)
        energy = energy_model.calculate_path_energy(full_path)['E_total']
        return full_path, energy

    except Exception as e:
        print(f"    [TSP error] {e}")
        return None, float('inf')


def find_boundary_primitives(primitives_a, primitives_b, k):
    """
    Find the k primitives in cluster_a that are geometrically closest to cluster_b.
    These are candidates for move/swap.
    Returns list of local indices in primitives_a.
    """
    if not primitives_a or not primitives_b:
        return []

    def centroid(prim):
        pts = prim['points']
        return np.mean(pts[:, :2], axis=0) if len(pts) > 0 else np.zeros(2)

    centers_a = np.array([centroid(p) for p in primitives_a])
    centers_b = np.array([centroid(p) for p in primitives_b])

    dists = cdist(centers_a, centers_b, metric='euclidean')
    min_dists = dists.min(axis=1)
    sorted_idx = np.argsort(min_dists)
    return sorted_idx[:k].tolist()


def load_tsp_results(results_dir, clustering_method, task_id):
    """Load existing TSP result paths and summary."""
    tsp_dir = os.path.join(results_dir, f'{clustering_method}_tsp', task_id)
    if not os.path.exists(tsp_dir):
        print(f"[ERROR] TSP result dir not found: {tsp_dir}")
        return None, None

    with open(os.path.join(tsp_dir, 'summary.json'), 'r') as f:
        summary = json.load(f)

    num_clusters = summary.get('num_uavs', 0)
    cluster_energies = summary.get('cluster_energies', [])

    return tsp_dir, summary


def main():
    task_id = args.task_id
    repair_start = time.time()

    print('=' * 80)
    print('Route-Level Local Repair')
    print('=' * 80)
    print(f'Task:       {task_id}')
    print(f'Method:     {args.clustering_method}')
    print(f'Rounds:     {args.repair_rounds}')
    print(f'Boundary k: {args.boundary_k}')
    print(f'Criterion:  {args.accept_criterion}')
    print('=' * 80)

    # ── Load terrain ──────────────────────────────────────────────────────────
    dem_file = os.path.join(args.task_areas_dir, f'{task_id}_dem.npy')
    x_file = os.path.join(args.task_areas_dir, f'{task_id}_x_meters.npy')
    y_file = os.path.join(args.task_areas_dir, f'{task_id}_y_meters.npy')
    if not all(os.path.exists(f) for f in [dem_file, x_file, y_file]):
        print('[ERROR] Terrain files not found')
        return

    dem_data = np.load(dem_file)
    x_meters = np.load(x_file)
    y_meters = np.load(y_file)

    task_min_x, task_min_y = x_meters.min(), y_meters.min()
    depot_x, depot_y = task_min_x, task_min_y
    i_idx = np.argmin(np.abs(y_meters[:, 0] - depot_y))
    j_idx = np.argmin(np.abs(x_meters[0, :] - depot_x))
    terrain_z = dem_data[i_idx, j_idx]
    if np.isnan(terrain_z):
        terrain_z = float(np.nanmean(dem_data))
    depot_3d = np.array([depot_x, depot_y, terrain_z + RELATIVE_FLIGHT_HEIGHT])

    # ── Load primitives + cluster assignments ─────────────────────────────────
    primitives_file = os.path.join(args.primitives_dir, task_id, 'path_primitives.npy')
    if not os.path.exists(primitives_file):
        print(f'[ERROR] Primitives not found: {primitives_file}')
        return
    prim_data = np.load(primitives_file, allow_pickle=True).item()
    all_primitives = prim_data['primitives']

    # Try multiple candidate dirs for cluster assignments
    cand_dirs = [
        os.path.join(args.primitives_dir, task_id, 'clustering'),
        os.path.join(args.primitives_dir, task_id, f'{args.clustering_method}_clustering'),
        os.path.join(args.primitives_dir, task_id, 'kmeans_clustering'),
    ]
    assignments_file = None
    for cd in cand_dirs:
        f = os.path.join(cd, 'cluster_assignments.npy')
        if os.path.exists(f):
            assignments_file = f
            break
    if assignments_file is None:
        print('[ERROR] cluster_assignments.npy not found')
        return
    cluster_assignments = np.load(assignments_file)
    num_clusters = int(cluster_assignments.max()) + 1
    print(f'Loaded {len(all_primitives)} primitives, {num_clusters} clusters')

    # ── Load existing TSP result (energies) ───────────────────────────────────
    tsp_dir = os.path.join(args.results_dir, f'{args.clustering_method}_tsp', task_id)
    if not os.path.exists(tsp_dir):
        print(f'[ERROR] TSP result dir not found: {tsp_dir}')
        print('        Run 09_run_primitive_tsp.py first.')
        return
    with open(os.path.join(tsp_dir, 'summary.json'), 'r') as f:
        original_summary = json.load(f)

    # Build cluster energy list from summary (may be shorter if some clusters failed)
    cluster_energies = list(original_summary.get('cluster_energies', []))
    if len(cluster_energies) < num_clusters:
        cluster_energies += [float('inf')] * (num_clusters - len(cluster_energies))
    cluster_energies = np.array(cluster_energies, dtype=float)

    print(f'Initial max_uav_energy: {cluster_energies.max()/1e6:.3f} MJ')
    print(f'Initial total_energy:   {cluster_energies[np.isfinite(cluster_energies)].sum()/1e6:.3f} MJ')

    # ── Current cluster primitive index sets ──────────────────────────────────
    cluster_prim_indices = {c: list(np.where(cluster_assignments == c)[0])
                            for c in range(num_clusters)}

    # ── Repair loop ───────────────────────────────────────────────────────────
    repair_log = []
    best_assignments = cluster_assignments.copy()
    best_energies = cluster_energies.copy()

    def objective(energies):
        fin = energies[np.isfinite(energies)]
        if args.accept_criterion == 'max_energy':
            return float(fin.max()) if len(fin) > 0 else float('inf')
        else:
            return float(fin.sum()) if len(fin) > 0 else float('inf')

    best_obj = objective(best_energies)

    for rnd in range(args.repair_rounds):
        print(f'\n--- Repair round {rnd + 1}/{args.repair_rounds} ---')
        improved_this_round = False

        # Find heaviest and lightest clusters (finite energies only)
        fin_mask = np.isfinite(best_energies)
        if fin_mask.sum() < 2:
            print('  Not enough solved clusters, skipping.')
            break
        sorted_clusters = np.argsort(best_energies)
        heavy_c = sorted_clusters[-1]
        light_c = sorted_clusters[0]

        print(f'  Heavy cluster: {heavy_c} ({best_energies[heavy_c]/1e6:.3f} MJ)')
        print(f'  Light cluster: {light_c} ({best_energies[light_c]/1e6:.3f} MJ)')

        heavy_prims = [all_primitives[i] for i in cluster_prim_indices[heavy_c]]
        light_prims = [all_primitives[i] for i in cluster_prim_indices[light_c]]

        # Identify boundary primitives in heavy cluster nearest to light cluster
        boundary_local_idx = find_boundary_primitives(heavy_prims, light_prims, args.boundary_k)
        boundary_global_idx = [cluster_prim_indices[heavy_c][li] for li in boundary_local_idx]

        print(f'  Boundary primitives to try: {len(boundary_global_idx)}')

        # Try MOVE: move each boundary primitive from heavy -> light
        for prim_global_idx in boundary_global_idx:
            if len(cluster_prim_indices[heavy_c]) <= 1:
                break  # Don't empty a cluster

            # Propose move
            new_heavy_indices = [i for i in cluster_prim_indices[heavy_c] if i != prim_global_idx]
            new_light_indices = cluster_prim_indices[light_c] + [prim_global_idx]

            new_heavy_prims = [all_primitives[i] for i in new_heavy_indices]
            new_light_prims = [all_primitives[i] for i in new_light_indices]

            print(f'    Try MOVE prim {prim_global_idx}: heavy({len(new_heavy_prims)}) light({len(new_light_prims)})')

            # Re-solve TSP for both clusters
            h_path, h_energy = quick_tsp_for_cluster(
                new_heavy_prims, dem_data, x_meters, y_meters, depot_3d, args.tsp_time_limit)
            l_path, l_energy = quick_tsp_for_cluster(
                new_light_prims, dem_data, x_meters, y_meters, depot_3d, args.tsp_time_limit)

            if h_path is None or l_path is None:
                print(f'      TSP failed, skip.')
                continue

            candidate_energies = best_energies.copy()
            candidate_energies[heavy_c] = h_energy
            candidate_energies[light_c] = l_energy
            candidate_obj = objective(candidate_energies)

            accepted = candidate_obj < best_obj
            log_entry = {
                'round': rnd + 1,
                'operation': 'move',
                'prim_global_idx': int(prim_global_idx),
                'from_cluster': int(heavy_c),
                'to_cluster': int(light_c),
                'old_obj': best_obj,
                'new_obj': candidate_obj,
                'accepted': accepted
            }
            repair_log.append(log_entry)

            if accepted:
                print(f'      ACCEPTED: obj {best_obj/1e6:.3f} -> {candidate_obj/1e6:.3f} MJ')
                best_obj = candidate_obj
                best_energies = candidate_energies
                cluster_prim_indices[heavy_c] = new_heavy_indices
                cluster_prim_indices[light_c] = new_light_indices
                best_assignments[prim_global_idx] = light_c
                improved_this_round = True
                break  # Accept first improvement, re-sort next iteration
            else:
                print(f'      rejected: obj {best_obj/1e6:.3f} vs {candidate_obj/1e6:.3f} MJ')

        if not improved_this_round:
            # Try SWAP: swap a boundary primitive from heavy <-> one from light
            for prim_h_global in boundary_global_idx[:args.boundary_k]:
                if improved_this_round:
                    break
                light_boundary = find_boundary_primitives(light_prims, heavy_prims, args.boundary_k)
                for li in light_boundary:
                    prim_l_global = cluster_prim_indices[light_c][li]

                    new_heavy_indices = [i for i in cluster_prim_indices[heavy_c] if i != prim_h_global] + [prim_l_global]
                    new_light_indices = [i for i in cluster_prim_indices[light_c] if i != prim_l_global] + [prim_h_global]

                    new_heavy_prims = [all_primitives[i] for i in new_heavy_indices]
                    new_light_prims = [all_primitives[i] for i in new_light_indices]

                    print(f'    Try SWAP h={prim_h_global} <-> l={prim_l_global}')

                    h_path, h_energy = quick_tsp_for_cluster(
                        new_heavy_prims, dem_data, x_meters, y_meters, depot_3d, args.tsp_time_limit)
                    l_path, l_energy = quick_tsp_for_cluster(
                        new_light_prims, dem_data, x_meters, y_meters, depot_3d, args.tsp_time_limit)

                    if h_path is None or l_path is None:
                        continue

                    candidate_energies = best_energies.copy()
                    candidate_energies[heavy_c] = h_energy
                    candidate_energies[light_c] = l_energy
                    candidate_obj = objective(candidate_energies)

                    accepted = candidate_obj < best_obj
                    log_entry = {
                        'round': rnd + 1, 'operation': 'swap',
                        'prim_heavy': int(prim_h_global), 'prim_light': int(prim_l_global),
                        'from_cluster': int(heavy_c), 'to_cluster': int(light_c),
                        'old_obj': best_obj, 'new_obj': candidate_obj, 'accepted': accepted
                    }
                    repair_log.append(log_entry)

                    if accepted:
                        print(f'      ACCEPTED (swap): {best_obj/1e6:.3f} -> {candidate_obj/1e6:.3f} MJ')
                        best_obj = candidate_obj
                        best_energies = candidate_energies
                        cluster_prim_indices[heavy_c] = new_heavy_indices
                        cluster_prim_indices[light_c] = new_light_indices
                        best_assignments[prim_h_global] = light_c
                        best_assignments[prim_l_global] = heavy_c
                        improved_this_round = True
                        break

        if not improved_this_round:
            print(f'  No improvement in round {rnd + 1}, stopping early.')
            break

    # ── Save repaired results ─────────────────────────────────────────────────
    repair_elapsed = time.time() - repair_start
    out_dir = os.path.join(args.results_dir,
                           f'{args.clustering_method}_tsp{args.output_suffix}', task_id)
    os.makedirs(out_dir, exist_ok=True)

    # Re-solve TSP for all clusters with updated assignments and save paths
    final_cluster_energies = []
    for c in range(num_clusters):
        c_prims = [all_primitives[i] for i in cluster_prim_indices[c]]
        if not c_prims:
            final_cluster_energies.append(0.0)
            continue
        path, energy = quick_tsp_for_cluster(
            c_prims, dem_data, x_meters, y_meters, depot_3d, args.tsp_time_limit)
        if path is not None:
            np.save(os.path.join(out_dir, f'cluster_{c}_path.npy'), path)
            final_cluster_energies.append(float(energy))
        else:
            final_cluster_energies.append(float('inf'))

    fin_ce = [e for e in final_cluster_energies if np.isfinite(e)]
    _max_e = max(fin_ce) if fin_ce else 0.0
    _min_e = min(fin_ce) if fin_ce else 0.0
    _mean_e = float(np.mean(fin_ce)) if fin_ce else 0.0
    _std_e = float(np.std(fin_ce)) if fin_ce else 0.0

    summary = {
        'task_id': task_id,
        'method': f'{args.clustering_method}_tsp{args.output_suffix}',
        'source_stage': 'tsp_repaired',
        'num_uavs': num_clusters,
        'total_energy': sum(fin_ce),
        'max_uav_energy': _max_e,
        'min_uav_energy': _min_e,
        'energy_std': _std_e,
        'balance_cv': _std_e / _mean_e if _mean_e > 0 else 0.0,
        'balance_maxmin': _max_e / _min_e if _min_e > 0 else 0.0,
        'cluster_energies': final_cluster_energies,
        'planning_time_sec': repair_elapsed,
        'repair_rounds_done': len([r for r in repair_log if r['accepted']]),
        'before_repair': {
            'max_uav_energy': original_summary.get('max_uav_energy', 0),
            'total_energy': original_summary.get('total_energy', 0),
            'balance_cv': original_summary.get('balance_cv', 0),
        }
    }

    with open(os.path.join(out_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    with open(os.path.join(out_dir, 'repair_log.json'), 'w') as f:
        json.dump(repair_log, f, indent=2)

    print(f'\n{"="*80}')
    print(f'Repair complete in {repair_elapsed:.1f}s')
    print(f'Accepted moves/swaps: {len([r for r in repair_log if r["accepted"]])}')
    print(f'Before: max_uav_energy = {original_summary.get("max_uav_energy", 0)/1e6:.3f} MJ')
    print(f'After:  max_uav_energy = {_max_e/1e6:.3f} MJ')
    print(f'Results saved to: {out_dir}')
    print(f'{"="*80}')


if __name__ == '__main__':
    main()
