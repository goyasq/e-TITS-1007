#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compare_clustering_methods.py
实验性对比三种聚类算法：
  1. ILS (当前 M1 方法)
  2. Simulated Annealing (SA)
  3. GRASP (多次随机贪心+局部搜索)
  4. ML 基线 (Spectral Clustering / GMM)

用法：
  python compare_clustering_methods.py --task_id area_001_slope_25.18_aspvar_84.13
  python compare_clustering_methods.py --all_areas --time_limit 120
"""

import os, sys, json, csv, time, argparse
import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PRIMITIVES_BASE = os.path.join(BASE_DIR, 'optimized_path_primitives')

AREAS = [
    'area_001_slope_25.18_aspvar_84.13',
    'area_002_slope_26.50_aspvar_124.39',
    'area_003_slope_37.15_aspvar_43.68',
]


# ─────────────────────────────────────────────
#  Shared objective function (same as M1)
# ─────────────────────────────────────────────
def compute_cluster_cohesion(endpoints):
    if len(endpoints) <= 1:
        return 0.0
    dist_matrix = cdist(endpoints, endpoints, metric='euclidean')
    mst = minimum_spanning_tree(dist_matrix)
    return mst.sum()


def compute_objective(assignments, primitive_endpoints, primitive_energies,
                      num_uavs, alpha=1.0, beta=1.0, gamma=2.0):
    total_cohesion = 0.0
    total_outlier = 0.0
    cluster_energies = []

    for c in range(num_uavs):
        idx = np.where(assignments == c)[0]
        if len(idx) == 0:
            cluster_energies.append(0.0)
            continue
        endpoints = []
        for i in idx:
            s, e = primitive_endpoints[i]
            endpoints.append(s[:2])
            endpoints.append(e[:2])
        endpoints = np.array(endpoints)
        total_cohesion += compute_cluster_cohesion(endpoints)
        centroid = endpoints.mean(axis=0)
        dists = np.sqrt(np.sum((endpoints - centroid) ** 2, axis=1))
        r0 = np.percentile(dists, 90.0)
        over = dists - r0
        over[over < 0] = 0.0
        total_outlier += over.sum()
        cluster_energies.append(primitive_energies[idx].sum())

    cluster_energies = np.array(cluster_energies)
    norm = (primitive_energies.sum() * num_uavs) or 1.0
    energy_std = np.std(cluster_energies)
    obj = (alpha * total_cohesion / norm +
           beta * energy_std / norm +
           gamma * total_outlier / norm)
    return obj, cluster_energies


def balance_cv(cluster_energies):
    ce = np.array(cluster_energies)
    m = ce.mean()
    return ce.std() / m if m > 0 else 0.0


# ─────────────────────────────────────────────
#  Initialization
# ─────────────────────────────────────────────
def kmeans_init(positions, k, seed=42):
    np.random.seed(seed)
    n = len(positions)
    centers = positions[np.random.choice(n, k, replace=False)].copy()
    labels = np.zeros(n, dtype=int)
    for _ in range(100):
        D = cdist(positions, centers)
        new_labels = np.argmin(D, axis=1)
        if np.array_equal(labels, new_labels):
            break
        labels = new_labels
        for c in range(k):
            pts = positions[labels == c]
            if len(pts) > 0:
                centers[c] = pts.mean(axis=0)
    return labels


# ─────────────────────────────────────────────
#  1. ILS (current M1)
# ─────────────────────────────────────────────
def ils_clustering(primitive_endpoints, primitive_energies, num_uavs,
                   alpha, beta, gamma, time_limit, seed=42):
    positions = np.array([(s[:2] + e[:2]) / 2
                          for s, e in primitive_endpoints])
    assignments = kmeans_init(positions, num_uavs, seed=seed)
    best = assignments.copy()
    best_obj, _ = compute_objective(best, primitive_endpoints, primitive_energies,
                                     num_uavs, alpha, beta, gamma)
    n = len(primitive_energies)
    t0 = time.time()
    no_imp = 0

    while time.time() - t0 < time_limit * 0.9:
        improved = False
        for i in np.random.permutation(n)[:min(80, n)]:
            c_cur = assignments[i]
            for c_new in range(num_uavs):
                if c_new == c_cur:
                    continue
                assignments[i] = c_new
                obj, _ = compute_objective(assignments, primitive_endpoints,
                                           primitive_energies, num_uavs, alpha, beta, gamma)
                if obj < best_obj:
                    best_obj = obj
                    best = assignments.copy()
                    improved = True
                else:
                    assignments[i] = c_cur
        if not improved:
            no_imp += 1
            if no_imp >= 30:
                break
        else:
            no_imp = 0

    _, final_energies = compute_objective(best, primitive_endpoints,
                                          primitive_energies, num_uavs, alpha, beta, gamma)
    return best, final_energies


# ─────────────────────────────────────────────
#  2. Simulated Annealing (SA)
# ─────────────────────────────────────────────
def sa_clustering(primitive_endpoints, primitive_energies, num_uavs,
                  alpha, beta, gamma, time_limit, seed=42,
                  T_init=0.05, cooling=0.999):
    """
    Simulated Annealing for clustering.
    Temperature schedule: T_k = T_init * cooling^k
    Accept worse solution with probability exp(-delta/T).
    """
    np.random.seed(seed)
    positions = np.array([(s[:2] + e[:2]) / 2 for s, e in primitive_endpoints])
    assignments = kmeans_init(positions, num_uavs, seed=seed).copy()

    best = assignments.copy()
    best_obj, _ = compute_objective(best, primitive_endpoints, primitive_energies,
                                     num_uavs, alpha, beta, gamma)
    cur_obj = best_obj
    n = len(primitive_energies)
    T = T_init
    t0 = time.time()
    accepted = rejected = 0

    while time.time() - t0 < time_limit * 0.95:
        # Random move: either 1-opt or swap
        if np.random.rand() < 0.7:
            # 1-opt: move one primitive
            i = np.random.randint(n)
            old_c = assignments[i]
            new_c = np.random.randint(num_uavs)
            if new_c == old_c:
                continue
            assignments[i] = new_c
            new_obj, _ = compute_objective(assignments, primitive_endpoints,
                                           primitive_energies, num_uavs, alpha, beta, gamma)
            delta = new_obj - cur_obj
            if delta < 0 or (T > 1e-9 and np.random.rand() < np.exp(-delta / T)):
                cur_obj = new_obj
                accepted += 1
                if new_obj < best_obj:
                    best_obj = new_obj
                    best = assignments.copy()
            else:
                assignments[i] = old_c
                rejected += 1
        else:
            # 2-opt: swap two primitives from different clusters
            i, j = np.random.choice(n, 2, replace=False)
            if assignments[i] == assignments[j]:
                continue
            assignments[i], assignments[j] = assignments[j], assignments[i]
            new_obj, _ = compute_objective(assignments, primitive_endpoints,
                                           primitive_energies, num_uavs, alpha, beta, gamma)
            delta = new_obj - cur_obj
            if delta < 0 or (T > 1e-9 and np.random.rand() < np.exp(-delta / T)):
                cur_obj = new_obj
                accepted += 1
                if new_obj < best_obj:
                    best_obj = new_obj
                    best = assignments.copy()
            else:
                assignments[i], assignments[j] = assignments[j], assignments[i]
                rejected += 1

        T *= cooling

    _, final_energies = compute_objective(best, primitive_endpoints,
                                          primitive_energies, num_uavs, alpha, beta, gamma)
    print(f"    SA: T_final={T:.6f}, accepted={accepted}, rejected={rejected}")
    return best, final_energies


# ─────────────────────────────────────────────
#  3. GRASP (Greedy Randomized Adaptive Search)
# ─────────────────────────────────────────────
def grasp_clustering(primitive_endpoints, primitive_energies, num_uavs,
                     alpha, beta, gamma, time_limit, seed=42):
    """
    GRASP: multiple random initializations + short local search each.
    Takes the best result.
    """
    np.random.seed(seed)
    n = len(primitive_energies)
    positions = np.array([(s[:2] + e[:2]) / 2 for s, e in primitive_endpoints])

    best_global = None
    best_global_obj = float('inf')
    t0 = time.time()
    n_restarts = 0

    time_per_restart = max(10, time_limit / 8)  # ~8 restarts

    while time.time() - t0 < time_limit * 0.95:
        restart_seed = seed + n_restarts
        # Random greedy: random k-means seed
        assignments = kmeans_init(positions, num_uavs, seed=restart_seed)

        # Short local search (10% of total time)
        t_ls = time.time()
        ls_limit = min(time_per_restart * 0.8, time_limit * 0.95 - (time.time() - t0))
        best = assignments.copy()
        best_obj, _ = compute_objective(best, primitive_endpoints, primitive_energies,
                                         num_uavs, alpha, beta, gamma)
        no_imp = 0
        while time.time() - t_ls < ls_limit:
            improved = False
            for i in np.random.permutation(n)[:min(50, n)]:
                c_cur = best[i]
                for c_new in range(num_uavs):
                    if c_new == c_cur:
                        continue
                    best[i] = c_new
                    obj, _ = compute_objective(best, primitive_endpoints,
                                               primitive_energies, num_uavs, alpha, beta, gamma)
                    if obj < best_obj:
                        best_obj = obj
                        improved = True
                    else:
                        best[i] = c_cur
            if not improved:
                no_imp += 1
                if no_imp >= 15:
                    break
            else:
                no_imp = 0

        if best_obj < best_global_obj:
            best_global_obj = best_obj
            best_global = best.copy()

        n_restarts += 1

    print(f"    GRASP: {n_restarts} restarts, best_obj={best_global_obj:.4f}")
    _, final_energies = compute_objective(best_global, primitive_endpoints,
                                          primitive_energies, num_uavs, alpha, beta, gamma)
    return best_global, final_energies


# ─────────────────────────────────────────────
#  4. ML Baseline: Spectral Clustering
# ─────────────────────────────────────────────
def spectral_clustering(primitive_endpoints, primitive_energies, num_uavs, seed=42):
    """
    ML-based: Spectral Clustering on [position, normalized_energy] feature space.
    Represents an 'energy-aware' data-driven approach.
    """
    try:
        from sklearn.cluster import SpectralClustering
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        print("    [WARN] sklearn not available, falling back to KMeans")
        positions = np.array([(s[:2] + e[:2]) / 2 for s, e in primitive_endpoints])
        return kmeans_init(positions, num_uavs, seed=seed)

    # Feature vector: [x, y, z_mean, energy]
    features = []
    for i, (s, e) in enumerate(primitive_endpoints):
        mid = (np.array(s) + np.array(e)) / 2
        features.append([mid[0], mid[1], mid[2] if len(mid) > 2 else 0.0,
                         primitive_energies[i]])
    features = np.array(features)

    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    # Construct similarity matrix (RBF kernel) — guard against zero variance
    var = features_scaled.var()
    gamma_rbf = 1.0 / (features_scaled.shape[1] * var) if var > 1e-9 else 1.0
    sc = SpectralClustering(n_clusters=num_uavs, random_state=seed,
                            affinity='rbf', gamma=gamma_rbf, n_init=3)
    assignments = sc.fit_predict(features_scaled)
    return assignments.astype(int)


def gmm_clustering(primitive_endpoints, primitive_energies, num_uavs, seed=42):
    """
    ML-based: GMM clustering on [position, energy].
    Falls back to scipy KMeans if sklearn MKL fails.
    """
    features = []
    for i, (s, e) in enumerate(primitive_endpoints):
        mid = (np.array(s) + np.array(e)) / 2
        features.append([mid[0], mid[1], mid[2] if len(mid) > 2 else 0.0,
                         primitive_energies[i]])
    features = np.array(features)

    # Normalize
    mean = features.mean(axis=0)
    std = features.std(axis=0)
    std[std < 1e-9] = 1.0
    features_scaled = (features - mean) / std

    try:
        from sklearn.mixture import GaussianMixture
        gmm = GaussianMixture(n_components=num_uavs, random_state=seed,
                              n_init=2, max_iter=100)
        assignments = gmm.fit_predict(features_scaled)
        return assignments.astype(int)
    except Exception as ex:
        print(f"    [WARN] GMM failed ({ex}), using energy-aware KMeans fallback")
        # Fallback: KMeans on [x, y, energy] features
        return kmeans_init(features_scaled, num_uavs, seed=seed)


# ─────────────────────────────────────────────
#  Load data
# ─────────────────────────────────────────────
def load_primitives(task_id):
    prim_dir = os.path.join(PRIMITIVES_BASE, task_id)
    prim_file = os.path.join(prim_dir, 'path_primitives.npy')
    if not os.path.exists(prim_file):
        print(f"  [ERROR] {prim_file} not found")
        return None, None

    data = np.load(prim_file, allow_pickle=True).item()
    primitives = data['primitives']

    # Load UAV energy model to compute primitive energies
    sys.path.insert(0, BASE_DIR)
    from uav_energy_model import UAVEnergyModel
    energy_model = UAVEnergyModel()

    primitive_energies = []
    primitive_endpoints = []
    for p in primitives:
        path = p.get('path', p.get('waypoints', []))
        if len(path) < 2:
            path = [p.get('start', [0, 0, 0]), p.get('end', [0, 0, 0])]
        energy = energy_model.calculate_path_energy(path)['E_total']
        primitive_energies.append(energy)
        primitive_endpoints.append((np.array(path[0]), np.array(path[-1])))

    return np.array(primitive_energies), primitive_endpoints


# ─────────────────────────────────────────────
#  Run all methods and compare
# ─────────────────────────────────────────────
def run_comparison(task_id, num_uavs=8, time_limit=120,
                   alpha=1.0, beta=1.0, gamma=2.0):
    print(f"\n{'='*70}")
    print(f"  Task: {task_id[:40]}")
    print(f"  UAVs={num_uavs}, time_limit={time_limit}s, alpha={alpha}, beta={beta}, gamma={gamma}")
    print(f"{'='*70}")

    primitive_energies, primitive_endpoints = load_primitives(task_id)
    if primitive_energies is None:
        return None

    n = len(primitive_energies)
    total_e = primitive_energies.sum()
    print(f"  Primitives: {n}, Total energy: {total_e/1e6:.2f}MJ")

    results = {}

    methods = [
        ('ILS (M1 current)', 'ils'),
        ('Simulated Annealing', 'sa'),
        ('GRASP', 'grasp'),
        ('Spectral Clustering (ML)', 'spectral'),
        ('GMM Clustering (ML)', 'gmm'),
        # Also test improved ILS with beta=2.0, gamma=0.5
        ('ILS (beta=2.0,gamma=0.5)', 'ils_improved'),
    ]

    for method_name, method_key in methods:
        print(f"\n  [{method_name}]")
        t0 = time.time()

        try:
            if method_key == 'ils':
                assignments, energies = ils_clustering(
                    primitive_endpoints, primitive_energies, num_uavs,
                    alpha, beta, gamma, time_limit)
            elif method_key == 'sa':
                assignments, energies = sa_clustering(
                    primitive_endpoints, primitive_energies, num_uavs,
                    alpha, beta, gamma, time_limit)
            elif method_key == 'grasp':
                assignments, energies = grasp_clustering(
                    primitive_endpoints, primitive_energies, num_uavs,
                    alpha, beta, gamma, time_limit)
            elif method_key == 'spectral':
                assignments = spectral_clustering(
                    primitive_endpoints, primitive_energies, num_uavs)
                _, energies = compute_objective(
                    assignments, primitive_endpoints, primitive_energies,
                    num_uavs, alpha, beta, gamma)
            elif method_key == 'gmm':
                assignments = gmm_clustering(
                    primitive_endpoints, primitive_energies, num_uavs)
                _, energies = compute_objective(
                    assignments, primitive_endpoints, primitive_energies,
                    num_uavs, alpha, beta, gamma)
            elif method_key == 'ils_improved':
                # Same ILS but with β=2.0, γ=0.5 (sensitivity analysis best params)
                assignments, energies = ils_clustering(
                    primitive_endpoints, primitive_energies, num_uavs,
                    alpha, 2.0, 0.5, time_limit)

            elapsed = time.time() - t0
            cv = balance_cv(energies)
            max_e = max(energies)
            min_e = min(energies) if min(energies) > 0 else 1.0
            results[method_key] = {
                'method': method_name,
                'task_id': task_id,
                'total_energy_MJ': total_e / 1e6,
                'balance_cv': round(cv, 4),
                'max_uav_energy_MJ': round(max_e / 1e6, 4),
                'min_uav_energy_MJ': round(min_e / 1e6, 4),
                'max_min_ratio': round(max_e / min_e, 3),
                'clustering_time_s': round(elapsed, 1),
            }
            print(f"    CV={cv:.4f}, max={max_e/1e6:.3f}MJ, time={elapsed:.1f}s")

        except Exception as ex:
            print(f"    [ERROR] {ex}")
            import traceback
            traceback.print_exc()

    return results


def main():
    parser = argparse.ArgumentParser(description='Compare clustering methods')
    parser.add_argument('--task_id', type=str, default=None)
    parser.add_argument('--all_areas', action='store_true')
    parser.add_argument('--num_uavs', type=int, default=8)
    parser.add_argument('--time_limit', type=int, default=120)
    parser.add_argument('--output_csv', type=str, default='clustering_comparison.csv')
    args = parser.parse_args()

    areas = AREAS if args.all_areas else ([args.task_id] if args.task_id else [AREAS[0]])
    all_results = []

    for area in areas:
        res = run_comparison(area, args.num_uavs, args.time_limit)
        if res:
            for v in res.values():
                all_results.append(v)

    if all_results:
        # Print summary table
        print(f"\n{'='*80}")
        print("  SUMMARY (clustering quality only, no TSP)")
        print(f"{'='*80}")
        print(f"  {'Method':<30} {'CV':<10} {'MaxUAV(MJ)':<14} {'Time(s)':<10}")
        print(f"  {'-'*70}")
        for r in all_results:
            if r.get('task_id','')[:10] == areas[0][:10]:  # first area only for summary
                print(f"  {r['method']:<30} {r['balance_cv']:<10.4f} "
                      f"{r['max_uav_energy_MJ']:<14.4f} {r['clustering_time_s']:<10.1f}")

        # Save CSV
        out = os.path.join(BASE_DIR, args.output_csv)
        with open(out, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(all_results[0].keys()))
            writer.writeheader()
            writer.writerows(all_results)
        print(f"\nSaved: {out}")


if __name__ == '__main__':
    main()
