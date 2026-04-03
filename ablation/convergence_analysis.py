#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
convergence_analysis.py
收敛曲线分析：证明 M1 局部搜索在多少秒内达到近优解。

设计：
  在一次完整的 M1 优化运行中，每次迭代记录 (时间, 目标值, 均衡CV)
  然后用不同的 time_limit 截断点（30s, 60s, 120s, 300s, 600s）
  绘制收敛曲线，并计算各截断点相对于最终值的百分比。

这直接回应审稿人 R3 的计算时间质疑：
  "We show that M1 achieves >95% of its final solution quality within X seconds."
"""

import os, sys, json, time, argparse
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


# ── Objective (same as M1) ──────────────────────────────────────────────
def compute_cluster_cohesion(endpoints):
    if len(endpoints) <= 1:
        return 0.0
    dm = cdist(endpoints, endpoints)
    return minimum_spanning_tree(dm).sum()


def compute_obj_and_cv(assignments, endpoints_list, energies, num_uavs,
                       alpha=1.0, beta=2.0, gamma=0.5):
    """Return (objective, balance_cv, max_uav_energy)."""
    total_cohesion = 0.0
    total_outlier  = 0.0
    cluster_energies = []
    norm = (energies.sum() * num_uavs) or 1.0

    for c in range(num_uavs):
        idx = np.where(assignments == c)[0]
        if len(idx) == 0:
            cluster_energies.append(0.0)
            continue
        eps = np.vstack([np.array(endpoints_list[i][0][:2]) for i in idx] +
                        [np.array(endpoints_list[i][1][:2]) for i in idx])
        total_cohesion += compute_cluster_cohesion(eps)
        centroid = eps.mean(axis=0)
        dists = np.linalg.norm(eps - centroid, axis=1)
        r0 = np.percentile(dists, 90.0)
        over = np.maximum(0, dists - r0)
        total_outlier += over.sum()
        cluster_energies.append(energies[idx].sum())

    ce = np.array(cluster_energies)
    std = ce.std()
    mean = ce.mean()
    cv = std / mean if mean > 0 else 0.0
    obj = (alpha * total_cohesion / norm +
           beta  * std / norm +
           gamma * total_outlier / norm)
    return obj, cv, ce.max() / 1e6


# ── K-means init ────────────────────────────────────────────────────────
def kmeans_init(positions, k, seed=42):
    np.random.seed(seed)
    n = len(positions)
    centers = positions[np.random.choice(n, k, replace=False)].copy()
    labels = np.zeros(n, dtype=int)
    for _ in range(100):
        D = cdist(positions, centers)
        nl = np.argmin(D, axis=1)
        if np.array_equal(labels, nl):
            break
        labels = nl
        for c in range(k):
            pts = positions[labels == c]
            if len(pts) > 0:
                centers[c] = pts.mean(axis=0)
    return labels


# ── Run with convergence logging ────────────────────────────────────────
def run_with_logging(primitive_energies, primitive_endpoints, num_uavs,
                     alpha, beta, gamma, max_time_s=600, max_iter=5000,
                     log_every_s=2.0):
    """
    Run ILS for max_time_s seconds, logging (t, cv, max_uav_MJ) every log_every_s seconds.
    Returns: log = [(elapsed_s, cv, max_uav_MJ, obj), ...]
    """
    positions = np.array([(np.array(s[:2]) + np.array(e[:2])) / 2
                           for s, e in primitive_endpoints])
    assignments = kmeans_init(positions, num_uavs)
    best = assignments.copy()
    best_obj, best_cv, best_maxe = compute_obj_and_cv(
        best, primitive_endpoints, primitive_energies, num_uavs, alpha, beta, gamma)

    n = len(primitive_energies)
    t0 = time.time()
    last_log = t0
    log = [(0.0, best_cv, best_maxe, best_obj)]
    no_imp = 0
    MAX_NO_IMP = 150

    print(f"    t=0s: CV={best_cv:.4f}, maxE={best_maxe:.3f}MJ, obj={best_obj:.4f}")

    for iteration in range(max_iter):
        elapsed = time.time() - t0
        if elapsed >= max_time_s * 0.98:
            break

        improved = False

        # 1-opt moves
        for i in np.random.permutation(n)[:min(80, n)]:
            c_cur = assignments[i]
            for c_new in range(num_uavs):
                if c_new == c_cur:
                    continue
                assignments[i] = c_new
                obj, cv, maxe = compute_obj_and_cv(
                    assignments, primitive_endpoints, primitive_energies,
                    num_uavs, alpha, beta, gamma)
                if obj < best_obj:
                    best_obj, best_cv, best_maxe = obj, cv, maxe
                    best = assignments.copy()
                    improved = True
                else:
                    assignments[i] = c_cur

        # High-low load swap
        _, _, ce = compute_obj_and_cv.__wrapped__ if hasattr(compute_obj_and_cv, '__wrapped__') \
            else (None, None, None)
        # simplified: just do random swap between loaded clusters
        ce_arr = np.array([primitive_energies[np.where(assignments == c)[0]].sum()
                           if len(np.where(assignments == c)[0]) > 0 else 0.0
                           for c in range(num_uavs)])
        hi = np.argmax(ce_arr)
        lo = np.argmin(ce_arr)
        hi_idx = np.where(assignments == hi)[0]
        lo_idx = np.where(assignments == lo)[0]
        if len(hi_idx) > 0 and len(lo_idx) > 0:
            for _ in range(min(10, len(hi_idx), len(lo_idx))):
                i = np.random.choice(hi_idx)
                j = np.random.choice(lo_idx)
                assignments[i], assignments[j] = assignments[j], assignments[i]
                obj, cv, maxe = compute_obj_and_cv(
                    assignments, primitive_endpoints, primitive_energies,
                    num_uavs, alpha, beta, gamma)
                if obj < best_obj:
                    best_obj, best_cv, best_maxe = obj, cv, maxe
                    best = assignments.copy()
                    improved = True
                else:
                    assignments[i], assignments[j] = assignments[j], assignments[i]

        if not improved:
            no_imp += 1
            if no_imp >= MAX_NO_IMP:
                print(f"    Converged at t={elapsed:.1f}s (no improvement for {MAX_NO_IMP} iter)")
                break
        else:
            no_imp = 0

        # Log periodically
        now = time.time()
        if now - last_log >= log_every_s:
            elapsed2 = now - t0
            log.append((elapsed2, best_cv, best_maxe, best_obj))
            last_log = now
            if len(log) % 5 == 0:
                print(f"    t={elapsed2:.0f}s: CV={best_cv:.4f}, maxE={best_maxe:.3f}MJ")

    final_elapsed = time.time() - t0
    log.append((final_elapsed, best_cv, best_maxe, best_obj))
    print(f"    FINAL t={final_elapsed:.1f}s: CV={best_cv:.4f}, maxE={best_maxe:.3f}MJ")
    return log, best


def load_primitives(task_id):
    prim_file = os.path.join(PRIMITIVES_BASE, task_id, 'path_primitives.npy')
    if not os.path.exists(prim_file):
        print(f"  [ERROR] {prim_file} not found")
        return None, None
    data = np.load(prim_file, allow_pickle=True).item()
    primitives = data['primitives']
    sys.path.insert(0, BASE_DIR)
    from uav_energy_model import UAVEnergyModel
    em = UAVEnergyModel()
    energies, endpoints = [], []
    for p in primitives:
        # Key can be 'points', 'path', or 'waypoints' depending on generation version
        path = p.get('points', p.get('path', p.get('waypoints', [])))
        if len(path) < 2:
            path = [p.get('start', [0, 0, 0]), p.get('end', [0, 0, 0])]
        e = em.calculate_path_energy(path)['E_total']
        energies.append(e)
        endpoints.append((np.array(path[0][:3]), np.array(path[-1][:3])))
    return np.array(energies), endpoints


def analyse_convergence(logs, area_id, checkpoints=(30, 60, 120, 240, 300)):
    """Compute quality at each checkpoint relative to final."""
    if not logs:
        return {}
    final_cv  = logs[-1][1]
    final_max = logs[-1][2]
    print(f"\n  Convergence analysis: {area_id[:15]}")
    print(f"  {'Time(s)':<10} {'CV':<10} {'%ofFinal':<12} {'maxE(MJ)':<12} {'%ofFinal':<12}")
    print(f"  {'-'*56}")
    result = {}
    for t_check in checkpoints:
        # Find last log entry <= t_check
        candidates = [(t, cv, maxe, obj) for (t, cv, maxe, obj) in logs if t <= t_check]
        if not candidates:
            continue
        t, cv, maxe, obj = candidates[-1]
        pct_cv  = cv  / final_cv  * 100 if final_cv  > 1e-9 else 100.0
        pct_max = maxe / final_max * 100 if final_max > 1e-9 else 100.0
        print(f"  {t_check:<10} {cv:<10.4f} {pct_cv:<12.1f} {maxe:<12.3f} {pct_max:<12.1f}")
        result[t_check] = {'cv': cv, 'cv_pct': pct_cv, 'max_e': maxe, 'max_e_pct': pct_max}
    print(f"  {'FINAL':<10} {final_cv:<10.4f} {'100.0':<12} {final_max:<12.3f} {'100.0':<12}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task_ids', nargs='+', default=AREAS[:2])
    parser.add_argument('--num_uavs', type=int, default=8)
    parser.add_argument('--max_time', type=int, default=480,
                        help='Max optimization time in seconds (default 480s)')
    parser.add_argument('--alpha', type=float, default=1.0)
    parser.add_argument('--beta',  type=float, default=2.0)
    parser.add_argument('--gamma', type=float, default=0.5)
    parser.add_argument('--no_plot', action='store_true')
    args = parser.parse_args()

    all_logs = {}

    for task_id in args.task_ids:
        print(f"\n{'='*60}")
        print(f"  Convergence analysis: {task_id[:40]}")
        print(f"  Params: alpha={args.alpha}, beta={args.beta}, gamma={args.gamma}")
        print(f"  Max time: {args.max_time}s")
        print(f"{'='*60}")

        energies, endpoints = load_primitives(task_id)
        if energies is None:
            continue

        logs, _ = run_with_logging(
            energies, endpoints, args.num_uavs,
            args.alpha, args.beta, args.gamma,
            max_time_s=args.max_time
        )
        all_logs[task_id] = logs
        analyse_convergence(logs, task_id)

    # Save logs
    import csv
    out_csv = os.path.join(BASE_DIR, 'convergence_results.csv')
    rows = []
    for tid, logs in all_logs.items():
        for t, cv, maxe, obj in logs:
            rows.append({'task_id': tid, 'time_s': round(t, 2),
                         'balance_cv': round(cv, 5),
                         'max_uav_energy_MJ': round(maxe, 4),
                         'objective': round(obj, 6)})
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['task_id', 'time_s', 'balance_cv',
                                          'max_uav_energy_MJ', 'objective'])
        w.writeheader()
        w.writerows(rows)
    print(f"\nData saved: {out_csv}")

    if not args.no_plot:
        try:
            _plot_convergence(all_logs, args.beta, args.gamma)
        except Exception as ex:
            print(f"[WARN] Plot failed: {ex}")


def _plot_convergence(all_logs, beta, gamma):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = plt.cm.tab10.colors

    checkpoints_x = [30, 60, 120, 240, 300, 480]

    for i, (tid, logs) in enumerate(all_logs.items()):
        if not logs:
            continue
        times = [r[0] for r in logs]
        cvs   = [r[1] for r in logs]
        maxes = [r[2] for r in logs]
        label = tid[:12]
        axes[0].plot(times, cvs,   'o-', color=colors[i], label=label,
                     linewidth=2, markersize=3)
        axes[1].plot(times, maxes, 's-', color=colors[i], label=label,
                     linewidth=2, markersize=3)

    # Mark checkpoints
    for xv in [60, 120, 300]:
        axes[0].axvline(x=xv, color='gray', linestyle='--', alpha=0.5, linewidth=1)
        axes[1].axvline(x=xv, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    axes[0].text(62, axes[0].get_ylim()[1] * 0.95, '60s', fontsize=9, color='gray')
    axes[1].text(62, axes[1].get_ylim()[1] * 0.95, '60s', fontsize=9, color='gray')

    axes[0].set_xlabel('Optimization time (s)', fontsize=12)
    axes[0].set_ylabel('Balance CV (lower = better)', fontsize=12)
    axes[0].set_title(f'M1 Convergence: Load Balance', fontsize=13)
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel('Optimization time (s)', fontsize=12)
    axes[1].set_ylabel('Max per-UAV energy (MJ)', fontsize=12)
    axes[1].set_title(f'M1 Convergence: Peak Energy', fontsize=13)
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    plt.suptitle(f'M1 ILS Convergence Curve (β={beta}, γ={gamma})',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()

    figs_dir = os.path.join(BASE_DIR, 'figs')
    os.makedirs(figs_dir, exist_ok=True)
    out = os.path.join(figs_dir, 'fig_convergence.pdf')
    plt.savefig(out, bbox_inches='tight', dpi=150)
    plt.savefig(out.replace('.pdf', '.png'), bbox_inches='tight', dpi=150)
    print(f"Plot saved: {out}")


if __name__ == '__main__':
    main()
