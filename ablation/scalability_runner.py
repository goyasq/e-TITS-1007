#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scalability_runner.py
UAV 数量扩展实验：K = 4, 8, 12, 16
对比 M1 vs M2 vs M3 vs M4 vs B1 vs B2 在不同 K 值下的性能。

设计原则：
  - 只跑 3 个代表性区域
  - 使用纯聚类阶段（不跑完整 TSP）以节省时间
  - 重点指标：总能量、max UAV 能量、balance CV、聚类时间

预计运行时间：
  - M2/M3/M4（确定性）: ~1-3 min per (area, K)
  - M1（随机）: ~2-3 min per (area, K)（time_limit=120s）
  - 总计: 4 K × 3 areas × 6 methods ≈ 40-60 min

用法：
  python scalability_runner.py                          # 默认所有配置
  python scalability_runner.py --k_values 4 8 16       # 指定 K 值
  python scalability_runner.py --dry_run               # 打印命令不执行
"""

import os, sys, json, csv, time, subprocess, argparse
from pathlib import Path

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

AREAS = [
    'area_001_slope_25.18_aspvar_84.13',
    'area_002_slope_26.50_aspvar_124.39',
    'area_003_slope_37.15_aspvar_43.68',
]

METHODS_CLUSTERING = {
    'm1_multiobj':  '05_clustering_m1_multiobj.py',
    'm2_altitude':  '06_clustering_m2_altitude.py',
    'm3_spatial':   '07_clustering_m3_spatial.py',
    'm4_kmeans':    '08_clustering_m4_kmeans.py',
}

RESULTS_FILE = os.path.join(BASE_DIR, 'scalability_results.csv')

CSV_FIELDS = ['task_id', 'method', 'num_uavs', 'total_energy_MJ',
              'max_uav_energy_MJ', 'balance_cv', 'max_min_ratio',
              'clustering_time_s', 'num_primitives']


def run_clustering(method_script, task_id, num_uavs, time_limit, dry_run=False):
    """Run a clustering script for one (task_id, K) combination."""
    cmd = [
        sys.executable,
        os.path.join(BASE_DIR, method_script),
        '--task_id', task_id,
        '--num_uavs', str(num_uavs),
    ]
    if 'm1' in method_script:
        cmd += ['--time_limit', str(time_limit), '--max_iterations', '500']

    if dry_run:
        print(f"    [DRY] {' '.join(cmd[2:])}")
        return None

    t0 = time.time()
    try:
        result = subprocess.run(
            cmd, capture_output=True, encoding='utf-8', errors='replace',
            cwd=BASE_DIR, timeout=time_limit * 3 + 60
        )
        elapsed = time.time() - t0
        if result.returncode != 0:
            print(f"    [ERROR rc={result.returncode}] {result.stderr[-200:]}")
            return None

        # Read clustering_summary.json
        summary_path = os.path.join(
            BASE_DIR, 'optimized_path_primitives', task_id,
            'clustering', 'clustering_summary.json'
        )
        if os.path.exists(summary_path):
            with open(summary_path, encoding='utf-8') as f:
                s = json.load(f)
            return {
                'task_id': task_id,
                'method': method_script.split('.')[0].replace('_clustering_', '_').replace('_baseline_', '_'),
                'num_uavs': num_uavs,
                'total_energy_MJ': round((s.get('total_energy') or 0) / 1e6, 4),
                'max_uav_energy_MJ': round((s.get('max_uav_energy') or 0) / 1e6, 4),
                'balance_cv': round(s.get('balance_cv') or 0, 4),
                'max_min_ratio': round(s.get('balance_maxmin') or 0, 3),
                'clustering_time_s': round(elapsed, 1),
                'num_primitives': s.get('num_primitives', 0),
            }
    except subprocess.TimeoutExpired:
        print(f"    [TIMEOUT]")
    except Exception as ex:
        print(f"    [EXCEPTION] {ex}")
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--k_values', nargs='+', type=int, default=[4, 8, 12, 16])
    parser.add_argument('--areas', nargs='+', default=AREAS)
    parser.add_argument('--time_limit', type=int, default=120)
    parser.add_argument('--dry_run', action='store_true')
    args = parser.parse_args()

    K_values = args.k_values
    areas = args.areas

    # Estimate time
    n_fast = len(METHODS_CLUSTERING) - 1  # M2/M3/M4
    n_slow = 1  # M1
    total_fast = len(K_values) * len(areas) * n_fast * 2  # 2 min each
    total_slow = len(K_values) * len(areas) * n_slow * (args.time_limit / 60 + 1)
    print(f"Scalability Experiment")
    print(f"  K values: {K_values}")
    print(f"  Areas: {len(areas)}")
    print(f"  Methods: {list(METHODS_CLUSTERING.keys())}")
    print(f"  Estimated time: ~{total_fast + total_slow:.0f} min")
    print()

    if args.dry_run:
        for k in K_values:
            for area in areas:
                for method, script in METHODS_CLUSTERING.items():
                    run_clustering(script, area, k, args.time_limit, dry_run=True)
        return

    all_rows = []
    total_combinations = len(K_values) * len(areas) * len(METHODS_CLUSTERING)
    done = 0

    for k in K_values:
        print(f"\n{'='*60}")
        print(f"  K = {k} UAVs")
        print(f"{'='*60}")

        for area in areas:
            print(f"\n  Area: {area[:30]}")

            for method_key, method_script in METHODS_CLUSTERING.items():
                done += 1
                print(f"\n  [{done}/{total_combinations}] {method_key} K={k}")
                row = run_clustering(method_script, area, k, args.time_limit)
                if row:
                    # Fix method name
                    row['method'] = method_key
                    all_rows.append(row)
                    print(f"    CV={row['balance_cv']:.4f}, "
                          f"maxE={row['max_uav_energy_MJ']:.3f}MJ, "
                          f"time={row['clustering_time_s']:.1f}s")

    # Save results
    if all_rows:
        with open(RESULTS_FILE, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"\nSaved: {RESULTS_FILE}")

    # Print summary table
    print(f"\n{'='*80}")
    print(f"  SCALABILITY RESULTS: Balance CV by (Method, K)")
    print(f"{'='*80}")
    print(f"  {'Method':<18}", end='')
    for k in K_values:
        print(f" {'K='+str(k):<12}", end='')
    print()
    print(f"  {'-'*70}")

    for method_key in METHODS_CLUSTERING.keys():
        print(f"  {method_key:<18}", end='')
        for k in K_values:
            vals = [r['balance_cv'] for r in all_rows
                    if r['method'] == method_key and r['num_uavs'] == k]
            if vals:
                avg = sum(vals) / len(vals)
                print(f" {avg:<12.4f}", end='')
            else:
                print(f" {'N/A':<12}", end='')
        print()

    print(f"\n  Max UAV Energy (MJ) by (Method, K):")
    print(f"  {'Method':<18}", end='')
    for k in K_values:
        print(f" {'K='+str(k):<12}", end='')
    print()
    for method_key in METHODS_CLUSTERING.keys():
        print(f"  {method_key:<18}", end='')
        for k in K_values:
            vals = [r['max_uav_energy_MJ'] for r in all_rows
                    if r['method'] == method_key and r['num_uavs'] == k]
            if vals:
                avg = sum(vals) / len(vals)
                print(f" {avg:<12.3f}", end='')
            else:
                print(f" {'N/A':<12}", end='')
        print()

    # Plot if matplotlib available
    try:
        _plot_scalability(all_rows, K_values)
    except Exception as ex:
        print(f"\n[WARN] Plotting failed: {ex}")


def _plot_scalability(rows, K_values):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = plt.cm.tab10.colors

    method_labels = {
        'm1_multiobj': 'M1 (CAPG+Multi-Obj)',
        'm2_altitude': 'M2 (CAPG+Altitude)',
        'm3_spatial':  'M3 (CAPG+Spatial)',
        'm4_kmeans':   'M4 (CAPG+KMeans)',
    }

    for i, (method_key, label) in enumerate(method_labels.items()):
        cv_means, maxe_means = [], []
        for k in K_values:
            vals_cv = [r['balance_cv'] for r in rows
                       if r['method'] == method_key and r['num_uavs'] == k]
            vals_me = [r['max_uav_energy_MJ'] for r in rows
                       if r['method'] == method_key and r['num_uavs'] == k]
            cv_means.append(sum(vals_cv) / len(vals_cv) if vals_cv else None)
            maxe_means.append(sum(vals_me) / len(vals_me) if vals_me else None)

        valid_k_cv = [k for k, v in zip(K_values, cv_means) if v is not None]
        valid_cv = [v for v in cv_means if v is not None]
        valid_k_me = [k for k, v in zip(K_values, maxe_means) if v is not None]
        valid_me = [v for v in maxe_means if v is not None]

        style = 'o-' if 'm1' in method_key else 's--'
        lw = 2.5 if 'm1' in method_key else 1.5
        if valid_cv:
            axes[0].plot(valid_k_cv, valid_cv, style, color=colors[i],
                         label=label, linewidth=lw, markersize=7)
        if valid_me:
            axes[1].plot(valid_k_me, valid_me, style, color=colors[i],
                         label=label, linewidth=lw, markersize=7)

    axes[0].set_xlabel('Number of UAVs (K)', fontsize=12)
    axes[0].set_ylabel('Balance CV (lower = more balanced)', fontsize=12)
    axes[0].set_title('Load Balance vs. Fleet Size', fontsize=13)
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel('Number of UAVs (K)', fontsize=12)
    axes[1].set_ylabel('Max per-UAV Energy (MJ)', fontsize=12)
    axes[1].set_title('Peak UAV Energy vs. Fleet Size', fontsize=13)
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    plt.suptitle('Scalability: Performance Across Fleet Sizes', fontsize=14, fontweight='bold')
    plt.tight_layout()

    figs_dir = os.path.join(BASE_DIR, 'figs')
    os.makedirs(figs_dir, exist_ok=True)
    out = os.path.join(figs_dir, 'fig_scalability.pdf')
    plt.savefig(out, bbox_inches='tight', dpi=150)
    plt.savefig(out.replace('.pdf', '.png'), bbox_inches='tight', dpi=150)
    print(f"\nPlot saved: {out}")


if __name__ == '__main__':
    main()
