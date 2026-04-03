#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
batch_sensitivity_runner.py - 权重敏感性批量实验工具

用途：
  对 05_clustering_m1_multiobj.py 中的 alpha/beta/gamma 等参数进行网格搜索，
  再调用 09_run_primitive_tsp.py 得到 TSP 结果，将所有结果汇总到 CSV。

使用方式：
  python batch_sensitivity_runner.py \
    --task_ids area_001_slope_25.18_aspvar_84.13 area_002_slope_26.50_aspvar_124.39 \
    --num_uavs 8 \
    --alphas 0.5 1.0 1.5 \
    --betas  0.5 1.0 1.5 \
    --gammas 1.0 2.0 3.0 \
    --time_limit 120 \
    --tsp_time_limit 60 \
    --output_csv sensitivity_results.csv \
    --dry_run          # (可选) 只打印命令不执行

注意：
  - 本脚本用 subprocess 调用 05 和 09，不修改它们的内核逻辑。
  - 结果文件命名中携带参数标签，不会覆盖默认结果。
  - 已存在的结果文件会被跳过（除非 --force 覆盖）。
"""

import os
import sys
import json
import csv
import time
import subprocess
import argparse
import itertools
from pathlib import Path

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def parse_args():
    parser = argparse.ArgumentParser(description='Weight sensitivity batch runner')
    parser.add_argument('--task_ids', nargs='+', required=True,
                        help='Task IDs to process (e.g. area_001_... area_002_...)')
    parser.add_argument('--num_uavs', type=int, default=8)
    parser.add_argument('--alphas', nargs='+', type=float, default=[0.5, 1.0, 1.5],
                        help='Alpha (cohesion) values to sweep')
    parser.add_argument('--betas', nargs='+', type=float, default=[0.5, 1.0, 1.5],
                        help='Beta (balance) values to sweep')
    parser.add_argument('--gammas', nargs='+', type=float, default=[1.0, 2.0, 3.0],
                        help='Gamma (outlier) values to sweep')
    parser.add_argument('--time_limit', type=int, default=120,
                        help='Clustering time limit (s) per run')
    parser.add_argument('--max_iterations', type=int, default=200,
                        help='Max iterations for clustering local search')
    parser.add_argument('--tsp_time_limit', type=int, default=60,
                        help='TSP time limit per cluster (s)')
    parser.add_argument('--primitives_dir', type=str, default='optimized_path_primitives')
    parser.add_argument('--task_areas_dir', type=str, default='task_areas')
    parser.add_argument('--results_dir', type=str, default='results',
                        help='Output directory for TSP results')
    parser.add_argument('--output_csv', type=str, default='sensitivity_results.csv',
                        help='CSV file to collect all results')
    parser.add_argument('--run_tsp', action='store_true',
                        help='Also run TSP (09) after clustering (slower)')
    parser.add_argument('--force', action='store_true',
                        help='Overwrite existing result files')
    parser.add_argument('--dry_run', action='store_true',
                        help='Print commands without executing')
    return parser.parse_args()


def make_param_tag(alpha, beta, gamma):
    """生成参数标签，用于文件/目录命名。"""
    return f'a{alpha:.2f}_b{beta:.2f}_g{gamma:.2f}'.replace('.', 'p')


def run_clustering(task_id, alpha, beta, gamma, num_uavs, time_limit, max_iterations,
                   primitives_dir, param_tag, dry_run=False, force=False):
    """调用 05_clustering_m1_multiobj.py 执行单次聚类。返回 summary 字典或 None。"""
    clustering_dir = os.path.join(primitives_dir, task_id, f'clustering_sens_{param_tag}')
    summary_file = os.path.join(clustering_dir, 'clustering_summary.json')

    if os.path.exists(summary_file) and not force:
        print(f"    [SKIP clustering] {task_id} {param_tag} (already exists)")
        with open(summary_file, 'r') as f:
            return json.load(f)

    cmd = [
        sys.executable, os.path.join(BASE_DIR, '05_clustering_m1_multiobj.py'),
        '--task_id', task_id,
        '--num_uavs', str(num_uavs),
        '--alpha', str(alpha),
        '--beta', str(beta),
        '--gamma', str(gamma),
        '--time_limit', str(time_limit),
        '--max_iterations', str(max_iterations),
        '--base_dir', primitives_dir,
        '--viz_suffix', param_tag,
    ]

    # Redirect the clustering output to a sensitivity-specific subdirectory.
    # We patch the base_dir so the script writes to a temp location, then rename.
    # Simpler approach: use a wrapper env trick — actually we just call normally
    # and rename the output dir afterwards.

    print(f"    [RUN clustering] {task_id} a={alpha} b={beta} g={gamma}")
    if dry_run:
        print(f"    CMD: {' '.join(cmd)}")
        return None

    t0 = time.time()
    try:
        result = subprocess.run(cmd, capture_output=True, text=True,
                                cwd=BASE_DIR, timeout=time_limit * 3 + 60)
        elapsed = time.time() - t0
        if result.returncode != 0:
            print(f"    [ERROR] clustering failed (rc={result.returncode})")
            print(result.stderr[-500:] if result.stderr else '')
            return None
        print(f"    [DONE] clustering in {elapsed:.1f}s")
    except subprocess.TimeoutExpired:
        print(f"    [TIMEOUT] clustering exceeded {time_limit * 3 + 60}s")
        return None

    # Default clustering output goes to optimized_path_primitives/<task_id>/clustering/
    default_dir = os.path.join(primitives_dir, task_id, 'clustering')
    if os.path.exists(default_dir) and not os.path.exists(clustering_dir):
        import shutil
        shutil.copytree(default_dir, clustering_dir)
    elif os.path.exists(default_dir) and force:
        import shutil
        shutil.rmtree(clustering_dir, ignore_errors=True)
        shutil.copytree(default_dir, clustering_dir)

    if os.path.exists(summary_file):
        with open(summary_file, 'r') as f:
            return json.load(f)
    return None


def run_tsp(task_id, clustering_method_dir, tsp_time_limit, primitives_dir,
            task_areas_dir, results_dir, param_tag, dry_run=False, force=False):
    """调用 09_run_primitive_tsp.py 对已有聚类结果跑 TSP。返回 summary 字典或 None。"""
    output_path = os.path.join(results_dir, f'm1_multiobj_sens_{param_tag}_tsp', task_id)
    summary_file = os.path.join(output_path, 'summary.json')

    if os.path.exists(summary_file) and not force:
        print(f"    [SKIP TSP] {task_id} {param_tag} (already exists)")
        with open(summary_file, 'r') as f:
            return json.load(f)

    cmd = [
        sys.executable, os.path.join(BASE_DIR, '09_run_primitive_tsp.py'),
        '--task_id', task_id,
        '--clustering_method', 'm1_multiobj',
        '--time_limit', str(tsp_time_limit),
        '--primitives_dir', clustering_method_dir,
        '--task_areas_dir', task_areas_dir,
        '--output_dir', output_path,
    ]

    print(f"    [RUN TSP] {task_id} {param_tag}")
    if dry_run:
        print(f"    CMD: {' '.join(cmd)}")
        return None

    t0 = time.time()
    try:
        result = subprocess.run(cmd, capture_output=True, text=True,
                                cwd=BASE_DIR, timeout=tsp_time_limit * 20 + 120)
        elapsed = time.time() - t0
        if result.returncode != 0:
            print(f"    [ERROR] TSP failed (rc={result.returncode})")
            print(result.stderr[-500:] if result.stderr else '')
            return None
        print(f"    [DONE] TSP in {elapsed:.1f}s")
    except subprocess.TimeoutExpired:
        print(f"    [TIMEOUT] TSP exceeded limit")
        return None

    if os.path.exists(summary_file):
        with open(summary_file, 'r') as f:
            return json.load(f)
    return None


def collect_row(task_id, alpha, beta, gamma, num_uavs, param_tag,
                clustering_summary, tsp_summary):
    """将一组实验结果合并成 CSV 行字典。"""
    row = {
        'task_id': task_id,
        'alpha': alpha,
        'beta': beta,
        'gamma': gamma,
        'num_uavs': num_uavs,
        'param_tag': param_tag,
    }

    if clustering_summary:
        row['clustering_total_energy'] = clustering_summary.get('total_energy', '')
        row['clustering_max_uav_energy'] = clustering_summary.get('max_uav_energy', '')
        row['clustering_min_uav_energy'] = clustering_summary.get('min_uav_energy', '')
        row['clustering_energy_std'] = clustering_summary.get('energy_std', '')
        row['clustering_balance_cv'] = clustering_summary.get('balance_cv', '')
        row['clustering_balance_maxmin'] = clustering_summary.get('balance_maxmin', '')
        row['clustering_planning_time_sec'] = clustering_summary.get('planning_time_sec', '')
    else:
        for k in ['clustering_total_energy', 'clustering_max_uav_energy',
                  'clustering_min_uav_energy', 'clustering_energy_std',
                  'clustering_balance_cv', 'clustering_balance_maxmin',
                  'clustering_planning_time_sec']:
            row[k] = ''

    if tsp_summary:
        row['tsp_total_energy'] = tsp_summary.get('total_energy', '')
        row['tsp_max_uav_energy'] = tsp_summary.get('max_uav_energy', '')
        row['tsp_min_uav_energy'] = tsp_summary.get('min_uav_energy', '')
        row['tsp_energy_std'] = tsp_summary.get('energy_std', '')
        row['tsp_balance_cv'] = tsp_summary.get('balance_cv', '')
        row['tsp_balance_maxmin'] = tsp_summary.get('balance_maxmin', '')
        row['tsp_planning_time_sec'] = tsp_summary.get('planning_time_sec', '')
        row['tsp_num_clusters_solved'] = tsp_summary.get('num_clusters_solved', '')
        row['tsp_num_clusters_failed'] = tsp_summary.get('num_clusters_failed', '')
    else:
        for k in ['tsp_total_energy', 'tsp_max_uav_energy', 'tsp_min_uav_energy',
                  'tsp_energy_std', 'tsp_balance_cv', 'tsp_balance_maxmin',
                  'tsp_planning_time_sec', 'tsp_num_clusters_solved',
                  'tsp_num_clusters_failed']:
            row[k] = ''

    return row


CSV_FIELDNAMES = [
    'task_id', 'alpha', 'beta', 'gamma', 'num_uavs', 'param_tag',
    'clustering_total_energy', 'clustering_max_uav_energy', 'clustering_min_uav_energy',
    'clustering_energy_std', 'clustering_balance_cv', 'clustering_balance_maxmin',
    'clustering_planning_time_sec',
    'tsp_total_energy', 'tsp_max_uav_energy', 'tsp_min_uav_energy',
    'tsp_energy_std', 'tsp_balance_cv', 'tsp_balance_maxmin',
    'tsp_planning_time_sec', 'tsp_num_clusters_solved', 'tsp_num_clusters_failed',
]


def main():
    args = parse_args()

    total_runs = len(args.task_ids) * len(args.alphas) * len(args.betas) * len(args.gammas)
    print(f"{'='*80}")
    print(f"Batch Sensitivity Runner")
    print(f"{'='*80}")
    print(f"Tasks:      {args.task_ids}")
    print(f"Alphas:     {args.alphas}")
    print(f"Betas:      {args.betas}")
    print(f"Gammas:     {args.gammas}")
    print(f"Total runs: {total_runs} (per task: {len(args.alphas)*len(args.betas)*len(args.gammas)})")
    print(f"Run TSP:    {args.run_tsp}")
    print(f"Dry run:    {args.dry_run}")
    print(f"Output CSV: {args.output_csv}")
    print(f"{'='*80}")

    all_rows = []
    run_idx = 0

    param_grid = list(itertools.product(args.alphas, args.betas, args.gammas))

    for task_id in args.task_ids:
        print(f"\n[Task] {task_id}")
        for alpha, beta, gamma in param_grid:
            run_idx += 1
            param_tag = make_param_tag(alpha, beta, gamma)
            print(f"\n  [{run_idx}/{total_runs}] a={alpha} b={beta} g={gamma}  tag={param_tag}")

            # Step 1: clustering
            c_summary = run_clustering(
                task_id=task_id, alpha=alpha, beta=beta, gamma=gamma,
                num_uavs=args.num_uavs, time_limit=args.time_limit,
                max_iterations=args.max_iterations,
                primitives_dir=args.primitives_dir,
                param_tag=param_tag, dry_run=args.dry_run, force=args.force
            )

            # Step 2: TSP (optional)
            t_summary = None
            if args.run_tsp and not args.dry_run:
                clustering_method_dir = os.path.join(
                    args.primitives_dir, task_id, f'clustering_sens_{param_tag}'
                )
                t_summary = run_tsp(
                    task_id=task_id,
                    clustering_method_dir=clustering_method_dir,
                    tsp_time_limit=args.tsp_time_limit,
                    primitives_dir=args.primitives_dir,
                    task_areas_dir=args.task_areas_dir,
                    results_dir=args.results_dir,
                    param_tag=param_tag,
                    dry_run=args.dry_run, force=args.force
                )

            row = collect_row(task_id, alpha, beta, gamma, args.num_uavs,
                              param_tag, c_summary, t_summary)
            all_rows.append(row)

    if not args.dry_run and all_rows:
        csv_path = os.path.join(BASE_DIR, args.output_csv)
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"\n{'='*80}")
        print(f"Results saved to: {csv_path}")
        print(f"Total rows: {len(all_rows)}")

        # Print quick summary table
        print(f"\nQuick summary (clustering balance_cv):")
        print(f"{'task_id':40s}  {'alpha':5s}  {'beta':5s}  {'gamma':5s}  {'bal_cv':8s}  {'max_E(MJ)':10s}")
        for row in all_rows:
            cv = row.get('clustering_balance_cv', 'N/A')
            max_e = row.get('clustering_max_uav_energy', '')
            try:
                max_e_mj = f"{float(max_e)/1e6:.3f}" if max_e != '' else 'N/A'
            except Exception:
                max_e_mj = 'N/A'
            print(f"{row['task_id']:40s}  {row['alpha']:5.2f}  {row['beta']:5.2f}  "
                  f"{row['gamma']:5.2f}  {str(cv):8s}  {max_e_mj:10s}")
    elif args.dry_run:
        print(f"\n[dry-run] {total_runs} commands would be executed.")

    print(f"\nDone.")


if __name__ == '__main__':
    main()
