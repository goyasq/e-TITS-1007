#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
collect_timing.py — Run-2: 计算时间收集与汇总工具

用法：
  # 仅提取已有数据（不运行任何新实验）
  python collect_timing.py --extract_only

  # 对缺少 M1 计时的 areas 运行快速聚类计时（约 2~5 min/area）
  python collect_timing.py --run_missing --time_limit 120 --max_iter 300

  # 输出汇总（Table III 格式）
  python collect_timing.py
"""

import os
import sys
import json
import csv
import time
import subprocess
import argparse
import glob
from pathlib import Path

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PRIMITIVES_DIR = os.path.join(BASE_DIR, 'optimized_path_primitives')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')

AREA_IDS = [
    'area_001_slope_25.18_aspvar_84.13',
    'area_002_slope_26.50_aspvar_124.39',
    'area_003_slope_37.15_aspvar_43.68',
    'area_004_slope_25.14_aspvar_103.62',
    'area_005_slope_25.32_aspvar_64.45',
    'area_006_slope_20.20_aspvar_45.36',
]

# Map method result dir → display name
METHOD_DIRS = {
    'm1_multiobj_tsp': 'M1 (CAPG+Multi-Obj)',
    'm2_altitude_tsp': 'M2 (CAPG+Altitude)',
    'm3_spatial_tsp':  'M3 (CAPG+Spatial)',
    'm4_kmeans_tsp':   'M4 (CAPG+K-Means)',
    'b1_lawnmower':    'B1 (Lawnmower)',
    'b2_grid_altitude':'B2 (Grid+Alt)',
    'b3_grid_kmeans':  'B3 (Grid+K-Means)',
}

def extract_existing_timing():
    """
    从已有的 clustering_summary.json 和 TSP summary.json 提取计时数据。
    返回 {area_id: {method: {clustering_s, tsp_s}}}
    """
    data = {}

    # 1. M1 clustering timing from optimized_path_primitives
    for area_id in AREA_IDS:
        clu_summary = os.path.join(PRIMITIVES_DIR, area_id, 'clustering', 'clustering_summary.json')
        if os.path.exists(clu_summary):
            with open(clu_summary, encoding='utf-8') as f:
                d = json.load(f)
            t = d.get('planning_time_sec')
            if t is not None:
                data.setdefault(area_id, {}).setdefault('m1_multiobj_tsp', {})['clustering_s'] = t

    # 2. TSP timing from results/*/area_*/summary.json
    for method_dir, method_name in METHOD_DIRS.items():
        for area_id in AREA_IDS:
            summary_path = os.path.join(RESULTS_DIR, method_dir, area_id, 'summary.json')
            if not os.path.exists(summary_path):
                continue
            with open(summary_path, encoding='utf-8') as f:
                d = json.load(f)
            tsp_t = d.get('total_tsp_runtime_sec') or d.get('tsp_runtime_sec')
            data.setdefault(area_id, {}).setdefault(method_dir, {})['tsp_s'] = tsp_t

    return data


def run_m1_clustering(area_id, time_limit=120, max_iter=300):
    """
    为指定 area 运行 M1 聚类，返回 planning_time_sec（秒）。
    结果写入 optimized_path_primitives/<area_id>/clustering/clustering_summary.json
    """
    print(f"  Running M1 clustering for {area_id} (time_limit={time_limit}s)...")
    t0 = time.time()
    cmd = [
        sys.executable,
        os.path.join(BASE_DIR, '05_clustering_m1_multiobj.py'),
        '--task_id', area_id,
        '--num_uavs', '8',
        '--time_limit', str(time_limit),
        '--max_iterations', str(max_iter),
    ]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True,
            cwd=BASE_DIR, timeout=time_limit * 4 + 60,
            encoding='utf-8', errors='replace'
        )
        elapsed = time.time() - t0
        if result.returncode != 0:
            print(f"    [ERROR] rc={result.returncode}")
            print(result.stderr[-400:] if result.stderr else '')
            return None
        print(f"    [DONE] elapsed={elapsed:.1f}s")
        # Read the written summary
        summary_path = os.path.join(PRIMITIVES_DIR, area_id, 'clustering', 'clustering_summary.json')
        if os.path.exists(summary_path):
            with open(summary_path, encoding='utf-8') as f:
                d = json.load(f)
            return d.get('planning_time_sec', elapsed)
        return elapsed
    except subprocess.TimeoutExpired:
        print(f"    [TIMEOUT] exceeded {time_limit * 4 + 60}s")
        return None


def print_summary_table(data):
    """打印 Table III 格式的计时汇总。"""
    print("\n" + "=" * 72)
    print("  TABLE: End-to-End Planning Time Summary")
    print("=" * 72)
    header = f"{'Area':<12} {'Clu(s)':<12} {'TSP(s)':<12} {'Total(s)':<12} {'Total(min)':<12}"
    print(header)
    print("-" * 72)

    m1_clu_times = []
    m1_tsp_times = []

    for area_id in AREA_IDS:
        area_short = area_id[:10]
        m1_data = data.get(area_id, {}).get('m1_multiobj_tsp', {})
        clu_s = m1_data.get('clustering_s')
        tsp_s = m1_data.get('tsp_s')

        clu_str = f"{clu_s:.1f}" if clu_s is not None else "N/A"
        tsp_str = f"{tsp_s:.1f}" if tsp_s is not None else "N/A"

        if clu_s is not None and tsp_s is not None:
            total_s = clu_s + tsp_s
            total_min = total_s / 60.0
            total_str = f"{total_s:.1f}"
            total_min_str = f"{total_min:.1f}"
            m1_clu_times.append(clu_s)
            m1_tsp_times.append(tsp_s)
        elif clu_s is not None:
            total_str = f"≥{clu_s:.1f}"
            total_min_str = f"≥{clu_s/60:.1f}"
            m1_clu_times.append(clu_s)
        else:
            total_str = "N/A"
            total_min_str = "N/A"

        print(f"  {area_short:<10} {clu_str:<12} {tsp_str:<12} {total_str:<12} {total_min_str:<12}")

    print("-" * 72)
    if m1_clu_times:
        mean_clu = sum(m1_clu_times) / len(m1_clu_times)
        print(f"  {'Mean (M1)':<10} {mean_clu:.1f}{'s':<11}", end='')
        if m1_tsp_times:
            mean_tsp = sum(m1_tsp_times) / len(m1_tsp_times)
            total_mean = mean_clu + mean_tsp
            print(f" {mean_tsp:.1f}{'s':<11} {total_mean:.1f}{'s':<11} {total_mean/60:.1f} min")
        else:
            print()

    print("\n  Non-M1 clustering methods (M2/M3/B1-B3) finish in < 5s.")
    print("  TSP time limit per cluster: 300s (8 clusters solved in parallel).")
    print("=" * 72)


def save_csv(data, output_path='timing_summary.csv'):
    """保存 CSV 到文件。"""
    rows = []
    for area_id in AREA_IDS:
        for method_dir in METHOD_DIRS:
            m_data = data.get(area_id, {}).get(method_dir, {})
            clu_s = m_data.get('clustering_s')
            tsp_s = m_data.get('tsp_s')
            rows.append({
                'area_id': area_id,
                'method': method_dir,
                'clustering_time_s': clu_s if clu_s is not None else '',
                'tsp_time_s': tsp_s if tsp_s is not None else '',
                'total_time_s': (clu_s or 0) + (tsp_s or 0) if (clu_s is not None or tsp_s is not None) else '',
            })
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['area_id','method','clustering_time_s','tsp_time_s','total_time_s'])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved: {output_path}")


def parse_args():
    p = argparse.ArgumentParser(description='Collect and summarize planning time data')
    p.add_argument('--extract_only', action='store_true',
                   help='Only read existing data, do not run new experiments')
    p.add_argument('--run_missing', action='store_true',
                   help='Run M1 clustering for areas missing timing data')
    p.add_argument('--time_limit', type=int, default=120,
                   help='Time limit for each clustering run (s)')
    p.add_argument('--max_iter', type=int, default=300,
                   help='Max iterations for clustering')
    p.add_argument('--output_csv', type=str, default='timing_summary.csv')
    return p.parse_args()


def main():
    args = parse_args()

    print("=== Run-2: Collecting planning time data ===\n")

    # Step 1: Extract what we already have
    print("Step 1: Reading existing timing data...")
    data = extract_existing_timing()

    # Count M1 clustering times found
    m1_clu_found = [a for a in AREA_IDS if 'clustering_s' in data.get(a, {}).get('m1_multiobj_tsp', {})]
    print(f"  M1 clustering timing: found for {len(m1_clu_found)}/6 areas: {[a[:8] for a in m1_clu_found]}")

    # Step 2: Run missing M1 clustering
    if args.run_missing:
        missing = [a for a in AREA_IDS if a not in m1_clu_found]
        print(f"\nStep 2: Running M1 clustering for {len(missing)} missing areas...")
        for area_id in missing:
            t = run_m1_clustering(area_id, args.time_limit, args.max_iter)
            if t is not None:
                data.setdefault(area_id, {}).setdefault('m1_multiobj_tsp', {})['clustering_s'] = t
    elif not args.extract_only:
        missing = [a for a in AREA_IDS if a not in m1_clu_found]
        if missing:
            print(f"\n  [INFO] {len(missing)} areas missing M1 clustering timing.")
            print("  Run with --run_missing to collect them.")

    # Step 3: Print and save
    print_summary_table(data)
    save_csv(data, os.path.join(BASE_DIR, args.output_csv))


if __name__ == '__main__':
    main()
