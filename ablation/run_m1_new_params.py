#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_m1_new_params.py
用更优参数（beta=2.0, gamma=0.5）重跑 M1 全部 6 个区域，然后跑 TSP。
对比新旧结果。

新参数依据：
  敏感性分析显示 beta=2.0 + gamma=0.5 使聚类均衡 CV 降低 71-75%
  同时总能量不变
"""
import os, sys, subprocess, json, time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

AREAS = [
    'area_001_slope_25.18_aspvar_84.13',
    'area_002_slope_26.50_aspvar_124.39',
    'area_003_slope_37.15_aspvar_43.68',
    'area_004_slope_25.14_aspvar_103.62',
    'area_005_slope_25.32_aspvar_64.45',
    'area_006_slope_20.20_aspvar_45.36',
]

# New parameters from sensitivity analysis
BETA_NEW  = 2.0
GAMMA_NEW = 0.5
TIME_LIMIT = 120   # Bug fix + incremental → converges in <60s, 120s is safe margin
MAX_ITER = 2000

# Original paper parameters for comparison
BETA_OLD  = 1.0
GAMMA_OLD = 2.0


def run_clustering(area_id, beta, gamma, time_limit, max_iter, label='',
                   use_incremental=True):
    """Run M1 clustering for one area.
    use_incremental=True: enables incremental cache updates (bug fix + faster).
    """
    print(f"\n  [{label}] {area_id[:30]}")
    conv_csv = os.path.join(BASE_DIR, f'convergence_m1_{area_id[:8]}.csv')
    cmd = [
        sys.executable,
        os.path.join(BASE_DIR, '05_clustering_m1_multiobj.py'),
        '--task_id', area_id,
        '--num_uavs', '8',
        '--beta', str(beta),
        '--gamma', str(gamma),
        '--time_limit', str(time_limit),
        '--max_iterations', str(max_iter),
        '--convergence_csv', conv_csv,
    ]
    if use_incremental:
        cmd.append('--incremental')
    t0 = time.time()
    result = subprocess.run(
        cmd, capture_output=True, encoding='utf-8', errors='replace',
        cwd=BASE_DIR, timeout=time_limit * 2 + 120
    )
    elapsed = time.time() - t0
    if result.returncode != 0:
        print(f"    [ERROR] rc={result.returncode}: {result.stderr[-300:]}")
        return None

    # Read clustering_summary
    summary_path = os.path.join(
        BASE_DIR, 'optimized_path_primitives', area_id,
        'clustering', 'clustering_summary.json'
    )
    if os.path.exists(summary_path):
        with open(summary_path, encoding='utf-8') as f:
            s = json.load(f)
        print(f"    CV={s.get('balance_cv',0):.4f}, "
              f"maxE={s.get('max_uav_energy',0)/1e6:.3f}MJ, "
              f"totalE={s.get('total_energy',0)/1e6:.3f}MJ, "
              f"time={elapsed:.1f}s")
        return s
    return None


def run_tsp(area_id):
    """Run TSP for one area using m1_multiobj clustering."""
    print(f"  [TSP] {area_id[:30]}")
    cmd = [
        sys.executable,
        os.path.join(BASE_DIR, '09_run_primitive_tsp.py'),
        '--task_id', area_id,
        '--clustering_method', 'm1_multiobj',
        '--time_limit', '120',   # reduced from 300s (problem sizes ~50-85 prim/cluster)
    ]
    t0 = time.time()
    result = subprocess.run(
        cmd, capture_output=True, encoding='utf-8', errors='replace',
        cwd=BASE_DIR, timeout=3600
    )
    elapsed = time.time() - t0
    if result.returncode != 0:
        print(f"    [TSP ERROR] rc={result.returncode}: {result.stderr[-200:]}")
        return None

    summary_path = os.path.join(
        BASE_DIR, 'results', 'm1_multiobj_tsp', area_id, 'summary.json'
    )
    if os.path.exists(summary_path):
        with open(summary_path, encoding='utf-8') as f:
            s = json.load(f)
        print(f"    TSP: CV={s.get('balance_cv',0):.4f}, "
              f"maxE={s.get('max_uav_energy',0)/1e6:.3f}MJ, "
              f"totalE={s.get('total_energy',0)/1e6:.3f}MJ, "
              f"time={elapsed:.1f}s")
        return s
    return None


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--skip_tsp', action='store_true',
                        help='Only run clustering, skip TSP step')
    parser.add_argument('--areas', nargs='+', default=AREAS)
    args = parser.parse_args()

    print("=" * 70)
    print(f"M1 Re-run: beta={BETA_NEW}, gamma={GAMMA_NEW}")
    print(f"Time limit: {TIME_LIMIT}s per area")
    print(f"Areas: {len(args.areas)}")
    print(f"Skip TSP: {args.skip_tsp}")
    print("=" * 70)

    clustering_results = {}
    tsp_results = {}

    for area in args.areas:
        clu = run_clustering(area, BETA_NEW, GAMMA_NEW, TIME_LIMIT, MAX_ITER,
                             label=f'New b={BETA_NEW},g={GAMMA_NEW}')
        if clu:
            clustering_results[area] = clu
        if not args.skip_tsp and clu:
            tsp = run_tsp(area)
            if tsp:
                tsp_results[area] = tsp

    # Print comparison summary
    print("\n" + "=" * 70)
    print("RESULTS COMPARISON")
    print("=" * 70)

    # Original paper results for comparison
    PAPER_RESULTS = {
        'area_001_slope_25.18_aspvar_84.13': {'total_energy_MJ': 15.047 / 6, 'balance_cv': None},
        # Mean from paper: M1 total = 18.198 MJ / 6 = 3.033 per area (approximate)
    }
    PAPER_M1_MEAN_TOTAL_MJ = 18.198  # mean across 6 areas

    if clustering_results:
        print(f"\n  Clustering results (new params: beta={BETA_NEW}, gamma={GAMMA_NEW}):")
        print(f"  {'Area':<14} {'CV':<10} {'MaxUAV(MJ)':<14} {'TotalE(MJ)':<14}")
        print(f"  {'-'*55}")
        cvs = []
        maxes = []
        totals = []
        for area, s in clustering_results.items():
            cv = s.get('balance_cv', 0)
            maxe = s.get('max_uav_energy', 0) / 1e6
            total = s.get('total_energy', 0) / 1e6
            cvs.append(cv)
            maxes.append(maxe)
            totals.append(total)
            print(f"  {area[:12]:<14} {cv:<10.4f} {maxe:<14.3f} {total:<14.3f}")
        if cvs:
            print(f"  {'MEAN':<14} {sum(cvs)/len(cvs):<10.4f} "
                  f"{sum(maxes)/len(maxes):<14.3f} {sum(totals)/len(totals):<14.3f}")

    if tsp_results:
        print(f"\n  TSP results (new params):")
        print(f"  {'Area':<14} {'CV':<10} {'MaxUAV(MJ)':<14} {'TotalE(MJ)':<14}")
        print(f"  {'-'*55}")
        cvs = []
        maxes = []
        totals = []
        for area, s in tsp_results.items():
            cv = s.get('balance_cv', 0)
            maxe = s.get('max_uav_energy', 0) / 1e6
            total = s.get('total_energy', 0) / 1e6
            cvs.append(cv)
            maxes.append(maxe)
            totals.append(total)
            print(f"  {area[:12]:<14} {cv:<10.4f} {maxe:<14.3f} {total:<14.3f}")
        if cvs:
            print(f"  {'MEAN':<14} {sum(cvs)/len(cvs):<10.4f} "
                  f"{sum(maxes)/len(maxes):<14.3f} {sum(totals)/len(totals):<14.3f}")
        print(f"\n  Paper original M1 (all areas mean): total={PAPER_M1_MEAN_TOTAL_MJ:.3f}MJ")
        print(f"  Note: total energy should be ~same; balance metrics may improve")
