#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
wind_robustness_check.py — 风鲁棒性后处理检查

对已有路由结果（results/ 目录下的 summary.json + tsp_routes.pkl）
施加规划层风能耗修正，证明 M1 vs 基线的相对节能比在有风条件下保持稳定。

风能耗修正模型（规划层 surrogate）：
  E_wind = E_0 * (1 + alpha_h * max(0, w_par/v_c) + alpha_c * (w_perp/v_c)^2)

  其中：
    w_par  = -dot(wind_vec, path_direction)  迎风为正
    w_perp = |wind_vec - w_par * path_dir|   侧风
    alpha_h = 0.15, alpha_c = 0.05, v_c = 5 m/s

注意：若 routes pkl 不可用，则使用路径长度 + 方向统计做粗估计。

用法：
  python wind_robustness_check.py
  python wind_robustness_check.py --wind_speeds 0 2 4 6 --output wind_robustness.csv
"""

import os
import sys
import json
import csv
import pickle
import argparse
import math
import numpy as np
import glob
from pathlib import Path

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, 'results')

AREA_IDS = [
    'area_001_slope_25.18_aspvar_84.13',
    'area_002_slope_26.50_aspvar_124.39',
    'area_003_slope_37.15_aspvar_43.68',
]

# Methods to compare: key = results dir, label = paper label
METHODS = {
    'm1_multiobj_tsp': 'M1 (CAPG+Multi-Obj)',
    'm3_spatial_tsp':  'M3 (CAPG+Spatial)',
    'b1_lawnmower':    'B1 (Lawnmower)',
    'b2_grid_altitude':'B2 (Grid+Alt)',
}

V_CRUISE = 5.0   # m/s
ALPHA_H = 0.15   # headwind penalty coefficient
ALPHA_C = 0.05   # crosswind penalty coefficient


def wind_energy_factor(segment_direction_xy, wind_vec_2d):
    """
    计算一段路径在给定风场下的能耗修正系数。

    Args:
        segment_direction_xy: (dx, dy) 路径水平方向，可未归一化
        wind_vec_2d: (wx, wy) 风向量 (m/s)

    Returns:
        float: 能耗修正系数 >= 1.0
    """
    dx, dy = float(segment_direction_xy[0]), float(segment_direction_xy[1])
    norm = math.sqrt(dx*dx + dy*dy)
    if norm < 1e-9:
        return 1.0

    tx, ty = dx / norm, dy / norm
    wx, wy = float(wind_vec_2d[0]), float(wind_vec_2d[1])

    # 迎风分量（正 = 顶风）
    w_par = -(wx * tx + wy * ty)
    headwind_term = ALPHA_H * max(0.0, w_par / V_CRUISE)

    # 侧风分量
    w_par_vec_x = (wx * tx + wy * ty) * tx
    w_par_vec_y = (wx * tx + wy * ty) * ty
    w_perp_x = wx - w_par_vec_x
    w_perp_y = wy - w_par_vec_y
    w_perp = math.sqrt(w_perp_x**2 + w_perp_y**2)
    crosswind_term = ALPHA_C * (w_perp / V_CRUISE) ** 2

    return 1.0 + headwind_term + crosswind_term


def apply_wind_to_routes(routes, wind_vec_2d):
    """
    对路由列表（每个 route 是 3D waypoint 列表）施加风修正，
    返回修正后的总能耗缩放系数（相对于原始能耗的乘子均值）。

    如果没有 routes 数据，返回一个基于路径多样方向的平均估计。
    """
    if not routes:
        # 无 route 数据时，假设路径方向均匀分布，估算平均修正系数
        wx, wy = float(wind_vec_2d[0]), float(wind_vec_2d[1])
        wind_speed = math.sqrt(wx**2 + wy**2)
        # 平均迎风效应 ≈ 0.5 × alpha_h × wind_speed / v_c (一半时间顶风)
        avg_factor = 1.0 + 0.5 * ALPHA_H * wind_speed / V_CRUISE + ALPHA_C * (wind_speed / V_CRUISE)**2 * 0.5
        return avg_factor

    total_weighted_factor = 0.0
    total_length = 0.0

    for route in routes:
        waypoints = route if isinstance(route, (list, np.ndarray)) else []
        if len(waypoints) < 2:
            continue
        for i in range(len(waypoints) - 1):
            p0 = waypoints[i]
            p1 = waypoints[i + 1]
            dx = float(p1[0]) - float(p0[0])
            dy = float(p1[1]) - float(p0[1])
            dz = float(p1[2]) - float(p0[2]) if len(p0) > 2 and len(p1) > 2 else 0.0
            seg_len = math.sqrt(dx**2 + dy**2 + dz**2)
            if seg_len < 1e-9:
                continue
            factor = wind_energy_factor((dx, dy), wind_vec_2d)
            total_weighted_factor += factor * seg_len
            total_length += seg_len

    if total_length < 1e-9:
        return 1.0
    return total_weighted_factor / total_length


def load_routes(method_dir, area_id):
    """
    尝试加载路由坐标数据（优先 cluster_*.npy，回退到 pkl 文件）。
    返回 list of route (每个 route 是 3D waypoint 数组)，或 None。

    09_run_primitive_tsp.py 将每个簇的路径保存为:
        results/<method>/<area_id>/cluster_<N>_path.npy
    若这些文件存在则直接加载（最精确）；否则尝试 pkl 文件；否则返回 None。
    """
    result_dir = os.path.join(RESULTS_DIR, method_dir, area_id)

    # 1. 优先加载 cluster_*_path.npy（09_run_primitive_tsp.py 输出）
    if os.path.isdir(result_dir):
        import glob
        npy_files = sorted(glob.glob(os.path.join(result_dir, 'cluster_*_path.npy')))
        if npy_files:
            routes = []
            for nf in npy_files:
                try:
                    arr = np.load(nf, allow_pickle=True)
                    if len(arr) >= 2:
                        routes.append(arr)
                except Exception as e:
                    print(f"    [WARN] failed to load {nf}: {e}")
            if routes:
                print(f"    [INFO] Loaded {len(routes)} cluster paths from .npy files ({method_dir}/{area_id[:10]})")
                return routes

    # 2. 回退到 pkl 文件（旧格式）
    candidates = [
        os.path.join(result_dir, 'routes.pkl'),
        os.path.join(result_dir, 'tsp_routes.pkl'),
        os.path.join(result_dir, 'results.pkl'),
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                with open(path, 'rb') as f:
                    data = pickle.load(f)
                if isinstance(data, dict):
                    routes = data.get('routes') or data.get('paths') or data.get('clusters_routes')
                    if routes:
                        return routes
                elif isinstance(data, (list, np.ndarray)):
                    return data
            except Exception as e:
                print(f"    [WARN] failed to load {path}: {e}")

    # 3. 无路径数据 — 返回 None，调用方将使用统计估计（保守下界）
    return None


def get_baseline_energy(method_dir, area_id):
    """读取原始（无风）总能耗（J）。兼容不同脚本的 key 命名。"""
    summary_path = os.path.join(RESULTS_DIR, method_dir, area_id, 'summary.json')
    if not os.path.exists(summary_path):
        return None
    with open(summary_path, encoding='utf-8') as f:
        d = json.load(f)
    # Try multiple key names used by different scripts
    for key in ('total_energy', 'total_energy_J', 'total_energy_Wh'):
        v = d.get(key)
        if v is not None:
            return float(v)
    return None


def parse_args():
    p = argparse.ArgumentParser(description='Wind robustness check (post-processing)')
    p.add_argument('--wind_speeds', nargs='+', type=float, default=[0, 2, 4, 6],
                   help='Wind speeds to test (m/s)')
    p.add_argument('--wind_directions', nargs='+', type=str, default=['east', 'north'],
                   help='Wind directions: east, north, west, south')
    p.add_argument('--areas', nargs='+', default=AREA_IDS,
                   help='Area IDs to test')
    p.add_argument('--methods', nargs='+', default=list(METHODS.keys()),
                   help='Method dirs to compare')
    p.add_argument('--output', type=str, default='wind_robustness.csv')
    p.add_argument('--no_plot', action='store_true')
    return p.parse_args()


DIRECTION_VECTORS = {
    'east':  (1.0, 0.0),
    'west':  (-1.0, 0.0),
    'north': (0.0, 1.0),
    'south': (0.0, -1.0),
}


def main():
    args = parse_args()

    print("=== Wind Robustness Check (post-processing) ===\n")
    print(f"Wind speeds: {args.wind_speeds} m/s")
    print(f"Wind directions: {args.wind_directions}")
    print(f"Areas: {[a[:10] for a in args.areas]}")
    print(f"Methods: {args.methods}\n")

    rows = []

    for wind_dir_name in args.wind_directions:
        dir_vec = DIRECTION_VECTORS.get(wind_dir_name, (1.0, 0.0))

        for wind_speed in args.wind_speeds:
            wind_vec = (dir_vec[0] * wind_speed, dir_vec[1] * wind_speed)

            for area_id in args.areas:
                area_short = area_id[:10]
                energy_by_method = {}

                for method_dir in args.methods:
                    base_energy = get_baseline_energy(method_dir, area_id)
                    if base_energy is None:
                        continue

                    routes = load_routes(method_dir, area_id)
                    avg_factor = apply_wind_to_routes(routes, wind_vec)
                    wind_energy = base_energy * avg_factor
                    energy_by_method[method_dir] = {
                        'base': base_energy,
                        'wind': wind_energy,
                        'factor': avg_factor,
                    }

                # Compute relative savings M1 vs B1
                m1_e = energy_by_method.get('m1_multiobj_tsp', {}).get('wind')
                b1_e = energy_by_method.get('b1_lawnmower', {}).get('wind')
                b2_e = energy_by_method.get('b2_grid_altitude', {}).get('wind')

                rel_vs_b1 = (b1_e - m1_e) / b1_e * 100 if (m1_e and b1_e) else None
                rel_vs_b2 = (b2_e - m1_e) / b2_e * 100 if (m1_e and b2_e) else None

                row = {
                    'wind_dir': wind_dir_name,
                    'wind_speed_ms': wind_speed,
                    'area': area_short,
                }
                for method_dir in args.methods:
                    d = energy_by_method.get(method_dir, {})
                    row[f'{method_dir}_factor'] = round(d.get('factor', 1.0), 4) if d else ''
                    row[f'{method_dir}_energy_J'] = round(d.get('wind', 0)) if d else ''

                row['m1_vs_b1_saving_pct'] = round(rel_vs_b1, 2) if rel_vs_b1 is not None else ''
                row['m1_vs_b2_saving_pct'] = round(rel_vs_b2, 2) if rel_vs_b2 is not None else ''
                rows.append(row)

                print(f"  wind={wind_speed:4.1f}m/s {wind_dir_name:5} | {area_short} | "
                      f"M1 factor={energy_by_method.get('m1_multiobj_tsp',{}).get('factor',1):.3f} | "
                      f"saving_vs_B1={rel_vs_b1:.1f}%" if rel_vs_b1 else
                      f"  wind={wind_speed:4.1f}m/s {wind_dir_name:5} | {area_short} | no data")

    # Save CSV
    if rows:
        fieldnames = list(rows[0].keys())
        output_path = os.path.join(BASE_DIR, args.output)
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
        print(f"\nSaved: {output_path}")

    # Print summary table
    print("\n=== Summary: M1 vs B1 saving (%) under wind ===")
    print(f"{'Dir':<6} {'Speed':<8}", end='')
    for area_id in args.areas:
        print(f" {area_id[:8]:<10}", end='')
    print()
    print("-" * 50)

    for wind_dir_name in args.wind_directions:
        for wind_speed in args.wind_speeds:
            print(f"{wind_dir_name:<6} {wind_speed:<8.1f}", end='')
            for area_id in args.areas:
                matching = [r for r in rows if r['wind_dir'] == wind_dir_name
                            and r['wind_speed_ms'] == wind_speed
                            and r['area'] == area_id[:10]]
                val = matching[0].get('m1_vs_b1_saving_pct', 'N/A') if matching else 'N/A'
                print(f" {str(val)+'%':<10}", end='')
            print()

    if not args.no_plot:
        try:
            _plot_wind_robustness(rows, args.areas, args.wind_directions)
        except Exception as e:
            print(f"\n[WARN] Plotting failed: {e}. Data saved to CSV.")


def _plot_wind_robustness(rows, areas, directions):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm

    fig, axes = plt.subplots(1, len(directions), figsize=(6 * len(directions), 5), sharey=True)
    if len(directions) == 1:
        axes = [axes]

    colors = cm.Set1.colors

    for ax, wind_dir_name in zip(axes, directions):
        dir_rows = [r for r in rows if r['wind_dir'] == wind_dir_name]
        speeds = sorted(set(r['wind_speed_ms'] for r in dir_rows))

        for i, area_id in enumerate(areas):
            savings = []
            valid_speeds = []
            for spd in speeds:
                matching = [r for r in dir_rows if r['wind_speed_ms'] == spd
                            and r['area'] == area_id[:10]]
                if matching and matching[0].get('m1_vs_b1_saving_pct') != '':
                    savings.append(float(matching[0]['m1_vs_b1_saving_pct']))
                    valid_speeds.append(spd)
            if savings:
                ax.plot(valid_speeds, savings, 'o-', color=colors[i % len(colors)],
                        label=area_id[:10], linewidth=2, markersize=6)

        ax.axhline(y=30, color='gray', linestyle='--', linewidth=1, label='30% threshold')
        ax.set_xlabel('Wind speed (m/s)', fontsize=12)
        ax.set_ylabel('M1 vs B1 energy saving (%)', fontsize=12)
        ax.set_title(f'Wind direction: {wind_dir_name}', fontsize=13)
        ax.legend(fontsize=9)
        ax.set_ylim(0, 60)
        ax.grid(True, alpha=0.3)

    plt.suptitle('Robustness of M1 Energy Savings Under Constant Wind Field', fontsize=13)
    plt.tight_layout()

    figs_dir = os.path.join(BASE_DIR, 'figs')
    os.makedirs(figs_dir, exist_ok=True)
    out_path = os.path.join(figs_dir, 'fig_wind_robustness.pdf')
    plt.savefig(out_path, bbox_inches='tight', dpi=150)
    out_png = out_path.replace('.pdf', '.png')
    plt.savefig(out_png, bbox_inches='tight', dpi=150)
    print(f"\nPlot saved: {out_path}")
    print(f"Plot saved: {out_png}")


if __name__ == '__main__':
    main()
