#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_sensitivity.py — 权重敏感性分析图表生成

从 batch_sensitivity_runner.py 生成的 sensitivity_results.csv
生成论文图（Fig. sensitivity analysis）。

用法：
  python plot_sensitivity.py --input sensitivity_results.csv
  python plot_sensitivity.py --input sensitivity_results.csv --output figs/fig_sensitivity.pdf
"""

import os
import csv
import argparse
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_csv(path):
    rows = []
    with open(path, encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def to_float(v, default=None):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=str, default='sensitivity_results.csv')
    p.add_argument('--output', type=str, default=None,
                   help='Output PDF path (default: figs/fig_sensitivity.pdf)')
    p.add_argument('--metric', type=str, default='total_energy',
                   choices=['total_energy', 'balance_cv', 'max_uav_energy'],
                   help='Primary metric to plot')
    p.add_argument('--normalize', action='store_true',
                   help='Normalize metrics relative to baseline (alpha=1,beta=1,gamma=2)')
    return p.parse_args()


def main():
    args = parse_args()

    csv_path = os.path.join(BASE_DIR, args.input)
    if not os.path.exists(csv_path):
        print(f"[ERROR] File not found: {csv_path}")
        print("  Run batch_sensitivity_runner.py first.")
        return

    rows = load_csv(csv_path)
    print(f"Loaded {len(rows)} rows from {csv_path}")

    # Extract unique parameter values
    alphas = sorted(set(to_float(r.get('alpha', r.get('alpha_start'))) for r in rows if to_float(r.get('alpha', r.get('alpha_start'))) is not None))
    betas  = sorted(set(to_float(r.get('beta',  r.get('beta_start')))  for r in rows if to_float(r.get('beta',  r.get('beta_start')))  is not None))
    gammas = sorted(set(to_float(r.get('gamma', r.get('gamma_start'))) for r in rows if to_float(r.get('gamma', r.get('gamma_start'))) is not None))
    areas  = sorted(set(r.get('task_id', '') for r in rows))

    print(f"Alphas: {alphas}")
    print(f"Betas:  {betas}")
    print(f"Gammas: {gammas}")
    print(f"Areas:  {areas}")

    # Identify energy column (prefer clustering-level metrics)
    energy_col = None
    for candidate in ['clustering_total_energy', 'tsp_total_energy', 'total_energy_Wh', 'total_energy']:
        if rows and candidate in rows[0]:
            energy_col = candidate
            break
    balance_col = None
    for candidate in ['clustering_balance_cv', 'tsp_balance_cv', 'balance_cv', 'energy_balance_ratio']:
        if rows and candidate in rows[0]:
            balance_col = candidate
            break

    print(f"Energy column: {energy_col}")
    print(f"Balance column: {balance_col}")

    if energy_col is None:
        print("[ERROR] Cannot find energy column in CSV. Available columns:")
        print(list(rows[0].keys()) if rows else "empty")
        return

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # --- Plot 1: alpha sensitivity (fix beta=1.0, gamma=2.0 or closest) ---
    ax = axes[0]
    fixed_beta = min(betas, key=lambda x: abs(x - 1.0))
    fixed_gamma = min(gammas, key=lambda x: abs(x - 2.0))
    colors = cm.tab10.colors

    for i, area in enumerate(areas):
        xs, ys = [], []
        for alpha in alphas:
            matching = [r for r in rows
                        if abs(to_float(r.get('alpha', r.get('alpha_start', 0))) - alpha) < 0.01
                        and abs(to_float(r.get('beta',  r.get('beta_start',  0))) - fixed_beta) < 0.01
                        and abs(to_float(r.get('gamma', r.get('gamma_start', 0))) - fixed_gamma) < 0.01
                        and r.get('task_id', '') == area]
            if matching:
                e = to_float(matching[0].get(energy_col))
                if e is not None:
                    xs.append(alpha)
                    ys.append(e)
        if xs:
            area_label = area[:12]
            ax.plot(xs, ys, 'o-', color=colors[i % len(colors)], label=area_label, linewidth=2)

    ax.set_xlabel('α (cohesion weight)', fontsize=11)
    ax.set_ylabel(f'Total energy ({energy_col})', fontsize=11)
    ax.set_title(f'α sensitivity\n(β={fixed_beta}, γ={fixed_gamma})', fontsize=12)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # --- Plot 2: beta sensitivity (fix alpha=1.0, gamma=2.0) ---
    ax = axes[1]
    fixed_alpha = min(alphas, key=lambda x: abs(x - 1.0))

    for i, area in enumerate(areas):
        xs, ys = [], []
        for beta in betas:
            matching = [r for r in rows
                        if abs(to_float(r.get('alpha', r.get('alpha_start', 0))) - fixed_alpha) < 0.01
                        and abs(to_float(r.get('beta',  r.get('beta_start',  0))) - beta) < 0.01
                        and abs(to_float(r.get('gamma', r.get('gamma_start', 0))) - fixed_gamma) < 0.01
                        and r.get('task_id', '') == area]
            if matching:
                e = to_float(matching[0].get(energy_col))
                if e is not None:
                    xs.append(beta)
                    ys.append(e)
        if xs:
            ax.plot(xs, ys, 's-', color=colors[i % len(colors)], label=area[:12], linewidth=2)

    ax.set_xlabel('β (balance weight)', fontsize=11)
    ax.set_title(f'β sensitivity\n(α={fixed_alpha}, γ={fixed_gamma})', fontsize=12)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # --- Plot 3: gamma sensitivity (fix alpha=1.0, beta=1.0) ---
    ax = axes[2]

    for i, area in enumerate(areas):
        xs, ys = [], []
        for gamma in gammas:
            matching = [r for r in rows
                        if abs(to_float(r.get('alpha', r.get('alpha_start', 0))) - fixed_alpha) < 0.01
                        and abs(to_float(r.get('beta',  r.get('beta_start',  0))) - fixed_beta) < 0.01
                        and abs(to_float(r.get('gamma', r.get('gamma_start', 0))) - gamma) < 0.01
                        and r.get('task_id', '') == area]
            if matching:
                e = to_float(matching[0].get(energy_col))
                if e is not None:
                    xs.append(gamma)
                    ys.append(e)
        if xs:
            ax.plot(xs, ys, '^-', color=colors[i % len(colors)], label=area[:12], linewidth=2)

    ax.set_xlabel('γ (outlier penalty weight)', fontsize=11)
    ax.set_title(f'γ sensitivity\n(α={fixed_alpha}, β={fixed_beta})', fontsize=12)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.suptitle('M1 Weight Sensitivity Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()

    figs_dir = os.path.join(BASE_DIR, 'figs')
    os.makedirs(figs_dir, exist_ok=True)
    out_path = args.output or os.path.join(figs_dir, 'fig_sensitivity.pdf')
    out_png = out_path.replace('.pdf', '.png')
    plt.savefig(out_path, bbox_inches='tight', dpi=150)
    plt.savefig(out_png, bbox_inches='tight', dpi=150)
    print(f"\nFigure saved: {out_path}")
    print(f"Figure saved: {out_png}")


if __name__ == '__main__':
    main()
