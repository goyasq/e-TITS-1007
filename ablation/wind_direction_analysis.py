#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Wind Robustness Analysis — Heading Distribution and Altitude-Change Fraction
Produces fig_wind_direction_analysis.pdf for paper2.tex
"""

import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import circstd

BASE     = r"e:\TITS修改\论文二1007"
J2WH     = 1 / 3600
V_CRUISE = 5.0   # m/s

# (label, color, is_capg, path_format)
# path_format:
#   'tsp_cluster' -> results/<method>/<area>/cluster_N_path.npy
#   'b1_cluster'  -> results/<method>/<area>/cluster_N/complete_path.npy
#   'b23_cluster' -> results/<method>/<area>/cluster_N_path.npy  (same as tsp_cluster)
METHODS = {
    'm1_multiobj_tsp':  ('M1 CAPG-MultiObj', '#1565C0', True,  'tsp_cluster'),
    'm3_spatial_tsp':   ('M3 CAPG-Spatial',  '#2E7D32', True,  'tsp_cluster'),
    'm4_kmeans_tsp':    ('M4 CAPG-K-Means',  '#00838F', True,  'tsp_cluster'),
    'b1_lawnmower':     ('B1 Lawnmower',     '#C62828', False, 'b1_cluster'),
    'b2_grid_altitude': ('B2 Grid+Alt',      '#E65100', False, 'b23_cluster'),
    'b3_grid_kmeans':   ('B3 Grid+K-Means',  '#6A1B9A', False, 'b23_cluster'),
}

AREAS = [
    "area_001_slope_25.18_aspvar_84.13",
    "area_002_slope_26.50_aspvar_124.39",
    "area_003_slope_37.15_aspvar_43.68",
    "area_004_slope_25.14_aspvar_103.62",
    "area_005_slope_25.32_aspvar_64.45",
    "area_006_slope_20.20_aspvar_45.36",
]


def load_segments(method, path_fmt, area):
    """Load path segments; returns (N,5) array [dx,dy,dz,h_dist,total_dist]."""
    area_dir = os.path.join(BASE, 'results', method, area)
    if not os.path.exists(area_dir):
        return None
    segs = []
    for c in range(16):
        if path_fmt == 'tsp_cluster':
            p = os.path.join(area_dir, f'cluster_{c}_path.npy')
        elif path_fmt == 'b23_cluster':   # 1-based: cluster_1_path.npy
            p = os.path.join(area_dir, f'cluster_{c+1}_path.npy')
        else:                              # b1_cluster: cluster_N/complete_path.npy
            p = os.path.join(area_dir, f'cluster_{c+1}', 'complete_path.npy')
        if not os.path.exists(p):
            break
        path = np.load(p, allow_pickle=True)
        if path.ndim == 0:
            path = path.item()
        if not isinstance(path, np.ndarray) or path.ndim != 2 or path.shape[1] < 3:
            continue
        for i in range(len(path) - 1):
            dx = path[i+1,0] - path[i,0]
            dy = path[i+1,1] - path[i,1]
            dz = path[i+1,2] - path[i,2]
            hd = np.hypot(dx, dy)
            td = np.sqrt(dx**2 + dy**2 + dz**2)
            if hd > 0.1:
                segs.append([dx, dy, dz, hd, td])
    return np.array(segs) if segs else None


def altitude_change_fraction(segs):
    """
    Altitude-change fraction = climbing-segment gravitational work / total propulsion energy.
    Uses simplified model: E_horiz = hd*150 J/m, E_climb = max(dz,0)*500 J/m.
    """
    climb_e = total_e = 0.0
    for s in segs:
        dx, dy, dz, hd, td = s
        e_horiz = hd * 150
        e_climb = max(0.0, dz) * 500
        climb_e += e_climb
        total_e += e_horiz + e_climb
    return climb_e / total_e if total_e > 0 else 0.0


def main():
    print("=" * 60)
    print("Wind Robustness Analysis: Heading Distribution & Alt-Change Fraction")
    print("=" * 60)

    all_headings = {m: [] for m in METHODS}
    alt_fracs    = {m: [] for m in METHODS}

    for area in AREAS:
        for method, (label, color, is_capg, fmt) in METHODS.items():
            summ_path = os.path.join(BASE, 'results', method, area, 'summary.json')
            if not os.path.exists(summ_path):
                continue
            segs = load_segments(method, fmt, area)
            if segs is None or len(segs) == 0:
                continue
            headings = np.degrees(np.arctan2(segs[:,1], segs[:,0]))
            all_headings[method].extend(headings.tolist())
            alt_fracs[method].append(altitude_change_fraction(segs))

    # ── Summary printout ───────────────────────────────────────────────
    print(f"\n{'Method':>20} | {'Segs':>7} | {'Heading std':>11} | {'Alt-chg frac':>12}")
    print("─" * 58)
    for method, (label, color, is_capg, _) in METHODS.items():
        angles = np.array(all_headings[method])
        af     = np.mean(alt_fracs[method]) if alt_fracs[method] else float('nan')
        if len(angles) == 0:
            print(f"  {label:>18} | {'N/A':>7}")
            continue
        std_d = np.degrees(circstd(np.radians(angles)))
        print(f"  {label:>18} | {len(angles):>7d} | {std_d:>8.1f} deg | {af*100:>10.1f}%")

    # ── Figure ─────────────────────────────────────────────────────────
    # Times New Roman throughout
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif':  ['Times New Roman', 'Times', 'DejaVu Serif'],
        'axes.titlesize': 12,
        'axes.labelsize': 11,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
    })

    CAPG_COLOR = '#2166AC'   # single blue for all CAPG methods
    GRID_COLOR = '#D6604D'   # single red for all Grid baselines

    # Manual axis placement for precise height alignment
    # [left, bottom, width, height] in figure-fraction units
    fig = plt.figure(figsize=(9, 5.0))
    ax_rose = fig.add_axes([0.04, 0.06, 0.42, 0.88], projection='polar')
    # Bar chart: slightly shorter and vertically centered vs the rose
    ax_alt  = fig.add_axes([0.57, 0.13, 0.38, 0.74])

    # ── (a) Overlay rose diagram ────────────────────────────────────────
    bins = np.linspace(-np.pi, np.pi, 37)
    bc   = (bins[:-1] + bins[1:]) / 2
    bw   = bins[1] - bins[0]

    for group_label, group_is_capg, col, alpha in [
        ('CAPG methods', True,  CAPG_COLOR, 0.65),
        ('Grid baselines', False, GRID_COLOR, 0.60),
    ]:
        pool = []
        for method, (_, _, is_capg, _) in METHODS.items():
            if is_capg == group_is_capg:
                pool.extend(all_headings[method])
        if not pool:
            continue
        counts, _ = np.histogram(np.radians(pool), bins=bins)
        norm = counts / counts.max()
        ax_rose.bar(bc, norm, width=bw, color=col, alpha=alpha,
                    edgecolor='white', linewidth=0.3, label=group_label)

    ax_rose.set_theta_zero_location('E')
    ax_rose.set_theta_direction(1)
    ax_rose.set_xticks(np.linspace(0, 2*np.pi, 8, endpoint=False))
    ax_rose.set_xticklabels(['E','NE','N','NW','W','SW','S','SE'], fontsize=10)
    ax_rose.set_yticklabels([])
    ax_rose.tick_params(labelsize=9)
    leg = ax_rose.legend(loc='lower left', bbox_to_anchor=(-0.18, -0.22),
                         fontsize=10, frameon=False)

    # ── (b) Vertical bar chart ───────────────────────────────────────────
    bar_labels, bar_vals, bar_cols = [], [], []
    for method, (label, _, is_capg, _) in METHODS.items():
        if alt_fracs[method]:
            # shorten labels for x-axis readability
            short = label.replace('CAPG-', '').replace('Grid+', '')
            bar_labels.append(short)
            bar_vals.append(np.mean(alt_fracs[method]) * 100)
            bar_cols.append(CAPG_COLOR if is_capg else GRID_COLOR)

    x    = np.arange(len(bar_labels))
    bars = ax_alt.bar(x, bar_vals, color=bar_cols, alpha=0.82,
                      edgecolor='white', linewidth=0.5, width=0.6)
    for bar, val in zip(bars, bar_vals):
        ax_alt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    f'{val:.1f}%', ha='center', va='bottom', fontsize=10)

    ax_alt.set_xticks(x)
    ax_alt.set_xticklabels(bar_labels, fontsize=10, rotation=30, ha='right')
    ax_alt.set_ylabel('Altitude-change fraction (%)', fontsize=11)
    ax_alt.set_ylim(0, max(bar_vals) * 1.18)

    capg_mean = np.mean([v for v, c in zip(bar_vals, bar_cols) if c == CAPG_COLOR])
    grid_mean = np.mean([v for v, c in zip(bar_vals, bar_cols) if c == GRID_COLOR])
    ax_alt.axhline(y=capg_mean, color=CAPG_COLOR, ls='--', alpha=0.75, lw=1.2)
    ax_alt.axhline(y=grid_mean, color=GRID_COLOR, ls='--', alpha=0.75, lw=1.2)
    # Labels placed just outside the right border of the axes
    ax_alt.annotate('CAPG mean', xy=(1.02, capg_mean), xycoords=('axes fraction', 'data'),
                    fontsize=8.5, color=CAPG_COLOR, va='center', clip_on=False)
    ax_alt.annotate('Grid mean', xy=(1.02, grid_mean), xycoords=('axes fraction', 'data'),
                    fontsize=8.5, color=GRID_COLOR, va='center', clip_on=False)
    ax_alt.grid(True, axis='y', alpha=0.22)
    ax_alt.set_axisbelow(True)

    os.makedirs(os.path.join(BASE, 'figs'), exist_ok=True)
    out_png = os.path.join(BASE, 'figs', 'fig_wind_direction_analysis.png')
    out_pdf = os.path.join(BASE, 'figs', 'fig_wind_direction_analysis.pdf')
    fig.savefig(out_png, dpi=150, bbox_inches='tight')
    fig.savefig(out_pdf,           bbox_inches='tight')
    print(f"\nFigure saved: {out_png}")
    print(f"Figure saved: {out_pdf}")


if __name__ == '__main__':
    main()
