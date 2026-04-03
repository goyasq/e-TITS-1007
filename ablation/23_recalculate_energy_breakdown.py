#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
23_recalculate_energy_breakdown.py
基于已有路径结果重新计算详细能耗分解

功能：
1. 读取所有方法的已保存路径文件
2. 使用能耗模型重新计算详细能耗组成
3. 保存详细能耗分解数据（水平/垂直、位移/加速等）
4. 生成能耗分解汇总表格和可视化
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from uav_energy_model import UAVEnergyModel

# 添加控制台颜色支持
try:
    from colorama import init, Fore, Style
    init()
    COLORS_AVAILABLE = True
except ImportError:
    class Fore:
        RED = GREEN = YELLOW = BLUE = MAGENTA = CYAN = WHITE = RESET = ''
    class Style:
        BRIGHT = DIM = NORMAL = RESET_ALL = ''
    COLORS_AVAILABLE = False

def recalculate_cluster_energy_breakdown(cluster_path_file, energy_model):
    """
    重新计算单个cluster的详细能耗分解
    
    Args:
        cluster_path_file: complete_path.npy文件路径
        energy_model: UAV能耗模型实例
        
    Returns:
        能耗分解字典
    """
    if not os.path.exists(cluster_path_file):
        return None
    
    try:
        # 读取完整飞行路径
        full_path = np.load(cluster_path_file)
        
        if len(full_path) < 2:
            return {
                'E_total': 0,
                'E_horizontal': 0,
                'E_d_xy': 0,
                'E_a_xy': 0,
                'E_vertical': 0,
                'E_d_z': 0,
                'E_a_z': 0,
                'path_length': 0,
                'num_waypoints': len(full_path)
            }
        
        # 使用能耗模型计算详细能耗
        energy_breakdown = energy_model.calculate_path_energy(full_path)
        
        # 计算路径长度
        path_length = 0.0
        for i in range(1, len(full_path)):
            dx = full_path[i][0] - full_path[i-1][0]
            dy = full_path[i][1] - full_path[i-1][1]
            dz = full_path[i][2] - full_path[i-1][2]
            path_length += np.sqrt(dx**2 + dy**2 + dz**2)
        
        # 添加额外信息
        energy_breakdown['path_length'] = float(path_length)
        energy_breakdown['num_waypoints'] = len(full_path)
        
        return energy_breakdown
        
    except Exception as e:
        print(f"    ❌ 计算能耗失败: {e}")
        return None

def recalculate_method_area_energy(method, area_id, results_dir, energy_model, num_uavs=8):
    """
    重新计算某个方法在某个任务区域上的所有cluster能耗
    
    Args:
        method: 方法名称 (如 'm1_multiobj_tsp')
        area_id: 任务区域ID (如 'area_001_slope_25.18_aspvar_84.13')
        results_dir: 结果根目录
        energy_model: UAV能耗模型实例
        num_uavs: UAV数量
        
    Returns:
        详细能耗分解字典
    """
    method_area_dir = os.path.join(results_dir, method, area_id)
    
    if not os.path.exists(method_area_dir):
        print(f"  ⚠️  目录不存在: {method_area_dir}")
        return None
    
    print(f"\n  📊 处理: {method} / {area_id}")
    
    # 收集所有cluster的能耗数据
    cluster_breakdowns = []
    total_breakdown = {
        'E_total': 0,
        'E_horizontal': 0,
        'E_d_xy': 0,
        'E_a_xy': 0,
        'E_vertical': 0,
        'E_d_z': 0,
        'E_a_z': 0,
        'path_length': 0,
        'num_waypoints': 0
    }
    
    # 遍历所有cluster（支持0-based和1-based索引）
    for cluster_id in range(num_uavs):
        # 尝试不同的路径文件位置（0-based和1-based命名）
        path_candidates = [
            # 0-based索引（M1-M4使用）
            os.path.join(method_area_dir, f'cluster_{cluster_id}_path.npy'),
            os.path.join(method_area_dir, f'cluster_{cluster_id}', 'complete_path.npy'),
            # 1-based索引（B1-B2可能使用）
            os.path.join(method_area_dir, f'cluster_{cluster_id+1}', 'complete_path.npy'),
            os.path.join(method_area_dir, f'cluster_{cluster_id+1}_path.npy'),
            os.path.join(method_area_dir, f'{area_id}_cluster_{cluster_id+1}', 'complete_flight_path.npy'),
        ]
        
        cluster_path_file = None
        for candidate in path_candidates:
            if os.path.exists(candidate):
                cluster_path_file = candidate
                break
        
        if cluster_path_file is None:
            print(f"    ⚠️  Cluster {cluster_id+1} 路径文件未找到")
            continue
        
        # 计算能耗分解
        breakdown = recalculate_cluster_energy_breakdown(cluster_path_file, energy_model)
        
        if breakdown is not None:
            cluster_breakdowns.append({
                'cluster_id': cluster_id + 1,  # 存储为1-based给用户看
                **breakdown
            })
            
            # 累加到总能耗
            for key in total_breakdown.keys():
                total_breakdown[key] += breakdown[key]
            
            print(f"    ✅ Cluster {cluster_id+1}: {breakdown['E_total']/1e6:.3f} MJ " +
                  f"(H: {breakdown['E_horizontal']/1e6:.3f}, V: {breakdown['E_vertical']/1e6:.3f})")
    
    if len(cluster_breakdowns) == 0:
        print(f"  ❌ 没有找到有效的cluster数据")
        return None
    
    # 计算统计数据
    cluster_energies = [c['E_total'] for c in cluster_breakdowns]
    max_energy = max(cluster_energies)
    min_energy = min(cluster_energies)
    std_energy = np.std(cluster_energies)
    mean_energy = np.mean(cluster_energies)
    balance_ratio = std_energy / mean_energy if mean_energy > 0 else 0
    
    # 构建完整结果
    result = {
        'method': method,
        'area_id': area_id,
        'num_clusters': len(cluster_breakdowns),
        'total_energy': total_breakdown['E_total'],
        'total_energy_MJ': total_breakdown['E_total'] / 1e6,
        'max_uav_energy': max_energy,
        'max_uav_energy_MJ': max_energy / 1e6,
        'min_uav_energy': min_energy,
        'energy_std': std_energy,
        'energy_balance_ratio': balance_ratio,
        'cluster_energies': cluster_energies,
        # 详细能耗分解
        'total_horizontal': total_breakdown['E_horizontal'],
        'total_horizontal_MJ': total_breakdown['E_horizontal'] / 1e6,
        'total_E_d_xy': total_breakdown['E_d_xy'],
        'total_E_a_xy': total_breakdown['E_a_xy'],
        'total_vertical': total_breakdown['E_vertical'],
        'total_vertical_MJ': total_breakdown['E_vertical'] / 1e6,
        'total_E_d_z': total_breakdown['E_d_z'],
        'total_E_a_z': total_breakdown['E_a_z'],
        'total_path_length': total_breakdown['path_length'],
        'total_waypoints': total_breakdown['num_waypoints'],
        # 百分比统计
        'horizontal_percent': 100 * total_breakdown['E_horizontal'] / total_breakdown['E_total'] if total_breakdown['E_total'] > 0 else 0,
        'vertical_percent': 100 * total_breakdown['E_vertical'] / total_breakdown['E_total'] if total_breakdown['E_total'] > 0 else 0,
        'displacement_percent': 100 * (total_breakdown['E_d_xy'] + total_breakdown['E_d_z']) / total_breakdown['E_total'] if total_breakdown['E_total'] > 0 else 0,
        'acceleration_percent': 100 * (total_breakdown['E_a_xy'] + total_breakdown['E_a_z']) / total_breakdown['E_total'] if total_breakdown['E_total'] > 0 else 0,
        # 每个cluster的详细数据
        'cluster_breakdowns': cluster_breakdowns
    }
    
    print(f"  📈 汇总: {result['total_energy_MJ']:.3f} MJ " +
          f"(水平: {result['horizontal_percent']:.1f}%, 垂直: {result['vertical_percent']:.1f}%)")
    
    return result

def generate_energy_breakdown_summary_table(all_results, output_dir):
    """
    生成能耗分解汇总表格
    """
    # 准备数据
    rows = []
    for result in all_results:
        rows.append({
            'Method': result['method'],
            'Area': result['area_id'],
            'Total (MJ)': result['total_energy_MJ'],
            'Horizontal (MJ)': result['total_horizontal_MJ'],
            'Vertical (MJ)': result['total_vertical_MJ'],
            'H %': result['horizontal_percent'],
            'V %': result['vertical_percent'],
            'Disp %': result['displacement_percent'],
            'Accel %': result['acceleration_percent'],
            'Path Length (km)': result['total_path_length'] / 1000.0,
            'Balance Ratio': result['energy_balance_ratio']
        })
    
    df = pd.DataFrame(rows)
    
    # 保存CSV
    csv_file = os.path.join(output_dir, 'energy_breakdown_detailed.csv')
    df.to_csv(csv_file, index=False, float_format='%.3f')
    print(f"\n✅ 详细能耗分解表格已保存: {csv_file}")
    
    # 计算每个方法的平均值
    summary_rows = []
    for method in df['Method'].unique():
        method_data = df[df['Method'] == method]
        summary_rows.append({
            'Method': method,
            'Avg Total (MJ)': method_data['Total (MJ)'].mean(),
            'Avg H (MJ)': method_data['Horizontal (MJ)'].mean(),
            'Avg V (MJ)': method_data['Vertical (MJ)'].mean(),
            'Avg H %': method_data['H %'].mean(),
            'Avg V %': method_data['V %'].mean(),
            'Avg Disp %': method_data['Disp %'].mean(),
            'Avg Accel %': method_data['Accel %'].mean(),
            'Avg Path (km)': method_data['Path Length (km)'].mean(),
            'Avg Balance': method_data['Balance Ratio'].mean()
        })
    
    summary_df = pd.DataFrame(summary_rows)
    summary_csv = os.path.join(output_dir, 'energy_breakdown_summary.csv')
    summary_df.to_csv(summary_csv, index=False, float_format='%.3f')
    print(f"✅ 能耗分解汇总表格已保存: {summary_csv}")
    
    return df, summary_df

def visualize_energy_breakdown(summary_df, output_dir):
    """
    可视化能耗分解对比
    """
    import matplotlib.pyplot as plt
    
    # 设置字体
    plt.rcParams['font.family'] = 'DejaVu Sans'
    plt.rcParams['font.size'] = 10
    
    # 创建图形
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Energy Breakdown Comparison Across Methods', fontsize=14, fontweight='bold')
    
    methods = summary_df['Method'].tolist()
    x_pos = np.arange(len(methods))
    
    # 1. 总能耗对比
    ax1 = axes[0, 0]
    ax1.bar(x_pos, summary_df['Avg Total (MJ)'], color='steelblue', alpha=0.8)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(methods, rotation=45, ha='right')
    ax1.set_ylabel('Total Energy (MJ)')
    ax1.set_title('(a) Total Energy Consumption')
    ax1.grid(axis='y', alpha=0.3)
    
    # 2. 水平 vs 垂直能耗堆叠柱状图
    ax2 = axes[0, 1]
    ax2.bar(x_pos, summary_df['Avg H (MJ)'], label='Horizontal', color='#2E8B57', alpha=0.8)
    ax2.bar(x_pos, summary_df['Avg V (MJ)'], bottom=summary_df['Avg H (MJ)'], 
            label='Vertical', color='#CD853F', alpha=0.8)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(methods, rotation=45, ha='right')
    ax2.set_ylabel('Energy (MJ)')
    ax2.set_title('(b) Horizontal vs Vertical Energy')
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)
    
    # 3. 水平/垂直能耗占比
    ax3 = axes[1, 0]
    width = 0.35
    ax3.bar(x_pos - width/2, summary_df['Avg H %'], width, label='Horizontal %', 
            color='#4682B4', alpha=0.8)
    ax3.bar(x_pos + width/2, summary_df['Avg V %'], width, label='Vertical %', 
            color='#B8860B', alpha=0.8)
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(methods, rotation=45, ha='right')
    ax3.set_ylabel('Percentage (%)')
    ax3.set_title('(c) Energy Component Percentages')
    ax3.legend()
    ax3.grid(axis='y', alpha=0.3)
    
    # 4. 位移 vs 加速能耗占比
    ax4 = axes[1, 1]
    ax4.bar(x_pos - width/2, summary_df['Avg Disp %'], width, label='Displacement %', 
            color='#20B2AA', alpha=0.8)
    ax4.bar(x_pos + width/2, summary_df['Avg Accel %'], width, label='Acceleration %', 
            color='#FF6347', alpha=0.8)
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(methods, rotation=45, ha='right')
    ax4.set_ylabel('Percentage (%)')
    ax4.set_title('(d) Displacement vs Acceleration')
    ax4.legend()
    ax4.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    # 保存图像
    fig_file = os.path.join(output_dir, 'energy_breakdown_comparison.png')
    plt.savefig(fig_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✅ 能耗分解可视化已保存: {fig_file}")

def main():
    """主函数"""
    print(f"{Fore.CYAN}{Style.BRIGHT}{'='*60}")
    print(f"🔋 重新计算能耗详细分解")
    print(f"{'='*60}{Style.RESET_ALL}")
    
    # 配置
    results_dir = 'results'
    output_dir = os.path.join(results_dir, 'energy_breakdown_analysis')
    os.makedirs(output_dir, exist_ok=True)
    
    # 初始化能耗模型（与其他脚本保持一致的参数）
    print(f"\n🔧 初始化能耗模型...")
    energy_model = UAVEnergyModel(
        m=6.3,
        P_hover=600.0,
        k_h=5.5,
        P_asc=250.0,
        P_desc=130.0,
        v_xy=5.0,
        v_z_asc=3.0,
        v_z_desc=2.0
    )
    print(f"  ✅ 能耗模型初始化完成")
    
    # 定义要处理的方法和任务区域
    methods = [
        'm1_multiobj_tsp',
        'm2_altitude_tsp',
        'm3_spatial_tsp',
        'm4_kmeans_tsp',
        'm5_random_tsp',
        'b1_lawnmower',
        'b2_grid_altitude',
        'b3_grid_kmeans'
    ]
    
    # 获取所有任务区域
    area_ids = []
    for method in methods:
        method_dir = os.path.join(results_dir, method)
        if os.path.exists(method_dir):
            for item in os.listdir(method_dir):
                if item.startswith('area_') and os.path.isdir(os.path.join(method_dir, item)):
                    if item not in area_ids:
                        area_ids.append(item)
    
    area_ids.sort()
    
    print(f"\n📋 发现 {len(methods)} 个方法, {len(area_ids)} 个任务区域:")
    print(f"  方法: {', '.join(methods)}")
    print(f"  区域: {', '.join(area_ids)}")
    
    # 重新计算所有能耗
    all_results = []
    
    for method in methods:
        print(f"\n{Fore.YELLOW}{'='*60}")
        print(f"处理方法: {method}")
        print(f"{'='*60}{Style.RESET_ALL}")
        
        for area_id in area_ids:
            result = recalculate_method_area_energy(method, area_id, results_dir, energy_model)
            
            if result is not None:
                all_results.append(result)
                
                # 保存单个结果的详细JSON
                result_json_file = os.path.join(output_dir, f'{method}_{area_id}_energy_breakdown.json')
                with open(result_json_file, 'w') as f:
                    # 转换numpy类型为python原生类型
                    result_serializable = {}
                    for key, value in result.items():
                        if isinstance(value, np.ndarray):
                            result_serializable[key] = value.tolist()
                        elif isinstance(value, (np.integer, np.floating)):
                            result_serializable[key] = float(value)
                        elif isinstance(value, list):
                            result_serializable[key] = [float(v) if isinstance(v, (np.integer, np.floating)) else v for v in value]
                        elif isinstance(value, dict):
                            # 递归处理字典
                            result_serializable[key] = {k: (float(v) if isinstance(v, (np.integer, np.floating)) else v) for k, v in value.items()}
                        else:
                            result_serializable[key] = value
                    
                    json.dump(result_serializable, f, indent=2)
    
    if len(all_results) == 0:
        print(f"\n{Fore.RED}❌ 没有找到有效的结果数据{Style.RESET_ALL}")
        return
    
    print(f"\n{Fore.GREEN}{'='*60}")
    print(f"✅ 成功处理 {len(all_results)} 个方法-区域组合")
    print(f"{'='*60}{Style.RESET_ALL}")
    
    # 生成汇总表格
    print(f"\n📊 生成汇总表格...")
    detailed_df, summary_df = generate_energy_breakdown_summary_table(all_results, output_dir)
    
    # 生成可视化
    print(f"\n📈 生成可视化...")
    visualize_energy_breakdown(summary_df, output_dir)
    
    # 打印汇总统计
    print(f"\n{Fore.CYAN}{'='*60}")
    print(f"📈 能耗分解汇总统计")
    print(f"{'='*60}{Style.RESET_ALL}")
    print(summary_df.to_string(index=False))
    
    print(f"\n{Fore.GREEN}{'='*60}")
    print(f"🎯 能耗分解分析完成!")
    print(f"{'='*60}{Style.RESET_ALL}")
    print(f"📁 结果保存在: {output_dir}")

if __name__ == '__main__':
    main()

