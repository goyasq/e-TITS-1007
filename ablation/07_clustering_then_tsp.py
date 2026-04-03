#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
预聚类+独立TSP方法
对聚类结果的每个簇单独运行TSP，每个簇一架UAV
用于与VRP一体化方法对比
"""

import os
import sys
import numpy as np
import json
import time
import argparse
from typing import List, Dict, Tuple
import matplotlib.pyplot as plt
from matplotlib import cm

# 导入必要的模块
try:
    from ortools.constraint_solver import routing_enums_pb2
    from ortools.constraint_solver import pywrapcp
except ImportError as e:
    print("[ERROR] OR-Tools not installed or not in current environment")
    print(f"[ERROR] {e}")
    print("[HINT] Please activate virtual environment: .\\310venv\\Scripts\\activate")
    print("[HINT] Or install: pip install ortools")
    sys.exit(1)

from uav_energy_model import UAVEnergyModel
from matplotlib.colors import LinearSegmentedColormap

# 脚本常量
EFFECTIVE_DELTA_Z_TOL = 5.0
INTER_PRIMITIVE_SAMPLE_STEP = 10.0
RELATIVE_FLIGHT_HEIGHT_FINAL_ADJUST = 50.0

class ClusteringThenTSP:
    """预聚类+独立TSP规划器"""
    
    def __init__(self):
        self.energy_model = UAVEnergyModel()
    
    def load_clustering_results(self, clustering_file: str) -> Dict:
        """加载聚类结果"""
        print(f"[INFO] Loading clustering results: {clustering_file}")
        
        with open(clustering_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        num_clusters = data.get('num_clusters', 0)
        print(f"   [OK] Loaded {num_clusters} clusters")
        
        return data
    
    def load_task_area_data(self, task_area_id: str, task_areas_dir: str):
        """加载任务区域地形数据"""
        print(f"  [INFO] Loading terrain data: {task_area_id}")
        
        dem_file = os.path.join(task_areas_dir, f'{task_area_id}_dem.npy')
        x_meters_file = os.path.join(task_areas_dir, f'{task_area_id}_x_meters.npy')
        y_meters_file = os.path.join(task_areas_dir, f'{task_area_id}_y_meters.npy')
        
        if not all(os.path.exists(f) for f in [dem_file, x_meters_file, y_meters_file]):
            print(f"  [ERROR] Terrain data not found")
            return None, None, None, None
        
        dem_data = np.load(dem_file)
        x_meters = np.load(x_meters_file)
        y_meters = np.load(y_meters_file)
        
        # 计算depot位置（左下角）
        min_x_coord = np.min(x_meters)
        min_y_coord = np.min(y_meters)
        
        depot_idx_r = np.argmin(np.abs(y_meters[:, 0] - min_y_coord))
        depot_idx_c = np.argmin(np.abs(x_meters[0, :] - min_x_coord))
        depot_altitude = float(dem_data[depot_idx_r, depot_idx_c])
        
        depot_3d_loc = np.array([min_x_coord, min_y_coord, depot_altitude])
        
        print(f"    Terrain: {dem_data.shape}, Depot: {depot_3d_loc}")
        
        return dem_data, x_meters, y_meters, depot_3d_loc
    
    def generate_tsp_nodes(self, cluster_primitives: List, depot_3d_loc: np.ndarray) -> List[Dict]:
        """为一个簇生成TSP节点（包含方向约束）"""
        tsp_nodes = []
        
        # Depot节点
        tsp_nodes.append({
            'id': 0,
            'type': 'depot',
            'entry_point_3d': depot_3d_loc.copy(),
            'exit_point_3d': depot_3d_loc.copy(),
            'internal_points_3d_ordered': np.array([depot_3d_loc]),
            'traversal_energy': 0.0,
            'physical_primitive_id': -1
        })
        
        # 路径基元节点（每个基元有两个方向）
        for phys_id, coords in enumerate(cluster_primitives):
            # coords现在直接是numpy数组(N, 3)
            if len(coords) < 2:
                continue
            
            # 计算遍历能耗
            energy_dict = self.energy_model.calculate_path_energy(coords)
            traversal_energy = energy_dict['E_total']
            
            # 正向节点
            tsp_nodes.append({
                'id': len(tsp_nodes),
                'type': 'primitive',
                'entry_point_3d': coords[0].copy(),
                'exit_point_3d': coords[-1].copy(),
                'internal_points_3d_ordered': coords.copy(),
                'traversal_energy': traversal_energy,
                'physical_primitive_id': phys_id,
                'direction': 'forward'
            })
            
            # 反向节点
            tsp_nodes.append({
                'id': len(tsp_nodes),
                'type': 'primitive',
                'entry_point_3d': coords[-1].copy(),
                'exit_point_3d': coords[0].copy(),
                'internal_points_3d_ordered': coords[::-1].copy(),
                'traversal_energy': traversal_energy,
                'physical_primitive_id': phys_id,
                'direction': 'backward'
            })
        
        print(f"    Generated {len(tsp_nodes)} TSP nodes (1 depot + {len(tsp_nodes)-1} primitive nodes)")
        return tsp_nodes
    
    def calculate_connection_path(self, exit_point, entry_point, dem_data, x_m, y_m, sample_step, delta_z_tol):
        """计算两点间的连接路径"""
        connection_2d = np.linspace(exit_point[:2], entry_point[:2], 
                                    max(2, int(np.linalg.norm(entry_point[:2] - exit_point[:2]) / sample_step)))
        
        connection_path_3d = []
        for pt_2d in connection_2d:
            x_val, y_val = pt_2d
            # 找最近的DEM点
            row_idx = np.argmin(np.abs(y_m[:, 0] - y_val))
            col_idx = np.argmin(np.abs(x_m[0, :] - x_val))
            terrain_z = float(dem_data[row_idx, col_idx])
            flight_z = terrain_z + RELATIVE_FLIGHT_HEIGHT_FINAL_ADJUST
            connection_path_3d.append([x_val, y_val, flight_z])
        
        return np.array(connection_path_3d)
    
    def solve_cluster_tsp(self, cluster_id: int, cluster_primitives: List, 
                         dem_data, x_m, y_m, depot_3d_loc, time_limit_s: int = 20):
        """对单个簇求解TSP"""
        print(f"\n  [TSP] Solving cluster {cluster_id} ({len(cluster_primitives)} primitives)")
        
        # 生成TSP节点
        tsp_nodes = self.generate_tsp_nodes(cluster_primitives, depot_3d_loc)
        
        if len(tsp_nodes) <= 1:
            print(f"    [WARN] No primitives in cluster {cluster_id}")
            return None
        
        # 构建能耗矩阵
        num_nodes = len(tsp_nodes)
        energy_matrix = np.full((num_nodes, num_nodes), np.inf)
        
        for i in range(num_nodes):
            for j in range(num_nodes):
                if i == j:
                    energy_matrix[i, j] = 0 if tsp_nodes[i]['type'] == 'depot' else np.inf
                    continue
                
                exit_i = tsp_nodes[i]['exit_point_3d']
                entry_j = tsp_nodes[j]['entry_point_3d']
                traversal_j = tsp_nodes[j]['traversal_energy']
                
                # 连接能耗
                connection_path = self.calculate_connection_path(
                    exit_i, entry_j, dem_data, x_m, y_m, 
                    INTER_PRIMITIVE_SAMPLE_STEP, EFFECTIVE_DELTA_Z_TOL
                )
                
                connection_energy = 0
                if len(connection_path) > 1:
                    conn_energy_dict = self.energy_model.calculate_path_energy(connection_path)
                    connection_energy = conn_energy_dict['E_total']
                
                total_cost = connection_energy + traversal_j
                energy_matrix[i, j] = total_cost if total_cost > 0 else 0.001
        
        # OR-Tools TSP求解
        cost_scale = 100.0
        large_int = np.iinfo(np.int64).max // (num_nodes + 10)
        
        # 先处理inf和nan值，再转换为整数
        energy_matrix_clean = energy_matrix.copy()
        energy_matrix_clean[np.isinf(energy_matrix_clean)] = large_int / cost_scale
        energy_matrix_clean[np.isnan(energy_matrix_clean)] = large_int / cost_scale
        
        energy_matrix_int = (energy_matrix_clean * cost_scale).astype(np.int64)
        
        manager = pywrapcp.RoutingIndexManager(num_nodes, 1, 0)
        routing = pywrapcp.RoutingModel(manager)
        
        def distance_callback(from_index, to_index):
            from_node = manager.IndexToNode(from_index)
            to_node = manager.IndexToNode(to_index)
            return int(energy_matrix_int[from_node][to_node])
        
        transit_callback_index = routing.RegisterTransitCallback(distance_callback)
        routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)
        
        # 添加方向约束（disjunction）
        physical_primitives = set()
        for node in tsp_nodes:
            if node['type'] == 'primitive':
                physical_primitives.add(node['physical_primitive_id'])
        
        for phys_id in physical_primitives:
            associated_indices = []
            for idx, node in enumerate(tsp_nodes):
                if node['type'] == 'primitive' and node['physical_primitive_id'] == phys_id:
                    associated_indices.append(idx)
            
            if len(associated_indices) == 2:
                or_tools_indices = [manager.NodeToIndex(idx) for idx in associated_indices]
                penalty = large_int // 2
                routing.AddDisjunction(or_tools_indices, penalty)
        
        # 求解参数
        search_parameters = pywrapcp.DefaultRoutingSearchParameters()
        search_parameters.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
        search_parameters.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
        search_parameters.time_limit.seconds = time_limit_s
        
        # 求解
        solution = routing.SolveWithParameters(search_parameters)
        
        if not solution:
            print(f"    [ERROR] TSP failed for cluster {cluster_id}")
            return None
        
        # 提取路径
        ordered_indices = []
        or_tools_idx = routing.Start(0)
        while not routing.IsEnd(or_tools_idx):
            node_idx = manager.IndexToNode(or_tools_idx)
            ordered_indices.append(node_idx)
            or_tools_idx = solution.Value(routing.NextVar(or_tools_idx))
        
        ordered_indices.append(manager.IndexToNode(or_tools_idx))
        
        # 重建完整路径
        full_path, segment_types = self.reconstruct_path(ordered_indices, tsp_nodes, dem_data, x_m, y_m)
        
        # 计算能耗
        energy_dict = self.energy_model.calculate_path_energy(full_path)
        total_energy = energy_dict['E_total']
        
        distance = np.sum(np.linalg.norm(full_path[1:] - full_path[:-1], axis=1)) if len(full_path) > 1 else 0
        
        print(f"    [OK] Cluster {cluster_id}: {len(full_path)} points, {total_energy/1e6:.3f} MJ, {distance:.0f}m")
        
        return {
            'cluster_id': cluster_id,
            'path': full_path,
            'segment_info': segment_types,  # ✅ 添加段类型信息
            'energy': total_energy,
            'distance': distance,
            'num_primitives': len(cluster_primitives)
        }
    
    def reconstruct_path(self, ordered_indices, tsp_nodes, dem_data, x_m, y_m):
        """从TSP解重建完整路径"""
        segments = []
        segment_types = []  # 🆕 记录每个点的类型
        
        for k in range(len(ordered_indices) - 1):
            idx_i = ordered_indices[k]
            idx_j = ordered_indices[k + 1]
            
            node_i = tsp_nodes[idx_i]
            node_j = tsp_nodes[idx_j]
            
            # 添加当前节点的内部路径
            if k == 0 and node_i['type'] == 'depot':
                segments.append(np.array([node_i['exit_point_3d']]))
                segment_types.extend(['depot'])
            elif node_i['type'] == 'primitive':
                internal = node_i['internal_points_3d_ordered']
                # ✅ 保留完整基元，不跳过起点
                segments.append(internal)
                segment_types.extend(['primitive'] * len(internal))
            
            # 添加连接路径
            exit_i = node_i['exit_point_3d']
            entry_j = node_j['entry_point_3d']
            
            connection = self.calculate_connection_path(
                exit_i, entry_j, dem_data, x_m, y_m,
                INTER_PRIMITIVE_SAMPLE_STEP, EFFECTIVE_DELTA_Z_TOL
            )
            
            # ✅ 保留完整连接段，不去重
            if len(connection) > 0:
                segments.append(connection)
                segment_types.extend(['connection'] * len(connection))
        
        if not segments:
            return np.array([]), []
        
        final_path = np.concatenate(segments, axis=0)
        
        # ✅ 移除去重逻辑，保留所有路径点
        print(f"      ✅ 保留所有路径点（不去重），总计: {len(final_path)} 个点")
        
        return final_path, segment_types
    
    def process_clustering_method(self, method_name: str, area_id: str, 
                                  task_areas_dir: str, output_dir: str,
                                  time_limit_s: int = 20):
        """处理一个聚类方法的结果"""
        print(f"\n{'='*80}")
        print(f"[Processing] Method: {method_name.upper()}, Area: {area_id}")
        print(f"{'='*80}")
        
        # 构建聚类结果文件路径（适配新的路径结构）
        if method_name == 'genetic':
            # 遗传算法：clustered_path_primitives/{area_id}/{area_id}_clustering_results.json
            clustering_file = os.path.join("clustered_path_primitives", area_id, 
                                           f"{area_id}_clustering_results.json")
        elif method_name == 'equal_count':
            # 等数量分割：clustered_path_primitives/equal_count/{area_id}/{area_id}_equal_count_clustering_results.json
            clustering_file = os.path.join("clustered_path_primitives", "equal_count", area_id, 
                                           f"{area_id}_equal_count_clustering_results.json")
        else:
            # 默认路径格式（向后兼容）
            clustering_file = os.path.join("clustered_path_primitives", method_name, area_id, 
                                           f"{area_id}_{method_name}_clustering_results.json")
        
        if not os.path.exists(clustering_file):
            print(f"[ERROR] Clustering file not found: {clustering_file}")
            return None
        
        clustering_data = self.load_clustering_results(clustering_file)
        
        # 加载地形数据
        dem_data, x_m, y_m, depot_3d_loc = self.load_task_area_data(area_id, task_areas_dir)
        if dem_data is None:
            return None
        
        # 加载所有路径基元
        primitives_file = os.path.join("optimized_path_primitives", area_id, 'optimized_path_primitives.npy')
        if not os.path.exists(primitives_file):
            print(f"  [ERROR] Primitives file not found: {primitives_file}")
            return None
        
        primitives_data = np.load(primitives_file, allow_pickle=True).item()
        all_primitives = primitives_data['optimized_primitives']
        print(f"  [INFO] Loaded {len(all_primitives)} optimized primitives")
        
        # 处理每个簇（每个簇一架UAV）
        all_results = []
        total_energy = 0
        total_distance = 0
        
        for cluster_id, cluster_data in enumerate(clustering_data.get('clusters', [])):
            primitive_ids = cluster_data.get('primitive_ids', [])
            
            if not primitive_ids:
                print(f"  [WARN] Cluster {cluster_id} is empty, skipping")
                continue
            
            # 根据primitive_ids提取对应的primitives
            cluster_primitives = [all_primitives[pid] for pid in primitive_ids]
            print(f"  [INFO] Cluster {cluster_id}: {len(cluster_primitives)} primitives")
            
            result = self.solve_cluster_tsp(
                cluster_id, cluster_primitives, 
                dem_data, x_m, y_m, depot_3d_loc, time_limit_s
            )
            
            if result:
                all_results.append(result)
                total_energy += result['energy']
                total_distance += result['distance']
        
        # 保存结果
        method_output_dir = os.path.join(output_dir, method_name, area_id)
        os.makedirs(method_output_dir, exist_ok=True)
        
        summary = {
            'method': f'clustering_then_tsp_{method_name}',
            'area_id': area_id,
            'num_uavs': len(all_results),
            'total_energy_J': total_energy,
            'total_distance_m': total_distance,
            'uavs': []
        }
        
        for result in all_results:
            uav_info = {
                'uav_id': result['cluster_id'],
                'energy_J': result['energy'],
                'distance_m': result['distance'],
                'num_primitives': result['num_primitives'],
                'path_length': len(result['path'])
            }
            summary['uavs'].append(uav_info)
            
            # 保存路径
            path_file = os.path.join(method_output_dir, f"uav_{result['cluster_id']}_path.npy")
            np.save(path_file, result['path'])
        
        # 保存summary
        summary_file = os.path.join(method_output_dir, f"{area_id}_summary.json")
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n[Summary]")
        print(f"  Total energy: {total_energy/1e6:.3f} MJ")
        print(f"  Total distance: {total_distance/1000:.3f} km")
        print(f"  Number of UAVs: {len(all_results)}")
        print(f"  Results saved to: {method_output_dir}")
        
        # 创建可视化
        if len(all_results) > 0:
            # 准备uav_results格式（与05脚本兼容）
            uav_results_for_viz = []
            for result in all_results:
                uav_results_for_viz.append({
                    'uav_id': result['cluster_id'],
                    'path': result['path'],
                    'segment_info': result.get('segment_info', ['primitive'] * len(result['path']))  # ✅ 添加段类型
                })
            
            # 2D可视化
            viz_2d_path = os.path.join(method_output_dir, f"{area_id}_{method_name}_2d.png")
            create_clustering_tsp_2d_visualization(
                area_id, dem_data, x_m, y_m, uav_results_for_viz, viz_2d_path, method_name
            )
            
            # 3D可视化
            viz_3d_path = os.path.join(method_output_dir, f"{area_id}_{method_name}_3d.png")
            create_clustering_tsp_3d_visualization(
                area_id, dem_data, x_m, y_m, uav_results_for_viz, viz_3d_path, method_name
            )
        
        return summary

def create_clustering_tsp_2d_visualization(area_id: str, dem_data: np.ndarray, x_m: np.ndarray, y_m: np.ndarray,
                                           uav_results: List[Dict], output_path: str, method_name: str):
    """为Clustering+TSP结果创建2D可视化"""
    print(f"   [VIZ] Creating 2D visualization...")
    
    # 设置Times New Roman字体和更大字体
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['font.size'] = 16
    plt.rcParams['axes.titlesize'] = 20
    plt.rcParams['axes.labelsize'] = 18
    plt.rcParams['legend.fontsize'] = 16
    
    # 创建2D图形
    fig, ax = plt.subplots(1, 1, figsize=(12, 10), dpi=300)
    
    # 计算地形范围
    x_min, x_max = x_m.min(), x_m.max()
    y_min, y_max = y_m.min(), y_m.max()
    extent = [x_min, x_max, y_min, y_max]
    
    # 创建自定义地形色彩映射
    terrain_colors = ['#2E8B57', '#32CD32', '#ADFF2F', '#FFFF00', '#FFA500', '#FF6347', '#8B4513', '#FFFFFF']
    terrain_cmap = LinearSegmentedColormap.from_list('terrain_custom', terrain_colors, N=256)
    
    # 显示地形
    terrain_im = ax.imshow(dem_data, extent=extent, origin='lower', cmap=terrain_cmap, alpha=0.7)
    plt.colorbar(terrain_im, ax=ax, label='Elevation (m)', shrink=0.6)
    
    # 专业配色方案（用于图例）
    professional_colors = [
        '#E64B35', '#4DBBD5', '#00A087', '#3C5488', '#F39B7F', 
        '#8491B4', '#91D1C2', '#DC0000', '#7E6148', '#B09C85'
    ]
    
    # 高对比度配色方案
    high_contrast_colors = [
        '#FF0000',  '#0000FF',  '#00FF00',  '#FF8000',  '#8000FF',
        '#FF0080',  '#00FFFF',  '#FFFF00',  '#800000',  '#000080'
    ]
    
    # 确保有足够的颜色
    while len(high_contrast_colors) < len(uav_results):
        high_contrast_colors.extend(high_contrast_colors)
    
    # 定义线型映射（用于区分段类型）
    linestyle_mapping = {
        'primitive': '-',     # 基元段：实线
        'connection': '--',   # 连接段：虚线
        'depot': '-'          # depot段：实线
    }
    
    # 绘制每架无人机的路径
    for i, uav_result in enumerate(uav_results):
        path = uav_result['path']
        color = high_contrast_colors[i % len(high_contrast_colors)]
        uav_id = uav_result['uav_id']
        segment_info = uav_result.get('segment_info', ['primitive'] * len(path))
        
        # 分段绘制不同线型
        pt_idx = 0
        while pt_idx < len(path):
            current_type = segment_info[pt_idx] if pt_idx < len(segment_info) else 'primitive'
            linestyle = linestyle_mapping.get(current_type, '-')
            
            # 找到相同类型的连续段
            end_idx = pt_idx + 1
            while end_idx < len(path) and end_idx < len(segment_info) and segment_info[end_idx] == current_type:
                end_idx += 1
            
            # 绘制当前类型的段
            segment_path = path[pt_idx:end_idx+1] if end_idx < len(path) else path[pt_idx:]
            alpha = 0.9 if current_type == 'primitive' else 0.6
            linewidth = 4 if current_type == 'primitive' else 3
            
            # 不在绘制时添加label，稍后统一创建UAV图例（Y轴翻转）
            ax.plot(segment_path[:, 0], y_max - segment_path[:, 1], color=color, 
                   linewidth=linewidth, alpha=alpha, linestyle=linestyle, 
                   zorder=10)
            
            pt_idx = end_idx
        
        # ✅ 只标记起终点（不添加label，已在图例中统一添加）（Y轴翻转）
        ax.scatter(path[0, 0], y_max - path[0, 1], color='red', s=250, marker='*', 
                   edgecolor='white', linewidth=3, alpha=1.0, zorder=15)
        ax.scatter(path[-1, 0], y_max - path[-1, 1], color='red', s=250, marker='*', 
                   edgecolor='black', linewidth=3, alpha=1.0, zorder=15)
    
    ax.set_title(f'{area_id} - Clustering+TSP ({method_name}) (2D View)', 
                 fontsize=20, fontweight='bold', pad=20)
    ax.set_xlabel('X (m)', fontsize=18)
    ax.set_ylabel('Y (m)', fontsize=18)
    
    # 创建UAV图例（统一使用实线）
    from matplotlib.lines import Line2D
    uav_legend_handles = [
        Line2D([0], [0], color=professional_colors[i % len(professional_colors)], 
               linewidth=3, linestyle='-', label=f"UAV {i+1}")
        for i in range(len(uav_results))
    ]
    # 添加起终点标记
    uav_legend_handles.extend([
        Line2D([0], [0], marker='*', color='w', markerfacecolor='red', markersize=12, 
               markeredgecolor='white', markeredgewidth=2, linestyle='', label='Start'),
        Line2D([0], [0], marker='*', color='w', markerfacecolor='red', markersize=12, 
               markeredgecolor='black', markeredgewidth=2, linestyle='', label='End')
    ])
    
    uav_legend = ax.legend(handles=uav_legend_handles, bbox_to_anchor=(1.25, 1), 
                          loc='upper left', frameon=True, fancybox=True, shadow=True, fontsize=16)
    uav_legend.get_frame().set_facecolor('white')
    uav_legend.get_frame().set_alpha(0.9)
    
    # 添加线型图例
    linestyle_legend = [
        Line2D([0], [0], color='black', linewidth=2, linestyle='-', label='Primitive (Solid)'),
        Line2D([0], [0], color='black', linewidth=2, linestyle='--', label='Connection (Dashed)')
    ]
    linestyle_legend_obj = ax.legend(handles=linestyle_legend, bbox_to_anchor=(1.25, 0.3), 
                                     loc='upper left', fontsize=12, title='Path Types')
    ax.add_artist(uav_legend)  # 保留UAV图例
    
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"   [OK] 2D visualization saved: {output_path}")

def create_clustering_tsp_3d_visualization(area_id: str, dem_data: np.ndarray, x_m: np.ndarray, y_m: np.ndarray,
                                           uav_results: List[Dict], output_path: str, method_name: str):
    """为Clustering+TSP结果创建3D可视化"""
    print(f"   [VIZ] Creating 3D visualization...")
    
    # 设置Times New Roman字体和更大字体
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['font.size'] = 16
    plt.rcParams['axes.titlesize'] = 20
    plt.rcParams['axes.labelsize'] = 18
    
    # 创建3D图形
    fig = plt.figure(figsize=(12, 10), dpi=300)
    ax = fig.add_subplot(111, projection='3d')
    
    # 计算地形范围
    x_min, x_max = x_m.min(), x_m.max()
    y_min, y_max = y_m.min(), y_m.max()
    
    # 创建自定义地形色彩映射
    terrain_colors = ['#2E8B57', '#32CD32', '#ADFF2F', '#FFFF00', '#FFA500', '#FF6347', '#8B4513', '#FFFFFF']
    terrain_cmap = LinearSegmentedColormap.from_list('terrain_custom', terrain_colors, N=256)
    
    # 创建地形网格
    x_grid = np.linspace(x_min, x_max, dem_data.shape[1])
    y_grid = np.linspace(y_min, y_max, dem_data.shape[0])
    X, Y = np.meshgrid(x_grid, y_grid, indexing='xy')
    
    # 显示地形
    ax.plot_surface(X, Y, dem_data, cmap=terrain_cmap, alpha=0.4, 
                     linewidth=0, antialiased=True, rasterized=True)
    
    # 专业配色方案（用于图例）
    professional_colors = [
        '#E64B35', '#4DBBD5', '#00A087', '#3C5488', '#F39B7F', 
        '#8491B4', '#91D1C2', '#DC0000', '#7E6148', '#B09C85'
    ]
    
    # 高对比度配色方案
    high_contrast_colors = [
        '#FF0000',  '#0000FF',  '#00FF00',  '#FF8000',  '#8000FF',
        '#FF0080',  '#00FFFF',  '#FFFF00',  '#800000',  '#000080'
    ]
    
    # 定义线型映射（用于区分段类型）
    linestyle_mapping = {
        'primitive': '-',     # 基元段：实线
        'connection': '--',   # 连接段：虚线
        'depot': '-'          # depot段：实线
    }
    
    # 绘制每架无人机的3D路径
    for i, uav_result in enumerate(uav_results):
        path = uav_result['path']
        color = high_contrast_colors[i % len(high_contrast_colors)]
        uav_id = uav_result['uav_id']
        segment_info = uav_result.get('segment_info', ['primitive'] * len(path))
        
        # 翻转Y坐标以匹配地形方向
        y_flipped = y_max + y_min - path[:, 1]
        
        # 分段绘制不同线型
        pt_idx = 0
        while pt_idx < len(path):
            current_type = segment_info[pt_idx] if pt_idx < len(segment_info) else 'primitive'
            linestyle = linestyle_mapping.get(current_type, '-')
            
            # 找到相同类型的连续段
            end_idx = pt_idx + 1
            while end_idx < len(path) and end_idx < len(segment_info) and segment_info[end_idx] == current_type:
                end_idx += 1
            
            # 绘制当前类型的3D段
            segment_path = path[pt_idx:end_idx+1] if end_idx < len(path) else path[pt_idx:]
            segment_y_flipped = y_max + y_min - segment_path[:, 1]
            alpha = 0.9 if current_type == 'primitive' else 0.6
            linewidth = 6 if current_type == 'primitive' else 4
            
            # 不在绘制时添加label，稍后统一创建UAV图例
            ax.plot(segment_path[:, 0], segment_y_flipped, segment_path[:, 2], 
                   color=color, linewidth=linewidth, alpha=alpha, linestyle=linestyle, 
                   zorder=10)
            
            pt_idx = end_idx
        
        # ✅ 只标记起终点
        y_start_flipped = y_max + y_min - path[0, 1]
        ax.scatter(path[0, 0], y_start_flipped, path[0, 2], color='red', s=400, marker='*', 
                   edgecolor='white', linewidth=4, alpha=1.0, zorder=15)
        y_end_flipped = y_max + y_min - path[-1, 1]
        ax.scatter(path[-1, 0], y_end_flipped, path[-1, 2], color='red', s=400, marker='*',
                   edgecolor='white', linewidth=4, alpha=1.0, zorder=15)
    
    ax.set_title(f'{area_id} - Clustering+TSP ({method_name}) (3D View)', 
                 fontsize=20, fontweight='bold', pad=20)
    ax.set_xlabel('X (m)', fontsize=18)
    ax.set_ylabel('Y (m)', fontsize=18)
    ax.set_zlabel('Z (m)', fontsize=18)
    
    # 设置视角
    ax.view_init(elev=30, azim=45)
    
    # 设置视图范围
    ax.set_xlim([x_min, x_max])
    ax.set_ylim([y_min, y_max])
    ax.set_zlim([np.min(dem_data), np.max(dem_data) + 200])
    
    # 优化3D视图样式
    ax.grid(True, alpha=0.2)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor('gray')
    ax.yaxis.pane.set_edgecolor('gray')
    ax.zaxis.pane.set_edgecolor('gray')
    ax.xaxis.pane.set_alpha(0.1)
    ax.yaxis.pane.set_alpha(0.1)
    ax.zaxis.pane.set_alpha(0.1)
    
    # 创建UAV图例（统一使用实线）
    from matplotlib.lines import Line2D
    uav_legend_handles = [
        Line2D([0], [0], color=professional_colors[i % len(professional_colors)], 
               linewidth=3, linestyle='-', label=f"UAV {i+1}")
        for i in range(len(uav_results))
    ]
    # 添加起终点标记
    uav_legend_handles.extend([
        Line2D([0], [0], marker='*', color='w', markerfacecolor='red', markersize=12, 
               markeredgecolor='white', markeredgewidth=2, linestyle='', label='Start/End')
    ])
    
    uav_legend = ax.legend(handles=uav_legend_handles, loc='upper left', bbox_to_anchor=(0, 1), 
                          fontsize=16, frameon=True, fancybox=True, shadow=True)
    
    # 添加线型图例
    linestyle_legend = [
        Line2D([0], [0], color='black', linewidth=2, linestyle='-', label='Primitive (Solid)'),
        Line2D([0], [0], color='black', linewidth=2, linestyle='--', label='Connection (Dashed)')
    ]
    linestyle_legend_obj = ax.legend(handles=linestyle_legend, bbox_to_anchor=(1, 0.85), 
                                     loc='upper right', fontsize=12, title='Path Types')
    ax.add_artist(uav_legend)  # 保留UAV图例
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"   [OK] 3D visualization saved: {output_path}")

def main():
    parser = argparse.ArgumentParser(description='Clustering-Then-TSP Method')
    parser.add_argument('--method', type=str, choices=['genetic', 'equal_count', 'all'], 
                       default='equal_count', help='Clustering method to use (默认: equal_count 等数量分割)')
    parser.add_argument('--area-id', type=str, default=None, 
                       help='Specific area ID (if None, process all areas)')
    parser.add_argument('--task-areas-dir', type=str, default='task_areas',
                       help='Task areas directory')
    parser.add_argument('--output-dir', type=str, default='clustering_tsp_results',
                       help='Output directory')
    parser.add_argument('--time-limit', type=int, default=20,
                       help='TSP time limit per cluster (seconds)')
    
    args = parser.parse_args()
    
    planner = ClusteringThenTSP()
    
    # 确定要处理的方法
    if args.method == 'all':
        methods = ['genetic', 'equal_count']
    else:
        methods = [args.method]
    
    # 确定要处理的区域
    if args.area_id:
        areas = [args.area_id]
    else:
        # 自动发现所有区域（从equal_count聚类结果中）
        equal_count_dir = os.path.join("clustered_path_primitives", "equal_count")
        if os.path.exists(equal_count_dir):
            # 查找所有子目录
            areas = sorted([d for d in os.listdir(equal_count_dir) 
                          if os.path.isdir(os.path.join(equal_count_dir, d))])
        else:
            print("[ERROR] clustered_path_primitives/equal_count/ directory not found")
            print("[HINT] Please run: python 06_intelligent_clustering_optimizer.py first")
            return
    
    print(f"\n[Config]")
    print(f"  Methods: {methods}")
    print(f"  Areas: {len(areas)}")
    print(f"  Time limit: {args.time_limit}s per cluster")
    
    # 处理所有组合
    for method in methods:
        for area in areas:
            try:
                planner.process_clustering_method(
                    method, area, args.task_areas_dir, 
                    args.output_dir, args.time_limit
                )
            except Exception as e:
                print(f"[ERROR] Failed for {method}/{area}: {e}")
                import traceback
                traceback.print_exc()

if __name__ == '__main__':
    main()

