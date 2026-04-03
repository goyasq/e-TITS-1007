#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
11_baseline_b3_grid_kmeans.py: Baseline B3 -- grid waypoints + K-Means clustering.
Generates a regular 37.2m-spaced waypoint grid over the terrain, then applies
2D K-Means clustering to partition waypoints into K groups. Same grid input as B2
but with K-Means instead of altitude-based clustering. Enables fair comparison
between CAPG primitives and grid waypoints under identical clustering logic.
See README.md for overall project structure and pipeline execution order.
"""

"""
11_baseline_b3_grid_kmeans.py: Baseline B3 - Generates waypoints on a regular 37.2m grid and clusters them using standard K-means on spatial centroids. Each cluster is assigned to one UAV. Demonstrates a conventional spatial clustering strategy on grid waypoints as a comparison to the proposed contour-based and multi-objective clustering methods.

See README.md for overall project structure and pipeline execution order.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.mplot3d import Axes3D
import time
import argparse
from sklearn.cluster import KMeans
from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp
from uav_energy_model import UAVEnergyModel

# Parse command line arguments
parser = argparse.ArgumentParser(description='方形网格K-means聚类TSP规划')
parser.add_argument('--no-visualization', action='store_true', help='禁用可视化')
parser.add_argument('--task_id', type=str, default=None, help='指定任务区域ID')
parser.add_argument('--num_clusters', type=int, default=5, help='无人机数量/簇数')
parser.add_argument('--time_limit', type=int, default=60, help='TSP时间限制（秒）')
args = parser.parse_args()

# DJI M300 RTK参数
horizontal_fov = 84
vertical_fov = 56
flight_height = 50
overlap_ratio = 0.3

# 计算对称化覆盖
cover_width = 2 * flight_height * np.tan(np.radians(horizontal_fov/2))
cover_length = 2 * flight_height * np.tan(np.radians(vertical_fov/2))
min_coverage = min(cover_width, cover_length)
symmetric_half_size = min_coverage / 2
grid_spacing = min_coverage * (1 - overlap_ratio)

print("="*80)
print("方形网格K-means聚类规划 (Baseline B3)")
print("="*80)
print(f"聚类策略: K-means空间聚类在网格点上")
print(f"对比B2: 展示不同聚类算法（K-means vs 高度聚类）的影响")
print("="*80)

# 初始化能量模型
energy_model = UAVEnergyModel()

def query_elevation(points_2d, dem_data, x_meters, y_meters):
    """查询点的地形高度"""
    points_3d = []
    for p in points_2d:
        px, py = p[0], p[1]
        i_dem = np.argmin(np.abs(y_meters[:, 0] - py))
        j_dem = np.argmin(np.abs(x_meters[0, :] - px))
        terrain_z = dem_data[i_dem, j_dem]
        if np.isnan(terrain_z):
            terrain_z = np.nanmean(dem_data)
        flight_z = terrain_z + flight_height
        points_3d.append([px, py, flight_z])
    return np.array(points_3d)

def kmeans_spatial_clustering(grid_points_3d, k, seed=42):
    """
    基于K-means的空间聚类（只用x,y坐标）
    
    策略：
    1. 提取网格点的2D坐标（x, y）
    2. 应用标准K-means聚类
    3. 返回聚类标签
    
    这是标准的空间聚类基线，对比B2的高度聚类
    """
    print(f"\n  使用K-means空间聚类...")
    
    n = len(grid_points_3d)
    
    # 提取2D坐标（只用x, y，忽略z）
    points_2d = grid_points_3d[:, :2]
    
    # K-means聚类
    kmeans = KMeans(
        n_clusters=k,
        random_state=seed,
        n_init=10,
        max_iter=300
    )
    labels = kmeans.fit_predict(points_2d)
    
    print(f"  总点数: {n}, 簇数: {k}")
    print(f"  K-means收敛于{kmeans.n_iter_}次迭代")
    print(f"  Inertia: {kmeans.inertia_:.0f}")
    
    # 统计每个簇的信息
    for i in range(k):
        cluster_indices = np.where(labels == i)[0]
        cluster_points = grid_points_3d[cluster_indices]
        
        cluster_altitudes = cluster_points[:, 2]
        min_alt = cluster_altitudes.min()
        max_alt = cluster_altitudes.max()
        avg_alt = cluster_altitudes.mean()
        
        # 计算簇的空间范围
        x_range = cluster_points[:, 0].max() - cluster_points[:, 0].min()
        y_range = cluster_points[:, 1].max() - cluster_points[:, 1].min()
        
        print(f"    簇 {i+1}: {len(cluster_indices)}个点, "
              f"海拔 {min_alt:.1f}m-{max_alt:.1f}m (avg {avg_alt:.1f}m), "
              f"范围 {x_range:.0f}×{y_range:.0f}m")
    
    final_sizes = np.bincount(labels, minlength=k)
    print(f"  最终簇大小: {final_sizes[:k]}")
    
    # K-means不需要split_points，返回None以保持接口兼容
    return labels, None

def calculate_coverage_around_point(point_x, point_y, dem_data, x_meters, y_meters, x_resolution, y_resolution):
    """计算单点覆盖（使用对称化）"""
    point_i = np.argmin(np.abs(y_meters[:, 0] - point_y))
    point_j = np.argmin(np.abs(x_meters[0, :] - point_x))
    
    temp_mask = np.zeros(dem_data.shape, dtype=bool)
    half_width = symmetric_half_size
    half_length = symmetric_half_size
    
    search_radius = np.sqrt(half_width**2 + half_length**2)
    search_radius_pixels_x = int(search_radius / x_resolution) + 2
    search_radius_pixels_y = int(search_radius / y_resolution) + 2
    
    i_min = max(0, point_i - search_radius_pixels_y)
    i_max = min(dem_data.shape[0], point_i + search_radius_pixels_y + 1)
    j_min = max(0, point_j - search_radius_pixels_x)
    j_max = min(dem_data.shape[1], point_j + search_radius_pixels_x + 1)
    
    y_coords_window = y_meters[i_min:i_max, j_min:j_max]
    x_coords_window = x_meters[i_min:i_max, j_min:j_max]
    
    dx_matrix = x_coords_window - point_x
    dy_matrix = y_coords_window - point_y
    
    covered_pixels_in_window = (np.abs(dx_matrix) <= half_width) & (np.abs(dy_matrix) <= half_length)
    temp_mask[i_min:i_max, j_min:j_max][covered_pixels_in_window] = True
    
    return temp_mask

def interpolate_path_with_terrain(point_a, point_b, dem_data, x_meters, y_meters, flight_height):
    """
    在两点间插值并采样地形，生成完整路径
    
    关键：地形高度 + AGL，并保证不低于端点连线高度
    """
    # 计算两点间距离
    dist = np.linalg.norm(point_b[:2] - point_a[:2])
    
    # 如果距离很近，直接返回两点
    if dist < 1.0:
        return np.array([point_a, point_b])
    
    # 插值点数：每5米一个点（密集采样）
    num_samples = max(3, int(dist / 5.0))
    
    # 在XY平面插值
    t = np.linspace(0, 1, num_samples)
    x_interp = point_a[0] + t * (point_b[0] - point_a[0])
    y_interp = point_a[1] + t * (point_b[1] - point_a[1])
    
    # 查询每个点的地形高度并加上AGL
    path_points = []
    for idx, (x, y) in enumerate(zip(x_interp, y_interp)):
        # 查询地形高度
        i_dem = np.argmin(np.abs(y_meters[:, 0] - y))
        j_dem = np.argmin(np.abs(x_meters[0, :] - x))
        terrain_z = dem_data[i_dem, j_dem]
        
        if np.isnan(terrain_z):
            terrain_z = np.nanmean(dem_data)
        # 端点连线高度
        t = idx / (len(x_interp) - 1) if len(x_interp) > 1 else 0.0
        linear_z = point_a[2] + t * (point_b[2] - point_a[2])
        
        # 地形高度 + AGL 与 端点连线高度 取最大
        flight_z = max(terrain_z + flight_height, linear_z)
        path_points.append([x, y, flight_z])
    
    return np.array(path_points)

def solve_tsp_ortools(points_3d, energy_model, dem_data, x_meters, y_meters, flight_height):
    """使用OR-Tools求解TSP（带地形采样）"""
    n = len(points_3d)
    
    # 计算能量矩阵（使用地形采样）
    energy_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                # 插值采样地形
                path_segment = interpolate_path_with_terrain(
                    points_3d[i], points_3d[j], 
                    dem_data, x_meters, y_meters, flight_height
                )
                # 使用采样后的路径计算能量
                energy_matrix[i, j] = energy_model.calculate_path_energy(path_segment)['E_total']
    
    # 整型缩放
    scale_factor = 100.0
    energy_matrix_int = (energy_matrix * scale_factor).astype(np.int64)
    
    # TSP模型
    manager = pywrapcp.RoutingIndexManager(n, 1, 0)
    routing = pywrapcp.RoutingModel(manager)
    
    def distance_callback(from_index, to_index):
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return int(energy_matrix_int[from_node, to_node])
    
    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)
    
    # 求解参数
    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    search_parameters.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    
    try:
        from google.protobuf import duration_pb2
        search_parameters.time_limit.CopyFrom(duration_pb2.Duration(seconds=args.time_limit))
    except:
        search_parameters.time_limit_ms = args.time_limit * 1000
    
    # 求解
    solution = routing.SolveWithParameters(search_parameters)
    
    if solution:
        # 提取路径
        index = routing.Start(0)
        route = []
        while not routing.IsEnd(index):
            route.append(manager.IndexToNode(index))
            index = solution.Value(routing.NextVar(index))
        route.append(manager.IndexToNode(routing.End(0)))
        
        tsp_path = points_3d[route]
        
        # 计算能量
        path_energy = 0
        for i in range(len(route) - 1):
            path_energy += energy_matrix[route[i], route[i+1]]
        
        return tsp_path, path_energy
    
    return None, float('inf')

# 主程序
task_areas_dir = 'task_areas'
output_base_dir = 'results/b3_grid_kmeans'
os.makedirs(output_base_dir, exist_ok=True)

# 获取任务区域列表
if args.task_id:
    task_area_files = [args.task_id]
else:
    task_area_files = sorted(list(set([f.replace('_dem.npy', '') 
                             for f in os.listdir(task_areas_dir) 
                             if f.endswith('_dem.npy')])))

print(f"\n找到 {len(task_area_files)} 个任务区域")

# 专业配色
professional_colors = [
    '#C0392B',  # 石榴红
    '#2980B9',  # 钴蓝色
    '#27AE60',  # 翡翠绿
    '#8E44AD',  # 紫水晶
    '#34495E',  # 深灰蓝
]

for task_area_id in task_area_files:
    print(f"\n{'='*80}")
    print(f"处理任务区域: {task_area_id}")
    print(f"{'='*80}")
    task_start_time = time.time()
    
    # 加载DEM数据
    dem_file = os.path.join(task_areas_dir, f'{task_area_id}_dem.npy')
    x_meters_file = os.path.join(task_areas_dir, f'{task_area_id}_x_meters.npy')
    y_meters_file = os.path.join(task_areas_dir, f'{task_area_id}_y_meters.npy')
    
    if not all(os.path.exists(f) for f in [dem_file, x_meters_file, y_meters_file]):
        print(f"错误：找不到必需的文件")
        continue
    
    dem_data = np.load(dem_file)
    x_meters = np.load(x_meters_file)
    y_meters = np.load(y_meters_file)
    
    task_mask = np.ones(dem_data.shape, dtype=bool)
    nan_mask = np.isnan(dem_data)
    task_mask[nan_mask] = False
    
    x_resolution = np.abs(x_meters[0, 1] - x_meters[0, 0])
    y_resolution = np.abs(y_meters[1, 0] - y_meters[0, 0])
    
    task_min_x = x_meters.min()
    task_max_x = x_meters.max()
    task_min_y = y_meters.min()
    task_max_y = y_meters.max()
    
    print(f"任务区域范围: X=[{task_min_x:.1f}, {task_max_x:.1f}], Y=[{task_min_y:.1f}, {task_max_y:.1f}]")
    print(f"海拔范围: {np.nanmin(dem_data):.1f}m - {np.nanmax(dem_data):.1f}m")
    
    # 生成网格点
    x_start = task_min_x + grid_spacing / 2
    x_end = task_max_x - grid_spacing / 2 + grid_spacing * 0.1
    y_start = task_min_y + grid_spacing / 2
    y_end = task_max_y - grid_spacing / 2 + grid_spacing * 0.1
    
    x_grid = np.arange(x_start, x_end, grid_spacing)
    y_grid = np.arange(y_start, y_end, grid_spacing)
    xx, yy = np.meshgrid(x_grid, y_grid)
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])
    
    grid_points_3d_raw = query_elevation(grid_points, dem_data, x_meters, y_meters)
    
    # Depot
    depot_x, depot_y = task_min_x, task_min_y
    depot_terrain_z = dem_data[np.argmin(np.abs(y_meters[:, 0] - depot_y)), 
                                np.argmin(np.abs(x_meters[0, :] - depot_x))]
    if np.isnan(depot_terrain_z):
        depot_terrain_z = np.nanmean(dem_data)
    depot_z = depot_terrain_z + flight_height
    depot_point = np.array([depot_x, depot_y, depot_z])
    
    grid_points_3d = np.vstack([depot_point, grid_points_3d_raw])
    
    print(f"生成网格点: {len(grid_points_3d_raw)}个")
    
    # 海拔聚类（排除depot）
    points_for_clustering = grid_points_3d[1:]
    cluster_labels, split_points = kmeans_spatial_clustering(points_for_clustering, args.num_clusters, seed=42)
    
    # 保存聚类结果
    task_output_dir = os.path.join(output_base_dir, task_area_id)
    os.makedirs(task_output_dir, exist_ok=True)
    
    cluster_dir = os.path.join(task_output_dir, 'clustering')
    os.makedirs(cluster_dir, exist_ok=True)
    
    cluster_labels_full = np.concatenate([np.array([-1]), cluster_labels])
    np.save(os.path.join(cluster_dir, 'labels.npy'), cluster_labels_full)
    if split_points is not None:
        np.save(os.path.join(cluster_dir, 'split_points.npy'), split_points)
    else:
        np.save(os.path.join(cluster_dir, 'split_points.npy'), np.array([]))  # 保存空数组
    
    # 每个簇运行TSP
    print(f"\n运行每个簇的TSP...")
    cluster_paths = []
    cluster_energies = []
    total_energy = 0
    max_cluster_energy = 0
    
    for k in range(args.num_clusters):
        cluster_indices = np.where(cluster_labels == k)[0] + 1  # +1因为depot在索引0
        
        if len(cluster_indices) == 0:
            continue
        
        # 包含depot的簇点
        cluster_points_with_depot = np.vstack([depot_point, grid_points_3d[cluster_indices]])
        
        print(f"  簇 {k+1}: {len(cluster_indices)}个点...")
        tsp_path, cluster_energy = solve_tsp_ortools(
            cluster_points_with_depot, energy_model, 
            dem_data, x_meters, y_meters, flight_height
        )
        
        if tsp_path is not None:
            cluster_paths.append((k, tsp_path))
            cluster_energies.append(cluster_energy)
            total_energy += cluster_energy
            max_cluster_energy = max(max_cluster_energy, cluster_energy)
            print(f"    能量: {cluster_energy:.0f}J")
    
    print(f"\n总能量: {total_energy:.0f}J")
    print(f"最大簇能量: {max_cluster_energy:.0f}J")
    
    # 计算覆盖率
    print(f"\n计算覆盖率...")
    coverage_mask = np.zeros_like(dem_data, dtype=bool)
    
    for k, path in cluster_paths:
        for point in path[1:-1]:  # 排除起终点depot
            px, py = point[0], point[1]
            point_coverage = calculate_coverage_around_point(
                px, py, dem_data, x_meters, y_meters, x_resolution, y_resolution
            )
            coverage_mask = np.logical_or(coverage_mask, point_coverage)
    
    coverage_percent = 100.0 * np.sum(coverage_mask & task_mask) / np.sum(task_mask)
    print(f"最终覆盖率: {coverage_percent:.2f}%")
    
    # 保存结果
    for k, path in cluster_paths:
        path_file = os.path.join(task_output_dir, f'cluster_{k+1}_path.npy')
        np.save(path_file, path)
    
    # 保存摘要
    _ce = cluster_energies
    _max_e = float(max_cluster_energy)
    _min_e = float(np.min(_ce)) if len(_ce) > 0 else 0.0
    _mean_e = float(np.mean(_ce)) if len(_ce) > 0 else 0.0
    _std_e = float(np.std(_ce)) if len(_ce) > 0 else 0.0
    _planning_time = time.time() - task_start_time
    summary = {
        'task_id': task_area_id,
        'method': 'b3_grid_kmeans',
        'source_stage': 'baseline',
        'num_uavs': args.num_clusters,
        'clustering_method': 'altitude_based_equal_count',
        'total_waypoints': len(grid_points_3d) - 1,
        'coverage_percent': coverage_percent,
        'total_energy': int(total_energy),
        'total_energy_MJ': total_energy / 1e6,
        'max_uav_energy': _max_e,
        'max_uav_energy_MJ': _max_e / 1e6,
        'min_uav_energy': _min_e,
        'energy_std': _std_e,
        'balance_cv': _std_e / _mean_e if _mean_e > 0 else 0.0,
        'balance_maxmin': _max_e / _min_e if _min_e > 0 else 0.0,
        'energy_balance_ratio': (_max_e - _min_e) / _max_e if _max_e > 0 else 0.0,
        'cluster_energies': [int(float(e)) for e in _ce],
        'planning_time_sec': _planning_time,
        'split_points': split_points.tolist() if isinstance(split_points, np.ndarray) else split_points
    }
    np.save(os.path.join(task_output_dir, 'summary.npy'), summary)
    
    # Also save as JSON for compatibility with visualization scripts
    import json
    with open(os.path.join(task_output_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    
    # 生成摘要文本
    with open(os.path.join(task_output_dir, 'summary.txt'), 'w', encoding='utf-8') as f:
        f.write(f"任务区域: {task_area_id}\n")
        f.write(f"聚类方法: 海拔聚类（等数量分割）\n")
        f.write(f"簇数: {args.num_clusters}\n")
        f.write(f"总航点数: {len(grid_points_3d) - 1}\n")
        f.write(f"覆盖率: {coverage_percent:.2f}%\n")
        f.write(f"总能量消耗: {total_energy:.0f}J\n")
        f.write(f"最大簇能量: {max_cluster_energy:.0f}J\n")
        if split_points is not None:
            f.write(f"\n海拔分层:\n")
            for i, sp in enumerate(split_points):
                f.write(f"  分割点 {i+1}: {sp:.1f}m\n")
        else:
            f.write(f"\n聚类方法: K-means空间聚类（无海拔分割点）\n")
    
    # 生成可视化（类似05脚本）
    if not args.no_visualization:
        print(f"\n生成可视化...")
        
        # 设置字体
        plt.rcParams['font.family'] = 'Times New Roman'
        plt.rcParams['font.size'] = 14
        
        # 创建2D+3D组合图
        fig = plt.figure(figsize=(20, 10))
        
        # 2D可视化
        ax2d = fig.add_subplot(121)
        
        # 地形
        terrain_cmap = LinearSegmentedColormap.from_list('terrain', 
            ['#2E7D32', '#66BB6A', '#FDD835', '#FB8C00', '#D84315'])
        extent = [x_meters.min(), x_meters.max(), y_meters.min(), y_meters.max()]
        terrain_im = ax2d.imshow(dem_data, extent=extent, origin='lower', cmap=terrain_cmap, alpha=0.7)
        plt.colorbar(terrain_im, ax=ax2d, label='Elevation (m)', shrink=0.6)
        
        # Y轴翻转参数
        y_min_plot, y_max_plot = y_meters.min(), y_meters.max()
        
        # 绘制每个簇的路径
        for k, path in cluster_paths:
            color = professional_colors[k % len(professional_colors)]
            path_y_flipped = y_max_plot + y_min_plot - path[:, 1]
            ax2d.plot(path[:, 0], path_y_flipped, color=color, linewidth=2.0, 
                     label=f"UAV {k+1}", zorder=10)
        
        # Depot
        depot_y_flipped = y_max_plot + y_min_plot - depot_point[1]
        ax2d.scatter([depot_point[0]], [depot_y_flipped], c='red', s=200, 
                    marker='*', edgecolors='white', linewidths=2, label='Depot', zorder=15)
        
        ax2d.set_xlabel('X (m)', fontsize=14)
        ax2d.set_ylabel('Y (m)', fontsize=14)
        ax2d.set_title(f'{task_area_id} - Altitude Clustering (2D)\nCoverage: {coverage_percent:.1f}%', 
                      fontsize=16, fontweight='bold')
        ax2d.legend(loc='best', fontsize=10)
        ax2d.grid(True, alpha=0.3)
        
        # 3D可视化
        ax3d = fig.add_subplot(122, projection='3d')
        
        # 地形表面
        X_mesh, Y_mesh = np.meshgrid(x_meters[0, :], y_meters[:, 0])
        surf = ax3d.plot_surface(X_mesh, Y_mesh, dem_data, cmap=terrain_cmap, 
                                alpha=0.3, linewidth=0)
        
        # 绘制每个簇的路径
        for k, path in cluster_paths:
            color = professional_colors[k % len(professional_colors)]
            ax3d.plot(path[:, 0], path[:, 1], path[:, 2], color=color, 
                     linewidth=2.0, label=f"UAV {k+1}", zorder=10)
        
        # Depot
        ax3d.scatter([depot_point[0]], [depot_point[1]], [depot_point[2]], 
                    c='red', s=200, marker='*', edgecolors='white', linewidths=2, 
                    label='Depot', zorder=15)
        
        ax3d.set_xlabel('X (m)', fontsize=12)
        ax3d.set_ylabel('Y (m)', fontsize=12)
        ax3d.set_zlabel('Altitude (m)', fontsize=12)
        ax3d.set_title(f'{task_area_id} - Altitude Clustering (3D)', 
                      fontsize=16, fontweight='bold')
        ax3d.legend(loc='best', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(os.path.join(task_output_dir, 'kmeans_clustering_overview.png'), dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"可视化已保存: altitude_clustering_overview.png")
    
    print(f"\n任务区域 {task_area_id} 完成！")
    print(f"结果保存至: {task_output_dir}")

print(f"\n{'='*80}")
print(f"所有任务区域处理完成！")
print(f"结果保存至: {output_base_dir}")
print(f"{'='*80}")

