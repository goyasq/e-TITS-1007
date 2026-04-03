#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
primitive_tsp_planner.py: TSP path planner wrapper that combines clustering output
with TSP routing to generate full 3D UAV routes. Supports both OR-Tools and 2-opt
solver backends. For each UAV cluster: builds cost matrix from primitives and
connectors, runs TSP solver, reconstructs full 3D path by concatenating depot
takeoff, connector segments, and primitive traversals.
See README.md for overall project structure and pipeline execution order.
"""

"""
primitive_tsp_planner.py: TSP path planner that wraps both OR-Tools exact solver and 2-opt heuristic for clustered path primitives. Orchestrates the complete routing pipeline by loading clustered primitives, computing terrain-sampled energy costs between primitives, solving the TSP for each UAV cluster, and generating complete 3D flight routes including vertical takeoff and approach segments.

See README.md for overall project structure and pipeline execution order.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
import glob
from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp
import time
import argparse
import shutil
import json
from typing import List, Dict, Tuple, Any

from uav_energy_model import UAVEnergyModel

# --- Script Constants ---
EFFECTIVE_DELTA_Z_TOL = 5.0
INTER_PRIMITIVE_SAMPLE_STEP = 10.0
RELATIVE_FLIGHT_HEIGHT_FINAL_ADJUST = 50.0
LARGE_PENALTY_FOR_SKIPPING_PRIMITIVE = np.iinfo(np.int64).max // 1000 # Significantly larger penalty

# Parse command line arguments
parser = argparse.ArgumentParser(description="批量TSP路径规划器 - 处理所有任务区域的最优聚类结果")
parser.add_argument('--task_areas_dir', type=str, default='task_areas', help='任务区域DEM数据目录')
parser.add_argument('--clustering_dir', type=str, default='clustered_path_primitives', help='聚类结果目录')
parser.add_argument('--primitives_dir', type=str, default='optimized_path_primitives', help='优化后路径基元目录')
parser.add_argument('--output_dir', type=str, default='multi_area_tsp_results', help='输出目录')
parser.add_argument('--area_id', type=str, default=None, help='指定单个任务区域ID（可选）')

# --- Helper Functions ---

def discover_task_areas_with_clustering(clustering_dir: str) -> List[str]:
    """发现所有有聚类结果的任务区域"""
    print(f"🔍 从 {clustering_dir} 发现有聚类结果的任务区域...")
    
    if not os.path.exists(clustering_dir):
        print(f"❌ 聚类结果目录不存在: {clustering_dir}")
        return []
    
    available_areas = []
    
    for item in os.listdir(clustering_dir):
        item_path = os.path.join(clustering_dir, item)
        if os.path.isdir(item_path) and item.startswith('area_'):
            # 检查是否有最优结果文件
            best_results_file = os.path.join(item_path, f'{item}_best_clustering_results.json')
            if os.path.exists(best_results_file):
                available_areas.append(item)
                print(f"   ✅ 发现任务区域: {item}")
            else:
                print(f"   ⚠️  跳过任务区域 {item}: 缺少最优结果文件")
    
    print(f"📊 总共发现 {len(available_areas)} 个有聚类结果的任务区域")
    return sorted(available_areas)

def load_clustering_results(clustering_results_file):
    """加载聚类结果JSON文件"""
    print(f" 加载聚类结果: {clustering_results_file}")
    
    if not os.path.exists(clustering_results_file):
        raise FileNotFoundError(f"聚类结果文件不存在: {clustering_results_file}")
    
    with open(clustering_results_file, 'r', encoding='utf-8') as f:
        clustering_data = json.load(f)
    
    print(f"    加载成功共 {len(clustering_data['clusters'])} 个聚类")
    return clustering_data

def load_cluster_primitives(area_id, cluster_id, clustering_data, primitives_dir):
    """加载指定聚类的路径基元数据"""
    print(f" 加载聚类 {cluster_id} 的路径基元...")
    
    # 获取聚类信息
    if cluster_id >= len(clustering_data['clusters']):
        raise ValueError(f"聚类ID {cluster_id} 超出范围共有 {len(clustering_data['clusters'])} 个聚类")
    
    cluster_info = clustering_data['clusters'][cluster_id]
    primitive_ids = cluster_info['primitive_ids']
    
    print(f"   聚类 {cluster_id} 包含 {len(primitive_ids)} 个路径基元")
    print(f"   基元IDs: {primitive_ids[:10]}{'...' if len(primitive_ids) > 10 else ''}")
    
    # 加载优化后的路径基元数据
    area_primitives_dir = os.path.join(primitives_dir, area_id)
    optimized_file = os.path.join(area_primitives_dir, "optimized_path_primitives.npy")
    
    if not os.path.exists(optimized_file):
        print(f"    错误: 优化后路径基元文件不存在: {optimized_file}")
        return []
    
    try:
        # 加载优化后的路径基元数据
        optimized_data = np.load(optimized_file, allow_pickle=True).item()
        all_optimized_primitives = optimized_data['optimized_primitives']
        
        print(f"    成功加载优化文件，共 {len(all_optimized_primitives)} 个基元")
        
        # 根据聚类的primitive_ids提取对应的基元
        primitives_data = []
        
        for primitive_id in primitive_ids:
            if primitive_id < len(all_optimized_primitives):
                primitive_coords = all_optimized_primitives[primitive_id]
                
                # 确保是3D坐标
                if primitive_coords.shape[1] >= 3:
                    primitives_data.append({
                        'id': primitive_id,
                        'points': primitive_coords  # 已经是3D坐标 (N, 3)
                    })
                else:
                    print(f"    警告: 基元 {primitive_id} 坐标维度不足: {primitive_coords.shape}")
            else:
                print(f"    警告: 基元ID {primitive_id} 超出范围 (总数: {len(all_optimized_primitives)})")
        
        print(f"    成功加载 {len(primitives_data)} 个路径基元")
        return primitives_data
        
    except Exception as e:
        print(f"    错误: 加载优化基元数据失败: {e}")
        return []

def load_task_area_data(task_area_id, base_task_areas_dir='task_areas'):
    print(f"  Loading terrain data for task area: {task_area_id}...")
    dem_file = os.path.join(base_task_areas_dir, f'{task_area_id}_dem.npy')
    x_meters_file = os.path.join(base_task_areas_dir, f'{task_area_id}_x_meters.npy')
    y_meters_file = os.path.join(base_task_areas_dir, f'{task_area_id}_y_meters.npy')

    if not all(os.path.exists(f) for f in [dem_file, x_meters_file, y_meters_file]):
        print(f"  ERROR: Essential terrain data not found for {task_area_id}. Skipping.")
        return None, None, None, None

    dem_data = np.load(dem_file)
    x_meters = np.load(x_meters_file)
    y_meters = np.load(y_meters_file)
    
    min_x_coord = np.min(x_meters)
    min_y_coord = np.min(y_meters)
    
    depot_idx_r = np.argmin(np.abs(y_meters[:, 0] - min_y_coord))
    depot_idx_c = np.argmin(np.abs(x_meters[0, :] - min_x_coord))
    dem_depot_z = dem_data[depot_idx_r, depot_idx_c]
    
    if np.isnan(dem_depot_z):
        print("WARNING: DEM is NaN at min_x, min_y for depot. Using mean elevation of area.")
        valid_dem_mean = np.nanmean(dem_data)
        dem_depot_z = valid_dem_mean if not np.isnan(valid_dem_mean) else 0
        
    depot_base_z = np.round(dem_depot_z / EFFECTIVE_DELTA_Z_TOL) * EFFECTIVE_DELTA_Z_TOL
    depot_3d_location = np.array([min_x_coord, min_y_coord, depot_base_z])
    
    print(f"  Terrain data loaded: DEM shape {dem_data.shape}. Depot at {depot_3d_location}")
    return dem_data, x_meters, y_meters, depot_3d_location

def load_path_primitives(task_area_id, base_primitives_dir='path_primitives_diverse'):
    print(f"  Loading path primitives for task area: {task_area_id}...")
    primitives_dir = os.path.join(base_primitives_dir, task_area_id)
    
    # Try to load from the new format first
    primitive_data_file = os.path.join(primitives_dir, 'path_primitives.npy')
    if os.path.exists(primitive_data_file):
        try:
            data = np.load(primitive_data_file, allow_pickle=True).item()
            primitives = data['primitives']
            path_primitives_data = []
            for idx, prim in enumerate(primitives):
                path_primitives_data.append({
                    'id': idx,
                    'points': prim['points'],
                    'base_contour_elevation': prim['contour_elevation']
                })
            print(f"  Loaded {len(path_primitives_data)} primitives from new format.")
            return path_primitives_data
        except Exception as e:
            print(f"  Error loading from new format: {e}")
    
    # Fallback to individual primitive files
    primitive_files = sorted(glob.glob(os.path.join(primitives_dir, 'primitive_*.npy')))
    
    if not primitive_files:
        print(f"  WARNING: No path primitive files found in {primitives_dir} for {task_area_id}.")
        return []

    path_primitives_data = []
    for idx, f_path in enumerate(primitive_files):
        try:
            points = np.load(f_path)
            if len(points) >= 2:  # Only include primitives with at least 2 points
                path_primitives_data.append({
                    'id': idx, 
                    'points': points, 
                    'base_contour_elevation': points[0, 2]  # Use first point's Z as contour elevation
                })
        except Exception as e:
            print(f"  Error loading primitive file {f_path}: {e}")
    
    print(f"  Loaded {len(path_primitives_data)} physical primitives.")
    return path_primitives_data

def generate_tsp_nodes_from_primitives(physical_primitives, energy_model, depot_3d_location):
    print("  Generating TSP nodes from physical primitives...")
    tsp_nodes = []
    
    # Add depot node (index 0)
    tsp_nodes.append({
        'id': 0,
        'type': 'depot',
        'physical_primitive_id': -1, 
        'direction': None,
        'entry_point_3d': depot_3d_location,
        'exit_point_3d': depot_3d_location,
        'internal_points_3d_ordered': np.array([depot_3d_location]),
        'traversal_energy': 0.0
    })
    print(f"    TSP Node 0 (Depot): phys_id=-1, entry={depot_3d_location}, exit={depot_3d_location}")

    tsp_node_idx_counter = 1
    for p_prim in physical_primitives:
        if len(p_prim['points']) < 2:
            print(f"    Skipping physical primitive {p_prim['id']} as it has < 2 points.")
            continue

        # Forward direction node
        points_fwd = p_prim['points']
        traversal_energy_fwd = energy_model.calculate_path_energy(points_fwd)['E_total'] if len(points_fwd) > 1 else 0
        tsp_nodes.append({
            'id': tsp_node_idx_counter,
            'type': 'primitive',
            'physical_primitive_id': p_prim['id'],
            'direction': 'forward',
            'entry_point_3d': points_fwd[0],
            'exit_point_3d': points_fwd[-1],
            'internal_points_3d_ordered': points_fwd,
            'traversal_energy': traversal_energy_fwd
        })
        print(f"    TSP Node {tsp_node_idx_counter}: type=primitive, phys_id={p_prim['id']}, dir=forward, entry={points_fwd[0]}, exit={points_fwd[-1]}, trav_E={traversal_energy_fwd:.2f}")
        tsp_node_idx_counter += 1

        # Backward direction node
        points_bwd = p_prim['points'][::-1]
        traversal_energy_bwd = energy_model.calculate_path_energy(points_bwd)['E_total'] if len(points_bwd) > 1 else 0
        tsp_nodes.append({
            'id': tsp_node_idx_counter,
            'type': 'primitive',
            'physical_primitive_id': p_prim['id'], 
            'direction': 'backward',
            'entry_point_3d': points_bwd[0],
            'exit_point_3d': points_bwd[-1],
            'internal_points_3d_ordered': points_bwd,
            'traversal_energy': traversal_energy_bwd
        })
        print(f"    TSP Node {tsp_node_idx_counter}: type=primitive, phys_id={p_prim['id']}, dir=backward, entry={points_bwd[0]}, exit={points_bwd[-1]}, trav_E={traversal_energy_bwd:.2f}")
        tsp_node_idx_counter += 1
        
    print(f"  Generated {len(tsp_nodes)} TSP nodes (1 depot + {len(tsp_nodes)-1} directed primitive nodes).")
    return tsp_nodes

def calculate_inter_primitive_connection_path(ep1_3d, ep2_3d, dem_data, x_m, y_m, sample_step, tol):
    p1_2d = ep1_3d[:2]
    p2_2d = ep2_3d[:2]
    dist_2d = np.linalg.norm(p2_2d - p1_2d)

    if dist_2d < 1e-3:
        return np.array([ep1_3d])

    num_samples = max(2, int(np.ceil(dist_2d / sample_step)) + 1)
    path_3d_points = []
    for i in range(num_samples):
        ratio = i / (num_samples - 1)
        curr_x = p1_2d[0] + ratio * (p2_2d[0] - p1_2d[0])
        curr_y = p1_2d[1] + ratio * (p2_2d[1] - p1_2d[1])

        idx_r = np.argmin(np.abs(y_m[:, 0] - curr_y))
        idx_c = np.argmin(np.abs(x_m[0, :] - curr_x))
        terrain_z = dem_data[idx_r, idx_c]
        
        final_z = 0
        if np.isnan(terrain_z):
            # If terrain data is invalid, interpolate between endpoints
            final_z = ep1_3d[2] + ratio * (ep2_3d[2] - ep1_3d[2])
        else:
            # Adjust terrain height to nearest tol increment for contour-like behavior
            final_z = np.round(terrain_z / tol) * tol
        path_3d_points.append([curr_x, curr_y, final_z])
    return np.array(path_3d_points)

def create_takeoff_and_approach_path(depot_3d, first_primitive_entry_point, flight_height_buffer=50.0):
    """创建起飞和水平接近路径
    
    Args:
        depot_3d: depot的3D坐标
        first_primitive_entry_point: 第一个路径基元的入口点
        flight_height_buffer: 飞行高度缓冲
    
    Returns:
        takeoff_path: 垂直起飞路径点
        approach_path: 水平接近路径点
        cruise_altitude: 巡航高度
    """
    # 计算巡航高度第一个基元入口点的高度 + 缓冲
    cruise_altitude = first_primitive_entry_point[2] + flight_height_buffer
    
    # 垂直起飞路径从depot垂直上升到巡航高度
    takeoff_path = []
    num_takeoff_points = max(3, int((cruise_altitude - depot_3d[2]) / 10.0))  # 每10米一个点
    for i in range(num_takeoff_points + 1):
        altitude = depot_3d[2] + i * (cruise_altitude - depot_3d[2]) / num_takeoff_points
        takeoff_path.append([depot_3d[0], depot_3d[1], altitude])
    
    # 水平接近路径在巡航高度水平飞行到第一个基元上方
    approach_start = [depot_3d[0], depot_3d[1], cruise_altitude]
    approach_end = [first_primitive_entry_point[0], first_primitive_entry_point[1], cruise_altitude]
    
    # 计算水平距离并插入中间点
    horizontal_distance = np.linalg.norm(np.array(approach_end[:2]) - np.array(approach_start[:2]))
    num_approach_points = max(2, int(horizontal_distance / 20.0))  # 每20米一个点
    
    approach_path = []
    for i in range(num_approach_points + 1):
        t = i / num_approach_points
        x = approach_start[0] + t * (approach_end[0] - approach_start[0])
        y = approach_start[1] + t * (approach_end[1] - approach_start[1])
        approach_path.append([x, y, cruise_altitude])
    
    # 下降到第一个基元入口点
    descent_path = []
    num_descent_points = max(2, int((cruise_altitude - first_primitive_entry_point[2]) / 10.0))
    for i in range(1, num_descent_points + 1):  # 从1开始避免重复最后一个approach点
        t = i / num_descent_points
        altitude = cruise_altitude + t * (first_primitive_entry_point[2] - cruise_altitude)
        descent_path.append([first_primitive_entry_point[0], first_primitive_entry_point[1], altitude])
    
    return np.array(takeoff_path), np.array(approach_path), np.array(descent_path), cruise_altitude

def create_return_path(last_primitive_exit_point, depot_3d, cruise_altitude):
    """创建返回depot的路径"""
    # 从最后一个基元爬升到巡航高度
    climb_path = []
    if last_primitive_exit_point[2] < cruise_altitude:
        num_climb_points = max(2, int((cruise_altitude - last_primitive_exit_point[2]) / 10.0))
        for i in range(1, num_climb_points + 1):
            t = i / num_climb_points
            altitude = last_primitive_exit_point[2] + t * (cruise_altitude - last_primitive_exit_point[2])
            climb_path.append([last_primitive_exit_point[0], last_primitive_exit_point[1], altitude])
    
    # 水平返回到depot上方
    return_start = [last_primitive_exit_point[0], last_primitive_exit_point[1], cruise_altitude]
    return_end = [depot_3d[0], depot_3d[1], cruise_altitude]
    
    horizontal_distance = np.linalg.norm(np.array(return_end[:2]) - np.array(return_start[:2]))
    num_return_points = max(2, int(horizontal_distance / 20.0))
    
    return_path = []
    for i in range(1, num_return_points + 1):  # 从1开始避免重复climb的最后一点
        t = i / num_return_points
        x = return_start[0] + t * (return_end[0] - return_start[0])
        y = return_start[1] + t * (return_end[1] - return_start[1])
        return_path.append([x, y, cruise_altitude])
    
    # 垂直降落到depot
    landing_path = []
    num_landing_points = max(3, int((cruise_altitude - depot_3d[2]) / 10.0))
    for i in range(1, num_landing_points + 1):
        t = i / num_landing_points
        altitude = cruise_altitude + t * (depot_3d[2] - cruise_altitude)
        landing_path.append([depot_3d[0], depot_3d[1], altitude])
    
    return np.array(climb_path), np.array(return_path), np.array(landing_path)

def save_cluster_results(area_id, cluster_id, flight_path, coverage_mask, total_energy, coverage_percent,
                        primitive_loading_time, tsp_solving_time, overall_start_time, output_dir, 
                        clustering_data, takeoff_path, approach_path, descent_path, 
                        climb_path, return_path, landing_path):
    """保存聚类TSP结果"""
    
    # 创建输出目录
    cluster_output_dir = os.path.join(output_dir, f"{area_id}_cluster_{cluster_id}")
    os.makedirs(cluster_output_dir, exist_ok=True)
    
    print(f"    保存结果到: {cluster_output_dir}")
    
    # 保存完整飞行路径
    np.save(os.path.join(cluster_output_dir, 'complete_flight_path.npy'), flight_path)
    
    # 保存覆盖掩码
    np.save(os.path.join(cluster_output_dir, 'coverage_mask.npy'), coverage_mask)
    
    # 保存能耗信息
    energy_info = {
        'total_energy_J': total_energy,
        'coverage_percent': coverage_percent
    }
    np.save(os.path.join(cluster_output_dir, 'energy_info.npy'), energy_info)
    
    # 保存运行时信息
    runtime_info = {
        'primitive_loading_time': primitive_loading_time,
        'tsp_solving_time': tsp_solving_time,
        'total_runtime': time.time() - overall_start_time,
        'cluster_id': cluster_id,
        'area_id': area_id
    }
    np.save(os.path.join(cluster_output_dir, 'runtime_info.npy'), runtime_info)
    
    # 保存飞行阶段路径
    flight_phases = {
        'takeoff_path': takeoff_path,
        'approach_path': approach_path, 
        'descent_path': descent_path,
        'climb_path': climb_path,
        'return_path': return_path,
        'landing_path': landing_path
    }
    np.save(os.path.join(cluster_output_dir, 'flight_phases.npy'), flight_phases)
    
    # 保存聚类信息
    cluster_info = clustering_data['clusters'][cluster_id]
    with open(os.path.join(cluster_output_dir, 'cluster_info.json'), 'w', encoding='utf-8') as f:
        json.dump(cluster_info, f, indent=2, ensure_ascii=False)
    
    print(f"    所有结果文件保存完成")

def create_cluster_visualization(area_id, cluster_id, flight_path, dem_data, x_m, y_m, 
                                depot_3d, coverage_mask, output_dir,
                                takeoff_path, approach_path, descent_path,
                                climb_path, return_path, landing_path):
    """创建聚类的2D和3D可视化"""
    
    cluster_output_dir = os.path.join(output_dir, f"{area_id}_cluster_{cluster_id}")
    
    print(f"    生成可视化图像...")
    
    # 创建2D+3D组合可视化
    fig = plt.figure(figsize=(20, 10))
    
    # 2D可视化
    ax1 = fig.add_subplot(1, 2, 1)
    
    # 显示地形
    im = ax1.imshow(dem_data, extent=[x_m.min(), x_m.max(), y_m.min(), y_m.max()], 
                    cmap='terrain', alpha=0.7)
    
    # 显示覆盖区域
    coverage_colored = np.ma.masked_where(coverage_mask == 0, coverage_mask)
    ax1.imshow(coverage_colored, extent=[x_m.min(), x_m.max(), y_m.min(), y_m.max()], 
               cmap='Reds', alpha=0.5)
    
    # 绘制飞行路径的不同阶段
    if len(takeoff_path) > 0:
        ax1.plot(takeoff_path[:, 0], takeoff_path[:, 1], 'g-', linewidth=3, label='Takeoff', alpha=0.8)
    if len(approach_path) > 0:
        ax1.plot(approach_path[:, 0], approach_path[:, 1], 'b-', linewidth=2, label='Approach', alpha=0.8)
    if len(descent_path) > 0:
        ax1.plot(descent_path[:, 0], descent_path[:, 1], 'c-', linewidth=2, label='Descent', alpha=0.8)
    
    # 绘制主要TSP路径
    tsp_start_idx = len(takeoff_path) + len(approach_path) + len(descent_path)
    tsp_end_idx = len(flight_path) - len(climb_path) - len(return_path) - len(landing_path)
    if tsp_end_idx > tsp_start_idx:
        tsp_path = flight_path[tsp_start_idx:tsp_end_idx]
        ax1.plot(tsp_path[:, 0], tsp_path[:, 1], 'r-', linewidth=2, label='TSP Path', alpha=0.8)
    
    # 绘制返回阶段
    if len(climb_path) > 0:
        ax1.plot(climb_path[:, 0], climb_path[:, 1], 'm-', linewidth=2, label='Climb', alpha=0.8)
    if len(return_path) > 0:
        ax1.plot(return_path[:, 0], return_path[:, 1], 'orange', linewidth=2, label='Return', alpha=0.8)
    if len(landing_path) > 0:
        ax1.plot(landing_path[:, 0], landing_path[:, 1], 'brown', linewidth=3, label='Landing', alpha=0.8)
    
    # 标记depot和起终点
    ax1.plot(depot_3d[0], depot_3d[1], 'ko', markersize=10, label='Depot')
    if len(flight_path) > 0:
        ax1.plot(flight_path[0, 0], flight_path[0, 1], 'go', markersize=8, label='Start')
        ax1.plot(flight_path[-1, 0], flight_path[-1, 1], 'ro', markersize=8, label='End')
    
    ax1.set_title(f'2D Flight Path - Cluster {cluster_id}', fontsize=14, fontweight='bold')
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # 添加颜色条
    plt.colorbar(im, ax=ax1, shrink=0.8, label='Elevation (m)')
    
    # 3D可视化
    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    
    # 绘制地形表面采样
    x_sample = x_m[::10, ::10]
    y_sample = y_m[::10, ::10] 
    dem_sample = dem_data[::10, ::10]
    ax2.plot_surface(x_sample, y_sample, dem_sample, alpha=0.3, cmap='terrain')
    
    # 绘制3D飞行路径的不同阶段
    if len(takeoff_path) > 0:
        ax2.plot(takeoff_path[:, 0], takeoff_path[:, 1], takeoff_path[:, 2], 'g-', linewidth=4, label='Takeoff')
    if len(approach_path) > 0:
        ax2.plot(approach_path[:, 0], approach_path[:, 1], approach_path[:, 2], 'b-', linewidth=3, label='Approach')
    if len(descent_path) > 0:
        ax2.plot(descent_path[:, 0], descent_path[:, 1], descent_path[:, 2], 'c-', linewidth=3, label='Descent')
    
    # 绘制TSP路径
    if tsp_end_idx > tsp_start_idx:
        tsp_path = flight_path[tsp_start_idx:tsp_end_idx]
        ax2.plot(tsp_path[:, 0], tsp_path[:, 1], tsp_path[:, 2], 'r-', linewidth=3, label='TSP Path')
    
    # 绘制返回阶段
    if len(climb_path) > 0:
        ax2.plot(climb_path[:, 0], climb_path[:, 1], climb_path[:, 2], 'm-', linewidth=3, label='Climb')
    if len(return_path) > 0:
        ax2.plot(return_path[:, 0], return_path[:, 1], return_path[:, 2], 'orange', linewidth=3, label='Return')
    if len(landing_path) > 0:
        ax2.plot(landing_path[:, 0], landing_path[:, 1], landing_path[:, 2], 'brown', linewidth=4, label='Landing')
    
    # 标记关键点
    ax2.scatter(depot_3d[0], depot_3d[1], depot_3d[2], color='black', s=100, label='Depot')
    if len(flight_path) > 0:
        ax2.scatter(flight_path[0, 0], flight_path[0, 1], flight_path[0, 2], color='green', s=80, label='Start')
        ax2.scatter(flight_path[-1, 0], flight_path[-1, 1], flight_path[-1, 2], color='red', s=80, label='End')
    
    ax2.set_title(f'3D Flight Path - Cluster {cluster_id}', fontsize=14, fontweight='bold')
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Y (m)')
    ax2.set_zlabel('Z (m)')
    ax2.legend()
    
    plt.tight_layout()
    
    # 保存图像
    vis_file = os.path.join(cluster_output_dir, f'{area_id}_cluster_{cluster_id}_flight_path.png')
    plt.savefig(vis_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"    可视化保存到: {vis_file}")

def solve_tsp_with_disjunctions(tsp_nodes, energy_model, dem_data, x_m, y_m):
    num_total_tsp_nodes = len(tsp_nodes)
    depot_or_tools_idx = 0

    energy_matrix = np.full((num_total_tsp_nodes, num_total_tsp_nodes), np.inf)

    print("  Building energy cost matrix for TSP with disjunctions...")
    max_raw_energy_cost = 0.0
    for i in range(num_total_tsp_nodes):
        tsp_node_i = tsp_nodes[i]
        exit_of_i = tsp_node_i['exit_point_3d']
        
        for j in range(num_total_tsp_nodes):
            if i == j:
                energy_matrix[i, j] = 0 if tsp_node_i['type'] == 'depot' else np.inf
                continue

            tsp_node_j = tsp_nodes[j]
            entry_of_j = tsp_node_j['entry_point_3d']
            traversal_energy_of_j = tsp_node_j['traversal_energy']

            connection_path_3d = calculate_inter_primitive_connection_path(
                exit_of_i, entry_of_j, dem_data, x_m, y_m, 
                INTER_PRIMITIVE_SAMPLE_STEP, EFFECTIVE_DELTA_Z_TOL
            )
            
            connection_energy = 0
            if len(connection_path_3d) > 1:
                energy_dict = energy_model.calculate_path_energy(connection_path_3d)
                connection_energy = energy_dict['E_total']
            elif len(connection_path_3d) == 1 and not np.allclose(exit_of_i, entry_of_j): 
                connection_energy = 0.001 
            
            total_cost_arc_ij = connection_energy + traversal_energy_of_j
            energy_matrix[i, j] = total_cost_arc_ij if total_cost_arc_ij > 0 else 0.001
            if not np.isinf(energy_matrix[i,j]):
                 max_raw_energy_cost = max(max_raw_energy_cost, energy_matrix[i,j])

    print(f"    Max raw energy cost observed in matrix (before scaling): {max_raw_energy_cost:.2f}")
    cost_scale_factor = 100.0 
    energy_matrix_int = (energy_matrix * cost_scale_factor).astype(np.int64)
    large_int_for_inf = np.iinfo(np.int64).max // (num_total_tsp_nodes + 10)
    energy_matrix_int[np.isinf(energy_matrix)] = large_int_for_inf
    
    manager = pywrapcp.RoutingIndexManager(num_total_tsp_nodes, 1, depot_or_tools_idx)
    routing = pywrapcp.RoutingModel(manager)

    def energy_callback_internal(from_index, to_index):
        from_node_our_idx = manager.IndexToNode(from_index)
        to_node_our_idx = manager.IndexToNode(to_index)
        return energy_matrix_int[from_node_our_idx, to_node_our_idx]

    transit_callback_idx = routing.RegisterTransitCallback(energy_callback_internal)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_idx)

    print("  Applying Disjunctions...")
    physical_prim_to_tsp_nodes = {}
    for node_data in tsp_nodes:
        if node_data['type'] == 'primitive':
            phys_id = node_data['physical_primitive_id']
            if phys_id not in physical_prim_to_tsp_nodes:
                physical_prim_to_tsp_nodes[phys_id] = []
            physical_prim_to_tsp_nodes[phys_id].append(node_data['id'])

    num_disjunctions_applied = 0
    for phys_id, associated_tsp_node_indices in physical_prim_to_tsp_nodes.items():
        if len(associated_tsp_node_indices) == 2: 
            or_tools_indices_for_disjunction = [manager.NodeToIndex(our_idx) for our_idx in associated_tsp_node_indices]
            routing.AddDisjunction(or_tools_indices_for_disjunction, LARGE_PENALTY_FOR_SKIPPING_PRIMITIVE, 1) 
            print(f"    Applied Disjunction for physical_primitive_id {phys_id} between TSP nodes {associated_tsp_node_indices}")
            num_disjunctions_applied += 1
        else:
            print(f"    WARNING: Physical primitive {phys_id} does not have exactly 2 TSP nodes ({associated_tsp_node_indices}). Skipping disjunction application for it.")
    print(f"  Total disjunctions applied: {num_disjunctions_applied}")

    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    search_parameters.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    search_parameters.time_limit.seconds = 38  # 600s总预算 / 16簇 ≈ 37.5s，向上取38s

    print("  Solving TSP with Disjunctions...")
    solution = routing.SolveWithParameters(search_parameters)
    
    if solution:
        print(f"  TSP solution found. Objective value: {solution.ObjectiveValue() / cost_scale_factor:.2f} (raw energy)")
        if solution.ObjectiveValue() >= LARGE_PENALTY_FOR_SKIPPING_PRIMITIVE:
            num_penalties_paid = solution.ObjectiveValue() // LARGE_PENALTY_FOR_SKIPPING_PRIMITIVE
            print(f"    WARNING: TSP solution objective value ({solution.ObjectiveValue()}) is very high, suggesting {num_penalties_paid} disjunction penalties might have been paid.")
        
        ordered_our_indices = []
        or_tools_current_idx = routing.Start(0)
        route_output = "Route: "
        while not routing.IsEnd(or_tools_current_idx):
            node_our_idx = manager.IndexToNode(or_tools_current_idx)
            ordered_our_indices.append(node_our_idx)
            route_output += f" {node_our_idx} ->"
            or_tools_current_idx = solution.Value(routing.NextVar(or_tools_current_idx))
        
        node_our_idx = manager.IndexToNode(or_tools_current_idx)
        ordered_our_indices.append(node_our_idx)
        route_output += f" {node_our_idx}"
        print(f"    {route_output}")
        return ordered_our_indices
    else:
        print("  ERROR: No TSP solution found with disjunctions.")
        return None

def reconstruct_full_path_from_tsp_solution(ordered_tsp_node_indices, tsp_nodes_list, 
                                            dem_data, x_m, y_m, energy_model):
    print(f"  Reconstructing full path from {len(ordered_tsp_node_indices)} TSP nodes in sequence...")
    full_path_segments = []
    
    if not ordered_tsp_node_indices or len(ordered_tsp_node_indices) < 2:
        print("  ERROR: TSP node sequence is too short for reconstruction.")
        return np.array([])

    for k in range(len(ordered_tsp_node_indices) - 1):
        tsp_node_idx_i = ordered_tsp_node_indices[k]
        tsp_node_idx_j = ordered_tsp_node_indices[k+1]

        current_tsp_node_obj = tsp_nodes_list[tsp_node_idx_i]
        next_tsp_node_obj = tsp_nodes_list[tsp_node_idx_j]
        
        # Add internal path of current TSP node (if it's a primitive)
        if current_tsp_node_obj['type'] == 'depot' and k == 0:
            full_path_segments.append(np.array([current_tsp_node_obj['exit_point_3d']]))
        elif current_tsp_node_obj['type'] == 'primitive':
            current_prim_points = current_tsp_node_obj['internal_points_3d_ordered']
            if full_path_segments and np.allclose(full_path_segments[-1][-1], current_prim_points[0]):
                 if len(current_prim_points) > 1: full_path_segments.append(current_prim_points[1:])
            else:
                 full_path_segments.append(current_prim_points)

        # Add connection path from exit of current to entry of next
        exit_i = current_tsp_node_obj['exit_point_3d']
        entry_j = next_tsp_node_obj['entry_point_3d']
        
        connection_segment_3d = calculate_inter_primitive_connection_path(
            exit_i, entry_j, dem_data, x_m, y_m, 
            INTER_PRIMITIVE_SAMPLE_STEP, EFFECTIVE_DELTA_Z_TOL
        )
        
        if len(connection_segment_3d) > 0:
            if full_path_segments and np.allclose(full_path_segments[-1][-1], connection_segment_3d[0]):
                if len(connection_segment_3d) > 1:
                    full_path_segments.append(connection_segment_3d[1:])
            else:
                 full_path_segments.append(connection_segment_3d)
        
    if not full_path_segments:
        print("  Warning: No path segments generated during reconstruction. Path may be empty.")
        return np.array([])
        
    final_path = np.concatenate(full_path_segments, axis=0)
    
    if len(final_path) > 1:
        unique_rows_idx = [0] + [i for i in range(1, len(final_path)) if not np.allclose(final_path[i], final_path[i-1], atol=1e-2)]
        final_path = final_path[unique_rows_idx]
        
    return final_path

def calculate_coverage_mask(final_flight_path_3d, dem_data, x_m, y_m):
    """Calculate coverage mask for the flight path"""
    # Coverage parameters
    flight_height = RELATIVE_FLIGHT_HEIGHT_FINAL_ADJUST
    horizontal_fov = 60.0  # degrees
    vertical_fov = 45.0    # degrees
    cover_width = 2 * flight_height * np.tan(np.radians(horizontal_fov/2))
    cover_length = 2 * flight_height * np.tan(np.radians(vertical_fov/2))
    
    # ========== Symmetric Coverage (ALL scripts use same model) ==========
    min_coverage = min(cover_width, cover_length)
    symmetric_half_size = min_coverage / 2
    
    # Create task mask
    task_mask = np.ones(dem_data.shape, dtype=bool)
    nan_mask = np.isnan(dem_data)
    task_mask[nan_mask] = False
    
    coverage_mask = np.zeros(dem_data.shape, dtype=bool)
    
    def calculate_coverage_around_point(point_x, point_y):
        """Calculate rectangular coverage area mask around a point"""
        point_i = np.argmin(np.abs(y_m[:, 0] - point_y))
        point_j = np.argmin(np.abs(x_m[0, :] - point_x))
        
        temp_mask = np.zeros(dem_data.shape, dtype=bool)
        
        # Calculate coverage area (symmetric square)
        y_coords_window = y_m
        x_coords_window = x_m
        
        dx_matrix = x_coords_window - point_x
        dy_matrix = y_coords_window - point_y
        
        covered_pixels = (np.abs(dx_matrix) <= symmetric_half_size) & (np.abs(dy_matrix) <= symmetric_half_size)
        temp_mask[covered_pixels] = True
        
        return temp_mask
    
    # Calculate coverage for each point in the flight path
    for point in final_flight_path_3d:
        point_coverage = calculate_coverage_around_point(point[0], point[1])
        coverage_mask = np.logical_or(coverage_mask, point_coverage)
    
    # Calculate coverage percentage
    total_covered_pixels = np.sum(coverage_mask & task_mask)
    total_task_pixels = np.sum(task_mask)
    coverage_percent = 100.0 * total_covered_pixels / total_task_pixels if total_task_pixels > 0 else 0.0
    
    return coverage_mask, coverage_percent

def process_cluster_tsp(area_id, cluster_id, clustering_data, task_areas_dir, primitives_dir, output_dir, energy_model_instance):
    print(f"\n 处理聚类 {cluster_id} 的TSP路径规划")
    print(f"   任务区域: {area_id}")
    print(f"   模式: 基于聚类的单无人机路径规划")
    
    # Record overall start time
    overall_start_time = time.time()
    
    # 加载地形数据
    dem_data, x_m, y_m, depot_3d_loc = load_task_area_data(area_id, task_areas_dir)
    if dem_data is None: 
        print(f"    地形数据加载失败")
        return None
    
    print(f"    地形数据加载成功Depot位置: {depot_3d_loc}")
    
    # 加载聚类的路径基元
    primitive_loading_start = time.time()
    cluster_primitives = load_cluster_primitives(area_id, cluster_id, clustering_data, primitives_dir)
    primitive_loading_time = time.time() - primitive_loading_start
    
    if not cluster_primitives:
        print(f"    聚类 {cluster_id} 没有有效的路径基元")
        return None
    
    print(f"    加载了 {len(cluster_primitives)} 个路径基元")

    # TSP求解
    tsp_start_time = time.time()
    
    # 生成TSP节点
    tsp_nodes = generate_tsp_nodes_from_primitives(cluster_primitives, energy_model_instance, depot_3d_loc)
    if len(tsp_nodes) <= 1: 
        print(f"    TSP节点数量不足 ({len(tsp_nodes)})跳过TSP求解")
        return None
    
    print(f"    生成了 {len(tsp_nodes)} 个TSP节点")
    
    # 求解TSP
    tsp_ordered_indices = solve_tsp_with_disjunctions(tsp_nodes, energy_model_instance, dem_data, x_m, y_m)
    tsp_solving_time = time.time() - tsp_start_time
    
    if not tsp_ordered_indices:
        print(f"    TSP求解失败")
        return None
    
    print(f"    TSP求解成功路径顺序: {tsp_ordered_indices}")

    if tsp_ordered_indices:
        print(f"  TSP node sequence (our indices): {tsp_ordered_indices}")
        
        # 统计包含的路径基元
        included_physical_primitives = set()
        for tsp_node_idx in tsp_ordered_indices:
            if tsp_node_idx < len(tsp_nodes):
                tsp_node_data = tsp_nodes[tsp_node_idx]
                if tsp_node_data['type'] == 'primitive':
                    included_physical_primitives.add(tsp_node_data['physical_primitive_id'])
        
        print(f"    TSP解包含 {len(included_physical_primitives)}/{len(cluster_primitives)} 个路径基元")
        
        # 重构完整飞行路径
        final_flight_path_3d = reconstruct_full_path_from_tsp_solution(
            tsp_ordered_indices, tsp_nodes, dem_data, x_m, y_m, energy_model_instance
        )
        
        # 计算能耗
        final_energy_dict = energy_model_instance.calculate_path_energy(final_flight_path_3d)
        final_energy_J = final_energy_dict['E_total']
        
        print(f"    生成最终路径共 {len(final_flight_path_3d)} 个点")
        print(f"    总能耗: {final_energy_J:.2f} J")
        
        # 计算覆盖率
        coverage_mask, coverage_percent = calculate_coverage_mask(final_flight_path_3d, dem_data, x_m, y_m)
        print(f"    覆盖率: {coverage_percent:.2f}%")
        
        # 创建增强的飞行路径包含起飞和返回
        if len(final_flight_path_3d) > 0:
            first_primitive_point = final_flight_path_3d[1] if len(final_flight_path_3d) > 1 else final_flight_path_3d[0]
            last_primitive_point = final_flight_path_3d[-2] if len(final_flight_path_3d) > 1 else final_flight_path_3d[-1]
            
            # 创建起飞和接近路径
            takeoff_path, approach_path, descent_path, cruise_altitude = create_takeoff_and_approach_path(
                depot_3d_loc, first_primitive_point
            )
            
            # 创建返回路径
            climb_path, return_path, landing_path = create_return_path(
                last_primitive_point, depot_3d_loc, cruise_altitude
            )
            
            # 组合完整路径
            enhanced_flight_path = []
            
            # 添加起飞阶段
            enhanced_flight_path.extend(takeoff_path)
            enhanced_flight_path.extend(approach_path)
            enhanced_flight_path.extend(descent_path)
            
            # 添加TSP路径跳过第一个depot点
            enhanced_flight_path.extend(final_flight_path_3d[1:])
            
            # 添加返回阶段
            enhanced_flight_path.extend(climb_path)
            enhanced_flight_path.extend(return_path)
            enhanced_flight_path.extend(landing_path)
            
            enhanced_flight_path = np.array(enhanced_flight_path)
            
            # 重新计算总能耗
            enhanced_energy_dict = energy_model_instance.calculate_path_energy(enhanced_flight_path)
            enhanced_total_energy = enhanced_energy_dict['E_total']
            
            print(f"    增强路径生成共 {len(enhanced_flight_path)} 个点")
            print(f"    增强路径总能耗: {enhanced_total_energy:.2f} J")
            
            # 保存结果
            save_cluster_results(area_id, cluster_id, enhanced_flight_path, coverage_mask, 
                               enhanced_total_energy, coverage_percent,
                               primitive_loading_time, tsp_solving_time, overall_start_time,
                               output_dir, clustering_data, takeoff_path, approach_path, 
                               descent_path, climb_path, return_path, landing_path)
            
            # 生成可视化
            create_cluster_visualization(area_id, cluster_id, enhanced_flight_path, dem_data, x_m, y_m, 
                                       depot_3d_loc, coverage_mask, output_dir,
                                       takeoff_path, approach_path, descent_path,
                                       climb_path, return_path, landing_path)
            
            total_time = time.time() - overall_start_time
            print(f"    聚类 {cluster_id} 处理完成耗时 {total_time:.2f}秒")
            print(f"    结果保存到: {output_dir}")
            
            # 返回处理结果
            return {
                'flight_path': enhanced_flight_path,
                'total_energy': enhanced_total_energy,
                'coverage_percent': coverage_percent,
                'total_distance': np.sum(np.linalg.norm(enhanced_flight_path[1:] - enhanced_flight_path[:-1], axis=1)) if len(enhanced_flight_path) > 1 else 0,
                'processing_time': total_time,
                'tsp_solving_time': tsp_solving_time,
                'num_primitives': len(cluster_primitives)
            }
        else:
            print(f"    最终飞行路径为空")
            return None


def process_all_areas_tsp(task_areas: List[str], clustering_dir: str, task_areas_dir: str, 
                          primitives_dir: str, output_dir: str, energy_model: UAVEnergyModel) -> Dict:
    """处理所有任务区域的TSP路径规划"""
    print(f"\n🚀 开始批量TSP处理 {len(task_areas)} 个任务区域")
    
    global_results = {}
    all_flight_paths = []  # 存储所有飞行路径用于合并可视化
    total_start_time = time.time()
    
    for area_idx, area_id in enumerate(task_areas, 1):
        print(f"\n{'='*80}")
        print(f"🎯 处理任务区域 {area_idx}/{len(task_areas)}: {area_id}")
        print(f"{'='*80}")
        
        # 加载该区域的最优聚类结果
        best_results_file = os.path.join(clustering_dir, area_id, f'{area_id}_best_clustering_results.json')
        
        try:
            clustering_data = load_clustering_results(best_results_file)
            print(f"   📊 聚类数量: {clustering_data['num_clusters']}")
            
            area_results = {
                'area_id': area_id,
                'clustering_data': clustering_data,
                'cluster_results': {},
                'total_energy': 0,
                'total_distance': 0,
                'flight_paths': []
            }
            
            # 对每个聚类运行TSP
            for cluster_id in range(clustering_data['num_clusters']):
                print(f"\n{'='*60}")
                print(f"🔄 处理聚类 {cluster_id + 1}/{clustering_data['num_clusters']}")
                print(f"{'='*60}")
                
                try:
                    # 创建聚类专用输出目录
                    cluster_output_dir = os.path.join(output_dir, area_id, f'cluster_{cluster_id}')
                    os.makedirs(cluster_output_dir, exist_ok=True)
                    
                    # 处理单个聚类的TSP
                    cluster_result = process_cluster_tsp(
                        area_id, cluster_id, clustering_data, 
                        task_areas_dir, primitives_dir, cluster_output_dir, energy_model
                    )
                    
                    if cluster_result and 'flight_path' in cluster_result:
                        area_results['cluster_results'][cluster_id] = cluster_result
                        area_results['total_energy'] += cluster_result.get('total_energy', 0)
                        area_results['total_distance'] += cluster_result.get('total_distance', 0)
                        
                        # 收集飞行路径用于合并可视化
                        flight_path_info = {
                            'area_id': area_id,
                            'cluster_id': cluster_id,
                            'path': cluster_result['flight_path'],
                            'energy': cluster_result.get('total_energy', 0),
                            'uav_id': f"{area_id}_UAV_{cluster_id}"
                        }
                        area_results['flight_paths'].append(flight_path_info)
                        all_flight_paths.append(flight_path_info)
                        
                        print(f"   ✅ 聚类 {cluster_id} 处理成功!")
                    else:
                        print(f"   ❌ 聚类 {cluster_id} 处理失败!")
                        
                except Exception as e:
                    print(f"   💥 聚类 {cluster_id} 处理异常: {e}")
            
            global_results[area_id] = area_results
            
            # 输出区域总结
            successful_clusters = len(area_results['cluster_results'])
            print(f"\n📊 任务区域 {area_id} 处理完成:")
            print(f"   ✅ 成功聚类: {successful_clusters}/{clustering_data['num_clusters']}")
            print(f"   ⚡ 总能耗: {area_results['total_energy']:.0f}J")
            print(f"   📏 总距离: {area_results['total_distance']:.0f}m")
            
        except Exception as e:
            print(f"❌ 任务区域 {area_id} 处理失败: {e}")
            global_results[area_id] = {'error': str(e)}
    
    # 生成合并的可视化
    if all_flight_paths:
        print(f"\n🎨 生成合并可视化...")
        create_merged_visualization(all_flight_paths, output_dir)
    
    total_time = time.time() - total_start_time
    print(f"\n{'='*80}")
    print(f"🎉 所有任务区域TSP处理完成!")
    print(f"{'='*80}")
    print(f"⏱️  总耗时: {total_time:.1f}秒 ({total_time/60:.1f}分钟)")
    print(f"🛩️  总飞行路径: {len(all_flight_paths)} 条")
    
    return global_results

def create_merged_visualization(all_flight_paths: List[Dict], output_dir: str):
    """创建合并的可视化，显示所有无人机的飞行路径"""
    print(f"   📊 合并可视化 {len(all_flight_paths)} 条飞行路径...")
    
    # 创建图形：2D和3D子图
    fig = plt.figure(figsize=(20, 10))
    ax1 = fig.add_subplot(121)  # 2D视图
    ax2 = fig.add_subplot(122, projection='3d')  # 3D视图
    
    # 颜色映射
    colors = plt.cm.tab20(np.linspace(0, 1, len(all_flight_paths)))
    
    # 统计信息
    total_energy = 0
    total_distance = 0
    area_counts = {}
    
    for i, flight_info in enumerate(all_flight_paths):
        path = flight_info['path']
        area_id = flight_info['area_id']
        cluster_id = flight_info['cluster_id']
        energy = flight_info['energy']
        uav_id = flight_info['uav_id']
        
        if len(path) < 2:
            continue
            
        # 提取坐标
        x_coords = path[:, 0]
        y_coords = path[:, 1] 
        z_coords = path[:, 2]
        
        color = colors[i % len(colors)]
        
        # 2D视图
        ax1.plot(x_coords, y_coords, color=color, linewidth=2, alpha=0.8, 
                label=f'{uav_id} ({energy:.0f}J)')
        ax1.scatter(x_coords[0], y_coords[0], color=color, s=100, marker='o', 
                   edgecolor='black', linewidth=2)  # 起点
        ax1.scatter(x_coords[-1], y_coords[-1], color=color, s=100, marker='s', 
                   edgecolor='black', linewidth=2)  # 终点
        
        # 3D视图
        ax2.plot(x_coords, y_coords, z_coords, color=color, linewidth=2, alpha=0.8)
        ax2.scatter(x_coords[0], y_coords[0], z_coords[0], color=color, s=100, marker='o')
        ax2.scatter(x_coords[-1], y_coords[-1], z_coords[-1], color=color, s=100, marker='s')
        
        # 统计
        total_energy += energy
        total_distance += np.sum(np.linalg.norm(path[1:] - path[:-1], axis=1))
        area_counts[area_id] = area_counts.get(area_id, 0) + 1
    
    # 设置2D视图
    ax1.set_title(f'Multi-Area UAV Flight Paths (2D)\n{len(all_flight_paths)} UAVs, Total Energy: {total_energy:.0f}J', 
                  fontsize=14, fontweight='bold')
    ax1.set_xlabel('X Coordinate (meters)')
    ax1.set_ylabel('Y Coordinate (meters)')
    ax1.grid(True, alpha=0.3)
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    
    # 设置3D视图
    ax2.set_title(f'Multi-Area UAV Flight Paths (3D)\nTotal Distance: {total_distance:.0f}m', 
                  fontsize=14, fontweight='bold')
    ax2.set_xlabel('X Coordinate (meters)')
    ax2.set_ylabel('Y Coordinate (meters)')
    ax2.set_zlabel('Altitude (meters)')
    
    # 添加统计信息
    stats_text = "Area Distribution:\n"
    for area, count in sorted(area_counts.items()):
        stats_text += f"  {area}: {count} UAVs\n"
    
    ax1.text(0.02, 0.02, stats_text, transform=ax1.transAxes, 
             verticalalignment='bottom', fontsize=10, 
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    plt.tight_layout()
    
    # 保存图像
    output_file = os.path.join(output_dir, 'merged_multi_area_flight_paths.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"   ✅ 合并可视化已保存: {output_file}")
    
    plt.close()

if __name__ == '__main__':
    args = parser.parse_args()
    
    print("🚁 批量TSP路径规划器")
    print("="*60)
    print(f"📋 参数设置:")
    print(f"   任务区域目录: {args.task_areas_dir}")
    print(f"   聚类结果目录: {args.clustering_dir}")
    print(f"   路径基元目录: {args.primitives_dir}")
    print(f"   输出目录: {args.output_dir}")
    
    # 初始化能量模型
    energy_model = UAVEnergyModel()
    print(f"⚡ 能量模型初始化完成")
    
    try:
        # 发现任务区域
        if args.area_id:
            task_areas = [args.area_id]
            print(f"📍 指定处理单个任务区域: {args.area_id}")
        else:
            task_areas = discover_task_areas_with_clustering(args.clustering_dir)
            if not task_areas:
                print("❌ 没有发现可用的任务区域！")
                exit(1)
            print(f"🎯 将处理所有发现的任务区域: {len(task_areas)} 个")
        
        # 创建输出目录
        os.makedirs(args.output_dir, exist_ok=True)
        
        # 批量处理TSP
        global_results = process_all_areas_tsp(
            task_areas, args.clustering_dir, args.task_areas_dir,
            args.primitives_dir, args.output_dir, energy_model
        )
        
        # 保存全局结果总结
        summary_file = os.path.join(args.output_dir, 'global_tsp_summary.json')
        with open(summary_file, 'w', encoding='utf-8') as f:
            # 简化结果以便JSON序列化
            simplified_results = {}
            for area_id, result in global_results.items():
                if 'error' not in result:
                    simplified_results[area_id] = {
                        'total_energy': result['total_energy'],
                        'total_distance': result['total_distance'],
                        'num_clusters': len(result['cluster_results']),
                        'num_flight_paths': len(result['flight_paths'])
                    }
                else:
                    simplified_results[area_id] = {'error': result['error']}
            
            json.dump(simplified_results, f, indent=2, ensure_ascii=False)
        
        print(f"\n💾 全局结果总结已保存: {summary_file}")
        print(f"🎉 批量TSP路径规划完成!")
        
    except Exception as e:
        print(f"❌ 处理失败: {e}")
        import traceback
        traceback.print_exc() 