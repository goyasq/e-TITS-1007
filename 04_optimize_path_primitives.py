#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
04_optimize_path_primitives.py: Refines raw CAPG primitives from 03 by:
  1) Splitting primitives at high-curvature points (angle > 55 deg)
  2) Trimming redundant endpoints while preserving global coverage
The result is a more compact, homogeneous primitive set (350-668 per terrain)
suitable for multi-UAV fleet-level routing.
See README.md for overall project structure and pipeline execution order.
"""

"""
04_optimize_path_primitives.py: Post-processes path primitives from Stage I by (1) splitting long segments at sharp turns (>55 degrees) to facilitate multi-UAV distribution, and (2) removing redundant endpoint points while preserving coverage. The optimization maintains terrain coverage while reducing path complexity for downstream TSP routing.

See README.md for overall project structure and pipeline execution order.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import time
import argparse
import shutil

# 添加控制台颜色支持
try:
    from colorama import init, Fore, Back, Style
    init()  # 初始化colorama
    COLORS_AVAILABLE = True
except ImportError:
    # 如果没有colorama，定义空的颜色变量
    class Fore:
        RED = GREEN = YELLOW = BLUE = MAGENTA = CYAN = WHITE = RESET = ''
    class Back:
        RED = GREEN = YELLOW = BLUE = MAGENTA = CYAN = WHITE = RESET = ''
    class Style:
        BRIGHT = DIM = NORMAL = RESET_ALL = ''
    COLORS_AVAILABLE = False

def _compute_turn_angle_degrees(p_prev, p_curr, p_next):
    """计算三点在平面上的转角（0-180度）。"""
    v1 = np.array([p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]])
    v2 = np.array([p_next[0] - p_curr[0], p_next[1] - p_curr[1]])
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_theta = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    theta = np.degrees(np.arccos(cos_theta))
    return float(theta)

def _compute_turn_angle_degrees_window(points, i, window_half=1):
    """用窗口版本的三点角度：用 i-window_half, i, i+window_half 估计转角。"""
    n = len(points)
    if n < 3:
        return 0.0
    left = max(0, i - window_half)
    right = min(n - 1, i + window_half)
    if left == i:
        left = max(0, i - 1)
    if right == i:
        right = min(n - 1, i + 1)
    return _compute_turn_angle_degrees(points[left], points[i], points[right])

def _cumulative_arc_lengths(points):
    if points is None or len(points) == 0:
        return np.array([0.0])
    diffs = np.diff(points[:, :2], axis=0)
    seg = np.sqrt((diffs**2).sum(axis=1))
    s = np.concatenate([[0.0], np.cumsum(seg)])
    return s

def resample_polyline_by_spacing(points, spacing_m):
    """按最小间距下采样折线。spacing_m<=0时直接返回原始。"""
    if spacing_m is None or spacing_m <= 0 or points is None or len(points) == 0:
        return points
    pts = np.asarray(points)
    out = [pts[0]]
    last = pts[0]
    acc = 0.0
    for k in range(1, len(pts)):
        d = float(np.linalg.norm(pts[k, :2] - last[:2]))
        if d >= spacing_m:
            out.append(pts[k])
            last = pts[k]
    if (out[-1] != pts[-1]).any():
        out.append(pts[-1])
    return np.array(out)

def split_primitive_by_angle(points, angle_deg_threshold=60.0, min_segment_points=3,
                             window_half=1, min_arc_m=0.0):
    """在转角大的位置切分路径（无缝隙，切点同时作为两段端点）。
    返回切分后的若干段（list[np.ndarray]）。
    """
    if points is None or len(points) < 3:
        return [points] if points is not None else []

    split_indices = []
    for i in range(1, len(points) - 1):
        ang = _compute_turn_angle_degrees_window(points, i, window_half=window_half)
        if ang >= angle_deg_threshold:
            split_indices.append(i)

    if not split_indices:
        return [points]

    # 按最小弧长做滞回过滤，防止密集切分
    if min_arc_m and min_arc_m > 0:
        s = _cumulative_arc_lengths(points)
        filtered = []
        last_accept_s = -1e18
        for idx in split_indices:
            if s[idx] - last_accept_s >= min_arc_m:
                filtered.append(idx)
                last_accept_s = s[idx]
        split_indices = filtered if len(filtered) > 0 else split_indices[:1]

    # 去重并确保段长满足最小点数
    segments = []
    last_start = 0
    for idx in split_indices:
        seg = points[last_start:idx + 1]  # 包含切分点
        if len(seg) >= min_segment_points:
            segments.append(seg)
            last_start = idx  # 下一段从切分点开始（切点重复作为端点）
    # 最后一段
    tail = points[last_start:]
    if len(tail) >= min_segment_points:
        segments.append(tail)

    # 若因最小点数导致没有有效切分，则返回原始
    return segments if len(segments) > 0 else [points]

def pre_split_primitives_by_curvature(original_primitives,
                                      angle_deg_threshold=60.0,
                                      min_segment_points=3,
                                      window_half=1,
                                      min_arc_m=0.0,
                                      resample_spacing_m=0.0):
    """对原始基元列表按转角阈值进行预切分，返回(新基元列表, 总切分次数, 切分点坐标列表)。
    支持窗口化角度、最小弧长滞回、可选下采样。"""
    new_primitives = []
    total_splits = 0
    split_points = []
    for prim in original_primitives:
        coords = extract_coordinates_from_primitive(prim)
        if coords is None or len(coords) == 0:
            continue
        # 可选：先按最小间距下采样，降低噪声
        coords_proc = resample_polyline_by_spacing(coords, resample_spacing_m)
        # 记录该primitive的切分点
        local_split_indices = []
        for i in range(1, len(coords_proc) - 1):
            ang = _compute_turn_angle_degrees_window(coords_proc, i, window_half=window_half)
            if ang >= angle_deg_threshold:
                local_split_indices.append(i)
        segments = split_primitive_by_angle(coords_proc, angle_deg_threshold, min_segment_points,
                                            window_half=window_half, min_arc_m=min_arc_m)
        total_splits += max(0, len(segments) - 1)
        for si in local_split_indices:
            split_points.append(coords_proc[si])
        for seg in segments:
            new_primitives.append({
                'points': seg,
                'coverage_contribution': 0,
                'length': calculate_path_length(seg) if len(seg) > 1 else 0,
                'contour_elevation': float(seg[0, 2]) if seg is not None and len(seg) > 0 and seg.shape[1] >= 3 else 0.0
            })
    return new_primitives, total_splits, split_points

def calculate_path_length(path_points):
    """计算路径长度"""
    if path_points is None or len(path_points) < 2:
        return 0.0
    
    # 确保path_points是numpy数组
    if not isinstance(path_points, np.ndarray):
        path_points = np.array(path_points)
    
    # 确保是2D数组
    if path_points.ndim == 1:
        return 0.0
    
    if path_points.shape[0] < 2:
        return 0.0
        
    try:
        distances = np.sqrt(np.sum(np.diff(path_points, axis=0)**2, axis=1))
        return np.sum(distances)
    except Exception as e:
        print(f"    警告: 计算路径长度失败: {e}, 路径形状: {path_points.shape}")
        return 0.0

def extract_coordinates_from_primitive(primitive):
    """从路径基元中提取坐标数据"""
    if primitive is None:
        return None
        
    # 如果是字典格式，提取points字段
    if isinstance(primitive, dict) and 'points' in primitive:
        points = primitive['points']
        # 保留所有坐标（包括Z高度坐标，TSP规划器需要3D坐标）
        if isinstance(points, np.ndarray) and points.ndim == 2 and points.shape[1] >= 2:
            return points  # 保留所有列 (X, Y, Z)
    
    # 如果已经是numpy数组格式
    elif isinstance(primitive, np.ndarray):
        if primitive.ndim == 2 and primitive.shape[1] >= 2:
            return primitive  # 保留所有列，包括Z坐标
    
    return None

def optimize_single_primitive_pointwise_cleaning(primitive_coords, all_primitives_coords, primitive_idx, 
                                               dem_data, x_meters, y_meters, absolute_baseline, 
                                               point_coverage_cache=None):
    """
    路径基元端点裁剪算法 - 增量式优化版本
    
    核心逻辑：
    1. 从起点开始向内裁剪，直到覆盖率下降
    2. 从终点开始向内裁剪，直到覆盖率下降
    3. 使用预计算缓存避免重复计算
    4. 在保证覆盖率的前提下，去除端点冗余
    
    Args:
        primitive_coords: 当前路径基元坐标数组 (N×3)
        all_primitives_coords: 所有路径基元坐标列表
        primitive_idx: 当前路径基元在列表中的索引
        dem_data, x_meters, y_meters: 地形数据
        absolute_baseline: 绝对基准覆盖率（不变的参考值）
        point_coverage_cache: 预计算的点覆盖缓存（增量优化）
        
    Returns:
        端点裁剪后的坐标数组
    """
    if primitive_coords is None or len(primitive_coords) == 0:
        return None  # 空基元直接删除
    
    current_coords = primitive_coords.copy()
    total_removed = 0
    start_removed = 0
    end_removed = 0
    
    # 统一覆盖率测试：对任何长度的基元都测试完全删除的可能性
    if len(current_coords) >= 1:
        # 首先测试完全删除该基元是否影响覆盖率
        test_primitives = all_primitives_coords.copy()
        test_primitives[primitive_idx] = np.array([]).reshape(0, 3)  # 空基元
        
        try:
            new_coverage_without_primitive = calculate_coverage_percentage_incremental(
                test_primitives, dem_data, x_meters, y_meters, point_coverage_cache)
            if new_coverage_without_primitive >= absolute_baseline:
                # 完全删除该基元不影响覆盖率
                print(f"      ✅ 完全删除基元#{primitive_idx} ({len(current_coords)}点): 覆盖率 {new_coverage_without_primitive:.3f}% ≥ {absolute_baseline:.3f}%")
                return None  # 返回None表示基元被完全删除
        except:
            pass  # 如果测试失败，继续端点裁剪流程
    
    # 如果不能完全删除，则进行端点裁剪
    # 第一阶段：从起点开始向内裁剪
    while len(current_coords) > 1:  # 至少保留1个点（修改：降低最小保留点数）
        # 尝试删除第一个点（起点）
        test_coords = current_coords[1:]  # 删除起点，保留其余点
        
        # 更新路径基元列表并测试覆盖率（使用增量缓存）
        test_primitives = all_primitives_coords.copy()
        test_primitives[primitive_idx] = test_coords
        
        new_coverage = calculate_coverage_percentage_incremental(
            test_primitives, dem_data, x_meters, y_meters, point_coverage_cache)
        
        if new_coverage >= absolute_baseline:
            # 覆盖率没有显著下降，可以删除起点
            current_coords = test_coords
            start_removed += 1
            total_removed += 1
            
            # 调试输出
            if start_removed <= 2:
                print(f"      ✅ 删除起点#{start_removed}: 覆盖率 {new_coverage:.3f}% ≥ {absolute_baseline:.3f}%")
        else:
            # 覆盖率下降，停止起点裁剪
            if start_removed == 0:
                print(f"      ❌ 起点裁剪停止: 覆盖率 {new_coverage:.3f}% < {absolute_baseline:.3f}%")
            break
    
    # 第二阶段：从终点开始向内裁剪
    while len(current_coords) > 1:  # 至少保留1个点（修改：统一标准）
        # 尝试删除最后一个点（终点）
        test_coords = current_coords[:-1]  # 删除终点，保留其余点
        
        # 更新路径基元列表并测试覆盖率（使用增量缓存）
        test_primitives = all_primitives_coords.copy()
        test_primitives[primitive_idx] = test_coords
        
        new_coverage = calculate_coverage_percentage_incremental(
            test_primitives, dem_data, x_meters, y_meters, point_coverage_cache)
        
        if new_coverage >= absolute_baseline:
            # 覆盖率没有显著下降，可以删除终点
            current_coords = test_coords
            end_removed += 1
            total_removed += 1
            
            # 调试输出
            if end_removed <= 2:
                print(f"      ✅ 删除终点#{end_removed}: 覆盖率 {new_coverage:.3f}% ≥ {absolute_baseline:.3f}%")
        else:
            # 覆盖率下降，停止终点裁剪
            if end_removed == 0 and start_removed == 0:
                print(f"      ❌ 终点裁剪停止: 覆盖率 {new_coverage:.3f}% < {absolute_baseline:.3f}%")
            break
    
    # 输出详细裁剪信息（仅在有删除时）
    if total_removed > 0:
        original_length = len(primitive_coords)
        final_length = len(current_coords)
        print(f"    路径#{primitive_idx}: {original_length}->{final_length}点 (起点删除{start_removed}, 终点删除{end_removed})")
    
    return current_coords

def optimize_single_primitive_simple(primitive_coords, max_trim_per_end=2):
    """
    简化版端点收缩 - 不做覆盖率检查，用于快速演示
    """
    if primitive_coords is None or len(primitive_coords) == 0:
        return None  # 空基元删除
    
    current_coords = primitive_coords.copy()
    
    # 从起点收缩
    for _ in range(max_trim_per_end):
        if len(current_coords) > 3:  # 保留至少3个点
            current_coords = current_coords[1:]
    
    # 从终点收缩
    for _ in range(max_trim_per_end):
        if len(current_coords) > 3:  # 保留至少3个点
            current_coords = current_coords[:-1]
    
    return current_coords

def precompute_point_coverage_cache(primitives_coords_list, dem_data, x_meters, y_meters):
    """
    预计算每个基元每个点的覆盖掩码（一次性计算，后续复用）
    
    Returns:
        point_coverage_dict: {(prim_idx, pt_idx): coverage_mask_2d}
    """
    h, w = dem_data.shape
    DEFAULT_FLIGHT_HEIGHT = 50.0
    DEFAULT_HORIZONTAL_FOV = 84.0
    DEFAULT_VERTICAL_FOV = 56.0
    
    x_resolution = (x_meters[0, -1] - x_meters[0, 0]) / (x_meters.shape[1] - 1) if x_meters.shape[1] > 1 else 1.0
    y_resolution = abs((y_meters[-1, 0] - y_meters[0, 0]) / (y_meters.shape[0] - 1)) if y_meters.shape[0] > 1 else 1.0
    
    cover_width = 2 * DEFAULT_FLIGHT_HEIGHT * np.tan(np.radians(DEFAULT_HORIZONTAL_FOV/2))
    cover_length = 2 * DEFAULT_FLIGHT_HEIGHT * np.tan(np.radians(DEFAULT_VERTICAL_FOV/2))
    min_coverage = min(cover_width, cover_length)
    symmetric_half_size = min_coverage / 2
    
    point_coverage_cache = {}
    
    print(f"      [缓存] 预计算点覆盖掩码（使用坐标key避免索引失效）...")
    total_points = sum(len(coords) for coords in primitives_coords_list if coords is not None and len(coords) > 0)
    
    processed = 0
    for prim_idx, primitive_coords in enumerate(primitives_coords_list):
        if primitive_coords is None or len(primitive_coords) == 0:
            continue
        
        for pt_idx, point in enumerate(primitive_coords):
            point_x, point_y = point[0], point[1]
            
            # 使用坐标作为缓存key（精确到cm，避免索引失效）
            cache_key = (round(point_x, 2), round(point_y, 2))
            
            # 如果已缓存，跳过
            if cache_key in point_coverage_cache:
                continue
            
            # 计算该点的覆盖
            point_i = np.argmin(np.abs(y_meters[:, 0] - point_y))
            point_j = np.argmin(np.abs(x_meters[0, :] - point_x))
            
            search_radius = np.sqrt(symmetric_half_size**2 + symmetric_half_size**2)
            search_radius_pixels_x = int(search_radius / x_resolution) + 2
            search_radius_pixels_y = int(search_radius / y_resolution) + 2
            
            i_min = max(0, point_i - search_radius_pixels_y)
            i_max = min(h, point_i + search_radius_pixels_y + 1)
            j_min = max(0, point_j - search_radius_pixels_x)
            j_max = min(w, point_j + search_radius_pixels_x + 1)
            
            y_coords_window = y_meters[i_min:i_max, j_min:j_max]
            x_coords_window = x_meters[i_min:i_max, j_min:j_max]
            
            dx_matrix = x_coords_window - point_x
            dy_matrix = y_coords_window - point_y
            
            covered_pixels_in_window = (np.abs(dx_matrix) <= symmetric_half_size) & (np.abs(dy_matrix) <= symmetric_half_size)
            
            temp_mask = np.zeros((h, w), dtype=bool)
            temp_mask[i_min:i_max, j_min:j_max] = covered_pixels_in_window
            
            point_coverage_cache[cache_key] = temp_mask
            
            processed += 1
            if processed % 1000 == 0:
                print(f"        预计算进度: {processed}/{total_points}")
    
    print(f"      [缓存] 完成！缓存了 {len(point_coverage_cache)} 个唯一点的覆盖掩码")
    return point_coverage_cache


def calculate_coverage_percentage_incremental(primitives_coords_list, dem_data, x_meters, y_meters, 
                                               point_coverage_cache=None):
    """
    增量式计算覆盖率（使用预计算缓存）
    
    Args:
        primitives_coords_list: 路径基元坐标列表
        dem_data, x_meters, y_meters: 地形数据
        point_coverage_cache: 预计算的点覆盖缓存
        
    Returns:
        覆盖率百分比
    """
    if len(primitives_coords_list) == 0:
        return 0.0
    
    h, w = dem_data.shape
    task_mask = ~np.isnan(dem_data)
    
    # 使用缓存增量计算覆盖
    if point_coverage_cache is not None:
        coverage_mask = np.zeros((h, w), dtype=bool)
        
        for prim_idx, primitive_coords in enumerate(primitives_coords_list):
            if primitive_coords is None or len(primitive_coords) == 0:
                continue
            
            for point in primitive_coords:
                # 使用坐标作为key（与预计算时一致）
                cache_key = (round(point[0], 2), round(point[1], 2))
                if cache_key in point_coverage_cache:
                    coverage_mask |= point_coverage_cache[cache_key]
        
        total_covered = np.sum(coverage_mask & task_mask)
        total_task = np.sum(task_mask)
        coverage_percent = 100.0 * total_covered / total_task if total_task > 0 else 0.0
        return coverage_percent
    
    # 备用：无缓存时使用原始方法
    DEFAULT_FLIGHT_HEIGHT = 50.0
    DEFAULT_HORIZONTAL_FOV = 84.0
    DEFAULT_VERTICAL_FOV = 56.0   # 修正：04脚本使用56度
    
    # 计算像素分辨率
    x_resolution = (x_meters[0, -1] - x_meters[0, 0]) / (x_meters.shape[1] - 1) if x_meters.shape[1] > 1 else 1.0
    y_resolution = abs((y_meters[-1, 0] - y_meters[0, 0]) / (y_meters.shape[0] - 1)) if y_meters.shape[0] > 1 else 1.0

    # 创建覆盖掩码和任务掩码
    coverage_mask = np.zeros(dem_data.shape, dtype=bool)
    task_mask = np.ones(dem_data.shape, dtype=bool)
    nan_dem_mask = np.isnan(dem_data)
    task_mask[nan_dem_mask] = False
    
    # 计算覆盖参数 - 与03脚本对称化保持一致
    flight_height = DEFAULT_FLIGHT_HEIGHT
    horizontal_fov = DEFAULT_HORIZONTAL_FOV
    vertical_fov = DEFAULT_VERTICAL_FOV
    
    # 计算覆盖尺寸
    cover_width = 2 * flight_height * np.tan(np.radians(horizontal_fov/2))
    cover_length = 2 * flight_height * np.tan(np.radians(vertical_fov/2))
    
    # ========== Symmetric Coverage (Consistent with 03 script) ==========
    min_coverage = min(cover_width, cover_length)  # 53.17m
    symmetric_half_size = min_coverage / 2  # 26.59m
    
    def calculate_coverage_around_point(point_x, point_y):
        """计算单点的覆盖区域 - 与04脚本完全相同的精确逻辑"""
        point_i = np.argmin(np.abs(y_meters[:, 0] - point_y))
        point_j = np.argmin(np.abs(x_meters[0, :] - point_x))
        
        # Use symmetric coverage (consistent with 03 script)
        # 搜索半径
        search_radius = np.sqrt(symmetric_half_size**2 + symmetric_half_size**2)
        search_radius_pixels_x = int(search_radius / x_resolution) + 2
        search_radius_pixels_y = int(search_radius / y_resolution) + 2
        
        i_min = max(0, point_i - search_radius_pixels_y)
        i_max = min(h, point_i + search_radius_pixels_y + 1)  # 注意：h而不是h-1
        j_min = max(0, point_j - search_radius_pixels_x)
        j_max = min(w, point_j + search_radius_pixels_x + 1)  # 注意：w而不是w-1
        
        # 提取坐标窗口
        y_coords_window = y_meters[i_min:i_max, j_min:j_max]
        x_coords_window = x_meters[i_min:i_max, j_min:j_max]
        
        # 计算距离矩阵
        dx_matrix = x_coords_window - point_x
        dy_matrix = y_coords_window - point_y
        
        # Use symmetric coverage判断（与03脚本一致）
        covered_pixels_in_window = (np.abs(dx_matrix) <= symmetric_half_size) & (np.abs(dy_matrix) <= symmetric_half_size)
        
        # 创建覆盖掩码 - 修复双重索引问题
        temp_mask = np.zeros_like(coverage_mask)
        temp_mask[i_min:i_max, j_min:j_max] = covered_pixels_in_window
        
        return temp_mask

    # 为每个路径基元计算覆盖 - 修复：包含单点基元
    for primitive_coords in primitives_coords_list:
        if primitive_coords is None or len(primitive_coords) == 0:
            continue
            
        for point in primitive_coords:
            x, y = point[0], point[1]
            point_coverage = calculate_coverage_around_point(x, y)
            coverage_mask = np.logical_or(coverage_mask, point_coverage)
    
    # 计算覆盖率 - 与04脚本相同
    total_task_pixels = np.sum(task_mask)
    covered_pixels = np.sum(coverage_mask & task_mask)
    
    coverage_percent = 100.0 * covered_pixels / total_task_pixels if total_task_pixels > 0 else 0.0
    return coverage_percent

def optimize_all_primitives(primitives_list, dem_data, x_meters, y_meters, absolute_baseline_coverage,
                           point_coverage_cache=None):
    """
    优化所有路径基元 - 增量式优化（使用预计算缓存）
    
    Args:
        absolute_baseline_coverage: 绝对基准覆盖率（不变的参考值）
        point_coverage_cache: 预计算的点覆盖缓存（增量加速）
    
    Returns:
        tuple: (优化后的路径基元列表, 优化统计信息)
    """
    cache_mode = "增量缓存" if point_coverage_cache else "标准"
    print(f"\n  🔧 开始路径基元端点收缩优化（{cache_mode}模式）...")
    print(f"  原始路径基元数量: {len(primitives_list)}")
    
    # 检查并转换路径基元格式 - 修复：包含所有基元，包括单点基元
    original_coords_list = []
    for i, prim in enumerate(primitives_list):
        coords = extract_coordinates_from_primitive(prim)
        if coords is not None and len(coords) >= 1:  # 修复：接受单点基元
            original_coords_list.append(coords)
        # 不再输出警告，减少噪音
    
    print(f"  有效路径基元数量: {len(original_coords_list)}")
    
    if len(original_coords_list) == 0:
        print("  ❌ 没有找到有效的路径基元")
        return [], {
            'total_primitives': 0,
            'primitives_optimized': 0,
            'total_points_trimmed': 0,
            'total_length_saved': 0.0,
            'optimization_time': 0.0
        }
    
    # 1. 按长度排序（从短到长）
    primitive_lengths = []
    for i, coords in enumerate(original_coords_list):
        try:
            length = calculate_path_length(coords)
            primitive_lengths.append((i, len(coords), length, coords))
        except Exception as e:
            primitive_lengths.append((i, len(coords), 0.0, coords))
    
    primitive_lengths.sort(key=lambda x: x[2])  # 按路径长度排序
    
    if len(primitive_lengths) > 0:
        print(f"  路径基元长度范围: {primitive_lengths[0][1]}-{primitive_lengths[-1][1]} 点")
        print(f"  路径长度范围: {primitive_lengths[0][2]:.1f}-{primitive_lengths[-1][2]:.1f} 米")
    
    # 2. 优化统计
    total_stats = {
        'total_primitives': len(original_coords_list),
        'primitives_optimized': 0,
        'total_points_trimmed': 0,
        'total_length_saved': 0.0,
        'optimization_time': 0.0
    }
    
    start_time = time.time()
    optimized_coords_list = []
    
    # 3. 按排序顺序逐个优化（端点裁剪算法）
    print(f"  >> 开始逐个裁剪路径基元（端点删除测试）...")
    
    # 初始化优化列表为原始坐标
    optimized_coords_list = original_coords_list.copy()
    
    for sort_idx, (original_idx, original_points, original_length, coords) in enumerate(primitive_lengths):
        # 显示主要进度节点和测试前几个路径的详细信息
        if (sort_idx + 1) % 100 == 0 or sort_idx == 0 or sort_idx == len(primitive_lengths) - 1:
            print(f"  优化进度: {sort_idx + 1}/{len(primitive_lengths)}")
        
        # 对前3个路径显示详细信息用于调试
        if sort_idx < 3:
            print(f"    调试路径#{original_idx}: {original_points}点, {original_length:.1f}米")
        
        # 执行端点裁剪算法（增量缓存优化版本）
        optimized_coords = optimize_single_primitive_pointwise_cleaning(
            coords, optimized_coords_list, original_idx, 
            dem_data, x_meters, y_meters, absolute_baseline_coverage,
            point_coverage_cache=point_coverage_cache
        )
        
        if optimized_coords is None:
            # 基元被完全删除
            optimized_coords_list[original_idx] = None
            total_stats['primitives_optimized'] += 1
            total_stats['total_points_trimmed'] += original_points
            total_stats['total_length_saved'] += original_length
            print(f"    ✅ 基元#{original_idx}被完全删除 ({original_points}点, {original_length:.1f}米)")
            
        elif len(optimized_coords) != len(coords):
            # 基元被部分优化
            optimized_length = calculate_path_length(optimized_coords)
            points_trimmed = original_points - len(optimized_coords)
            length_saved = original_length - optimized_length
            
            # 更新优化列表
            optimized_coords_list[original_idx] = optimized_coords
            
            total_stats['primitives_optimized'] += 1
            total_stats['total_points_trimmed'] += points_trimmed
            total_stats['total_length_saved'] += length_saved
        else:
            # 基元未改变
            optimized_coords_list[original_idx] = optimized_coords
    
    total_stats['optimization_time'] = time.time() - start_time
    
    # 过滤掉完全删除的基元（None值）
    final_optimized_coords_list = [coords for coords in optimized_coords_list if coords is not None and len(coords) > 0]
    deleted_primitives = len(optimized_coords_list) - len(final_optimized_coords_list)
    
    print(f"\n  🎯 优化完成!")
    print(f"    原始基元数: {total_stats['total_primitives']}")
    print(f"    完全删除基元: {deleted_primitives}")
    print(f"    剩余基元数: {len(final_optimized_coords_list)}")
    print(f"    部分优化基元: {total_stats['primitives_optimized'] - deleted_primitives}")
    print(f"    总计删除点数: {total_stats['total_points_trimmed']}")
    print(f"    总计节省长度: {total_stats['total_length_saved']:.1f}m")
    print(f"    优化耗时: {total_stats['optimization_time']:.2f}秒")
    
    total_stats['deleted_primitives'] = deleted_primitives
    total_stats['remaining_primitives'] = len(final_optimized_coords_list)
    
    return final_optimized_coords_list, total_stats

def create_optimization_comparison_visualization(task_area_identifier, output_dir, 
                                               dem_data, x_meters, y_meters,
                                               original_coords_list, optimized_coords_list,
                                               optimization_stats,
                                               split_points=None,
                                               show_endpoints=True):
    """
    创建优化前后对比可视化 - 模仿step_015.png右图风格
    """
    try:
        # 计算地形范围
        x_min, x_max = x_meters.min(), x_meters.max()
        y_min, y_max = y_meters.min(), y_meters.max()
        extent = [x_min, x_max, y_min, y_max]
        
        # 创建自定义地形色彩映射
        terrain_colors = ['#2E8B57', '#32CD32', '#ADFF2F', '#FFFF00', '#FFA500', '#FF6347', '#8B4513', '#FFFFFF']
        terrain_cmap = LinearSegmentedColormap.from_list('terrain_custom', terrain_colors, N=256)
        
        # 创建图形：1行2列布局
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10), dpi=150)
        fig.suptitle(f'Path Primitive Optimization Comparison - {task_area_identifier}', 
                     fontsize=16, fontweight='bold')
        
        # === 左图：优化前 ===
        ax1.imshow(dem_data, cmap=terrain_cmap, extent=extent, origin='lower', alpha=0.7)
        ax1.set_title(f'Before Optimization\n{len(original_coords_list)} primitives', 
                      fontsize=14, fontweight='bold')
        ax1.set_xlabel('X Coordinate (meters)', fontsize=12)
        ax1.set_ylabel('Y Coordinate (meters)', fontsize=12)
        
        # 绘制原始路径基元 - 修复：包含单点基元
        total_original_points = 0
        total_original_length = 0
        for i, coords in enumerate(original_coords_list):
            if coords is not None and len(coords) >= 1:  # 修复：包含单点基元
                # 🔧 修复Y轴方向：路径基元坐标需要与地形显示方向匹配
                # 由于imshow使用origin='lower'，而路径基元坐标是基于原始DEM坐标系，需要翻转Y坐标
                y_flipped = y_max + y_min - coords[:, 1]  # Y轴翻转公式
                
                if len(coords) == 1:
                    # 单点基元用散点图显示
                    ax1.scatter(coords[0, 0], y_flipped[0], 
                              color='red', s=30, alpha=0.9, marker='o')
                else:
                    # 多点基元用线条显示
                    ax1.plot(coords[:, 0], y_flipped, 
                            color='red', linewidth=2.0, alpha=0.8)
                    if show_endpoints:
                        ax1.scatter([coords[0, 0], coords[-1, 0]],
                                    [y_flipped[0], y_flipped[-1]],
                                    color='black', s=8, alpha=0.9, marker='o')
                
                total_original_points += len(coords)
                total_original_length += calculate_path_length(coords)
        
        # === 右图：优化后 ===
        ax2.imshow(dem_data, cmap=terrain_cmap, extent=extent, origin='lower', alpha=0.7)
        ax2.set_title(f'After Optimization\n{len(optimized_coords_list)} primitives', 
                      fontsize=14, fontweight='bold')
        ax2.set_xlabel('X Coordinate (meters)', fontsize=12)
        ax2.set_ylabel('Y Coordinate (meters)', fontsize=12)
        
        # 绘制优化后路径基元 - 修复：包含单点基元
        total_optimized_points = 0
        total_optimized_length = 0
        for i, coords in enumerate(optimized_coords_list):
            if coords is not None and len(coords) >= 1:  # 修复：包含单点基元
                # 🔧 修复Y轴方向：路径基元坐标需要与地形显示方向匹配
                # 由于imshow使用origin='lower'，而路径基元坐标是基于原始DEM坐标系，需要翻转Y坐标
                y_flipped = y_max + y_min - coords[:, 1]  # Y轴翻转公式
                
                if len(coords) == 1:
                    # 单点基元用散点图显示
                    ax2.scatter(coords[0, 0], y_flipped[0], 
                              color='blue', s=30, alpha=0.9, marker='o')
                else:
                    # 多点基元用线条显示
                    ax2.plot(coords[:, 0], y_flipped, 
                            color='blue', linewidth=2.0, alpha=0.8)
                    if show_endpoints:
                        ax2.scatter([coords[0, 0], coords[-1, 0]],
                                    [y_flipped[0], y_flipped[-1]],
                                    color='black', s=8, alpha=0.9, marker='o')
                # 统计优化后点数与长度
                total_optimized_points += len(coords)
                total_optimized_length += calculate_path_length(coords)
        # 若提供了切分点，叠加显示（橙色小点）
        if split_points is not None and len(split_points) > 0:
            sp = np.array(split_points)
            sp_yf = y_max + y_min - sp[:, 1]
            ax1.scatter(sp[:, 0], sp_yf, color='orange', s=10, alpha=0.9, marker='o', label='Split points')
            ax2.scatter(sp[:, 0], sp_yf, color='orange', s=10, alpha=0.9, marker='o')
        
        
        # 添加统计信息
        points_saved = total_original_points - total_optimized_points
        length_saved = total_original_length - total_optimized_length
        
        # 左图统计
        stats_text_orig = f'Total Points: {total_original_points:,}\nTotal Length: {total_original_length:.1f}m'
        ax1.text(0.02, 0.98, stats_text_orig, transform=ax1.transAxes,
                 verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                 fontsize=10, fontweight='bold')
        
        # 右图统计
        stats_text_opt = (f'Total Points: {total_optimized_points:,} (-{points_saved:,})\n'
                         f'Total Length: {total_optimized_length:.1f}m (-{length_saved:.1f}m)\n'
                         f'Points Reduction: {100*points_saved/total_original_points:.1f}%\n'
                         f'Length Reduction: {100*length_saved/total_original_length:.1f}%')
        
        ax2.text(0.02, 0.98, stats_text_opt, transform=ax2.transAxes,
                 verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8),
                 fontsize=10, fontweight='bold')
        
        # 添加优化算法统计信息到右图底部
        opt_stats_text = (f"Optimization Stats:\n"
                         f"• Primitives Optimized: {optimization_stats.get('primitives_optimized', 0)}\n"
                         f"• Processing Time: {optimization_stats.get('optimization_time', 0):.2f}s")
        
        ax2.text(0.02, 0.02, opt_stats_text, transform=ax2.transAxes,
                 verticalalignment='bottom', bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8),
                 fontsize=10)
        
        # 设置网格和坐标轴
        ax1.grid(True, alpha=0.3)
        ax2.grid(True, alpha=0.3)
        ax1.set_aspect('equal')
        ax2.set_aspect('equal')
        
        # 保存图像
        comparison_file = os.path.join(output_dir, f'{task_area_identifier}_optimization_comparison.png')
        plt.tight_layout()
        plt.savefig(comparison_file, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"  >> 优化对比图已保存: {comparison_file}")
        
        return comparison_file
        
    except Exception as e:
        print(f"  >> 可视化生成失败: {e}")
        return None

def optimize_path_primitives_for_task_area(task_area_identifier, primitives_dir, output_dir, args):
    """
    优化单个任务区域的路径基元 - 端点收缩算法
    
    Args:
        task_area_identifier: 任务区域标识符，如 'area_complex_mountain_01_std_249.7'
        primitives_dir: 原始路径基元目录，如 'path_primitives_results'
        output_dir: 优化结果输出目录
        args: 命令行参数
    """
    # 输入和输出目录
    primitives_input_dir = os.path.join(primitives_dir, task_area_identifier)
    task_output_dir = os.path.join(output_dir, task_area_identifier)
    
    # 检查输入目录是否存在
    if not os.path.exists(primitives_input_dir):
        print(f"\n>> 路径基元输入目录不存在: {primitives_input_dir}")
        return None, None
    
    # 创建输出目录
    os.makedirs(task_output_dir, exist_ok=True)

    print(f"\n{Fore.CYAN}{Style.BRIGHT}{'='*20} 优化路径基元: {task_area_identifier} {'='*20}{Style.RESET_ALL}")
    area_start_time = time.time()

    # 加载原始路径基元数据
    primitives_file = os.path.join(primitives_input_dir, 'path_primitives.npy')
    if not os.path.exists(primitives_file):
        print(f"  >> 路径基元文件不存在: {primitives_file}")
        return None, None
    
    print(f"  >> 加载路径基元数据: {primitives_file}")
    try:
        original_data = np.load(primitives_file, allow_pickle=True).item()
        original_primitives = original_data['primitives']
        dem_data = original_data.get('dem_data')
        x_meters = original_data.get('x_meters') 
        y_meters = original_data.get('y_meters')
        
        print(f"  >> 加载了 {len(original_primitives)} 个原始路径基元")
        print(f"  >> 原始覆盖率: {original_data.get('coverage_percent', 0):.2f}%")
        
    except Exception as e:
        print(f"  >> 路径基元数据加载失败: {e}")
        return None, None
        
    # 验证数据完整性
    if dem_data is None or x_meters is None or y_meters is None:
        print(f"  >> 路径基元数据不完整，缺少地形数据")
        return None, None
        
    if len(original_primitives) == 0:
        print(f"  >> 没有找到路径基元数据")
        return None, None
    
    # 可选：在端点裁剪前按曲率（转角）进行预切分
    split_points = None
    if getattr(args, 'pre_split_by_curvature', False):
        print(f"  >> 预切分（按转角）: angle>{args.pre_split_angle_deg:.1f}°, 最小段点数={args.pre_split_min_points}, 窗口half={args.pre_split_window_half}, 最小弧长={args.pre_split_min_arc_m}m, 采样间距={args.pre_split_resample_spacing_m}m")
        pre_count = len(original_primitives)
        original_primitives, total_splits, split_points = pre_split_primitives_by_curvature(
            original_primitives,
            angle_deg_threshold=args.pre_split_angle_deg,
            min_segment_points=args.pre_split_min_points,
            window_half=args.pre_split_window_half,
            min_arc_m=args.pre_split_min_arc_m,
            resample_spacing_m=args.pre_split_resample_spacing_m
        )
        print(f"     - 基元数: {pre_count} → {len(original_primitives)} (+{total_splits} 次切分)")

    # 方案1：用我自己的计算方法重新计算基准，确保一致性
    print(f"  >> 用当前计算方法重新计算基准覆盖率...")
    
    # 提取原始坐标用于计算
    original_coords_for_coverage = []
    for prim in original_primitives:
        coords = extract_coordinates_from_primitive(prim)
        if coords is not None:
            original_coords_for_coverage.append(coords)
    
    # 用当前方法计算基准覆盖率（确保计算方法一致）
    # 首次计算使用原始方法（无缓存）
    dynamic_baseline_coverage = calculate_coverage_percentage_incremental(
        original_coords_for_coverage, dem_data, x_meters, y_meters, point_coverage_cache=None
    )
    
    print(f"  >> 04脚本保存基准: {original_data.get('coverage_percent', 0):.2f}%")
    print(f"  >> 动态计算基准: {dynamic_baseline_coverage:.2f}%")
    print(f"  >> 使用动态基准确保计算一致性")
    
    # === 增量优化：预计算点覆盖缓存 ===
    print(f"\n  🚀 增量优化模式：预计算点覆盖缓存")
    cache_start_time = time.time()
    point_coverage_cache = precompute_point_coverage_cache(
        original_coords_for_coverage, dem_data, x_meters, y_meters
    )
    cache_time = time.time() - cache_start_time
    print(f"      [缓存] 耗时: {cache_time:.2f}秒")
    
    # 执行优化（使用动态基准覆盖率 + 缓存）
    optimized_coords_list, optimization_stats = optimize_all_primitives(
        original_primitives, dem_data, x_meters, y_meters, dynamic_baseline_coverage,
        point_coverage_cache=point_coverage_cache
    )
    
    if len(optimized_coords_list) == 0:
        print(f"  >> 优化失败，没有有效的路径基元")
        return None, None
    
    # 计算优化后覆盖率（使用增量缓存）
    print(f"  >> 计算优化后覆盖率...")
    optimized_coverage = calculate_coverage_percentage_incremental(
        optimized_coords_list, dem_data, x_meters, y_meters, point_coverage_cache
    )
    print(f"  >> 优化后覆盖率: {optimized_coverage:.2f}%")
    
    # 验证覆盖率变化
    coverage_change = optimized_coverage - dynamic_baseline_coverage
    if coverage_change >= -0.01:  # 允许微小误差
        print(f"  >> ✅ 覆盖率验证通过: 变化 {coverage_change:+.2f}%")
    else:
        print(f"  >> ⚠️ 覆盖率下降: 变化 {coverage_change:+.2f}%")
    
    # 将覆盖率信息添加到统计中
    optimization_stats['original_coverage'] = dynamic_baseline_coverage
    optimization_stats['optimized_coverage'] = optimized_coverage
    optimization_stats['coverage_change'] = coverage_change
    
    # 生成对比可视化
    print(f"  >> 生成优化前后对比可视化...")
    
    # 提取原始坐标用于可视化
    original_coords_for_viz = []
    for prim in original_primitives:
        coords = extract_coordinates_from_primitive(prim)
        if coords is not None:
            original_coords_for_viz.append(coords)
    
    create_optimization_comparison_visualization(
        task_area_identifier, task_output_dir, 
        dem_data, x_meters, y_meters,
        original_coords_for_viz, optimized_coords_list,
        optimization_stats,
        split_points=split_points
    )
    
    # 保存优化后的路径基元 (与03脚本完全相同格式)
    print(f"  >> 保存优化结果...")
    
    # 构建与03脚本相同的数据结构
    # 将优化后的坐标列表转换为03脚本的primitive格式
    optimized_primitives = []
    for coords in optimized_coords_list:
        if coords is not None and len(coords) > 0:
            # 计算等高线高度 (使用第一个点的Z坐标)
            contour_elevation = float(coords[0, 2]) if len(coords) > 0 else 300.0
            
            primitive = {
                'points': coords,
                'coverage_contribution': 0,  # 占位值
                'length': calculate_path_length(coords) if len(coords) > 1 else 0,
                'contour_elevation': contour_elevation  # 05脚本需要的字段
            }
            optimized_primitives.append(primitive)
    
    # 构建完整的primitive_data字典 (模仿03脚本格式)
    primitive_data = {
        'primitives': optimized_primitives,
        'coverage_mask': np.ones(dem_data.shape, dtype=bool),  # 占位值
        'task_mask': np.ones(dem_data.shape, dtype=bool),     # 占位值
        'coverage_percent': float(optimization_stats.get('optimized_coverage', 99.0)),
        'total_primitives': len(optimized_primitives),
        'attempted_seeds': [],      # 占位值
        'successful_seeds': [],     # 占位值
        'failed_seeds': [],         # 占位值
        'seed_failure_stats': {},   # 占位值
        'contour_collection': None, # 占位值
        'dem_data': dem_data,
        'x_meters': x_meters,
        'y_meters': y_meters,
        'x_coords': x_meters,  # 占位值
        'y_coords': y_meters   # 占位值
    }
    
    # 主基元文件 - 与03脚本格式完全一致
    primitives_file = os.path.join(task_output_dir, 'path_primitives.npy')
    np.save(primitives_file, primitive_data)
    print(f"    ✅ 路径基元文件: path_primitives.npy ({len(optimized_primitives)}个基元)")
    
    # 保存单独基元文件 (与03脚本一致)
    for i, primitive in enumerate(optimized_primitives):
        primitive_file = os.path.join(task_output_dir, f'primitive_{i:03d}.npy')
        np.save(primitive_file, primitive['points'])
    print(f"    ✅ 单独基元文件: primitive_000.npy - primitive_{len(optimized_primitives)-1:03d}.npy")
    
    # 保存详细数据文件 (用于分析)
    optimized_data = {
        'optimized_primitives': optimized_coords_list,
        'original_primitives': original_coords_for_viz,
        'dem_data': dem_data,
        'x_meters': x_meters,
        'y_meters': y_meters,
        'optimization_stats': optimization_stats,
        'original_primitive_count': len(original_coords_for_viz),
        'optimized_primitive_count': len(optimized_coords_list)
    }
    
    detailed_file = os.path.join(task_output_dir, 'optimized_path_primitives.npy')
    np.save(detailed_file, optimized_data)
    print(f"    ✅ 详细数据文件: optimized_path_primitives.npy")
    
    # 输出最终统计
    total_time = time.time() - area_start_time
    print(f"\n  {Fore.GREEN}✅ 优化完成!{Style.RESET_ALL}")
    print(f"  📊 优化统计:")
    print(f"    • 原始路径基元: {len(original_coords_for_viz)}")
    print(f"    • 优化后路径基元: {len(optimized_coords_list)}")
    print(f"    • 成功优化: {optimization_stats.get('primitives_optimized', 0)}")
    print(f"    • 删除点数: {optimization_stats.get('total_points_trimmed', 0)}")
    print(f"    • 节省长度: {optimization_stats.get('total_length_saved', 0):.1f}m")
    print(f"    • 原始覆盖率: {optimization_stats.get('original_coverage', 0):.2f}%")
    print(f"    • 优化后覆盖率: {optimization_stats.get('optimized_coverage', 0):.2f}%")
    print(f"    • 覆盖率变化: {optimization_stats.get('coverage_change', 0):+.2f}%")
    print(f"    • 总耗时: {total_time:.2f}秒")
    print(f"  📁 结果保存在: {task_output_dir}")
    
    return optimized_coords_list, optimization_stats

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='路径基元优化脚本 - 端点收缩算法（支持按曲率预切分）')
    parser.add_argument('--input-dir', default='path_primitives_results',
                       help='输入路径基元目录 (默认: path_primitives_results)')
    parser.add_argument('--output-dir', default='optimized_path_primitives',
                       help='输出优化结果目录 (默认: optimized_path_primitives)')
    parser.add_argument('--area-id', default=None,
                       help='指定处理的任务区域ID，如果不指定则处理所有区域')
    parser.add_argument('--test-mode', action='store_true',
                       help='测试模式：只处理第一个任务区域')
    parser.add_argument('--clear-output', action='store_true',
                       help='清空输出目录')
    # 预切分参数
    parser.add_argument('--pre-split-by-curvature', dest='pre_split_by_curvature', action='store_true', default=True,
                       help='在端点裁剪前，按曲率（转角阈值）切分基元（无缝隙）（默认启用）')
    parser.add_argument('--no-pre-split', dest='pre_split_by_curvature', action='store_false',
                       help='禁用预切分')
    parser.add_argument('--pre-split-angle-deg', dest='pre_split_angle_deg', type=float, default=55.0,
                       help='转角阈值（度），大于该阈值的位置会作为切分点（默认55°）')
    parser.add_argument('--pre-split-min-points', dest='pre_split_min_points', type=int, default=3,
                       help='切分后每段的最小点数（默认3）')
    parser.add_argument('--pre-split-window-half', dest='pre_split_window_half', type=int, default=5,
                       help='窗口半宽（点），用于稳健估计转角；5等价于11点窗口（默认5）')
    parser.add_argument('--pre-split-min-arc-m', dest='pre_split_min_arc_m', type=float, default=50.0,
                       help='相邻切分点之间的最小弧长（米），用于滞回抑制密集切分（默认50m）')
    parser.add_argument('--pre-split-resample-spacing-m', dest='pre_split_resample_spacing_m', type=float, default=0.0,
                       help='预切分前对折线按最小点间距（米）做下采样，降低噪声（默认0禁用）')
    
    args = parser.parse_args()
    
    input_dir = args.input_dir
    output_dir = args.output_dir
    area_id = args.area_id
    
    print(f"{Fore.CYAN}{Style.BRIGHT}{'='*60}")
    print(f"🔧 路径基元优化脚本 - 端点收缩算法")
    print(f"{'='*60}{Style.RESET_ALL}")
    print(f"输入目录: {input_dir}")
    print(f"输出目录: {output_dir}")
    
    # 清空输出目录
    if args.clear_output and os.path.exists(output_dir):
        print(f"清空输出目录: {output_dir}")
        shutil.rmtree(output_dir)
    
    # 创建输出目录
    print(f"创建输出目录: {output_dir}")
    os.makedirs(output_dir, exist_ok=True)
    
    # 查找任务区域
    if area_id:
        # 处理指定区域
        task_area_identifiers = [area_id]
    else:
        # 查找所有任务区域目录
        if not os.path.exists(input_dir):
            print(f"❌ 输入目录不存在: {input_dir}")
            return

        task_area_identifiers = []
        for item in os.listdir(input_dir):
            item_path = os.path.join(input_dir, item)
            if os.path.isdir(item_path) and item.startswith('area_'):
                # 检查是否有路径基元文件
                primitives_file = os.path.join(item_path, 'path_primitives.npy')
                if os.path.exists(primitives_file):
                    task_area_identifiers.append(item)
        
        task_area_identifiers.sort()  # 按名称排序
    
    if len(task_area_identifiers) == 0:
        print("❌ 没有找到有效的任务区域目录")
        return
    
        # 测试模式：只处理第一个任务区域
    if args.test_mode:
        if len(task_area_identifiers) > 0:
            test_task_area = task_area_identifiers[0]
            task_area_identifiers = [test_task_area]
            print(f"{Fore.YELLOW}🧪 测试模式：只处理第一个任务区域 {test_task_area}{Style.RESET_ALL}")
    
    print(f"找到 {len(task_area_identifiers)} 个任务区域需要优化:")
    for task_id in task_area_identifiers:
        print(f"  - {task_id}")
    
    # 处理每个任务区域
    script_start_time = time.time()
    total_optimized = 0
    total_failed = 0
    
    for task_area_identifier in task_area_identifiers:
        try:
            optimized_primitives, optimization_stats = optimize_path_primitives_for_task_area(
                task_area_identifier, input_dir, output_dir, args
            )
            
            if optimized_primitives is not None:
                total_optimized += 1
            else:
                total_failed += 1
                
        except Exception as e:
            print(f"\n❌ 处理任务区域 {task_area_identifier} 时发生错误: {e}")
            total_failed += 1
    
    # 输出总结
    total_time = time.time() - script_start_time
    print(f"\n{Fore.GREEN}{Style.BRIGHT}{'='*60}")
    print(f"🎯 路径基元优化完成!")
    print(f"{'='*60}{Style.RESET_ALL}")
    print(f"✅ 成功优化: {total_optimized} 个任务区域")
    print(f"❌ 优化失败: {total_failed} 个任务区域")
    print(f"⏱️  总耗时: {total_time:.2f} 秒")
    print(f"📁 优化结果保存在: {output_dir}")

if __name__ == '__main__':
    main() 