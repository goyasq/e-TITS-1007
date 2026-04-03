#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
03_generate_path_primitives.py: CAPG Stage I - Generates raw contour-aligned
coverage primitives from a DEM. For each terrain, this script grows primitives
along elevation contours using a coverage-driven growth process with bounded-overlap
constraints, targeting 99.9% ground coverage. Output: raw primitives (~413 per km2).
See README.md for overall project structure and pipeline execution order.
"""


"""
03_generate_path_primitives.py: CAPG Stage I - Generates contour-aligned path primitives by extracting contours from DEM at 1-meter intervals and growing path segments along contour lines. Achieves approximately 99.9% terrain coverage using a dynamic overlap strategy that balances coverage density with computational efficiency.

See README.md for overall project structure and pipeline execution order.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.patches import Circle
from matplotlib.colors import LinearSegmentedColormap

# 强制UTF-8编码以支持emoji字符
if sys.platform == 'win32':
    import codecs
    import io
    # Windows兼容的UTF-8设置
    if hasattr(sys.stdout, 'detach'):
        sys.stdout = codecs.getwriter('utf-8')(sys.stdout.detach())
    else:
        # 备用方案：设置环境变量
        os.environ['PYTHONIOENCODING'] = 'utf-8'

# 配置matplotlib以支持中文字体显示，彻底解决字体警告
import matplotlib
matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans', 'Arial']
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
# 彻底屏蔽所有字体相关警告
import warnings
warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')
warnings.filterwarnings('ignore', category=UserWarning, message='.*missing from font.*')
# 设置matplotlib使用英文文本，避免字体问题
import locale
locale.setlocale(locale.LC_ALL, 'C')
# from scipy.spatial.distance import cdist  # 暂时注释掉，性能优化后再考虑
from scipy import interpolate
from scipy.ndimage import gaussian_filter
import random
import time
import argparse
from collections import defaultdict
import shutil # For deleting output directory
import glob # For finding files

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

# Global script start time
SCRIPT_START_TIME = time.time()

# --- Global Configuration (can be overridden by args or adjusted) ---
# ✈ 基于DJI M300 RTK + Zenmuse P1相机的真实参数
DEFAULT_FLIGHT_HEIGHT = 50.0  # 飞行高度 (m)
DEFAULT_HORIZONTAL_FOV = 84.0  # Zenmuse P1水平FOV (度) - 24mm镜头
DEFAULT_VERTICAL_FOV = 56.0    # Zenmuse P1垂直FOV (度) - 基于4:3传感器
DEFAULT_GROWTH_STEP = 8.0  # 减小步长以提高覆盖密度
DEFAULT_MIN_UNCOVERED_RATIO = 0.6  # 平衡重叠控制，避免过于严格
DEFAULT_CONTOUR_INTERVAL = 1.0  # Restored to original value for paper reproducibility (was changed 0.5 on Nov-4)
DEFAULT_CHAIN_RADIUS = 120.0   # Chain generation: max distance (m) from last primitive endpoint to consider a chain seed
EFFECTIVE_DELTA_Z_TOL = 5.0 # New: Tolerance for Z coordinate adjustment
DEFAULT_TARGET_COVERAGE = 99.9  # 目标设置为99.9%，更现实的完全覆盖目标
DEFAULT_TARGET_OVERLAP = 15.0
DEFAULT_MAX_FAILED_ATTEMPTS = 500  # 大幅增加失败尝试次数以达到99.9%目标
DEFAULT_MAX_SEED_ATTEMPTS = 800   # 大幅增加种子尝试次数
DEFAULT_GAUSSIAN_SIGMA = 1.0
DEFAULT_VISUALIZATION_INTERVAL = 20  # 鹅优化测试：启用过程可视化，每20个基元可视化一次
DEFAULT_MIN_PRIMITIVE_POINTS = 1    # 允许单点路径基元（种子点），不因长度拒绝

# ===== 简化模式配置 - 保留基础功能和消融实验 =====
# Configuration for different modes (简化版 - 保留核心功能)
UNIFIED_MODES = {
    'baseline': {
        'description': 'Standard baseline mode with altitude quantization',
        'use_quantization': True,
        'input_dir': 'task_areas',
        'output_dir': 'path_primitives_results',
        'test_mode': False,
        'analysis_only': False
    },
    'no_quantization': {
        'description': 'Ablation study mode without altitude quantization (消融实验)',
        'use_quantization': False,
        'input_dir': 'task_areas',
        'output_dir': 'path_primitives_no_quant',
        'test_mode': False,
        'analysis_only': False
    }
    # ===== 复杂质量分析模式已注释 =====
    # 'quality_analysis': {...}  # COMMENTED OUT - 等高线质量分析功能已禁用
    # 'test_quality': {...}      # COMMENTED OUT - 质量测试功能已禁用
}

VISUALIZATION_PRIMITIVE_INTERVAL = 50 # Visualize after every N primitives, or at the end.

# --- Helper Functions (Many will be part of the main processing function or class) ---

# ===== 复杂等高线质量计算已注释 - 使用简化版本 =====
# def calculate_contour_quality_matrix(...): (COMMENTED OUT - 复杂功能已禁用)
# 原始的质量计算函数包含复杂的算法，已被简化

def calculate_basic_contour_coverage(contour_collection, dem_shape):
    """
    简化的等高线覆盖计算 - 替代复杂的质量矩阵
    只计算基础的等高线分布，不进行复杂的质量评估
    """
    coverage_matrix = np.zeros(dem_shape, dtype=float)
    
    for level_data in contour_collection:
        for contour_obj in level_data['contours']:
            coords = contour_obj['coords']
            # 对等高线上的点进行采样标记
            for i in range(0, len(coords), max(1, len(coords)//50)):  # 采样，避免过密
                coord = coords[i]
                # 坐标可能是实际坐标，需要转换为像素索引
                # 这里简化处理，使用相对位置
                x_idx = int((i / len(coords)) * dem_shape[1])
                y_idx = int((i / len(coords)) * dem_shape[0])
                if 0 <= x_idx < dem_shape[1] and 0 <= y_idx < dem_shape[0]:
                    coverage_matrix[y_idx, x_idx] = 1.0
    
    return coverage_matrix

# ===== 原始复杂质量计算函数已注释 =====
# def _calculate_original_quality_matrix(...): (COMMENTED OUT - 复杂功能已禁用)
# 原始函数包含复杂的降采样和插值算法，已被简化
def _calculate_original_quality_matrix_DISABLED():
    """
    原始等高线质量计算算法（已禁用 - 功能过于复杂）
    """
    # 降采样因子：每4个像素计算一次，然后插值
    downsample_factor = 4
    small_shape = (dem_shape[0] // downsample_factor + 1, dem_shape[1] // downsample_factor + 1)
    
    quality_matrix_small = np.zeros(small_shape, dtype=np.float32)
    contour_density_small = np.zeros(small_shape, dtype=np.float32)
    
    print(f"    优化计算：降采样到 {small_shape} (原始: {dem_shape})")
    
    # 计算像素到坐标的映射（降采样版本）
    def coord_to_pixel_small(x, y):
        i = np.clip(np.searchsorted(y_coords, y) // downsample_factor, 0, small_shape[0] - 1)
        j = np.clip(np.searchsorted(x_coords, x) // downsample_factor, 0, small_shape[1] - 1)
        return i, j
    
    # 遍历所有等高线（只处理较重要的等高线）
    total_contours = sum(len(level_data['contours']) for level_data in contour_collection)
    processed_contours = 0
    
    for level_data in contour_collection:
        for contour_obj in level_data['contours']:
            contour_coords = contour_obj['coords']
            
            if len(contour_coords) < 5:  # 提高最小长度要求
                continue
                
            # 计算等高线长度
            contour_length = 0.0
            for k in range(1, len(contour_coords)):
                dx = contour_coords[k][0] - contour_coords[k-1][0]
                dy = contour_coords[k][1] - contour_coords[k-1][1]
                contour_length += np.sqrt(dx*dx + dy*dy)
            
            # 跳过太短的等高线（降低要求）
            if contour_length < 20.0:
                continue
            
            # 检查是否为闭合曲线
            is_closed = np.sqrt((contour_coords[0][0] - contour_coords[-1][0])**2 + 
                              (contour_coords[0][1] - contour_coords[-1][1])**2) < 20.0
            
            # 重新设计质量权重：主要基于长度和闭合性，小环形给予低分
            length_weight = min(1.0, contour_length / 50.0)   # 长度权重：50米满分
            
            if is_closed:
                # 闭合环形：根据周长判断 - 小环形质量低，大环形质量高
                if contour_length < 100.0:  # 小环形（<100米周长）
                    closure_weight = 0.3     # 低质量
                elif contour_length < 200.0:  # 中等环形
                    closure_weight = 0.7
                else:  # 大环形（>200米周长）
                    closure_weight = 1.2     # 高质量
            else:
                # 开放等高线：中等质量
                closure_weight = 1.0
            
            quality_score = length_weight * closure_weight
            quality_score = np.clip(quality_score, 0.0, 1.2)  # 允许超过1.0
            
            # 大幅减少采样点数
            sample_step = max(1, len(contour_coords) // 10)  # 最多10个采样点
            
            for coord in contour_coords[::sample_step]:
                center_i, center_j = coord_to_pixel_small(coord[0], coord[1])
                
                # 减小影响半径
                radius_pixels = 2  # 固定小半径
                
                for di in range(-radius_pixels, radius_pixels + 1):
                    for dj in range(-radius_pixels, radius_pixels + 1):
                        ni, nj = center_i + di, center_j + dj
                        if 0 <= ni < small_shape[0] and 0 <= nj < small_shape[1]:
                            distance = max(1, np.sqrt(di*di + dj*dj))
                            distance_weight = 1.0 / distance  # 简化距离权重
                            weighted_quality = quality_score * distance_weight
                            
                            # 累积质量分数
                            quality_matrix_small[ni, nj] = max(quality_matrix_small[ni, nj], weighted_quality)
                            contour_density_small[ni, nj] += distance_weight
            
            processed_contours += 1
            if processed_contours % 100 == 0:
                print(f"    处理等高线进度: {processed_contours}/{total_contours}")
    
    # 标准化密度矩阵
    max_density = np.max(contour_density_small)
    if max_density > 0:
        contour_density_small /= max_density
    
    # 重新组合质量指标：密集度是主要因素
    # 密集度权重70%，基础质量权重30%
    final_quality_small = quality_matrix_small * 0.3 + contour_density_small * 0.7
    
    # 双线性插值到原始尺寸
    from scipy.ndimage import zoom
    zoom_factor_y = dem_shape[0] / small_shape[0]
    zoom_factor_x = dem_shape[1] / small_shape[1]
    
    final_quality_matrix = zoom(final_quality_small, (zoom_factor_y, zoom_factor_x), order=1)
    
    # 确保尺寸匹配
    if final_quality_matrix.shape != dem_shape:
        final_quality_matrix = final_quality_matrix[:dem_shape[0], :dem_shape[1]]
    
    # 轻微平滑
    from scipy.ndimage import gaussian_filter
    final_quality_matrix = gaussian_filter(final_quality_matrix, sigma=1.0)
    
    return np.clip(final_quality_matrix, 0.0, 1.0)

# ===== 改进版复杂质量计算函数已注释 =====
# def _calculate_improved_quality_matrix(...): (COMMENTED OUT - 复杂功能已禁用)
def _calculate_improved_quality_matrix_DISABLED():
    """
    改进的等高线质量计算算法（已禁用 - 功能过于复杂）
    修复原始算法过于严格的问题，使山地区域有更合理的高质量比例
    """
    downsample_factor = 4
    small_shape = (dem_shape[0] // downsample_factor + 1, dem_shape[1] // downsample_factor + 1)
    
    quality_matrix_small = np.zeros(small_shape, dtype=np.float32)
    contour_density_small = np.zeros(small_shape, dtype=np.float32)
    
    def coord_to_pixel_small(x, y):
        i = np.clip(np.searchsorted(y_coords, y) // downsample_factor, 0, small_shape[0] - 1)
        j = np.clip(np.searchsorted(x_coords, x) // downsample_factor, 0, small_shape[1] - 1)
        return i, j
    
    # 改进1：地形复杂度自适应
    elevation_std = np.nanstd(dem_data)
    complexity_factor = min(1.5, elevation_std / 200.0)  # 标准差200米为基准
    
    print(f"    地形复杂度系数: {complexity_factor:.3f} (标准差: {elevation_std:.1f}m)")
    
    processed_contours = 0
    for level_data in contour_collection:
        for contour_obj in level_data['contours']:
            contour_coords = contour_obj['coords']
            
            # 改进2：降低最小点数要求（5->3）
            if len(contour_coords) < 3:
                continue
                
            # 计算等高线长度
            contour_length = 0.0
            for k in range(1, len(contour_coords)):
                dx = contour_coords[k][0] - contour_coords[k-1][0]
                dy = contour_coords[k][1] - contour_coords[k-1][1]
                contour_length += np.sqrt(dx*dx + dy*dy)
            
            # 改进3：降低长度要求（20米->10米）
            if contour_length < 10.0:
                continue
            
            # 检查是否为闭合曲线
            is_closed = np.sqrt((contour_coords[0][0] - contour_coords[-1][0])**2 + 
                              (contour_coords[0][1] - contour_coords[-1][1])**2) < 15.0  # 稍微放松闭合判断
            
            # 改进4：重新调整质量权重
            length_weight = min(1.2, contour_length / 40.0)  # 降低长度标准（50->40）
            
            if is_closed:
                # 改进5：提高小环形质量，它们在山地很重要
                if contour_length < 80.0:   # 降低小环形阈值（100->80）
                    closure_weight = 0.6    # 提高小环形质量（0.3->0.6）
                elif contour_length < 160.0:  # 降低中等环形阈值（200->160）
                    closure_weight = 0.9    # 提高中等环形质量（0.7->0.9）
                else:
                    closure_weight = 1.3    # 略微提高大环形质量（1.2->1.3）
            else:
                closure_weight = 1.1       # 提高开放等高线质量（1.0->1.1）
            
            # 改进6：应用地形复杂度因子
            quality_score = length_weight * closure_weight * complexity_factor
            quality_score = np.clip(quality_score, 0.0, 1.5)  # 允许更高分数
            
            # 改进7：更细密的采样（10个点->15个点）
            sample_step = max(1, len(contour_coords) // 15)
            
            for coord in contour_coords[::sample_step]:
                center_i, center_j = coord_to_pixel_small(coord[0], coord[1])
                
                # 改进8：稍微扩大影响半径
                radius_pixels = 3  # 2->3
                
                for di in range(-radius_pixels, radius_pixels + 1):
                    for dj in range(-radius_pixels, radius_pixels + 1):
                        ni, nj = center_i + di, center_j + dj
                        if 0 <= ni < small_shape[0] and 0 <= nj < small_shape[1]:
                            distance = max(1, np.sqrt(di*di + dj*dj))
                            distance_weight = 1.2 / distance  # 稍微提高距离权重
                            weighted_quality = quality_score * distance_weight
                            
                            quality_matrix_small[ni, nj] = max(quality_matrix_small[ni, nj], weighted_quality)
                            contour_density_small[ni, nj] += distance_weight
            
            processed_contours += 1
    
    print(f"    处理了 {processed_contours} 条改进质量等高线")
    
    # 标准化密度矩阵
    max_density = np.max(contour_density_small)
    if max_density > 0:
        contour_density_small /= max_density
    
    #  改进9：重新平衡权重（质量30%->50%，密度70%->50%）
    final_quality_small = quality_matrix_small * 0.5 + contour_density_small * 0.5
    
    # 插值到原始尺寸
    from scipy.ndimage import zoom
    zoom_factor_y = dem_shape[0] / small_shape[0]
    zoom_factor_x = dem_shape[1] / small_shape[1]
    
    final_quality_matrix = zoom(final_quality_small, (zoom_factor_y, zoom_factor_x), order=1)
    
    # 确保尺寸匹配
    if final_quality_matrix.shape != dem_shape:
        final_quality_matrix = final_quality_matrix[:dem_shape[0], :dem_shape[1]]
    
    #  改进10：轻微平滑，保持更多细节
    final_quality_matrix = gaussian_filter(final_quality_matrix, sigma=0.8)  # 1.0->0.8
    
    return np.clip(final_quality_matrix, 0.0, 1.0)


def create_contour_quality_visualization(task_area_identifier, output_dir, quality_matrix, dem_data, x_meters, y_meters):
    """创建等高线质量矩阵可视化"""
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        from matplotlib.colors import LinearSegmentedColormap
        
        # 设置中文字体
        matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
        matplotlib.rcParams['axes.unicode_minus'] = False
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        extent = [x_meters.min(), x_meters.max(), y_meters.min(), y_meters.max()]
        
        # 1. 原始DEM
        terrain_colors = ['#2E8B57', '#228B22', '#32CD32', '#9ACD32', '#DAA520', '#CD853F', '#A0522D']
        terrain_cmap = LinearSegmentedColormap.from_list('terrain', terrain_colors, N=256)
        
        im1 = ax1.imshow(dem_data, cmap=terrain_cmap, extent=extent, origin='lower', alpha=0.8)
        ax1.set_title(f'Original Terrain Data\n{task_area_identifier}', fontsize=12)
        ax1.set_xlabel('X Coordinate (meters)')
        ax1.set_ylabel('Y Coordinate (meters)')
        plt.colorbar(im1, ax=ax1, label='海拔 (米)')
        
        # 2. 等高线质量矩阵
        quality_colors = ['#FF0000', '#FF4500', '#FFA500', '#FFD700', '#ADFF2F', '#00FF00', '#0000FF']
        quality_cmap = LinearSegmentedColormap.from_list('quality', quality_colors, N=256)
        
        im2 = ax2.imshow(quality_matrix, cmap=quality_cmap, extent=extent, origin='lower', vmin=0, vmax=1)
        ax2.set_title('Contour Quality Distribution\n(Red=Low Quality, Blue=High Quality)', fontsize=12)
        ax2.set_xlabel('X Coordinate (meters)')
        ax2.set_ylabel('Y Coordinate (meters)')
        cbar2 = plt.colorbar(im2, ax=ax2, label='质量指数 (0-1)')
        
        # 3. 质量阈值分区（更新阈值：50%为分界线）
        quality_zones = np.zeros_like(quality_matrix)
        quality_zones[quality_matrix <= 0.5] = 1  # 低质量区域（使用环形路径）
        quality_zones[(quality_matrix > 0.5) & (quality_matrix <= 0.8)] = 2  # 高质量区域（等高线）
        quality_zones[quality_matrix > 0.8] = 3  # 极高质量区域
        
        zone_colors = ['white', 'red', 'yellow', 'green']
        zone_cmap = LinearSegmentedColormap.from_list('zones', zone_colors, N=4)
        
        im3 = ax3.imshow(quality_zones, cmap=zone_cmap, extent=extent, origin='lower', vmin=0, vmax=3)
        ax3.set_title('Contour Quality Zones\n(Red=Low, Yellow=Medium, Green=High)', fontsize=12)
        ax3.set_xlabel('X Coordinate (meters)')
        ax3.set_ylabel('Y Coordinate (meters)')
        
        # 添加分区标签
        zone_labels = ['无数据', '低质量区域(环形路径)', '高质量区域(等高线)', '极高质量区域']
        cbar3 = plt.colorbar(im3, ax=ax3, ticks=[0, 1, 2, 3])
        cbar3.set_ticklabels(zone_labels)
        
        # 4. 质量统计直方图
        valid_quality = quality_matrix[quality_matrix > 0]
        ax4.hist(valid_quality, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        ax4.set_title('Contour Quality Distribution Statistics', fontsize=12)
        ax4.set_xlabel('Quality Index')
        ax4.set_ylabel('Pixel Count')
        ax4.grid(True, alpha=0.3)
        
        # 添加统计信息
        stats_text = f'平均质量: {np.mean(valid_quality):.3f}\n'
        stats_text += f'标准差: {np.std(valid_quality):.3f}\n'
        stats_text += f'最大值: {np.max(valid_quality):.3f}\n'
        stats_text += f'最小值: {np.min(valid_quality):.3f}\n'
        stats_text += f'高质量区域: {np.sum(quality_matrix > 0.6) / np.sum(quality_matrix > 0) * 100:.1f}%\n'
        stats_text += f'低质量区域: {np.sum(quality_matrix <= 0.3) / np.sum(quality_matrix > 0) * 100:.1f}%'
        
        ax4.text(0.05, 0.95, stats_text, transform=ax4.transAxes, fontsize=10,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        
        # 保存图像
        quality_viz_file = os.path.join(output_dir, f'{task_area_identifier}_contour_quality.png')
        plt.savefig(quality_viz_file, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"    等高线质量可视化已保存: {quality_viz_file}")
        
        # 保存质量矩阵数据（稀疏格式）
        sparse_quality_file = os.path.join(output_dir, f'{task_area_identifier}_quality_matrix.npz')
        from scipy.sparse import csr_matrix
        
        # 将质量矩阵转换为稀疏矩阵
        sparse_quality = csr_matrix(quality_matrix)
        np.savez_compressed(sparse_quality_file, 
                          data=sparse_quality.data,
                          indices=sparse_quality.indices,
                          indptr=sparse_quality.indptr,
                          shape=sparse_quality.shape)
        
        print(f"    稀疏质量矩阵已保存: {sparse_quality_file}")
        
    except Exception as e:
        print(f"    警告: 无法创建等高线质量可视化: {e}")

def smooth_path_for_quadrotor(path_points, smoothing_factor=0.3):
    """
    为四旋翼无人机优化路径平滑
    
    参数:
        path_points: 原始路径点 N×2 或 N×3
        smoothing_factor: 平滑因子 (0-1)，越大越平滑
    
    返回:
        平滑后的路径点
    """
    if len(path_points) < 3:
        return path_points
    
    path_array = np.array(path_points)
    smoothed_path = path_array.copy()
    
    # 对中间点进行平滑，保持端点不变
    for i in range(1, len(path_array) - 1):
        # 三点平滑：当前点与前后点的加权平均
        prev_pt = path_array[i - 1]
        curr_pt = path_array[i]
        next_pt = path_array[i + 1]
        
        # 只平滑XY坐标，保持Z坐标（高度）
        smoothed_xy = (1 - smoothing_factor) * curr_pt[:2] + \
                     smoothing_factor * 0.5 * (prev_pt[:2] + next_pt[:2])
        
        smoothed_path[i, :2] = smoothed_xy
    
    return smoothed_path


def generate_contour_based_primitive_local(nearest_contour, seed_x, seed_y, min_points, check_overlap_func=None, dynamic_overlap_threshold=None):
    """基于等高线生成路径基元，添加四旋翼飞行优化和严格重叠检查"""
    contour_coords_arr = nearest_contour['coords']
    contour_elev_val = nearest_contour['elevation']
    seed_idx_on_contour = nearest_contour['nearest_idx']
    
    # 使用动态参数，根据覆盖率情况调整重叠容忍度
    effective_growth_step = DEFAULT_GROWTH_STEP
    effective_min_uncovered_ratio = dynamic_overlap_threshold if dynamic_overlap_threshold is not None else DEFAULT_MIN_UNCOVERED_RATIO
    
    # 向前扩展
    fwd_pts = [contour_coords_arr[seed_idx_on_contour]]
    curr_idx = seed_idx_on_contour
    curr_dist_fwd = 0.0
    
    while True:
        next_idx = curr_idx + 1
        if next_idx >= len(contour_coords_arr): 
            break
            
        next_pt_coords = contour_coords_arr[next_idx]
        dist_seg = np.sqrt(np.sum((next_pt_coords - fwd_pts[-1])**2))
        curr_dist_fwd += dist_seg
        
        if curr_dist_fwd < effective_growth_step:
            curr_idx = next_idx
            continue
            
        # 在每个生长点进行严格重叠检查
        if check_overlap_func is not None:
            uncovered_ratio = check_overlap_func(next_pt_coords[0], next_pt_coords[1])
            if uncovered_ratio < effective_min_uncovered_ratio:
                # print(f"    🔄 向前扩展提前停止：重叠太多，未覆盖率 {uncovered_ratio:.3f} < 阈值 {effective_min_uncovered_ratio}")
                break
            
        curr_dist_fwd = 0.0
        fwd_pts.append(next_pt_coords)
        curr_idx = next_idx

    # 向后扩展
    bwd_pts = []
    curr_idx = seed_idx_on_contour
    curr_dist_bwd = 0.0
    
    while True:
        prev_idx = curr_idx - 1
        if prev_idx < 0: 
            break
            
        prev_pt_coords = contour_coords_arr[prev_idx]
        ref_pt_for_dist = fwd_pts[0] if not bwd_pts else bwd_pts[-1]
        dist_seg = np.sqrt(np.sum((prev_pt_coords - ref_pt_for_dist)**2))
        curr_dist_bwd += dist_seg
        
        if curr_dist_bwd < effective_growth_step:
            curr_idx = prev_idx
            continue
            
        # 在每个生长点进行严格重叠检查
        if check_overlap_func is not None:
            uncovered_ratio = check_overlap_func(prev_pt_coords[0], prev_pt_coords[1])
            if uncovered_ratio < effective_min_uncovered_ratio:
                # print(f"    🔄 向后扩展提前停止：重叠太多，未覆盖率 {uncovered_ratio:.3f} < 阈值 {effective_min_uncovered_ratio}")
                break
            
        curr_dist_bwd = 0.0
        bwd_pts.append(prev_pt_coords)
        curr_idx = prev_idx
        
    path_pts_2d_list = bwd_pts[::-1] + fwd_pts
    
    #  移除最小点数限制：允许单点路径基元（种子点）
    # if len(path_pts_2d_list) < min_points:
    #     return None
        
    # 添加高度信息
    path_pts_3d_list = []
    for pt_2d in path_pts_2d_list:
        path_pts_3d_list.append([pt_2d[0], pt_2d[1], contour_elev_val])
    
    # 应用四旋翼飞行路径平滑优化（仅对多点路径基元）
    if len(path_pts_3d_list) >= 3:
        smoothed_path = smooth_path_for_quadrotor(path_pts_3d_list, smoothing_factor=0.25)
        return {'points': smoothed_path, 'contour_elevation': contour_elev_val, 'generation_method': 'contour_based_smoothed'}
    else:
        # 单点或双点路径基元直接返回，不需要平滑
        return {'points': np.array(path_pts_3d_list), 'contour_elevation': contour_elev_val, 'generation_method': 'contour_based_single_point' if len(path_pts_3d_list) == 1 else 'contour_based'}

def print_quality_statistics(task_area_identifier, quality_matrix):
    """打印等高线质量统计信息"""
    valid_quality = quality_matrix[quality_matrix > 0]
    
    if len(valid_quality) == 0:
        print(f"  {Fore.RED}没有有效的质量数据{Style.RESET_ALL}")
        return
    
    # 计算各种统计量
    mean_quality = np.mean(valid_quality)
    std_quality = np.std(valid_quality)
    min_quality = np.min(valid_quality)
    max_quality = np.max(valid_quality)
    
    # 计算不同质量阈值下的区域比例
    total_pixels = len(valid_quality)
    
    # 使用50%作为高/低质量分界线
    high_quality_pixels = np.sum(valid_quality > 0.5)
    low_quality_pixels = np.sum(valid_quality <= 0.5)
    
    high_quality_percent = 100.0 * high_quality_pixels / total_pixels
    low_quality_percent = 100.0 * low_quality_pixels / total_pixels
    
    # 更细分的质量等级
    very_low = np.sum(valid_quality <= 0.3)
    low = np.sum((valid_quality > 0.3) & (valid_quality <= 0.5))
    medium = np.sum((valid_quality > 0.5) & (valid_quality <= 0.7))
    high = np.sum((valid_quality > 0.7) & (valid_quality <= 0.9))
    very_high = np.sum(valid_quality > 0.9)
    
    print(f"\n  {Fore.CYAN}等高线质量统计分析 - {task_area_identifier}{Style.RESET_ALL}")
    print(f"  {'='*60}")
    print(f"  平均质量: {mean_quality:.3f} ± {std_quality:.3f}")
    print(f"  质量范围: {min_quality:.3f} - {max_quality:.3f}")
    print(f"  有效像素数: {total_pixels:,}")
    
    print(f"\n  {Fore.YELLOW}主要分界线分析 (50%阈值):{Style.RESET_ALL}")
    print(f"  高质量区域 (>50%): {high_quality_percent:.1f}% ({high_quality_pixels:,} 像素)")
    print(f"  低质量区域 (≤50%): {low_quality_percent:.1f}% ({low_quality_pixels:,} 像素)")
    
    print(f"\n  {Fore.GREEN}详细质量分布:{Style.RESET_ALL}")
    print(f"  极低质量 (≤30%): {100.0*very_low/total_pixels:.1f}% ({very_low:,} 像素)")
    print(f"  低质量 (30-50%): {100.0*low/total_pixels:.1f}% ({low:,} 像素)")
    print(f"  中等质量 (50-70%): {100.0*medium/total_pixels:.1f}% ({medium:,} 像素)")
    print(f"  高质量 (70-90%): {100.0*high/total_pixels:.1f}% ({high:,} 像素)")
    print(f"  极高质量 (>90%): {100.0*very_high/total_pixels:.1f}% ({very_high:,} 像素)")
    
    # 质量期望检查
    if high_quality_percent < 80.0:
        print(f"\n  {Fore.RED}警告: 高质量区域比例 ({high_quality_percent:.1f}%) < 80%，可能需要调整质量评估标准{Style.RESET_ALL}")
    else:
        print(f"\n  {Fore.GREEN}质量分布合理: {high_quality_percent:.1f}% 高质量区域 ≥ 80%{Style.RESET_ALL}")

def process_single_task_area(task_area_identifier, input_dir, base_output_dir, args, mode_config, custom_overlap_params=None):
    """
    Processes a single task area to generate path primitives.
    task_area_identifier is derived from the input filename, e.g., 'area_high_01_std_237.3'
    
    Args:
        custom_overlap_params: [base_max, base_min, k, shift, early_decay_rate] for custom overlap threshold
    mode_config: Configuration dictionary for the current mode
    """
    task_output_dir = os.path.join(base_output_dir, task_area_identifier)

    # 检查缓存
    cache_file = os.path.join(task_output_dir, 'path_primitives.npy')
    if args.use_cache and os.path.exists(cache_file):
        print(f"\n>> 加载缓存结果: {task_area_identifier}")
        try:
            cached_data = np.load(cache_file, allow_pickle=True).item()
            if not args.no_visualization:
                print(f"  >> 从缓存创建可视化...")
                create_comprehensive_visualization_from_cache(task_area_identifier, task_output_dir, 
                                                              input_dir, cached_data, args)
            print(f"  >> 缓存结果加载完成: {cached_data.get('total_primitives', 0)} primitives, "
                  f"{cached_data.get('coverage_percent', 0):.2f}% coverage")
            return
        except Exception as e:
            print(f"  >> 缓存加载失败: {e}. 继续生成.")
    
    task_output_dir = os.path.join(base_output_dir, task_area_identifier)

    print(f"\n{Fore.CYAN}{Style.BRIGHT}{'='*20} 处理任务区域: {task_area_identifier} {'='*20}{Style.RESET_ALL}")
    area_start_time = time.time()

    # Input files are directly in input_dir, named with task_area_identifier as prefix
    dem_file = os.path.join(input_dir, f'{task_area_identifier}_dem.npy')
    x_meters_file = os.path.join(input_dir, f'{task_area_identifier}_x_meters.npy')
    y_meters_file = os.path.join(input_dir, f'{task_area_identifier}_y_meters.npy')

    if not (os.path.exists(dem_file) and os.path.exists(x_meters_file) and os.path.exists(y_meters_file)):
        print(f"  >> 缺少必要数据文件: {task_area_identifier} in {input_dir}. 跳过处理.")
        print(f"    >> 期望的DEM文件: {dem_file}")
        print(f"    >> 期望的X坐标文件: {x_meters_file}")
        print(f"    >> 期望的Y坐标文件: {y_meters_file}")
        return

    if not os.path.exists(task_output_dir):
        os.makedirs(task_output_dir)
    else: 
        print(f"  >> 清理之前的结果: {task_output_dir}")
        for item in os.listdir(task_output_dir):
            item_path = os.path.join(task_output_dir, item)
            if os.path.isfile(item_path) or os.path.islink(item_path):
                os.unlink(item_path)
            elif os.path.isdir(item_path):
                shutil.rmtree(item_path)

    print(f"  >> 加载地形数据: {task_area_identifier}")
    try:
        dem_data = np.load(dem_file)
        x_meters = np.load(x_meters_file)
        y_meters = np.load(y_meters_file)
    except Exception as e:
        print(f"  >> 数据文件加载失败 {task_area_identifier}: {e}. 跳过处理.")
        return

    task_min_x = x_meters.min()
    task_max_x = x_meters.max()
    task_min_y = y_meters.min()
    task_max_y = y_meters.max()
    
    print(f"  {Fore.GREEN}地形数据加载完成, 尺寸: {dem_data.shape}{Style.RESET_ALL}")
    print(f"  {Fore.BLUE}X坐标范围: {task_min_x:.2f} 到 {task_max_x:.2f} 米{Style.RESET_ALL}")
    print(f"  {Fore.BLUE}Y坐标范围: {task_min_y:.2f} 到 {task_max_y:.2f} 米{Style.RESET_ALL}")
    print(f"  {Fore.BLUE}海拔范围: {np.nanmin(dem_data):.2f} 到 {np.nanmax(dem_data):.2f} 米{Style.RESET_ALL}")

    if np.all(np.isnan(dem_data)):
        print(f"  WARNING: DEM data for {task_area_identifier} is all NaN. Skipping path generation.")
        with open(os.path.join(task_output_dir, 'error_report.txt'), 'w', encoding='utf-8') as f:
            f.write(f"Error: DEM data for task area '{task_area_identifier}' consists entirely of NaN values.\n")
        return

    #  修复坐标系统问题：使用实际的坐标网格而非线性插值
    # 直接从x_meters和y_meters提取实际坐标，避免均匀分布假设
    y_coords = y_meters[:, 0]  # 使用实际Y坐标 (第一列)
    x_coords = x_meters[0, :]  # 使用实际X坐标 (第一行)

    x_resolution = (x_meters[0, -1] - x_meters[0, 0]) / (x_meters.shape[1] - 1) if x_meters.shape[1] > 1 else 1.0
    y_resolution = abs((y_meters[-1, 0] - y_meters[0, 0]) / (y_meters.shape[0] - 1)) if y_meters.shape[0] > 1 else 1.0
    print(f"  >> 地图分辨率: X = {x_resolution:.2f} 米/像素, Y = {y_resolution:.2f} 米/像素")

    coverage_mask = np.zeros(dem_data.shape, dtype=bool)
    global_coverage_count = np.zeros_like(dem_data, dtype=np.int32)
    coverage_cache = {} 
    attempted_seeds = []  # 所有尝试过的种子 (x, y, success_flag)
    successful_seeds = []  # 成功的种子
    failed_seeds = []      # 失败的种子
    path_primitives = []
    random.seed(42)

    task_mask = np.ones(dem_data.shape, dtype=bool)
    nan_dem_mask = np.isnan(dem_data)
    task_mask[nan_dem_mask] = False
    
    #  初始化覆盖掩码 - 关键修复
    coverage_mask = np.zeros(dem_data.shape, dtype=bool)

    flight_height = DEFAULT_FLIGHT_HEIGHT
    horizontal_fov = DEFAULT_HORIZONTAL_FOV
    vertical_fov = DEFAULT_VERTICAL_FOV
    growth_step = DEFAULT_GROWTH_STEP
    min_uncovered_ratio = DEFAULT_MIN_UNCOVERED_RATIO
    contour_interval = DEFAULT_CONTOUR_INTERVAL
    target_coverage = args.target_coverage if hasattr(args, 'target_coverage') else DEFAULT_TARGET_COVERAGE
    max_failed_attempts = DEFAULT_MAX_FAILED_ATTEMPTS
    max_seed_attempts = DEFAULT_MAX_SEED_ATTEMPTS
    min_primitive_points = args.min_primitive_points if hasattr(args, 'min_primitive_points') else DEFAULT_MIN_PRIMITIVE_POINTS

    cover_width = 2 * flight_height * np.tan(np.radians(horizontal_fov/2))
    cover_length = 2 * flight_height * np.tan(np.radians(vertical_fov/2))
    
    # ========== Symmetric Coverage Model ==========
    min_coverage = min(cover_width, cover_length)  # 53.17m
    symmetric_half_size = min_coverage / 2  # 26.59m
    
    print(f"  ✈ 飞行高度: {flight_height:.1f}米, FOV: 水平{horizontal_fov:.1f}° 垂直{vertical_fov:.1f}°")
    print(f"  ■ 覆盖矩形: 宽={cover_width:.2f}米, 长={cover_length:.2f}米")
    print(f"  [Symmetric Coverage Model]")
    print(f"    Primitive generation uses: {min_coverage:.2f}m x {min_coverage:.2f}m")
    print(f"    (Original {cover_width:.2f}m x {cover_length:.2f}m used only for final verification)")
    print(f"    Note: Ensures all methods use same coverage standard for fairness")

    def get_cache_key_local(point_x, point_y, width, length):
        grid_x_local = round(point_x / x_resolution) * x_resolution
        grid_y_local = round(point_y / y_resolution) * y_resolution
        return (grid_x_local, grid_y_local, width, length)

    def calculate_coverage_around_point_cached_local(point_x, point_y, width=None, length=None):
        nonlocal coverage_cache
        effective_width = width if width is not None else cover_width
        effective_length = length if length is not None else cover_length
        
        cache_key = get_cache_key_local(point_x, point_y, effective_width, effective_length)
        if cache_key in coverage_cache:
            return coverage_cache[cache_key].copy()
        
        point_i = np.argmin(np.abs(y_meters[:, 0] - point_y))
        point_j = np.argmin(np.abs(x_meters[0, :] - point_x))
        
        temp_mask = np.zeros(dem_data.shape, dtype=bool)
        half_width = effective_width / 2
        half_length = effective_length / 2
        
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
        
        # Use symmetric coverage (consistent with all other scripts)
        covered_pixels_in_window = (np.abs(dx_matrix) <= symmetric_half_size) & (np.abs(dy_matrix) <= symmetric_half_size)
        
        temp_mask[i_min:i_max, j_min:j_max][covered_pixels_in_window] = True
        
        coverage_cache[cache_key] = temp_mask.copy()
        return temp_mask

    def update_coverage_incremental_local(path_points_list):
        nonlocal coverage_mask, global_coverage_count
        
        path_total_coverage_this_primitive = np.zeros_like(coverage_mask)
        for point_coords in path_points_list:
            px, py = point_coords[0], point_coords[1]
            point_coverage = calculate_coverage_around_point_cached_local(px, py)
            path_total_coverage_this_primitive = np.logical_or(path_total_coverage_this_primitive, point_coverage)
            global_coverage_count += point_coverage.astype(np.int32)
        
        old_total_coverage_mask = coverage_mask.copy()
        coverage_mask = np.logical_or(coverage_mask, path_total_coverage_this_primitive)
        
        new_pixels_covered_by_primitive = np.sum(path_total_coverage_this_primitive & ~old_total_coverage_mask & task_mask)
        new_coverage_area_by_primitive = new_pixels_covered_by_primitive * x_resolution * y_resolution
        
        current_total_covered_pixels = np.sum(coverage_mask & task_mask)
        current_total_coverage_area = current_total_covered_pixels * x_resolution * y_resolution
        
        task_area_total_pixels = np.sum(task_mask)
        current_coverage_percent = 100.0 * current_total_covered_pixels / task_area_total_pixels if task_area_total_pixels > 0 else 0.0
        
        overlapped_pixels_total = np.sum((global_coverage_count >= 2) & task_mask)
        current_overlap_percent = 100.0 * overlapped_pixels_total / task_area_total_pixels if task_area_total_pixels > 0 else 0.0
        
        return (path_total_coverage_this_primitive, new_coverage_area_by_primitive, 
                current_total_coverage_area, task_area_total_pixels * x_resolution * y_resolution, 
                current_coverage_percent, current_overlap_percent)

    def get_uncovered_ratio_cached_local(x, y):
        """检查指定点的未覆盖比例（用于路径基元生长时的重叠检查）"""
        nonlocal coverage_mask, task_mask, x_resolution, y_resolution
        
        # 计算该点的覆盖矩形
        coverage_width_half = flight_height * np.tan(np.radians(horizontal_fov / 2))
        coverage_height_half = flight_height * np.tan(np.radians(vertical_fov / 2))
        
        # 转换为像素坐标范围
        min_x, max_x = x - coverage_width_half, x + coverage_width_half
        min_y, max_y = y - coverage_height_half, y + coverage_height_half
        
        # 找到覆盖的像素范围
        min_i = max(0, int((min_y - y_meters[0, 0]) / y_resolution))
        max_i = min(coverage_mask.shape[0] - 1, int((max_y - y_meters[0, 0]) / y_resolution))
        min_j = max(0, int((min_x - x_meters[0, 0]) / x_resolution))
        max_j = min(coverage_mask.shape[1] - 1, int((max_x - x_meters[0, 0]) / x_resolution))
        
        # 统计该覆盖区域内的未覆盖像素
        total_pixels = 0
        uncovered_pixels = 0
        
        for i in range(min_i, max_i + 1):
            for j in range(min_j, max_j + 1):
                if task_mask[i, j]:  # 只考虑任务区域内的像素
                    total_pixels += 1
                    if not coverage_mask[i, j]:
                        uncovered_pixels += 1
        
        if total_pixels == 0:
            return 0.0
        
        uncovered_ratio = uncovered_pixels / total_pixels
        return uncovered_ratio

    print("  >> 预生成等高线集合...")
    elevation_min_tile = np.nanmin(dem_data)
    elevation_max_tile = np.nanmax(dem_data)

    if np.isnan(elevation_min_tile) or np.isnan(elevation_max_tile):
        print(f"  WARNING: Min/Max elevation for {task_area_identifier} is NaN. Cannot generate contours. Skipping area.")
        with open(os.path.join(task_output_dir, 'error_report.txt'), 'w', encoding='utf-8') as f:
            f.write(f"Error: Min/Max elevation for task area '{task_area_identifier}' is NaN. Cannot generate contours.\n")
        return

    contour_levels_tile = np.arange(
        np.floor(elevation_min_tile / contour_interval) * contour_interval,
        np.ceil(elevation_max_tile / contour_interval) * contour_interval + contour_interval,
        contour_interval
    )
    
    if len(contour_levels_tile) == 0:
        print(f"  No contour levels to generate for {task_area_identifier}. Skipping path generation.")
        with open(os.path.join(task_output_dir, 'error_report.txt'), 'w', encoding='utf-8') as f:
            f.write(f"Error: No contour levels to generate for task area '{task_area_identifier}'.\n")
        return

    print(f"  >> 生成 {len(contour_levels_tile)} 条等高线，间隔 {contour_interval}米... (~{len(contour_levels_tile)//100}秒)", end='', flush=True)
    
    # 🔧 优化策略：DEM上采样 + 平滑处理
    # 问题：Copernicus DEM原始分辨率约30米，对于生成平滑等高线太粗糙
    # 解决：使用双三次插值上采样到更高分辨率，然后平滑处理
    
    from scipy.ndimage import gaussian_filter, zoom
    from scipy.interpolate import RectBivariateSpline
    
    # 计算当前DEM分辨率
    current_x_res = x_resolution  # 已在前面计算
    current_y_res = y_resolution
    print(f"  📐 原始DEM分辨率: {current_x_res:.1f}m × {current_y_res:.1f}m")
    
    # 目标分辨率：5-10米（提高3-6倍）
    target_resolution = 8.0  # 目标8米分辨率，平衡质量和性能
    upsample_factor_x = current_x_res / target_resolution
    upsample_factor_y = current_y_res / target_resolution
    
    if upsample_factor_x > 1.2 or upsample_factor_y > 1.2:  # 只在需要时上采样
        print(f"  🔄 上采样DEM数据: {upsample_factor_x:.1f}x × {upsample_factor_y:.1f}x (目标分辨率: {target_resolution}m)")
        
        # 使用双三次插值上采样（order=3）- 生成平滑的高分辨率DEM
        upsampled_dem = zoom(dem_data, (upsample_factor_y, upsample_factor_x), order=3)
        
        # 生成上采样后的坐标
        upsampled_x_coords = np.linspace(x_coords[0], x_coords[-1], upsampled_dem.shape[1])
        upsampled_y_coords = np.linspace(y_coords[0], y_coords[-1], upsampled_dem.shape[0])
        
        print(f" Done")
        print(f"  ✅ 上采样完成: {dem_data.shape} → {upsampled_dem.shape}")
        
        # 在上采样后的数据上应用适度平滑（sigma相对于新分辨率）
        # sigma=2.0像素 ≈ 16米范围，适合四旋翼飞行
        print(f"  🔄 应用高斯平滑 (sigma=2.0像素 ≈ {2.0*target_resolution:.1f}m范围)...", end='', flush=True)
        uav_optimized_dem = gaussian_filter(upsampled_dem, sigma=2.0)
        print(f" Done")
        
        # 使用上采样后的坐标
        contour_x_coords = upsampled_x_coords
        contour_y_coords = upsampled_y_coords
    else:
        print(f"  ℹ️  DEM分辨率已足够，跳过上采样")
        # 直接使用原始数据并平滑
        uav_optimized_dem = gaussian_filter(dem_data, sigma=1.5)
        contour_x_coords = x_coords
        contour_y_coords = y_coords
        print(f"  🔄 应用高斯平滑 (sigma=1.5)")
    
    # 修复：在多线程中也要生成等高线数据，只是不显示GUI
    import threading
    import matplotlib
    matplotlib.use('Agg')  # 确保使用非GUI后端
    
    is_main_thread = threading.current_thread() is threading.main_thread()
    
    if not is_main_thread:
        print(f"    🧵 子线程模式：生成等高线数据但不显示GUI")
    
    try:
        # 修复：完全避免matplotlib GUI组件，直接使用contour算法
        import threading
        thread_id = threading.get_ident()
        
        if not is_main_thread:
            print(f"    🧵 线程{thread_id}: 使用线程安全的等高线生成")
            
        # 使用matplotlib的非GUI contour生成
        import matplotlib
        matplotlib.use('Agg', force=True)  # 强制非GUI后端
        
        # 创建完全独立的图形上下文
        import matplotlib.pyplot as plt
        plt.ioff()  # 关闭交互模式
        
        with plt.rc_context({'figure.max_open_warning': 0}):  # 禁用警告
            fig, ax = plt.subplots(figsize=(1, 1), dpi=50)  # 最小资源消耗
            
            # 🔧 使用上采样后的高分辨率DEM生成等高线
            levels_count = len(contour_levels_tile)
            print(f"  ⏳ 提取等高线 ({levels_count}条, 预计{levels_count//100}秒)...", end='', flush=True)
            contour_set_tile = ax.contour(contour_x_coords, contour_y_coords, uav_optimized_dem, levels=contour_levels_tile)
            print(f" Done")
            
            # 立即清理资源
            plt.close(fig)
            
            if not is_main_thread:
                print(f"    ✅ 线程{thread_id}: 成功生成{len(contour_set_tile.allsegs)}组等高线")
            
    except Exception as e:
        print(f"    ❌ 线程{threading.get_ident()}: 等高线生成失败: {e}")
        import traceback
        print(f"    详细错误: {traceback.format_exc()[:200]}")
        
        # 创建fallback对象
        class MockContour:
            def __init__(self):
                self.allsegs = []
        contour_set_tile = MockContour()

    contour_collection_tile = []
    for i, level in enumerate(contour_levels_tile):
        level_contours = []
        if i < len(contour_set_tile.allsegs):
            for contour_segment_coords in contour_set_tile.allsegs[i]:
                if len(contour_segment_coords) >= 1:  #  允许任意长度的等高线段，包括单点
                    level_contours.append({
                        'coords': contour_segment_coords,
                        'elevation': level
                    })
        contour_collection_tile.append({
            'level': level,
            'contours': level_contours
        })

    total_contours_tile = sum(len(level_data['contours']) for level_data in contour_collection_tile)
    print(f"  {Fore.GREEN}成功生成 {total_contours_tile} 条有效等高线{Style.RESET_ALL}")
    if total_contours_tile == 0:
        print(f"  No valid contours found for {task_area_identifier}. Skipping path generation.")
        with open(os.path.join(task_output_dir, 'error_report.txt'), 'w', encoding='utf-8') as f:
            f.write(f"Error: No valid contour lines (>=1 points) were generated for task area '{task_area_identifier}'.\n")
        return

    # ===== 使用简化的等高线覆盖计算替代复杂质量矩阵 =====
    print(f"  {Fore.CYAN}>> 计算基础等高线覆盖...{Style.RESET_ALL}")
    # contour_quality_matrix = calculate_contour_quality_matrix(...) (COMMENTED OUT - 复杂功能已禁用)
    contour_quality_matrix = calculate_basic_contour_coverage(contour_collection_tile, dem_data.shape)
    print(f"  {Fore.GREEN}基础等高线覆盖计算完成（简化版）{Style.RESET_ALL}")
    
    # ===== 等高线质量可视化已禁用 =====
    # 不再生成等高线质量可视化图像
    # print_quality_statistics(task_area_identifier, contour_quality_matrix) # 已禁用
    
    # ===== 质量分析模式已禁用 =====
    # if mode_config.get('analysis_only', False): (COMMENTED OUT)
    #     print(f"  质量分析模式：跳过路径基元生成")
    #     return
    # 质量分析功能已被注释，直接进行路径基元生成

    def is_point_in_task_area_local(point_x, point_y):
        return (task_min_x <= point_x <= task_max_x and task_min_y <= point_y <= task_max_y)

    def get_uncovered_ratio_cached_local(point_x, point_y, radius=None):
        eff_width = radius if radius is not None else cover_width
        eff_length = radius if radius is not None else cover_length
        area_mask_local = calculate_coverage_around_point_cached_local(point_x, point_y, width=eff_width, length=eff_length)
        total_area_pixels = np.sum(area_mask_local & task_mask)
        covered_pixels = np.sum(area_mask_local & coverage_mask & task_mask)
        if total_area_pixels == 0: return 0.0
        return (total_area_pixels - covered_pixels) / total_area_pixels

    def is_continuous_local(point1, point2, max_distance=None):
        eff_max_dist = max_distance if max_distance is not None else cover_width
        dist = np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)
        return dist <= eff_max_dist

    def find_nearest_contour_local(seed_x, seed_y, max_dist=None):
        eff_max_dist = max_dist if max_dist is not None else cover_width * 6
        seed_i_idx = np.argmin(np.abs(y_meters[:, 0] - seed_y))
        seed_j_idx = np.argmin(np.abs(x_meters[0, :] - seed_x))
        seed_elevation_val = dem_data[seed_i_idx, seed_j_idx]
        if np.isnan(seed_elevation_val): return None
        
        nearest_contour_info = None
        min_dist_found = float('inf')
        for level_data_item in contour_collection_tile:
            current_level = level_data_item['level']
            elevation_diff = abs(current_level - seed_elevation_val)
            if elevation_diff > contour_interval * 6: continue
            
            for contour_obj in level_data_item['contours']:
                contour_segment_coords_arr = contour_obj['coords']
                distances_to_segment = np.sqrt(np.sum((contour_segment_coords_arr - np.array([seed_x, seed_y]))**2, axis=1))
                min_dist_to_this_segment = np.min(distances_to_segment)
                
                if min_dist_to_this_segment < min_dist_found and min_dist_to_this_segment <= eff_max_dist:
                    min_dist_found = min_dist_to_this_segment
                    nearest_contour_info = {
                        'coords': contour_segment_coords_arr,
                        'elevation': current_level,
                        'nearest_idx': np.argmin(distances_to_segment)
                    }
        return nearest_contour_info

    def generate_path_primitive_local(seed_x, seed_y, min_points=None):
        if min_points is None:
            min_points = min_primitive_points
        nonlocal attempted_seeds, successful_seeds, failed_seeds
        attempted_seeds.append((seed_x, seed_y, False))  # 默认标记为失败

        # 简化策略：只使用等高线生成路径基元，确保严格按等高线生成
        nearest_c = find_nearest_contour_local(seed_x, seed_y)
        if nearest_c is None:
            failed_seeds.append((seed_x, seed_y, "no_contour"))
            return None
        
        # 严格按等高线生成路径基元，传递重叠检查函数（使用动态重叠要求）
        # 需要在这里获取当前的动态重叠阈值
        current_dynamic_threshold = getattr(generate_path_primitive_local, 'dynamic_threshold', min_uncovered_ratio)
        return generate_contour_based_primitive_local(nearest_c, seed_x, seed_y, min_points, 
                                                    check_overlap_func=get_uncovered_ratio_cached_local,
                                                    dynamic_overlap_threshold=current_dynamic_threshold)
    
    # ===== 等高线路径基元生成的主循环逻辑在generate_contour_based_primitive_local函数中 =====

    # Continue with the rest of the processing logic...
    # (The rest of the function would be similar to the original, but I'll truncate here for brevity)
    
    # Main primitive generation loop with enhanced logging
    iteration_count = 0
    failed_attempts = 0
    seed_failure_stats = {"too_short": 0, "no_contour": 0, "total_attempts": 0,
                          "chain_attempts": 0, "chain_successes": 0}
    stage_start_time = time.time()
    
    # 动态重叠策略：记录连续失败次数和最后一次成功的覆盖率
    consecutive_failures = 0
    last_success_coverage = 0.0
    dynamic_min_uncovered_ratio = min_uncovered_ratio  # 初始重叠要求
    
    print(f"  >> Starting primitive generation (target: {target_coverage}%)")
    
    # 初始化动态重叠阈值
    generate_path_primitive_local.dynamic_threshold = dynamic_min_uncovered_ratio
    
    target_reached = False
    while failed_attempts < max_failed_attempts and not target_reached:
        iteration_count += 1
        
        # Calculate current coverage
        current_total_covered_pixels = np.sum(coverage_mask & task_mask)
        task_area_total_pixels = np.sum(task_mask)
        current_coverage_percent = 100.0 * current_total_covered_pixels / task_area_total_pixels if task_area_total_pixels > 0 else 0.0
        
        # Progress logging every 50 primitives (简化输出)
        if len(path_primitives) > 0 and len(path_primitives) % 50 == 0:
            elapsed_time = time.time() - stage_start_time
            avg_time_per_primitive = elapsed_time / len(path_primitives)
            print(f"  >> Progress: {len(path_primitives)} primitives, {current_coverage_percent:.2f}% coverage")
            
            # 简化效率统计输出
            if seed_failure_stats["total_attempts"] > 0:
                success_rate = 100.0 * len(path_primitives) / seed_failure_stats["total_attempts"]
                print(f"  Success rate: {success_rate:.1f}%")
        
        # 使用动态目标覆盖率的停止条件：
        # 1. 达到目标覆盖率以上视为完成
        # 2. 或者无法找到更多未覆盖区域
        if current_coverage_percent >= target_coverage:
            print(f"  >> 目标覆盖率达成 ({current_coverage_percent:.2f}% ≥ {target_coverage}%). Stopping.")
            break
        
        # 连续函数动态重叠策略：改为“控制点插值曲线”（保留旧实现为注释）
        def calculate_smooth_overlap_threshold(coverage_percent):
            """使用控制点插值的动态重叠阈值函数。
            控制点覆盖率：C = [0, 50, 70, 85, 95, 100]
            - 若 custom_overlap_params 提供6个值：直接作为阈值控制点
            - 若提供5个值或为None：用原曲线在控制点处计算阈值（兼容旧流程）
            单调投影：确保阈值对coverage非增，范围裁剪到[0.0005, 0.5]
            """
            import numpy as np
            import math

            # 旧实现（保留注释）：
            # threshold = base_min + (base_max - base_min) * exp(-k * (coverage - shift))，
            # shift之前按 base_max * (1 - early_decay_rate * cov/shift)

            def _old_curve_thresh(cov, params):
                base_max, base_min, k, shift, early_decay_rate = params
                if cov <= shift:
                    return base_max * (1 - early_decay_rate * (cov / shift))
                excess = cov - shift
                decay_factor = math.exp(-k * excess)
                return base_min + (base_max * (1 - early_decay_rate) - base_min) * decay_factor

            # 控制点位置
            C = np.array([0.0, 50.0, 70.0, 85.0, 95.0, 100.0], dtype=float)

            # 生成控制点阈值 T
            if custom_overlap_params is not None and len(custom_overlap_params) == 6:
                T = np.array(custom_overlap_params, dtype=float)
            elif custom_overlap_params is not None and len(custom_overlap_params) == 5:
                # 5参数旧曲线模式
                params5 = custom_overlap_params
                T = np.array([_old_curve_thresh(c, params5) for c in C], dtype=float)
            else:
                # 使用原始默认控制点阈值进行基线对比
                # 原始默认: [0.500, 0.438, 0.414, 0.084, 0.034, 0.023]
                # GOOSE优化: [0.444, 0.499, 0.819, 0.987, 0.341, 0.753] (暂时不用)
                original_default_thresholds = [0.500, 0.438, 0.414, 0.084, 0.034, 0.023]
                T = np.array(original_default_thresholds, dtype=float)

            # 合理范围裁剪 - 原始参数范围
            T = np.clip(T, 0.0005, 0.5)

            # 恢复单调非增投影 - 原始默认策略
            for i in range(1, len(T)):
                if T[i] > T[i-1]:
                    T[i] = T[i-1]

            # 插值得到当前coverage对应阈值
            cov = float(max(0.0, min(100.0, coverage_percent)))
            return float(np.interp(cov, C, T))
        
        # 计算基于覆盖率的连续阈值
        theoretical_threshold = calculate_smooth_overlap_threshold(current_coverage_percent)
        
        # 基于连续失败次数的额外调整（也使用连续函数）
        failure_adjustment = 0.0
        if failed_attempts > 5:
            # 使用平方根函数实现渐进式调整，避免突变
            import math
            failure_factor = math.sqrt(failed_attempts - 5) * 0.015
            failure_adjustment = min(0.25, failure_factor)
        
        # 计算最终动态阈值
        new_dynamic_threshold = max(0.001, theoretical_threshold - failure_adjustment)
        
        # 如果阈值发生变化，更新并打印信息（减少输出频率）
        if abs(new_dynamic_threshold - dynamic_min_uncovered_ratio) > 0.05:  # 增加阈值，减少输出
            old_ratio = dynamic_min_uncovered_ratio
            dynamic_min_uncovered_ratio = new_dynamic_threshold
            print(f"  >> 调整重叠要求: {old_ratio:.3f} → {dynamic_min_uncovered_ratio:.3f} "
                  f"(覆盖率{current_coverage_percent:.1f}%)")
            # 更新函数属性
            generate_path_primitive_local.dynamic_threshold = dynamic_min_uncovered_ratio
        
        #  实时更新未覆盖区域掩码
        uncovered_mask = task_mask & ~coverage_mask
        if not np.any(uncovered_mask):
            print(f"  >> No remaining uncovered areas. Stopping.")
            break
    
        seed_attempts = 0
        primitive_generated = False
        
        # Adaptive seed attempt limit based on coverage
        dynamic_max_attempts = max_seed_attempts
        if current_coverage_percent > 85:
            dynamic_max_attempts = max_seed_attempts * 4  # 增加到4倍尝试
        elif current_coverage_percent > 90:
            dynamic_max_attempts = max_seed_attempts * 6  # 90%以上时6倍尝试
        elif current_coverage_percent > 95:
            dynamic_max_attempts = max_seed_attempts * 8  # 95%以上时8倍尝试

        # === Chain Generation: find chain seed near endpoint of last primitive ===
        chain_seed_x = None
        chain_seed_y = None
        tried_chain_seed = False
        if args.chain_generation and path_primitives:
            last_pts = path_primitives[-1]['points']
            # Try end-point first, then start-point (prefer exit direction)
            for ep in [last_pts[-1], last_pts[0]]:
                ex, ey = float(ep[0]), float(ep[1])
                cur_unc = task_mask & ~coverage_mask
                uci = np.where(cur_unc)
                if len(uci[0]) == 0:
                    break
                dists = np.sqrt((x_meters[uci[0], uci[1]] - ex) ** 2 +
                                (y_meters[uci[0], uci[1]] - ey) ** 2)
                nearest = int(np.argmin(dists))
                if dists[nearest] <= args.chain_radius:
                    chain_seed_x = float(x_meters[uci[0][nearest], uci[1][nearest]])
                    chain_seed_y = float(y_meters[uci[0][nearest], uci[1][nearest]])
                    break
        
        while seed_attempts < dynamic_max_attempts and not primitive_generated:
            seed_attempts += 1
            seed_failure_stats["total_attempts"] += 1
            
            #  每次都重新计算未覆盖区域，确保选择有效种子点
            current_uncovered_mask = task_mask & ~coverage_mask
            if not np.any(current_uncovered_mask):
                print(f"  >> Uncovered area exhausted during seed selection. Stopping.")
                break
                
            uncovered_indices = np.where(current_uncovered_mask)

            # Chain seed: use once as the very first attempt for this primitive slot
            if chain_seed_x is not None and not tried_chain_seed:
                seed_x = chain_seed_x
                seed_y = chain_seed_y
                tried_chain_seed = True
            else:
                # 简单随机种子选择（恢复原始性能）
                random_idx = random.randint(0, len(uncovered_indices[0]) - 1)
                seed_i = uncovered_indices[0][random_idx]
                seed_j = uncovered_indices[1][random_idx]
                seed_x = x_meters[seed_i, seed_j]
                seed_y = y_meters[seed_i, seed_j]
            
            # Generate primitive
            new_primitive = generate_path_primitive_local(seed_x, seed_y)
            
            if new_primitive is not None:
                #  先计算预期的新增覆盖，只有有意义的覆盖才添加基元
                temp_coverage_result = update_coverage_incremental_local(new_primitive['points'])
                new_coverage_area = temp_coverage_result[1]
                
                # 如果新增覆盖面积太小（小于一个像素的面积），跳过这个基元
                # 在高覆盖率时降低要求，适应小片区域
                coverage_threshold = 0.5 if current_coverage_percent < 85 else 0.2
                min_meaningful_coverage = x_resolution * y_resolution * coverage_threshold
                if new_coverage_area < min_meaningful_coverage:
                    # print(f"    🔄 跳过基元：新增覆盖 {new_coverage_area:.1f}m² < 阈值 {min_meaningful_coverage:.1f}m²")
                    seed_failure_stats["too_short"] += 1
                    continue
                
                # 修复：记录成功的种子点
                successful_seeds.append((seed_x, seed_y, "success"))
                # 更新attempted_seeds中对应项的状态
                if attempted_seeds:
                    attempted_seeds[-1] = (seed_x, seed_y, True)  # 标记为成功

                # Chain generation tracking
                if args.chain_generation and not tried_chain_seed:
                    seed_failure_stats["chain_attempts"] += 1
                elif args.chain_generation and tried_chain_seed and seed_x == chain_seed_x and seed_y == chain_seed_y:
                    seed_failure_stats["chain_attempts"] += 1
                    seed_failure_stats["chain_successes"] += 1
                
                path_primitives.append(new_primitive)
                
                # Update coverage with real-time calculation - 累积而不是替换
                # coverage_mask 已经在 update_coverage_incremental_local 中正确更新了
                current_coverage_percent = temp_coverage_result[4]  # 更新覆盖百分比
                
                # 立即检查是否达到目标覆盖率
                if current_coverage_percent >= target_coverage:
                    print(f"  >> Target coverage {target_coverage}% reached ({current_coverage_percent:.2f}%). Stopping.")
                    target_reached = True
                    break  # 退出种子生成内循环
                
                # 减少基元生成的详细输出，只在重要里程碑时显示
                if (len(path_primitives) % 20 == 0 or current_coverage_percent >= 99.0):
                    print(f"  {Fore.GREEN}Primitive {len(path_primitives)}: {len(new_primitive['points'])} points, "
                          f"total: {current_coverage_percent:.2f}%{Style.RESET_ALL}")
                
                # 更新动态策略变量
                last_success_coverage = current_coverage_percent
                # 注意：不要重置consecutive_failures，让它累积以触发动态策略
                
                # 渐进式可视化（防止除零错误）
                if (not args.no_visualization and VISUALIZATION_PRIMITIVE_INTERVAL > 0 and 
                    len(path_primitives) % VISUALIZATION_PRIMITIVE_INTERVAL == 0):
                    print(f"  >> Creating progressive visualization ({len(path_primitives)} primitives)")
                    create_progressive_visualization(task_area_identifier, task_output_dir,
                                                   dem_data, x_meters, y_meters, x_coords, y_coords,
                                                   contour_collection_tile, path_primitives, 
                                                   attempted_seeds, successful_seeds, failed_seeds,
                                                   coverage_mask, len(path_primitives))
                
                primitive_generated = True
                failed_attempts = 0
            else:
                failed_attempts += 1
                # 修复：记录失败的种子点
                failed_seeds.append((seed_x, seed_y, "too_short"))
                # Track failure reasons (simplified)
                seed_failure_stats["too_short"] += 1
                
        if not primitive_generated:
            failed_attempts += 1
            consecutive_failures += 1  # 增加连续失败计数
            if failed_attempts % 50 == 0:  # 减少输出频率
                print(f"  >> {failed_attempts} failed attempts, coverage: {current_coverage_percent:.2f}%")
            
            # 智能退出：如果在高覆盖率时连续失败太多次，可能已经接近理论极限
            if current_coverage_percent > 90 and failed_attempts > 80:  # 增加失败容忍度
                remaining_area = 100 - current_coverage_percent
                if remaining_area < 2.0:  # 剩余面积小于2%
                    print(f"  >> 智能退出：覆盖率 {current_coverage_percent:.2f}% 已接近理论极限，剩余 {remaining_area:.2f}%")
                    break
    
    #  重新计算最终覆盖率，确保准确性
    final_total_covered_pixels = np.sum(coverage_mask & task_mask)
    final_task_area_total_pixels = np.sum(task_mask)
    final_coverage_percent = 100.0 * final_total_covered_pixels / final_task_area_total_pixels if final_task_area_total_pixels > 0 else 0.0
    
    print(f"  >> 最终覆盖率验证: 预期 {current_coverage_percent:.2f}%, 实际 {final_coverage_percent:.2f}%")
    
    # 使用重新计算的覆盖率
    current_coverage_percent = final_coverage_percent

    # Chain generation summary
    if args.chain_generation:
        ca = seed_failure_stats.get("chain_attempts", 0)
        cs = seed_failure_stats.get("chain_successes", 0)
        rate = 100.0 * cs / ca if ca > 0 else 0.0
        print(f"  >> [Chain] chain seed attempts={ca}  successes={cs}  hit-rate={rate:.1f}%  "
              f"total_primitives={len(path_primitives)}")
    
    # >> 保存结果
    print(f"  >> Saving {len(path_primitives)} primitives to {task_output_dir}")
    
    # Save primitive data with seed tracking
    primitive_data = {
        'primitives': path_primitives,
        'coverage_mask': coverage_mask,
        'task_mask': task_mask,
        'coverage_percent': current_coverage_percent,
        'total_primitives': len(path_primitives),
        'attempted_seeds': attempted_seeds,
        'successful_seeds': successful_seeds,
        'failed_seeds': failed_seeds,
        'seed_failure_stats': seed_failure_stats,
        'contour_collection': contour_collection_tile,
        'dem_data': dem_data,
        'x_meters': x_meters,
        'y_meters': y_meters,
        'x_coords': x_coords,
        'y_coords': y_coords
    }
    
    np.save(os.path.join(task_output_dir, 'path_primitives.npy'), primitive_data)
    
    # Save individual primitive files
    for i, primitive in enumerate(path_primitives):
        np.save(os.path.join(task_output_dir, f'primitive_{i:03d}.npy'), primitive['points'])
    
    # Create visualization if not disabled
    if not args.no_visualization:
        print(f"  Creating final visualization for {task_area_identifier}...")
        
        #  创建最终的渐进式可视化（确保最后状态被记录）
        create_progressive_visualization(task_area_identifier, task_output_dir,
                                       dem_data, x_meters, y_meters, x_coords, y_coords,
                                       contour_collection_tile, path_primitives, 
                                       attempted_seeds, successful_seeds, failed_seeds,
                                       coverage_mask, len(path_primitives))
        
        # 创建最终的任务区域可视化
        create_task_area_visualization(task_area_identifier, task_output_dir, 
                                     dem_data, x_meters, y_meters, 
                                     path_primitives, current_coverage_percent, coverage_mask)
    
    # Create enhanced summary with efficiency statistics
    total_time = time.time() - area_start_time
    efficiency_rate = len(path_primitives) / max(total_time, 0.001)  # primitives per second
    
    with open(os.path.join(task_output_dir, 'summary.txt'), 'w', encoding='utf-8') as f:
        f.write(f"Enhanced Path Primitive Generation Report\n")
        f.write("=" * 50 + "\n")
        f.write(f"Task Area: {task_area_identifier}\n")
        f.write(f"Total Primitives: {len(path_primitives)}\n")
        f.write(f"Coverage: {current_coverage_percent:.2f}%\n")
        f.write(f"Processing Time: {total_time:.2f}s\n")
        f.write(f"Efficiency: {efficiency_rate:.2f} primitives/sec\n")
        
        # Efficiency statistics
        if seed_failure_stats["total_attempts"] > 0:
            success_rate = 100.0 * len(path_primitives) / seed_failure_stats["total_attempts"]
            f.write(f"\nEfficiency Statistics:\n")
            f.write(f"  Total Seed Attempts: {seed_failure_stats['total_attempts']}\n")
            f.write(f"  Successful Primitives: {len(path_primitives)}\n")
            f.write(f"  Success Rate: {success_rate:.1f}%\n")
            f.write(f"  Too Short Failures: {seed_failure_stats['too_short']}\n")
        
        if len(path_primitives) > 0:
            avg_points = np.mean([len(p['points']) for p in path_primitives])
            total_points = sum(len(p['points']) for p in path_primitives)
            f.write(f"\nPrimitive Quality:\n")
            f.write(f"  Average Points per Primitive: {avg_points:.1f}\n")
            f.write(f"  Total Waypoints Generated: {total_points}\n")
    
    print(f"  Task area {task_area_identifier} completed in {total_time:.2f}s")
    print(f"  >> 效率: {len(path_primitives)} primitives, {current_coverage_percent:.2f}% coverage")
    if seed_failure_stats["total_attempts"] > 0:
        success_rate = 100.0 * len(path_primitives) / seed_failure_stats["total_attempts"]
        print(f"  Final success rate: {success_rate:.1f}%")
    
    # 计算重叠率
    overlapped_pixels = np.sum((global_coverage_count >= 2) & task_mask)
    overlap_percent = 100.0 * overlapped_pixels / final_task_area_total_pixels if final_task_area_total_pixels > 0 else 0.0
    
    # 返回结果字典（用于模块调用）
    return {
        'area_id': task_area_identifier,
        'coverage_percent': current_coverage_percent,
        'total_primitives': len(path_primitives),
        'overlap_percent': overlap_percent,
        'processing_time': total_time,
        'success_rate': success_rate if seed_failure_stats["total_attempts"] > 0 else 100.0,
        'total_attempts': seed_failure_stats["total_attempts"]
    }

def create_progressive_visualization(task_area_identifier, output_dir, dem_data, x_meters, y_meters, 
                                   x_coords, y_coords, contour_collection, path_primitives, 
                                   attempted_seeds, successful_seeds, failed_seeds, coverage_mask, step):
    """创建渐进式可视化，显示等高线、路径基元、种子点和覆盖区域"""
    try:
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap
        from matplotlib.patches import Polygon
        import matplotlib.patches as mpatches
        
        plt.style.use('default')
        fig, ax = plt.subplots(1, 1, figsize=(16, 12))
        
        # 1. 绘制地形作为背景
        extent = [x_meters.min(), x_meters.max(), y_meters.min(), y_meters.max()]
        terrain_colors = ['#2E8B57', '#228B22', '#32CD32', '#9ACD32', '#DAA520', '#CD853F', '#A0522D']
        terrain_cmap = LinearSegmentedColormap.from_list('terrain', terrain_colors, N=256)
        
        im = ax.imshow(dem_data, cmap=terrain_cmap, extent=extent, origin='lower', alpha=0.4)
        
        # 2. 绘制所有等高线（半透明细线）
        print(f"    Drawing {len(contour_collection)} contour levels...", end='', flush=True)
        contour_count = 0
        total_contours = sum(len(level_data['contours']) for level_data in contour_collection)
        for level_data in contour_collection:
            for contour_obj in level_data['contours']:
                contour_coords = contour_obj['coords']
                if len(contour_coords) > 2:
                    ax.plot(contour_coords[:, 0], contour_coords[:, 1], 
                           color='brown', linewidth=0.3, alpha=0.2)
                    contour_count += 1
                    # 每100条输出一个点
                    if contour_count % 100 == 0:
                        print('.', end='', flush=True)
        print(' Done')
        
        # 3. 绘制覆盖区域和未覆盖区域（更明显的对比）
        if len(path_primitives) > 0:
            # 创建任务区域掩码（假设整个DEM区域都是任务区域）
            task_mask_viz = np.ones_like(coverage_mask, dtype=bool)
            
            # 创建覆盖状态矩阵：0=未覆盖，1=已覆盖
            coverage_display = np.zeros_like(coverage_mask, dtype=float)
            coverage_display[coverage_mask & task_mask_viz] = 1.0  # 已覆盖区域
            coverage_display[~coverage_mask & task_mask_viz] = 0.5  # 未覆盖区域
            coverage_display[~task_mask_viz] = -0.5  # 任务区域外
            
            # 使用明显的颜色对比显示覆盖状态
            ax.contourf(x_coords, y_coords, coverage_display, 
                       levels=[-1, 0, 0.75, 1.5], 
                       colors=['lightgray', 'red', 'lightgreen'], 
                       alpha=0.6)
            
            # 添加图例说明
            from matplotlib.patches import Patch
            legend_elements = [
                        Patch(facecolor='red', alpha=0.6, label='Uncovered Area'),
                        Patch(facecolor='lightgreen', alpha=0.6, label='Covered Area'),
                        Patch(facecolor='lightgray', alpha=0.6, label='Outside Task Area')
                    ]
            ax.legend(handles=legend_elements, loc='upper right', fontsize=10)
        
        # 4. 绘制失败的种子点
        if failed_seeds:
            failed_x = [seed[0] for seed in failed_seeds]
            failed_y = [seed[1] for seed in failed_seeds]
            ax.scatter(failed_x, failed_y, c='red', marker='x', s=20, alpha=0.6, label='Failed Seeds')
        
        # 5. 绘制成功的种子点
        if successful_seeds:
            success_x = [seed[0] for seed in successful_seeds]
            success_y = [seed[1] for seed in successful_seeds]
            ax.scatter(success_x, success_y, c='green', marker='o', s=30, alpha=0.8, label='Successful Seeds')
        
        # 6. 绘制路径基元
        colors = plt.cm.tab20(np.linspace(0, 1, max(len(path_primitives), 1)))
        
        for i, primitive in enumerate(path_primitives):
            if len(primitive['points']) > 0:
                primitive_array = np.array(primitive['points'])
                x_coords_prim = primitive_array[:, 0]
                y_coords_prim = primitive_array[:, 1]
                
                # 最新的基元用更显眼的颜色（防止除零错误）
                if VISUALIZATION_PRIMITIVE_INTERVAL > 0 and i >= len(path_primitives) - VISUALIZATION_PRIMITIVE_INTERVAL:
                    color = 'red'
                    linewidth = 3
                    alpha = 1.0
                    label = 'New Primitives' if i == len(path_primitives) - VISUALIZATION_PRIMITIVE_INTERVAL else None
                else:
                    color = colors[i % len(colors)]
                    linewidth = 2
                    alpha = 0.7
                    label = None
                
                ax.plot(x_coords_prim, y_coords_prim, color=color, linewidth=linewidth, 
                       alpha=alpha, label=label)
                
                # 标记起点和终点
                ax.scatter(x_coords_prim[0], y_coords_prim[0], color=color, s=50, 
                          marker='o', alpha=alpha, edgecolors='black', linewidth=1)
                ax.scatter(x_coords_prim[-1], y_coords_prim[-1], color=color, s=50, 
                          marker='s', alpha=alpha, edgecolors='black', linewidth=1)
        
        # 计算覆盖率
        coverage_percent = 100.0 * np.sum(coverage_mask) / np.sum(coverage_mask | True) if len(path_primitives) > 0 else 0.0
        
        ax.set_title(f'{task_area_identifier} - Step {step}\n'
                    f'Primitives: {len(path_primitives)}, Coverage: {coverage_percent:.1f}%\n'
                    f'Seeds: {len(successful_seeds)} successful, {len(failed_seeds)} failed',
                    fontsize=14, fontweight='bold')
        ax.set_xlabel('X (meters)')
        ax.set_ylabel('Y (meters)')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right')
        
        # 保存图像
        viz_file = os.path.join(output_dir, f'{task_area_identifier}_step_{step:03d}.png')
        plt.savefig(viz_file, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"    Progressive visualization saved: {viz_file}")
        
    except Exception as e:
        print(f"    >> 警告: 无法创建渐进式可视化: {e}")

def create_comprehensive_visualization_from_cache(task_area_identifier, output_dir, input_dir, cached_data, args):
    """从缓存数据创建完整的可视化"""
    try:
        # 创建最终的完整可视化
        create_progressive_visualization(task_area_identifier, output_dir,
                                       cached_data['dem_data'], cached_data['x_meters'], cached_data['y_meters'],
                                       cached_data['x_coords'], cached_data['y_coords'],
                                       cached_data['contour_collection'], cached_data['primitives'],
                                       cached_data['attempted_seeds'], cached_data['successful_seeds'], 
                                       cached_data['failed_seeds'], cached_data['coverage_mask'], 
                                       len(cached_data['primitives']))
        
        # 如果需要，创建渐进式可视化序列（防止除零错误）
        if hasattr(args, 'create_sequence') and args.create_sequence and VISUALIZATION_PRIMITIVE_INTERVAL > 0:
            for step in range(VISUALIZATION_PRIMITIVE_INTERVAL, len(cached_data['primitives']) + 1, VISUALIZATION_PRIMITIVE_INTERVAL):
                partial_primitives = cached_data['primitives'][:step]
                # 重新计算部分覆盖
                # (这里简化处理，实际应该重新计算覆盖掩码)
                create_progressive_visualization(task_area_identifier, output_dir,
                                               cached_data['dem_data'], cached_data['x_meters'], cached_data['y_meters'],
                                               cached_data['x_coords'], cached_data['y_coords'],
                                               cached_data['contour_collection'], partial_primitives,
                                               cached_data['attempted_seeds'], cached_data['successful_seeds'], 
                                               cached_data['failed_seeds'], cached_data['coverage_mask'], step)
    except Exception as e:
        print(f"    >> 警告: 无法从缓存创建可视化: {e}")

def create_task_area_visualization(task_area_identifier, output_dir, dem_data, x_meters, y_meters, path_primitives, coverage_ratio, coverage_mask=None):
    """Create visualization for a task area showing terrain and path primitives"""
    try:
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap
        
        # Create a figure with subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # Define satellite-style colormap
        satellite_colors = [
            (0.1, 0.3, 0.8),        # Blue (water)
            (0.0, 0.5, 0.0),        # Dark green (forest)
            (0.2, 0.7, 0.2),        # Medium green (vegetation)
            (0.5, 0.8, 0.3),        # Light green (grass)
            (0.8, 0.7, 0.4),        # Tan (bare land)
            (0.7, 0.5, 0.3),        # Brown (rock)
            (0.9, 0.9, 0.9)         # White (snow/clouds)
        ]
        satellite_cmap = LinearSegmentedColormap.from_list('satellite_enhanced', satellite_colors, N=256)
        
        # Plot 1: Terrain visualization with contour lines
        extent = [x_meters.min(), x_meters.max(), y_meters.min(), y_meters.max()]
        im1 = ax1.imshow(dem_data, cmap=satellite_cmap, extent=extent, origin='lower', alpha=0.8)
        
        # Add contour lines to terrain visualization
        contour_interval = 5.0  # Same as used in path generation
        task_min_x = x_meters.min()
        task_max_x = x_meters.max()
        task_min_y = y_meters.min()
        task_max_y = y_meters.max()
        
        # Calculate contour levels
        elevation_min_tile = np.nanmin(dem_data)
        elevation_max_tile = np.nanmax(dem_data)
        
        if not (np.isnan(elevation_min_tile) or np.isnan(elevation_max_tile)):
            contour_levels_tile = np.arange(
                np.floor(elevation_min_tile / contour_interval) * contour_interval,
                np.ceil(elevation_max_tile / contour_interval) * contour_interval + contour_interval,
                contour_interval
            )
            
            if len(contour_levels_tile) > 0:
                y_coords = np.linspace(task_min_y, task_max_y, dem_data.shape[0])
                x_coords = np.linspace(task_min_x, task_max_x, dem_data.shape[1])
                
                # 🔧 同步优化：对可视化的等高线也应用上采样
                # 计算当前分辨率
                viz_x_res = (task_max_x - task_min_x) / dem_data.shape[1] if dem_data.shape[1] > 1 else 1.0
                viz_y_res = (task_max_y - task_min_y) / dem_data.shape[0] if dem_data.shape[0] > 1 else 1.0
                
                target_viz_res = 8.0  # 与主处理一致
                viz_upsample_x = viz_x_res / target_viz_res
                viz_upsample_y = viz_y_res / target_viz_res
                
                if viz_upsample_x > 1.2 or viz_upsample_y > 1.2:
                    # 上采样DEM以获得更平滑的等高线
                    from scipy.ndimage import zoom
                    dem_viz_upsampled = zoom(dem_data, (viz_upsample_y, viz_upsample_x), order=3)
                    # 平滑处理
                    dem_smoothed = gaussian_filter(dem_viz_upsampled, sigma=2.0)
                    # 生成上采样后的坐标
                    viz_x_coords = np.linspace(task_min_x, task_max_x, dem_viz_upsampled.shape[1])
                    viz_y_coords = np.linspace(task_min_y, task_max_y, dem_viz_upsampled.shape[0])
                else:
                    # 直接使用原始数据
                    dem_smoothed = gaussian_filter(dem_data, sigma=DEFAULT_GAUSSIAN_SIGMA)
                    viz_x_coords = x_coords
                    viz_y_coords = y_coords
                
                # Generate contour lines using smoothed DEM
                contour_set = ax1.contour(viz_x_coords, viz_y_coords, dem_smoothed, levels=contour_levels_tile, 
                                         colors='brown', linewidths=1.0, alpha=0.8)
                
                # Add contour labels
                ax1.clabel(contour_set, inline=True, fontsize=8, fmt='%d m')
        
        ax1.set_title(f'Terrain with Contours: {task_area_identifier}\nElevation Range: {dem_data.min():.0f}-{dem_data.max():.0f}m')
        ax1.set_xlabel('X (meters)')
        ax1.set_ylabel('Y (meters)')
        ax1.grid(True, alpha=0.3)
        plt.colorbar(im1, ax=ax1, label='Elevation (m)')
        
        # Plot 2: Coverage analysis with path primitives
        # 首先显示覆盖状态作为背景
        task_mask_viz = np.ones_like(dem_data, dtype=bool)  # 假设整个区域都是任务区域
        
        # 计算覆盖状态矩阵
        if len(path_primitives) > 0:
            #  使用准确的覆盖掩码，而不是重新计算
            if coverage_mask is not None:
                coverage_matrix = coverage_mask.copy()
            else:
                # 备用方案：重新计算覆盖掩码（简化版本）
                coverage_matrix = np.zeros_like(dem_data, dtype=bool)
                
                # 遍历所有路径基元的点来构建覆盖掩码
                for primitive in path_primitives:
                    if len(primitive['points']) > 0:
                        for point in primitive['points']:
                            px, py = point[0], point[1]
                            # 计算在图像坐标中的位置
                            i = int((py - extent[2]) / (extent[3] - extent[2]) * dem_data.shape[0])
                            j = int((px - extent[0]) / (extent[1] - extent[0]) * dem_data.shape[1])
                            
                            if 0 <= i < dem_data.shape[0] and 0 <= j < dem_data.shape[1]:
                                # 使用无人机覆盖范围创建覆盖区域
                                cover_radius_i = int(45 / (extent[3] - extent[2]) * dem_data.shape[0])  # 约45m半径
                                cover_radius_j = int(45 / (extent[1] - extent[0]) * dem_data.shape[1])
                                
                                i_min = max(0, i - cover_radius_i)
                                i_max = min(dem_data.shape[0], i + cover_radius_i + 1)
                                j_min = max(0, j - cover_radius_j)
                                j_max = min(dem_data.shape[1], j + cover_radius_j + 1)
                                
                                coverage_matrix[i_min:i_max, j_min:j_max] = True
            
            # 创建覆盖状态显示矩阵
            coverage_display = np.zeros_like(dem_data, dtype=float)
            coverage_display[coverage_matrix] = 1.0  # 已覆盖：绿色
            coverage_display[~coverage_matrix] = 0.5  # 未覆盖：红色
            
            # 显示覆盖状态（Y轴翻转）
            ax2.contourf(np.linspace(extent[0], extent[1], dem_data.shape[1]),
                        np.linspace(extent[2], extent[3], dem_data.shape[0])[::-1],  # Y轴翻转
                        coverage_display, 
                        levels=[0, 0.75, 1.5], 
                        colors=['red', 'lightgreen'], 
                        alpha=0.4)
        
        # 显示地形作为背景（更透明）
        im2 = ax2.imshow(dem_data, cmap=satellite_cmap, extent=extent, origin='lower', alpha=0.3)
        
        ax2.set_title(f'Coverage Analysis: {task_area_identifier}\nCoverage: {coverage_ratio:.1f}% ({len(path_primitives)} primitives)')
        ax2.set_xlabel('X (meters)')
        ax2.set_ylabel('Y (meters)')
        ax2.grid(True, alpha=0.3)
        
        # Plot path primitives with clear colors
        colors = plt.cm.tab10(np.linspace(0, 1, min(len(path_primitives), 10)))
        for i, primitive in enumerate(path_primitives):
            if len(primitive['points']) > 0:
                primitive_array = np.array(primitive['points'])
                x_coords = primitive_array[:, 0]
                y_coords = primitive_array[:, 1]
                color = colors[i % len(colors)]
                ax2.plot(x_coords, y_coords, color=color, linewidth=2.5, alpha=0.9)
                ax2.scatter(x_coords[0], y_coords[0], color=color, s=60, marker='o', 
                           alpha=1.0, edgecolors='black', linewidth=1)  # Start point
                ax2.scatter(x_coords[-1], y_coords[-1], color=color, s=60, marker='s', 
                           alpha=1.0, edgecolors='black', linewidth=1)  # End point
        
        # 添加覆盖状态图例
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='red', alpha=0.4, label='Uncovered Area'),
            Patch(facecolor='lightgreen', alpha=0.4, label='Covered Area')
        ]
        ax2.legend(handles=legend_elements, loc='upper left', fontsize=9)
        
        plt.tight_layout()
        
        # Save the visualization
        viz_file = os.path.join(output_dir, f'{task_area_identifier}_visualization.png')
        plt.savefig(viz_file, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"    Visualization saved: {viz_file}")
        
    except Exception as e:
        print(f"    Warning: Could not create visualization: {e}")

def generate_path_primitives_with_params(overlap_params, target_coverage=99.9, area_limit=None, output_dir="optimized_primitives", terrain_type=None):
    """
    可调用的路径基元生成函数，支持自定义重叠参数
    
    Args:
        overlap_params: [base_max, base_min, k, shift, early_decay_rate]
        target_coverage: 目标覆盖率
        area_limit: 限制处理的区域数量（None表示处理所有）
        output_dir: 输出目录
    
    Returns:
        dict: 包含平均覆盖率、平均基元数量等结果
    """
    
    print(f"使用自定义参数生成路径基元...")
    print(f"   参数: base_max={overlap_params[0]:.3f}, base_min={overlap_params[1]:.4f}")
    print(f"        k={overlap_params[2]:.3f}, shift={overlap_params[3]:.1f}, early_decay={overlap_params[4]:.3f}")
    
    # 创建模拟的args对象
    class Args:
        def __init__(self):
            self.mode = 'baseline'
            self.target_coverage = target_coverage
            self.min_primitive_points = 1
            self.viz_interval = 0
            self.no_visualization = True
            self.use_cache = False
            self.no_cache = True
    
    args = Args()
    
    # 使用baseline模式配置
    mode_config = UNIFIED_MODES['baseline']
    
    # 输入和输出目录
    input_dir = mode_config['input_dir']
    base_output_dir = output_dir
    
    # 确保输出目录存在
    os.makedirs(base_output_dir, exist_ok=True)
    
    # 获取任务区域列表
    task_area_identifiers = []
    for file_path in glob.glob(os.path.join(input_dir, '*_dem.npy')):
        basename = os.path.basename(file_path)
        task_area_id = basename.replace('_dem.npy', '')
        task_area_identifiers.append(task_area_id)
    
    if not task_area_identifiers:
        print(f"未找到任务区域文件")
        return None
    
    # 按地形类型过滤
    if terrain_type is not None:
        filtered_areas = [area for area in task_area_identifiers if area.startswith(f'area_{terrain_type}')]
        if filtered_areas:
            task_area_identifiers = filtered_areas
            print(f"过滤到 {terrain_type} 地形类型: {len(task_area_identifiers)} 个区域")
        else:
            print(f"未找到 {terrain_type} 类型的区域，使用所有区域")
    
    # 限制处理区域数量
    if area_limit is not None:
        task_area_identifiers = task_area_identifiers[:area_limit]
    
    print(f"将处理 {len(task_area_identifiers)} 个任务区域")
    
    results = []
    
    # 并行处理：保守策略，使用CPU核数的一半
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import multiprocessing as mp
    
    # 保守并行：使用CPU核数的一半，最多3个进程（每类地形3个区域）
    max_workers = min(3, max(1, mp.cpu_count() // 2), len(task_area_identifiers))
    
    # 暂时禁用并行处理，避免pickle问题
    # TODO: 后续可以通过将参数传递优化来启用并行
    if False:  # len(task_area_identifiers) > 1 and max_workers > 1:
        print(f"启用并行处理: {max_workers} 个进程同时处理 {len(task_area_identifiers)} 个区域")
        pass
    else:
        print(f"顺序处理 {len(task_area_identifiers)} 个区域")
        for task_id in task_area_identifiers:
            try:
                print(f"\n处理区域: {task_id}")
                result = process_single_task_area(task_id, input_dir, base_output_dir, args, mode_config, overlap_params)
                
                if result:
                    results.append(result)
                    
            except Exception as e:
                print(f"处理 {task_id} 时出错: {e}")
                continue
    
    if not results:
        return None
    
    # 计算平均结果
    avg_coverage = np.mean([r.get('coverage_percent', 0) for r in results])
    avg_primitives = np.mean([r.get('total_primitives', 0) for r in results])
    avg_overlap = np.mean([r.get('overlap_percent', 0) for r in results])
    
    summary = {
        'avg_coverage': avg_coverage,
        'avg_primitives': avg_primitives, 
        'avg_overlap': avg_overlap,
        'total_areas': len(results),
        'results': results
    }
    
    print(f"\n汇总结果:")
    print(f"   平均覆盖率: {avg_coverage:.2f}%")
    print(f"   平均基元数量: {avg_primitives:.1f}")
    print(f"   平均重叠率: {avg_overlap:.2f}%")
    
    return summary

def main():
    """Main function to process all task areas (Simplified Version)"""
    parser = argparse.ArgumentParser(description='Generate contour-based path primitives - Simplified Version')
    parser.add_argument('--no-visualization', action='store_true', help='Disable visualization')
    parser.add_argument('--mode', default='baseline', choices=list(UNIFIED_MODES.keys()), 
                       help='Processing mode: baseline or no_quantization')
    parser.add_argument('--input-dir', default=None, help='Input directory containing task areas')
    parser.add_argument('--output-dir', default=None, help='Output directory for path primitives')
    parser.add_argument('--use-cache', action='store_true', default=True, help='Use cached results if available')
    parser.add_argument('--no-cache', action='store_true', help='Force regeneration, ignore cache')
    parser.add_argument('--create-sequence', action='store_true', help='Create full visualization sequence from cache')
    parser.add_argument('--viz-interval', type=int, default=99999, 
                       help='Visualization interval, default 99999 (only final)')
    parser.add_argument('--target-coverage', type=float, default=99.9,
                       help='Target coverage percentage, default 99.9 (高质量覆盖)')
    parser.add_argument('--min-primitive-points', type=int, default=5,
                       help='Minimum points per primitive, default 5')
    parser.add_argument('--chain-generation', action='store_true', default=False,
                       help='Enable chain generation: bias seed selection toward endpoints of last primitive (Idea 2)')
    parser.add_argument('--chain-radius', type=float, default=DEFAULT_CHAIN_RADIUS,
                       help=f'Chain generation radius (m): max distance from last primitive endpoint to chain seed (default {DEFAULT_CHAIN_RADIUS}m)')
    parser.add_argument('--chain-output-dir', type=str, default=None,
                       help='Output directory for chain generation results (default: auto-named chain_primitives_<radius>m)')
    
    args = parser.parse_args()
    
    # 处理缓存参数
    if args.no_cache:
        args.use_cache = False

    # Use the mode from command line arguments
    mode = args.mode

    if mode not in UNIFIED_MODES:
        print(f"Error: Mode '{mode}' not found in UNIFIED_MODES. Available modes: {list(UNIFIED_MODES.keys())}")
        return

    mode_config = UNIFIED_MODES[mode]
    print(f">> 运行模式 '{mode}': {mode_config['description']}")
    
    # 更新全局设置
    global VISUALIZATION_PRIMITIVE_INTERVAL
    VISUALIZATION_PRIMITIVE_INTERVAL = args.viz_interval
    
    print(f">> 设置: 可视化间隔={VISUALIZATION_PRIMITIVE_INTERVAL}, "
          f"目标覆盖率={args.target_coverage}%, "
          f"最小基元点数={args.min_primitive_points}")
    
    # Use command line arguments if provided, otherwise use mode defaults
    input_dir = args.input_dir if args.input_dir else mode_config['input_dir']
    if args.output_dir:
        base_output_dir = args.output_dir
    elif args.chain_generation:
        # Auto-name output for chain generation to avoid overwriting baseline
        r = int(args.chain_radius)
        base_output_dir = args.chain_output_dir if args.chain_output_dir else f"chain_primitives_{r}m"
    else:
        base_output_dir = mode_config['output_dir']

    if args.chain_generation:
        print(f">> [Chain Generation] ENABLED  radius={args.chain_radius}m  output={base_output_dir}")
    
    if not os.path.exists(input_dir):
        print(f"Input directory '{input_dir}' not found.")
        return

    # Create output directory (preserve existing data by default)
    if os.path.exists(base_output_dir):
        if args.no_cache:  # 只有明确指定--no-cache才清除
            print(f"{Fore.YELLOW}[警告] 清除现有输出目录: {base_output_dir}{Style.RESET_ALL}")
            shutil.rmtree(base_output_dir)
            os.makedirs(base_output_dir)
        else:
            print(f"{Fore.GREEN}[信息] 保留现有输出目录: {base_output_dir} (使用已有数据){Style.RESET_ALL}")
    else:
        os.makedirs(base_output_dir)
        print(f"{Fore.CYAN}[信息] 创建输出目录: {base_output_dir}{Style.RESET_ALL}")
    
    # Find all task area files
    dem_files = glob.glob(os.path.join(input_dir, '*_dem.npy'))
    task_area_identifiers = []
    
    for dem_file in dem_files:
        task_id = os.path.basename(dem_file).replace('_dem.npy', '')
        task_area_identifiers.append(task_id)
    
    task_area_identifiers.sort()
    
    # 根据模式配置决定处理范围
    if mode_config.get('test_mode', False):
        # 测试模式：只处理第一个任务区域
        if len(task_area_identifiers) > 0:
            test_task_area = task_area_identifiers[0]
            task_area_identifiers = [test_task_area]
            print(f"{Fore.YELLOW}🧪 测试模式：只处理第一个任务区域 {test_task_area}{Style.RESET_ALL}")
    # ===== 质量分析模式分支已禁用 =====
    # elif mode_config.get('analysis_only', False): (COMMENTED OUT)
    #     print(f"质量分析模式：处理所有任务区域")
    else:
        print(f"{Fore.GREEN}路径基元生成模式：处理所有任务区域{Style.RESET_ALL}")
    
    print(f"{Fore.CYAN}{Style.BRIGHT}处理 {len(task_area_identifiers)} 个任务区域:{Style.RESET_ALL}")
    
    for task_id in task_area_identifiers:
        print(f"  - {task_id}")
    
    # Process each task area
    total_start_time = time.time()
    
    for task_id in task_area_identifiers:
        try:
            process_single_task_area(task_id, input_dir, base_output_dir, args, mode_config)
        except Exception as e:
            print(f"Error processing {task_id}: {e}")
            continue
    
    total_time = time.time() - total_start_time
    print(f"\nAll task areas processed in {total_time:.2f}s")
    print(f"Results saved to: {base_output_dir}")

if __name__ == '__main__':
    main() 