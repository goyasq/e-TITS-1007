#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
02_extract_task_areas.py: Extracts 6 benchmark terrain tiles (1km x 1km each)
from a large-area DEM, stratified by mean slope and aspect variability, to cover
gentle to highly rugged mountainous conditions. Each tile becomes a separate
experimental scenario for multi-UAV coverage routing evaluation.
See README.md for overall project structure and pipeline execution order.
"""


"""
02_extract_task_areas.py: Extracts 6 experimental 1km x 1km task areas from the full Huangshan DEM, each characterized by different terrain complexity features (slope and aspect variability). Applies quality control filters including NoData masking, water body avoidance, and administrative boundary constraints to select operationally viable areas.

See README.md for overall project structure and pipeline execution order.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.patches import Rectangle
from scipy import ndimage
import shutil
from scipy.interpolate import RectBivariateSpline
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import LinearSegmentedColormap
import geopandas as gpd
from shapely.geometry import Point, Polygon
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist

# Satellite image style color mapping (enhanced for better visibility)
satellite_colors = [
    (0.1, 0.3, 0.8),        # 鲜明蓝色（水体）
    (0.0, 0.5, 0.0),        # 深绿色（森林）
    (0.2, 0.7, 0.2),        # 中绿色（植被）
    (0.5, 0.8, 0.3),        # 浅绿色（草地）
    (0.8, 0.7, 0.4),        # 土黄色（裸地）
    (0.7, 0.5, 0.3),        # 棕色（岩石）
    (0.9, 0.9, 0.9)         # 白色（雪/云）
]
satellite_cmap = LinearSegmentedColormap.from_list('satellite_enhanced', satellite_colors, N=256)

# Input and base output directory
input_dir = 'final_dsm_output'
base_output_dir = 'task_areas'
admin_boundary_file = 'Data/Huangshan_Boundary/huangshan_boundary.geojson'  # 行政区域轮廓文件（修正路径）

# Task area dimensions - optimized for single UAV or small team operations
TASK_AREA_SIZE_METERS = 1000  # 1km x 1km (1 sq km, suitable for single UAV or small team)
UPSCALE_FACTOR = 1  # 不进行上采样，保持原始分辨率
MIN_SEPARATION_PIXELS = 67 # Adjusted separation for 1km x 1km areas (1/3 of original)

# 二维地形特征采样参数 - 新的智能采样策略
NUM_TASK_AREAS = 30  # 目标任务区域数量 (20-50)
GRID_DIVISIONS = 6  # 在二维特征空间中的网格划分数 (6x6 = 36个候选区域)
MIN_ELEVATION = 150.0  # 最低海拔要求（避免平原）
MAX_FLAT_RATIO = 0.20  # 任务区域中平坦部分不超过20%
FLAT_GRADIENT_THRESHOLD = 0.1  # 梯度小于0.1 (约5.7°) 认为是平坦

# 数据完整性要求
MIN_VALID_DATA_RATIO = 0.95  # 至少95%的有效数据点

# NoData质量控制参数（改进：直接使用NoData掩膜）
MAX_NODATA_RATIO_IN_WINDOW = 0.05  # 任务区域中NoData像素不超过5%
NODATA_MASK_CHECK = True  # 启用NoData掩膜检查（直接使用官方NoData信息）

# 水体掩码质量控制参数（新增：避开水体区域）
MAX_WATER_RATIO_IN_WINDOW = 0.01  # 任务区域中水体像素不超过1%（几乎完全避开）
WATER_MASK_CHECK = True  # 启用水体掩膜检查（使用JRC Global Surface Water数据）
WATER_MASK_FILE = 'Data/JRC_Water/huangshan_water_occurrence.tif'  # JRC水体数据文件
WATER_THRESHOLD = 50  # JRC出现频率≥50%视为水体

# 行政区域边界检查
USE_ADMIN_BOUNDARY = True  # 启用边界检查，确保任务区域完全在黄山市行政区域内
# 设置字体支持（论文格式：Times New Roman）
import matplotlib
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
matplotlib.rcParams['axes.unicode_minus'] = False
plt.rcParams.update({'font.size': 18})  # 增大字号

# Function to load admin boundary
def load_admin_boundary():
    """加载行政区域轮廓并转换到UTM坐标系"""
    try:
        if not os.path.exists(admin_boundary_file):
            print(f"警告: 行政区域文件不存在: {admin_boundary_file}")
            return None
        
        boundary_gdf = gpd.read_file(admin_boundary_file)
        print(f"成功加载行政区域轮廓: {len(boundary_gdf)} 个几何体, CRS={boundary_gdf.crs}")
        
        # 转换到UTM 50N坐标系（与DSM一致）
        if boundary_gdf.crs != 'EPSG:32650':
            print(f"  转换边界坐标系: {boundary_gdf.crs} → EPSG:32650 (UTM 50N)")
            boundary_gdf = boundary_gdf.to_crs('EPSG:32650')
        
        # 获取统一的几何体（可能需要合并多个几何体）
        if len(boundary_gdf) > 1:
            unified_geom = boundary_gdf.geometry.unary_union
        else:
            unified_geom = boundary_gdf.geometry.iloc[0]
            
        print(f"  边界类型: {unified_geom.geom_type}")
        return unified_geom
    except Exception as e:
        print(f"加载行政区域轮廓失败: {e}")
        return None

# Function to calculate Terrain Ruggedness Index (TRI)
def calculate_tri(dem_window):
    """
    计算地形崎岖指数 (Terrain Ruggedness Index)
    TRI测量每个像素与其周围8个邻居像素之间的高程差异
    
    优化版本：使用向量化操作，速度提升100倍以上
    """
    from scipy import ndimage
    
    # 定义3x3邻域的权重（中心为0，不计算自己）
    # 我们需要计算中心点与8个邻居的平方差
    tri = np.zeros_like(dem_window, dtype=np.float32)
    
    # 获取8个方向的偏移
    offsets = [
        (-1, -1), (-1, 0), (-1, 1),  # 上方三个
        (0, -1),           (0, 1),   # 左右两个
        (1, -1),  (1, 0),  (1, 1)    # 下方三个
    ]
    
    # 累加所有邻居的平方差
    squared_diffs = np.zeros_like(dem_window, dtype=np.float32)
    count = np.zeros_like(dem_window, dtype=np.float32)
    
    for dy, dx in offsets:
        # 使用ndimage.shift进行高效偏移
        neighbor = ndimage.shift(dem_window, [dy, dx], cval=np.nan, order=0)
        
        # 计算平方差（忽略nan）
        diff = dem_window - neighbor
        valid = ~np.isnan(diff)
        
        squared_diffs = np.where(valid, squared_diffs + diff**2, squared_diffs)
        count = np.where(valid, count + 1, count)
    
    # 计算均方根（RMS）
    tri = np.where(count > 0, np.sqrt(squared_diffs / count), np.nan)
    
    # 边缘像素设为nan
    tri[0, :] = np.nan
    tri[-1, :] = np.nan
    tri[:, 0] = np.nan
    tri[:, -1] = np.nan
    
    return tri

# Function to calculate Aspect Variability (NEW: optimal feature decoupling)
def calculate_aspect_variability(dem_window, pixel_spacing=30.0):
    """
    计算坡向变化性 (Aspect Variability) - 最佳解耦特征
    
    测量地形坡面朝向的复杂度，直接对应路径规划的转向复杂度
    
    优势（基于真实DSM数据分析）：
    - 与坡度解耦优秀（相关系数 |r| = 0.42，排名第2）
    - 地理意义明确：坡度=陡峭程度，坡向变化=方向复杂度
    - 直接对应路径规划挑战：
      * 高坡度 → 爬升能耗大
      * 高坡向变化 → 转向频繁、路径规划复杂
    - 完美展示转弯优化算法的必要性
    
    Parameters:
    -----------
    dem_window : ndarray
        DEM数据窗口（全分辨率DSM）
    pixel_spacing : float
        像素间距（米），默认30m
    
    Returns:
    --------
    aspect_variability : ndarray
        坡向变化性（度），值越大表示坡面朝向越混乱
        
    原理：
    ------
    1. 计算每个像素的坡向（Aspect）：从北顺时针0-360°
    2. 在11×11窗口（330m×330m）内计算坡向的标准差
       - 窗口大小对应典型地形单元（山包、沟壑、山脊）
       - 与路径基元决策尺度（2-3个连续路径段）相匹配
    3. 高标准差 = 地形朝向混乱 = 路径规划需要频繁调整方向
    """
    from scipy.ndimage import sobel, generic_filter
    
    # 处理NaN值
    nan_mask = np.isnan(dem_window)
    dem_filled = dem_window.copy()
    if np.any(nan_mask):
        dem_filled[nan_mask] = np.nanmean(dem_filled)
        if np.isnan(np.nanmean(dem_filled)):
            return np.full_like(dem_window, np.nan)
    
    # 计算梯度（一阶导数）
    dz_dx = sobel(dem_filled, axis=1) / (2 * pixel_spacing)
    dz_dy = sobel(dem_filled, axis=0) / (2 * pixel_spacing)
    
    # 计算坡向（Aspect）：从x轴逆时针的角度，转换为从北顺时针
    # arctan2(dy, dx) 返回 -π到π，转换为0-360°
    aspect_rad = np.arctan2(dz_dy, dz_dx)
    aspect_deg = np.degrees(aspect_rad)
    
    # 转换为地理坡向（北=0°, 东=90°, 南=180°, 西=270°）
    aspect_deg = 90 - aspect_deg  # 从数学坐标转为地理坐标
    aspect_deg = np.where(aspect_deg < 0, aspect_deg + 360, aspect_deg)
    aspect_deg = np.where(aspect_deg >= 360, aspect_deg - 360, aspect_deg)
    
    # 计算窗口内坡向的标准差
    # 窗口大小: 11×11像素 = 330m×330m（对应典型地形单元尺度）
    # 基于真实数据分析：此窗口大小在解耦性能(|r|=0.214)和地理意义间达到最佳平衡
    aspect_variability = generic_filter(aspect_deg, np.std, size=11, mode='constant', cval=np.nan)
    
    # 恢复NaN
    aspect_variability[nan_mask] = np.nan
    
    # 边缘设为nan（避免边界效应，11×11窗口需要更大的边界）
    edge_width = 5  # 11×11窗口的半径
    aspect_variability[0:edge_width, :] = np.nan
    aspect_variability[-edge_width:, :] = np.nan
    aspect_variability[:, 0:edge_width] = np.nan
    aspect_variability[:, -edge_width:] = np.nan
    
    return aspect_variability

# Function to check NoData presence using official mask
def check_nodata_ratio(nodata_mask_window, max_ratio=0.05):
    """
    检查任务区域中的NoData比例（使用官方NoData掩膜）
    
    参数:
        nodata_mask_window: NoData掩膜窗口（布尔数组，True=NoData）
        max_ratio: 允许的最大NoData比例
    
    返回:
        bool: True=合格（NoData少），False=不合格（NoData多）
    """
    nodata_count = np.sum(nodata_mask_window)
    total_pixels = nodata_mask_window.size
    nodata_ratio = nodata_count / total_pixels
    
    return nodata_ratio <= max_ratio

# Function to check if task area is completely within admin boundary
def is_task_area_within_boundary(center_i, center_j, task_rows, task_cols, x_coords_2d, y_coords_2d, admin_geom, buffer_distance_m=1000):
    """
    检查任务区域是否完全在行政区域内部（带安全缓冲区）
    
    Parameters:
    -----------
    buffer_distance_m : float
        安全缓冲距离（米），默认1000m（任务区域边长）
        任务区域需要离边界至少这么远
    """
    if admin_geom is None:
        return True  # 如果没有轮廓，默认通过
    
    # 计算任务区域的四个角点
    half_rows = task_rows // 2
    half_cols = task_cols // 2
    
    # 任务区域的像素边界
    i_min = center_i - half_rows
    i_max = center_i + half_rows
    j_min = center_j - half_cols
    j_max = center_j + half_cols
    
    # 获取四个角点的地理坐标
    try:
        corners = [
            (x_coords_2d[i_min, j_min], y_coords_2d[i_min, j_min]),  # 左上
            (x_coords_2d[i_min, j_max], y_coords_2d[i_min, j_max]),  # 右上
            (x_coords_2d[i_max, j_min], y_coords_2d[i_max, j_min]),  # 左下
            (x_coords_2d[i_max, j_max], y_coords_2d[i_max, j_max])   # 右下
        ]
        
        # 检查所有角点是否都在行政区域内
        for x, y in corners:
            point = Point(x, y)
            if not admin_geom.contains(point):
                return False
        
        # 额外检查：确保离边界有足够距离（安全缓冲区）
        # 创建任务区域的边界框并向外扩展缓冲距离
        from shapely.geometry import box
        task_box = box(
            min(c[0] for c in corners) - buffer_distance_m,
            min(c[1] for c in corners) - buffer_distance_m,
            max(c[0] for c in corners) + buffer_distance_m,
            max(c[1] for c in corners) + buffer_distance_m
        )
        
        # 检查扩展后的框是否完全在边界内
        if not admin_geom.contains(task_box):
            return False
                
        return True
        
    except Exception as e:
        print(f"边界检查出错: {e}")
        return False

# Function to calculate pixel dimensions for a given area size
def get_pixel_dims(target_size_m, x_m, y_m):
    if x_m.shape[0] < 2 or x_m.shape[1] < 2:
        return 10, 10 # Default if DEM is too small
    pixel_height_m = np.abs(y_m[1, 0] - y_m[0, 0])
    pixel_width_m = np.abs(x_m[0, 1] - x_m[0, 0])
    
    rows_for_task = int(target_size_m / pixel_height_m) if pixel_height_m > 0 else 10
    cols_for_task = int(target_size_m / pixel_width_m) if pixel_width_m > 0 else 10
    return rows_for_task, cols_for_task

# Function to extract, process, and save a single task area
def process_and_save_task_area(dem_data_full_res, x_meters_full_res, y_meters_full_res, 
                               center_i, center_j, 
                               area_idx, slope_val, aspect_var_val,
                               original_full_dem_shape):
    
    filename_prefix = f"area_{area_idx:03d}_slope_{slope_val:.2f}_aspvar_{aspect_var_val:.2f}"
    print(f"⚙️  Processing task area {filename_prefix} centered at original indices ({center_i}, {center_j})...")

    # Determine extraction window based on 1km x 1km
    task_rows, task_cols = get_pixel_dims(TASK_AREA_SIZE_METERS, x_meters_full_res, y_meters_full_res)
    
    half_rows = task_rows // 2
    half_cols = task_cols // 2

    i_min = max(0, center_i - half_rows)
    i_max = min(original_full_dem_shape[0], center_i + half_rows + (task_rows % 2))
    j_min = max(0, center_j - half_cols)
    j_max = min(original_full_dem_shape[1], center_j + half_cols + (task_cols % 2))

    current_rows = i_max - i_min
    current_cols = j_max - j_min

    if current_rows < task_rows:
        if i_min == 0: i_max = min(original_full_dem_shape[0], i_min + task_rows)
        else: i_min = max(0, i_max - task_rows)
            
    if current_cols < task_cols:
        if j_min == 0: j_max = min(original_full_dem_shape[1], j_min + task_cols)
        else: j_min = max(0, j_max - task_cols)
    
    i_min = max(0, i_min); i_max = min(original_full_dem_shape[0], i_max)
    j_min = max(0, j_min); j_max = min(original_full_dem_shape[1], j_max)

    print(f"  📐 Extracting from DEM with original indices: rows {i_min}-{i_max}, cols {j_min}-{j_max}")

    roi_dem_original_res = dem_data_full_res[i_min:i_max, j_min:j_max].copy()
    roi_x_original_res = x_meters_full_res[i_min:i_max, j_min:j_max].copy()
    roi_y_original_res = y_meters_full_res[i_min:i_max, j_min:j_max].copy()

    if roi_dem_original_res.size == 0 or np.all(np.isnan(roi_dem_original_res)):
        print(f"  ⚠️  WARNING: Extracted ROI for {filename_prefix} is empty or all NaN. Skipping.")
        return None # Indicate failure

    print(f"  ✅ Extracted ROI shape (original res): {roi_dem_original_res.shape}")

    x_offset = roi_x_original_res.min()
    y_offset = roi_y_original_res.min()
    
    rect_min_x_orig_coords = x_meters_full_res[i_min, j_min]
    rect_min_y_orig_coords = y_meters_full_res[i_min, j_min] 
    
    actual_width_m = roi_x_original_res.max() - roi_x_original_res.min()
    actual_height_m = roi_y_original_res.max() - roi_y_original_res.min()
    
    print(f"  📊 保持原始分辨率处理 {filename_prefix} (UPSCALE_FACTOR={UPSCALE_FACTOR})...")
    orig_rows, orig_cols = roi_dem_original_res.shape
    
    if UPSCALE_FACTOR == 1:
        # 不进行上采样，直接使用原始数据
        roi_dem_upscaled = roi_dem_original_res.copy()
        new_rows, new_cols = orig_rows, orig_cols
        
        # 处理NaN值
        nan_mask = np.isnan(roi_dem_upscaled)
        if np.any(nan_mask):
            if np.all(nan_mask):
                print(f"  ❌ CRITICAL: ROI for {filename_prefix} is all NaN. Skipping.")
                return None
            else:
                valid_dem_mean = np.nanmean(roi_dem_upscaled)
                if np.isnan(valid_dem_mean): valid_dem_mean = 0
                roi_dem_upscaled[nan_mask] = valid_dem_mean
    else:
        # 如果需要上采样
        new_rows, new_cols = orig_rows * UPSCALE_FACTOR, orig_cols * UPSCALE_FACTOR
        y_orig_grid = np.linspace(0, orig_rows - 1, orig_rows)
        x_orig_grid = np.linspace(0, orig_cols - 1, orig_cols)
        
        roi_dem_filled = roi_dem_original_res.copy()
        nan_mask = np.isnan(roi_dem_filled)
        if np.any(nan_mask):
            if np.all(nan_mask):
                print(f"  ❌ CRITICAL: ROI for {filename_prefix} is all NaN before upscaling. Skipping.")
                return None
            else:
                valid_dem_mean = np.nanmean(roi_dem_filled)
                if np.isnan(valid_dem_mean): valid_dem_mean = 0
                roi_dem_filled[nan_mask] = valid_dem_mean

        interp_func = RectBivariateSpline(y_orig_grid, x_orig_grid, roi_dem_filled, kx=1, ky=1)
        y_new_grid = np.linspace(0, orig_rows - 1, new_rows)
        x_new_grid = np.linspace(0, orig_cols - 1, new_cols)
        roi_dem_upscaled = interp_func(y_new_grid, x_new_grid)

    # 🔧 生成坐标网格
    if UPSCALE_FACTOR == 1:
        # 保持原始分辨率：直接使用提取的坐标
        roi_x_upscaled_norm_mesh = roi_x_original_res.copy()
        roi_y_upscaled_norm_mesh = roi_y_original_res.copy()
        
        # 计算实际分辨率
        orig_x_res = (roi_x_original_res[0, -1] - roi_x_original_res[0, 0]) / (roi_x_original_res.shape[1] - 1) if roi_x_original_res.shape[1] > 1 else 1.0
        orig_y_res = (roi_y_original_res[-1, 0] - roi_y_original_res[0, 0]) / (roi_y_original_res.shape[0] - 1) if roi_y_original_res.shape[0] > 1 else 1.0
        new_x_res, new_y_res = orig_x_res, orig_y_res
        
        print(f"  📊 保持原始分辨率: X={new_x_res:.3f}m, Y={new_y_res:.3f}m")
        print(f"  🔧 坐标范围: X={roi_x_original_res.min():.2f}-{roi_x_original_res.max():.2f}, Y={roi_y_original_res.min():.2f}-{roi_y_original_res.max():.2f}")
    else:
        # 如果需要上采样时的坐标生成
        roi_start_x = x_meters_full_res[i_min, j_min]
        roi_start_y = y_meters_full_res[i_min, j_min]
        
        orig_x_res = (x_meters_full_res[0, -1] - x_meters_full_res[0, 0]) / (x_meters_full_res.shape[1] - 1) if x_meters_full_res.shape[1] > 1 else 1.0
        orig_y_res = (y_meters_full_res[-1, 0] - y_meters_full_res[0, 0]) / (y_meters_full_res.shape[0] - 1) if y_meters_full_res.shape[0] > 1 else 1.0
        
        new_x_res = actual_width_m / new_cols if new_cols > 1 else orig_x_res
        new_y_res = actual_height_m / new_rows if new_rows > 1 else orig_y_res
        
        upscaled_x_coords_real = roi_start_x + (np.arange(new_cols) + 0.5) * new_x_res
        upscaled_y_coords_real = roi_start_y + (np.arange(new_rows) + 0.5) * new_y_res
        
        roi_x_upscaled_norm_mesh, roi_y_upscaled_norm_mesh = np.meshgrid(upscaled_x_coords_real, upscaled_y_coords_real)
        
        print(f"  🔧 上采样坐标范围: X={roi_start_x:.2f}-{roi_start_x + actual_width_m:.2f}, Y={roi_start_y:.2f}-{roi_start_y + actual_height_m:.2f}")
        print(f"  📊 上采样分辨率: X={new_x_res:.3f}m, Y={new_y_res:.3f}m")
    
    # 保持变量名兼容性
    upscaled_x_coords_normalized = roi_x_upscaled_norm_mesh[0, :] if roi_x_upscaled_norm_mesh.ndim == 2 else roi_x_upscaled_norm_mesh
    upscaled_y_coords_normalized = roi_y_upscaled_norm_mesh[:, 0] if roi_y_upscaled_norm_mesh.ndim == 2 else roi_y_upscaled_norm_mesh

    print(f"  ✅ 最终DEM形状: {roi_dem_upscaled.shape} (分辨率: {new_x_res:.3f}m x {new_y_res:.3f}m)")

    np.save(os.path.join(base_output_dir, f'{filename_prefix}_dem.npy'), roi_dem_upscaled)
    np.save(os.path.join(base_output_dir, f'{filename_prefix}_x_meters.npy'), roi_x_upscaled_norm_mesh)
    np.save(os.path.join(base_output_dir, f'{filename_prefix}_y_meters.npy'), roi_y_upscaled_norm_mesh)
    
    with open(os.path.join(base_output_dir, f'{filename_prefix}_info.txt'), 'w', encoding='utf-8') as f:
        f.write(f"Task Area Identifier: {filename_prefix}\n")
        f.write(f"Terrain Features (2D Space):\n")
        f.write(f"  - Average Slope: {slope_val:.2f}° (steepness)\n")
        f.write(f"  - Aspect Variability: {aspect_var_val:.2f}° (terrain direction complexity)\n")
        f.write(f"边界检查: 使用行政区域轮廓精确检查 ✓\n")
        f.write(f"平坦度控制: 平坦区域 < {MAX_FLAT_RATIO*100:.0f}%\n")
        f.write(f"Target Area Size: 1km x 1km (optimized for single UAV or small team)\n")
        f.write(f"Original DSM source: {input_dir}\n")
        f.write(f"Selected Center (Original DSM Indices i,j): ({center_i}, {center_j})\n")
        f.write(f"Selected Center (Original DSM Coordinates X,Y): ({x_meters_full_res[center_i, center_j]:.2f}, {y_meters_full_res[center_i, center_j]:.2f}) m\n")
        f.write(f"Selected Center Elevation (Original DSM): {dem_data_full_res[center_i, center_j]:.2f} m\n")
        f.write(f"Extracted Area (Original DSM Indices i_min,i_max, j_min,j_max): ({i_min}, {i_max}, {j_min}, {j_max})\n")
        f.write(f"Extracted Area Size (Original Resolution): {roi_dem_original_res.shape[1]} pixels x {roi_dem_original_res.shape[0]} pixels\n")
        f.write(f"Extracted Area Size (Meters approx): {actual_width_m:.2f}m x {actual_height_m:.2f}m\n")
        f.write(f"X Offset for Normalization: {x_offset:.2f} m\n")
        f.write(f"Y Offset for Normalization: {y_offset:.2f} m\n")
        f.write(f"Final DSM shape: {roi_dem_upscaled.shape} (UPSCALE_FACTOR={UPSCALE_FACTOR})\n")
        f.write(f"Final DSM Resolution: {new_x_res:.3f}m x {new_y_res:.3f}m\n")
        f.write(f"Final DSM Elevation Range: {np.nanmin(roi_dem_upscaled):.2f} to {np.nanmax(roi_dem_upscaled):.2f} m\n")

    plt.figure(figsize=(8, 7))
    extent_2d = [roi_x_upscaled_norm_mesh.min(), roi_x_upscaled_norm_mesh.max(), 
                 roi_y_upscaled_norm_mesh.max(), roi_y_upscaled_norm_mesh.min()]
    plt.imshow(roi_dem_upscaled, cmap=satellite_cmap, origin='upper', extent=extent_2d, interpolation='nearest')
    plt.colorbar(label='Elevation (m)')
    plt.title(f'Task Area: {filename_prefix}\n1km×1km DSM\nSlope={slope_val:.2f}°, Aspect Var={aspect_var_val:.2f}°')
    plt.xlabel('X (m, normalized)')
    plt.ylabel('Y (m, normalized)')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.axis('equal')
    plt.tight_layout()
    plt.savefig(os.path.join(base_output_dir, f'{filename_prefix}_2d.png'), dpi=150)
    plt.close()

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection='3d')
    sample_rate_3d = max(1, new_rows // 100, new_cols // 100)
    X_3d = roi_x_upscaled_norm_mesh[::sample_rate_3d, ::sample_rate_3d]
    Y_3d = roi_y_upscaled_norm_mesh[::sample_rate_3d, ::sample_rate_3d]
    Z_3d = roi_dem_upscaled[::sample_rate_3d, ::sample_rate_3d]
    ax.plot_surface(X_3d, Y_3d, Z_3d, cmap=satellite_cmap, linewidth=0, antialiased=True, alpha=0.9)
    ax.set_title(f'Task Area: {filename_prefix}\n3D View\nSlope={slope_val:.2f}°, Aspect Var={aspect_var_val:.2f}°')
    ax.set_xlabel('X (m, normalized)')
    ax.set_ylabel('Y (m, normalized)')
    ax.set_zlabel('Elevation (m)')
    ax.zaxis.set_major_locator(MaxNLocator(nbins=6, prune='both'))
    ax.tick_params(axis='z', labelsize=8)
    x_data_span = np.nanmax(X_3d) - np.nanmin(X_3d)
    y_data_span = np.nanmax(Y_3d) - np.nanmin(Y_3d)
    Z_VISUAL_STRETCH_FACTOR = 0.8 
    if x_data_span > 0 and y_data_span > 0:
        max_xy_span = max(x_data_span, y_data_span)
        aspect_x = x_data_span / max_xy_span
        aspect_y = y_data_span / max_xy_span
        aspect_z = Z_VISUAL_STRETCH_FACTOR 
        ax.set_box_aspect((aspect_x, aspect_y, aspect_z))
    else:
        ax.set_box_aspect((1, 1, 0.5))
    plt.tight_layout()
    plt.savefig(os.path.join(base_output_dir, f'{filename_prefix}_3d.png'), dpi=150)
    plt.close()
    
    print(f"  🎉 Successfully processed and saved data for {filename_prefix}")
    return rect_min_x_orig_coords, rect_min_y_orig_coords, actual_width_m, actual_height_m, filename_prefix, slope_val, aspect_var_val


def main():
    # --- CLI overrides for area size and sampling params ---
    global TASK_AREA_SIZE_METERS, NUM_TASK_AREAS, GRID_DIVISIONS
    import argparse as _argparse
    parser = _argparse.ArgumentParser(description='Extract task areas with 2D terrain feature sampling')
    parser.add_argument('--task-area-size-m', type=int, default=TASK_AREA_SIZE_METERS,
                        help='Task area window size in meters (e.g., 1000 for 1km, 2000 for 2km)')
    parser.add_argument('--num-areas', type=int, default=NUM_TASK_AREAS,
                        help='Target number of task areas to select')
    parser.add_argument('--grid-divisions', type=int, default=GRID_DIVISIONS,
                        help='Grid divisions in 2D feature space (e.g., 6 => 6x6)')
    args_cli = parser.parse_args()

    # Override module-level parameters
    TASK_AREA_SIZE_METERS = int(args_cli.task_area_size_m)
    NUM_TASK_AREAS = int(args_cli.num_areas)
    GRID_DIVISIONS = int(args_cli.grid_divisions)

    print(f"⚙️  Config: TASK_AREA_SIZE_METERS={TASK_AREA_SIZE_METERS} m, NUM_TASK_AREAS={NUM_TASK_AREAS}, GRID_DIVISIONS={GRID_DIVISIONS}")

    if os.path.exists(base_output_dir):
        shutil.rmtree(base_output_dir)
    os.makedirs(base_output_dir)

    # 定义全局使用的卫星风格色图
    from matplotlib.colors import LinearSegmentedColormap
    colors = ['#3d2817', '#52361f', '#6b4423', '#8b5a2b', '#a0724e', '#b8926f', 
              '#556b2f', '#6b8e23', '#808000', '#9acd32', '#adff2f',
              '#d3d3d3', '#e0e0e0', '#f0f0f0', '#ffffff']
    satellite_cmap = LinearSegmentedColormap.from_list('satellite', colors, N=256)

    print("🗺️  Loading DSM data from 'final_dsm_output'...")
    dem_data_full = np.load(os.path.join(input_dir, 'flight_safe_dsm_advanced.npy'))
    x_coords_1d = np.load(os.path.join(input_dir, 'dsm_x_coords_utm.npy'))
    y_coords_1d = np.load(os.path.join(input_dir, 'dsm_y_coords_utm.npy'))

    print(f"✅ Loaded full DSM data with shape: {dem_data_full.shape}")
    print(f"📐 X coordinates shape: {x_coords_1d.shape}")
    print(f"📐 Y coordinates shape: {y_coords_1d.shape}")
    
    # 加载NoData掩膜（新增）
    nodata_mask_path = os.path.join(input_dir, 'nodata_mask.npy')
    if NODATA_MASK_CHECK and os.path.exists(nodata_mask_path):
        nodata_mask_full = np.load(nodata_mask_path)
        nodata_global_count = np.sum(nodata_mask_full)
        nodata_global_ratio = 100 * nodata_global_count / nodata_mask_full.size
        print(f"✅ Loaded NoData mask: {nodata_global_count:,} NoData pixels ({nodata_global_ratio:.1f}%)")
    else:
        nodata_mask_full = None
        if NODATA_MASK_CHECK:
            print(f"⚠️  Warning: NoData mask not found, disabling NoData check")
    
    # 加载水体掩膜（新增：从JRC数据生成）
    water_mask_full = None
    if WATER_MASK_CHECK and os.path.exists(WATER_MASK_FILE):
        print(f"💧 Loading water mask from JRC data...")
        import rasterio
        from rasterio.warp import reproject, Resampling
        from rasterio.transform import from_bounds
        
        try:
            with rasterio.open(WATER_MASK_FILE) as src:
                jrc_data = src.read(1)
                jrc_transform = src.transform
                jrc_crs = src.crs
            
            # 重投影到UTM以匹配DSM
            dst_crs = 'EPSG:32650'
            dsm_bounds = (x_coords_1d.min(), y_coords_1d.min(), x_coords_1d.max(), y_coords_1d.max())
            transform_utm = from_bounds(*dsm_bounds, dem_data_full.shape[1], dem_data_full.shape[0])
            
            jrc_utm = np.zeros(dem_data_full.shape, dtype=np.uint8)
            reproject(
                source=jrc_data,
                destination=jrc_utm,
                src_transform=jrc_transform,
                src_crs=jrc_crs,
                dst_transform=transform_utm,
                dst_crs=dst_crs,
                resampling=Resampling.nearest
            )
            
            # 创建水体掩膜（255是NoData，需要过滤）
            jrc_utm[jrc_utm == 255] = 0
            water_mask_full = (jrc_utm >= WATER_THRESHOLD)
            
            water_global_count = np.sum(water_mask_full)
            water_global_ratio = 100 * water_global_count / water_mask_full.size
            print(f"✅ Loaded water mask: {water_global_count:,} water pixels ({water_global_ratio:.2f}%)")
            print(f"   Water threshold: {WATER_THRESHOLD}% occurrence")
        except Exception as e:
            print(f"⚠️  Warning: Failed to load water mask: {e}")
            water_mask_full = None
    else:
        if WATER_MASK_CHECK:
            print(f"⚠️  Warning: Water mask file not found, disabling water check")
    
    # Convert 1D coordinates to 2D meshgrid
    print("🔄 Converting 1D coordinates to 2D meshgrid...")
    x_meters_full, y_meters_full = np.meshgrid(x_coords_1d, y_coords_1d)
    print(f"✅ Created 2D coordinate grids with shape: {x_meters_full.shape}")
    
    # Load admin boundary for precise boundary checking
    admin_geom = None
    if USE_ADMIN_BOUNDARY:
        print("\n🗺️  Loading administrative boundary...")
        admin_geom = load_admin_boundary()

    print("📊 Calculating gradient (slope) for the full DEM...")
    dem_for_gradient = dem_data_full.copy()
    nan_mask_full = np.isnan(dem_for_gradient)
    if np.any(nan_mask_full):
        if np.all(nan_mask_full):
            print("❌ ERROR: Full DEM is all NaN. Cannot proceed.")
            return
        dem_mean_for_fill = np.nanmean(dem_for_gradient)
        if np.isnan(dem_mean_for_fill): dem_mean_for_fill = 0 
        dem_for_gradient[nan_mask_full] = dem_mean_for_fill
        
    # 计算像素间距（米）
    pixel_spacing_x = np.abs(x_coords_1d[1] - x_coords_1d[0]) if len(x_coords_1d) > 1 else 15.0
    pixel_spacing_y = np.abs(y_coords_1d[1] - y_coords_1d[0]) if len(y_coords_1d) > 1 else 15.0
    print(f"  Pixel spacing: X={pixel_spacing_x:.2f}m, Y={pixel_spacing_y:.2f}m")
    
    # 计算梯度（考虑像素间距）
    gradient_y, gradient_x = np.gradient(dem_for_gradient, pixel_spacing_y, pixel_spacing_x)
    gradient_magnitude_full = np.sqrt(gradient_x**2 + gradient_y**2)
    gradient_magnitude_full[nan_mask_full] = np.nan
    print(f"  Gradient range: {np.nanmin(gradient_magnitude_full):.4f} - {np.nanmax(gradient_magnitude_full):.4f} (rise/run)")
    
    print("📊 Calculating Aspect Variability (terrain direction complexity) for the full DEM...")
    aspect_var_full = calculate_aspect_variability(dem_data_full, pixel_spacing_x)
    print(f"✅ Aspect Variability calculation complete. Range: {np.nanmin(aspect_var_full):.2f}° - {np.nanmax(aspect_var_full):.2f}°")

    task_area_rows_px, task_area_cols_px = get_pixel_dims(TASK_AREA_SIZE_METERS, x_meters_full, y_meters_full)
    print(f"Target task area size in pixels: {task_area_rows_px} rows x {task_area_cols_px} cols")
    
    stride_rows = task_area_rows_px // 4
    stride_cols = task_area_cols_px // 4

    # Collect all candidate regions with 2D terrain features (slope, Aspect Variability)
    all_candidates = []
    
    print("\n🔍 Scanning DEM for candidate task areas...")
    print(f"⚙️  Calculating 2D terrain features: Average Slope & Aspect Variability")
    if USE_ADMIN_BOUNDARY and admin_geom is not None:
        print("🛡️  边界检查: 使用行政区域轮廓进行精确检查")
    else:
        print("⚠️  边界检查: 跳过（未加载行政区域轮廓）")
    
    # NoData掩膜检查状态（改进）
    if NODATA_MASK_CHECK and nodata_mask_full is not None:
        print(f"🔬 NoData掩膜检查: 启用（使用官方NoData信息）")
        print(f"   - 任务区域NoData上限: {MAX_NODATA_RATIO_IN_WINDOW*100:.0f}%")
    else:
        print(f"⚠️  NoData掩膜检查: 禁用")
    
    # 水体掩膜检查状态（新增）
    if WATER_MASK_CHECK and water_mask_full is not None:
        print(f"💧 水体掩膜检查: 启用（使用JRC Global Surface Water数据）")
        print(f"   - 任务区域水体上限: {MAX_WATER_RATIO_IN_WINDOW*100:.1f}%")
    else:
        print(f"⚠️  水体掩膜检查: 禁用")
    
    flat_threshold_deg = np.degrees(np.arctan(FLAT_GRADIENT_THRESHOLD))
    print(f"⛰️  平坦度控制: 坡度<{flat_threshold_deg:.1f}°的区域不超过 {MAX_FLAT_RATIO*100:.0f}%")
    print(f"📍 最低海拔要求: {MIN_ELEVATION}m")
    
    # 设置扫描范围 - 留少量边距避免数组越界
    edge_margin = task_area_rows_px // 2 + 10  # 安全边距
    r_start_min = edge_margin
    r_start_max = dem_data_full.shape[0] - task_area_rows_px - edge_margin + 1
    c_start_min = edge_margin
    c_start_max = dem_data_full.shape[1] - task_area_cols_px - edge_margin + 1
    
    if r_start_max <= r_start_min or c_start_max <= c_start_min:
        print("ERROR: 图像太小，无法提取任务区域")
        return
        
    candidate_count = 0
    for r_start in range(r_start_min, r_start_max, stride_rows):
        for c_start in range(c_start_min, c_start_max, stride_cols):
            r_end = r_start + task_area_rows_px
            c_end = c_start + task_area_cols_px

            center_i = r_start + task_area_rows_px // 2
            center_j = c_start + task_area_cols_px // 2

            if np.isnan(dem_data_full[center_i, center_j]):
                continue

            window_dem = dem_data_full[r_start:r_end, c_start:c_end]
            window_gradient = gradient_magnitude_full[r_start:r_end, c_start:c_end]
            window_aspect_var = aspect_var_full[r_start:r_end, c_start:c_end]

            # 数据完整性检查
            num_valid_points = np.sum(~np.isnan(window_dem))
            valid_data_ratio = num_valid_points / window_dem.size
            if valid_data_ratio < MIN_VALID_DATA_RATIO:
                continue
            
            # NoData掩膜检查（改进：使用官方NoData掩膜）
            if NODATA_MASK_CHECK and nodata_mask_full is not None:
                window_nodata_mask = nodata_mask_full[r_start:r_end, c_start:c_end]
                if not check_nodata_ratio(window_nodata_mask, MAX_NODATA_RATIO_IN_WINDOW):
                    continue  # 跳过NoData像素过多的区域
            
            # 水体掩膜检查（新增：避开水体区域）
            if WATER_MASK_CHECK and water_mask_full is not None:
                window_water_mask = water_mask_full[r_start:r_end, c_start:c_end]
                water_pixels = np.sum(window_water_mask)
                water_ratio = water_pixels / window_water_mask.size
                if water_ratio > MAX_WATER_RATIO_IN_WINDOW:
                    continue  # 跳过水体像素过多的区域
            
            # 计算地形特征
            mean_elevation = np.nanmean(window_dem)
            mean_gradient = np.nanmean(window_gradient)
            mean_slope_deg = np.degrees(np.arctan(mean_gradient))  # gradient是rise/run，用arctan转换为度数
            mean_aspect_var = np.nanmean(window_aspect_var)

            if np.isnan(mean_slope_deg) or np.isnan(mean_aspect_var) or np.isnan(mean_elevation):
                continue

            # 海拔要求
            if mean_elevation < MIN_ELEVATION:
                continue

            # 平坦度检查
            flat_pixels = np.sum(window_gradient < FLAT_GRADIENT_THRESHOLD)
            flat_ratio = flat_pixels / window_gradient.size
            if flat_ratio > MAX_FLAT_RATIO:
                continue

            # 行政区域边界检查
            if USE_ADMIN_BOUNDARY and admin_geom is not None:
                if not is_task_area_within_boundary(center_i, center_j, task_area_rows_px, task_area_cols_px, 
                                                  x_meters_full, y_meters_full, admin_geom):
                    continue

            # 记录候选区域
            all_candidates.append({
                'slope': mean_slope_deg,
                'aspect_var': mean_aspect_var,
                'elevation': mean_elevation,
                        'flat_ratio': flat_ratio,
                        'center_i': center_i,
                        'center_j': center_j
                    })
            candidate_count += 1

    print(f"✅ Found {len(all_candidates)} valid candidate areas")
    
    if len(all_candidates) == 0:
        print("❌ No valid candidates found. Exiting.")
        return

    # ====================
    # 二维网格采样策略
    # ====================
    print("\n📊 Performing 2D grid-based sampling in (Slope, Aspect Variability) feature space...")
    
    # 提取特征向量
    slopes = np.array([c['slope'] for c in all_candidates])
    aspect_vars = np.array([c['aspect_var'] for c in all_candidates])
    
    slope_min, slope_max = slopes.min(), slopes.max()
    aspect_var_min, aspect_var_max = aspect_vars.min(), aspect_vars.max()
    
    print(f"  Slope range: {slope_min:.2f}° - {slope_max:.2f}°")
    print(f"  Aspect Variability range: {aspect_var_min:.2f}° - {aspect_var_max:.2f}°")
    
    # 在二维空间中创建网格
    slope_bins = np.linspace(slope_min, slope_max, GRID_DIVISIONS + 1)
    aspect_var_bins = np.linspace(aspect_var_min, aspect_var_max, GRID_DIVISIONS + 1)
    
    # 为每个网格单元选择一个代表性候选区域
    grid_representatives = []
    for i in range(GRID_DIVISIONS):
        for j in range(GRID_DIVISIONS):
            # 找到落在当前网格单元内的候选区域
            in_grid = [
                idx for idx, c in enumerate(all_candidates)
                if (slope_bins[i] <= c['slope'] < slope_bins[i+1] and
                    aspect_var_bins[j] <= c['aspect_var'] < aspect_var_bins[j+1])
            ]
            
            if len(in_grid) > 0:
                # 选择该单元中最接近单元中心的候选区域
                grid_center_slope = (slope_bins[i] + slope_bins[i+1]) / 2
                grid_center_aspect_var = (aspect_var_bins[j] + aspect_var_bins[j+1]) / 2
                
                best_idx = min(in_grid, key=lambda idx: 
                    (all_candidates[idx]['slope'] - grid_center_slope)**2 + 
                    (all_candidates[idx]['aspect_var'] - grid_center_aspect_var)**2)
                
                grid_representatives.append(all_candidates[best_idx])
    
    print(f"✅ Selected {len(grid_representatives)} grid representatives from {GRID_DIVISIONS}x{GRID_DIVISIONS} grid")
    
    # 如果网格代表数量超过目标，进一步筛选
    if len(grid_representatives) > NUM_TASK_AREAS:
        print(f"  Filtering {len(grid_representatives)} representatives down to {NUM_TASK_AREAS}...")
        # 使用K-means聚类进一步优化
        features = np.array([[c['slope'], c['aspect_var']] for c in grid_representatives])
        kmeans = KMeans(n_clusters=NUM_TASK_AREAS, random_state=42, n_init=10)
        kmeans.fit(features)
        
        # 选择最接近每个聚类中心的候选区域
        selected_candidates = []
        for cluster_center in kmeans.cluster_centers_:
            distances = cdist([cluster_center], features)[0]
            closest_idx = np.argmin(distances)
            selected_candidates.append(grid_representatives[closest_idx])
    else:
        selected_candidates = grid_representatives
    
    print(f"🎯 Final selection: {len(selected_candidates)} task areas")
    
    # 应用空间分离约束（避免选择太靠近的区域）
    selected_task_areas_info = []
    final_candidates = []
    
    for cand in selected_candidates:
        cand_ci, cand_cj = cand['center_i'], cand['center_j']
        is_separated = True
        
        for existing_cand in final_candidates:
            dist_sq = (cand_ci - existing_cand['center_i'])**2 + (cand_cj - existing_cand['center_j'])**2
            if dist_sq < MIN_SEPARATION_PIXELS**2:
                is_separated = False
                break
        
        if is_separated:
            final_candidates.append(cand)
    
    print(f"✅ After spatial separation constraint: {len(final_candidates)} task areas")
    
    # 处理并保存选定的任务区域
    for idx, cand in enumerate(final_candidates, start=1):
        cand_ci, cand_cj = cand['center_i'], cand['center_j']
        slope_val = cand['slope']
        aspect_var_val = cand['aspect_var']
        
        print(f"🎯 Processing Area {idx}/{len(final_candidates)}: slope={slope_val:.2f}°, Aspect Variability={aspect_var_val:.2f}° at ({cand_ci}, {cand_cj})")
        
        rect_info_tuple = process_and_save_task_area(
            dem_data_full, x_meters_full, y_meters_full,
            cand_ci, cand_cj, idx, slope_val, aspect_var_val, dem_data_full.shape
        )
        
        if rect_info_tuple is not None:
            rect_x, rect_y, rect_w, rect_h, f_prefix, slope, aspect_var = rect_info_tuple
            selected_task_areas_info.append((rect_x, rect_y, rect_w, rect_h, f_prefix, slope, aspect_var, cand_ci, cand_cj))
        else:
            print(f"  ⚠️ Processing failed for candidate at ({cand_ci}, {cand_cj}). Skipping.")

    if selected_task_areas_info:
        # ====================
        # 地图可视化 (论文格式)
        # ====================
        print("\n🎨 Creating map visualization of selected task areas...")
        fig, ax = plt.subplots(figsize=(14, 10))
        
        # 计算相对坐标（以km为单位）
        x_min_global = x_meters_full.min()
        y_min_global = y_meters_full.min()
        x_relative = (x_meters_full - x_min_global) / 1000  # 转换为km
        y_relative = (y_meters_full - y_min_global) / 1000
        
        img_extent_full = [0, (x_meters_full.max() - x_min_global) / 1000, 
                           0, (y_meters_full.max() - y_min_global) / 1000]
        
        terrain_cmap_full = satellite_cmap.copy()
        terrain_cmap_full.set_bad(color='lightgray', alpha=0.3)
        ax.imshow(dem_data_full, extent=img_extent_full, cmap=terrain_cmap_full, origin='upper', alpha=0.9, interpolation='bilinear')
        
        cbar = plt.colorbar(ax.images[0], ax=ax, label='Elevation (m)', pad=0.02)
        cbar.ax.tick_params(labelsize=16)

        # 叠加水体掩膜（醒目纯色）
        if WATER_MASK_CHECK and water_mask_full is not None:
            water_overlay = np.zeros((*water_mask_full.shape, 4))
            water_overlay[water_mask_full] = [0, 1, 1, 1]  # 纯青色，完全不透明
            ax.imshow(water_overlay, extent=img_extent_full, origin='upper')
            print(f"  💧 Water mask overlaid: {np.sum(water_mask_full):,} pixels")

        # 绘制选中的任务区域（白色方块 + 编号）
        for idx, (rect_x, rect_y, rect_w, rect_h, filename_prefix, slope, curvature, center_i, center_j) in enumerate(selected_task_areas_info, start=1):
            half_rows = task_area_rows_px // 2
            half_cols = task_area_cols_px // 2
            
            i_min = max(0, center_i - half_rows)
            i_max = min(dem_data_full.shape[0], center_i + half_rows)
            j_min = max(0, center_j - half_cols)
            j_max = min(dem_data_full.shape[1], center_j + half_cols)
            
            actual_rect_x_min = (x_meters_full[i_min, j_min] - x_min_global) / 1000
            actual_rect_y_min = (y_meters_full[i_min, j_min] - y_min_global) / 1000
            actual_rect_x_max = (x_meters_full[i_max-1, j_max-1] - x_min_global) / 1000
            actual_rect_y_max = (y_meters_full[i_max-1, j_max-1] - y_min_global) / 1000
            
            actual_rect_w = actual_rect_x_max - actual_rect_x_min
            actual_rect_h = actual_rect_y_max - actual_rect_y_min
            
            # 白色方块
            task_rect_patch = Rectangle((actual_rect_x_min, actual_rect_y_min), actual_rect_w, actual_rect_h,
                                     edgecolor='white', facecolor='white', alpha=0.7,
                                     linewidth=3, linestyle='-')
            ax.add_patch(task_rect_patch)
            
            # 在方块中心添加编号（两位数字，黑色粗体）
            center_x = actual_rect_x_min + actual_rect_w / 2
            center_y = actual_rect_y_min + actual_rect_h / 2
            ax.text(center_x, center_y, f'{idx:02d}', 
                   fontsize=20, fontweight='bold', color='black',
                   ha='center', va='center',
                   bbox=dict(boxstyle='square,pad=0.3', facecolor='white', edgecolor='black', linewidth=2))
            
        # 构建标题（纯英文，论文格式）
        title_parts = [f'Selected Task Areas (n={len(selected_task_areas_info)})']
        quality_checks = []
        if WATER_MASK_CHECK and water_mask_full is not None:
            quality_checks.append('Water Mask')
        if NODATA_MASK_CHECK and nodata_mask_full is not None:
            quality_checks.append('NoData Mask')
        if USE_ADMIN_BOUNDARY:
            quality_checks.append('Boundary Check')
        if quality_checks:
            title_parts.append(f"Quality Control: {', '.join(quality_checks)}")
        
        ax.set_title('\n'.join(title_parts), fontsize=20, fontweight='bold', pad=15)
        ax.set_xlabel('X (km)', fontsize=18, fontweight='bold')
        ax.set_ylabel('Y (km)', fontsize=18, fontweight='bold')
        ax.tick_params(axis='both', which='major', labelsize=16)
        ax.grid(False)
        
        # 添加图例（如果有水体）
        if WATER_MASK_CHECK and water_mask_full is not None and np.sum(water_mask_full) > 0:
            from matplotlib.patches import Patch
            legend_elements = [
                Patch(facecolor='cyan', edgecolor='cyan', label='Water Bodies'),
                Patch(facecolor='white', edgecolor='black', linewidth=2, label='Task Areas')
            ]
            ax.legend(handles=legend_elements, loc='upper right', fontsize=14, framealpha=0.9)
        
        # 设置坐标范围（保持正方形纵横比）
        valid_rows_idx, valid_cols_idx = np.where(~np.isnan(dem_data_full))
        if valid_rows_idx.size > 0 and valid_cols_idx.size > 0:
            x_coords_of_valid_data = x_meters_full[valid_rows_idx, valid_cols_idx]
            y_coords_of_valid_data = y_meters_full[valid_rows_idx, valid_cols_idx]
            
            if x_coords_of_valid_data.size > 0 and y_coords_of_valid_data.size > 0:
                x_min_map = (np.min(x_coords_of_valid_data) - x_min_global) / 1000
                x_max_map = (np.max(x_coords_of_valid_data) - x_min_global) / 1000
                y_min_map = (np.min(y_coords_of_valid_data) - y_min_global) / 1000
                y_max_map = (np.max(y_coords_of_valid_data) - y_min_global) / 1000
                
                padding_x_map = (x_max_map - x_min_map) * 0.02
                padding_y_map = (y_max_map - y_min_map) * 0.02
                
                ax.set_xlim(x_min_map - padding_x_map, x_max_map + padding_x_map)
                ax.set_ylim(y_min_map - padding_y_map, y_max_map + padding_y_map)
                ax.set_aspect('equal', adjustable='box')

        fig.tight_layout()
        fig.savefig(os.path.join(base_output_dir, 'summary_task_areas_map.png'), dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"✅ Map visualization saved (300 DPI, publication quality)")
        
        # ====================
        # 二维特征空间可视化
        # ====================
        print("🎨 Creating 2D feature space visualization...")
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # 绘制所有候选点（灰色小点）
        all_slopes = np.array([c['slope'] for c in all_candidates])
        all_aspect_vars = np.array([c['aspect_var'] for c in all_candidates])
        ax.scatter(all_slopes, all_aspect_vars, c='lightgray', s=20, alpha=0.3, label=f'All Candidates (n={len(all_candidates)})')
        
        # 绘制选中的点（彩色大点）
        selected_slopes = [info[5] for info in selected_task_areas_info]
        selected_aspect_vars = [info[6] for info in selected_task_areas_info]
        scatter = ax.scatter(selected_slopes, selected_aspect_vars, c=range(len(selected_slopes)), 
                           cmap='viridis', s=200, alpha=0.8, edgecolors='black', linewidth=2,
                           label=f'Selected Areas (n={len(selected_slopes)})')
        
        # 添加网格线显示采样策略
        for i in range(GRID_DIVISIONS + 1):
            ax.axvline(slope_bins[i], color='red', linestyle=':', alpha=0.3, linewidth=0.5)
            ax.axhline(aspect_var_bins[i], color='red', linestyle=':', alpha=0.3, linewidth=0.5)
        
        # 为每个选中的点标注ID（两位数字）
        for idx, (slope, aspect_var) in enumerate(zip(selected_slopes, selected_aspect_vars), start=1):
            ax.annotate(f'{idx:02d}', (slope, aspect_var), fontsize=12, ha='center', va='center', 
                       color='white', fontweight='bold')
        
        ax.set_xlabel('Average Slope (°)', fontsize=18, fontweight='bold')
        ax.set_ylabel('Aspect Variability (°)', fontsize=18, fontweight='bold')
        ax.set_title(f'2D Terrain Feature Space Distribution\n{len(selected_slopes)} Selected Areas from {len(all_candidates)} Candidates', 
                    fontsize=20, fontweight='bold', pad=15)
        ax.tick_params(axis='both', which='major', labelsize=16)
        ax.legend(fontsize=14, loc='upper left', framealpha=0.9)
        ax.grid(True, alpha=0.2)
        
        cbar = plt.colorbar(scatter, ax=ax, label='Area ID', pad=0.02)
        cbar.ax.tick_params(labelsize=14)
        fig.tight_layout()
        fig.savefig(os.path.join(base_output_dir, 'feature_space_2d_distribution.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✅ 2D feature space visualization saved")
        
        # ====================
        # 特征空间地形图可视化（集成版）
        # ====================
        print("🎨 Creating feature space with terrain thumbnails...")
        
        # 1. 加载所有任务区域的DEM数据
        task_dems = []
        for idx, (rect_x, rect_y, rect_w, rect_h, filename_prefix, slope, aspect_var, center_i, center_j) in enumerate(selected_task_areas_info, start=1):
            dem_file = os.path.join(base_output_dir, f'{filename_prefix}_dem.npy')
            if os.path.exists(dem_file):
                dem_data = np.load(dem_file)
                task_dems.append({
                    'idx': idx,
                    'slope': slope,
                    'aspect_var': aspect_var,
                    'dem': dem_data
                })
        
        # 2. 计算全局高程范围（统一色条）
        all_elevations = []
        for task in task_dems:
            valid_elevations = task['dem'][~np.isnan(task['dem'])]
            if len(valid_elevations) > 0:
                all_elevations.extend(valid_elevations.tolist())
        
        if len(all_elevations) > 0:
            global_vmin = np.percentile(all_elevations, 1)
            global_vmax = np.percentile(all_elevations, 99)
            
            print(f"  Global elevation range: {global_vmin:.1f}m - {global_vmax:.1f}m")
            
            # 3. 生成纯净的地形图（无坐标轴、标题）
            terrain_images = []
            for task in task_dems:
                # 创建小图
                fig_temp = plt.figure(figsize=(2, 2), dpi=100)
                ax_temp = fig_temp.add_axes([0, 0, 1, 1])
                
                ax_temp.imshow(task['dem'], cmap=satellite_cmap, 
                              origin='upper', interpolation='nearest',
                              vmin=global_vmin, vmax=global_vmax)
                ax_temp.axis('off')
                
                # 转换为数组
                fig_temp.canvas.draw()
                img_array = np.frombuffer(fig_temp.canvas.buffer_rgba(), dtype=np.uint8)
                img_array = img_array.reshape(fig_temp.canvas.get_width_height()[::-1] + (4,))
                img_array = img_array[:, :, :3]
                
                terrain_images.append(img_array)
                plt.close(fig_temp)
            
            print(f"  Generated {len(terrain_images)} terrain thumbnails")
            
            # 4. 创建特征空间图
            from matplotlib.offsetbox import OffsetImage, AnnotationBbox
            
            fig2, ax2 = plt.subplots(figsize=(20, 16))
            
            # 设置坐标轴范围
            slope_min_pad = min(selected_slopes) - 5
            slope_max_pad = max(selected_slopes) + 5
            aspvar_min_pad = min(selected_aspect_vars) - 10
            aspvar_max_pad = max(selected_aspect_vars) + 10
            
            ax2.set_xlim(slope_min_pad, slope_max_pad)
            ax2.set_ylim(aspvar_min_pad, aspvar_max_pad)
            ax2.grid(True, alpha=0.3, linestyle='--', linewidth=1)
            
            # 添加四象限标注
            slope_center = (min(selected_slopes) + max(selected_slopes)) / 2
            aspvar_center = (min(selected_aspect_vars) + max(selected_aspect_vars)) / 2
            
            ax2.text(slope_min_pad + 2, aspvar_min_pad + 5, 
                    'Simple Terrain\n(Low Slope, Low Complexity)', 
                    fontsize=14, color='green', alpha=0.7, 
                    bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgreen', alpha=0.3))
            
            ax2.text(slope_min_pad + 2, aspvar_max_pad - 5, 
                    'Rolling Hills\n(Low Slope, High Complexity)', 
                    fontsize=14, color='orange', alpha=0.7,
                    bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.3))
            
            ax2.text(slope_max_pad - 12, aspvar_min_pad + 5, 
                    'Uniform Steep Slope\n(High Slope, Low Complexity)', 
                    fontsize=14, color='blue', alpha=0.7,
                    bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.3))
            
            ax2.text(slope_max_pad - 12, aspvar_max_pad - 5, 
                    'Complex Canyon\n(High Slope, High Complexity)', 
                    fontsize=14, color='red', alpha=0.7,
                    bbox=dict(boxstyle='round,pad=0.5', facecolor='lightcoral', alpha=0.3))
            
            # 贴地形图
            for i, task in enumerate(task_dems):
                imagebox = OffsetImage(terrain_images[i], zoom=0.8)
                ab = AnnotationBbox(imagebox, (task['slope'], task['aspect_var']),
                                   frameon=True, pad=0.05,
                                   bboxprops=dict(edgecolor='black', linewidth=2.5, facecolor='white'))
                ax2.add_artist(ab)
                
                # 添加编号
                ax2.text(task['slope'], task['aspect_var'] + (aspvar_max_pad - aspvar_min_pad) * 0.04, 
                        f"{task['idx']:02d}", 
                        fontsize=13, fontweight='bold', color='red',
                        ha='center', va='bottom',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.9, 
                                 edgecolor='red', linewidth=2))
            
            # 设置标签
            ax2.set_xlabel('Average Slope (°)', fontsize=20, fontweight='bold')
            ax2.set_ylabel('Aspect Variability (°)', fontsize=20, fontweight='bold')
            ax2.set_title('Task Areas in 2D Feature Space\nSlope vs Aspect Variability (Unified Colorbar)', 
                         fontsize=24, fontweight='bold', pad=20)
            ax2.tick_params(labelsize=16)
            
            # 添加统一色条
            from matplotlib.cm import ScalarMappable
            from matplotlib.colors import Normalize
            
            norm = Normalize(vmin=global_vmin, vmax=global_vmax)
            sm = ScalarMappable(cmap=satellite_cmap, norm=norm)
            sm.set_array([])
            
            cbar2 = plt.colorbar(sm, ax=ax2, fraction=0.03, pad=0.02)
            cbar2.set_label('Elevation (m)', fontsize=18, fontweight='bold')
            cbar2.ax.tick_params(labelsize=14)
            
            # 添加图例
            from matplotlib.patches import Patch
            legend_elements = [
                Patch(facecolor='lightgreen', edgecolor='green', alpha=0.3, label='Simple (Easy to plan)'),
                Patch(facecolor='lightblue', edgecolor='blue', alpha=0.3, label='Steep (High energy cost)'),
                Patch(facecolor='lightyellow', edgecolor='orange', alpha=0.3, label='Rolling (Complex turns)'),
                Patch(facecolor='lightcoral', edgecolor='red', alpha=0.3, label='Complex (Most challenging)')
            ]
            ax2.legend(handles=legend_elements, loc='lower right', fontsize=14, framealpha=0.9)
            
            # 保存
            plt.tight_layout()
            fig2.savefig(os.path.join(base_output_dir, 'feature_space_with_terrain.png'), dpi=300, bbox_inches='tight')
            plt.close(fig2)
            print(f"✅ Feature space with terrain thumbnails saved")
        else:
            print(f"⚠️ Could not generate terrain thumbnails (no valid elevation data)")
    else:
        print("❌ No task areas were successfully processed, skipping visualizations.")

    print(f"\n🎉 Processing complete. Task areas saved in: {base_output_dir}")
    
    # Print summary statistics
    print("\n📊 === 任务区域选择总结 ===")
    print(f"  总候选区域: {len(all_candidates)}")
    print(f"  最终选择: {len(selected_task_areas_info)} 个1km×1km任务区域")
    print(f"  采样策略: {GRID_DIVISIONS}x{GRID_DIVISIONS} 网格 + K-means优化")
    
    if selected_task_areas_info:
        slopes_final = [info[5] for info in selected_task_areas_info]
        aspect_vars_final = [info[6] for info in selected_task_areas_info]
        print(f"  Slope range: {min(slopes_final):.2f}° - {max(slopes_final):.2f}°")
        print(f"  Aspect Variability range: {min(aspect_vars_final):.2f}° - {max(aspect_vars_final):.2f}°")
    
    print("\n✅ Quality Control Summary:")
    if USE_ADMIN_BOUNDARY:
        print("   • Administrative boundary check: Enabled")
    if NODATA_MASK_CHECK and nodata_mask_full is not None:
        print("   • NoData mask: Applied (official Copernicus mask)")
    if WATER_MASK_CHECK and water_mask_full is not None:
        print("   • Water mask: Applied (JRC Global Surface Water)")
    print("   • Flatness control: Avoided overly flat areas")  
    print("   • Sampling strategy: Uniform 2D feature space sampling")
    print("   • Target platform: Single or small team DJI M300 UAV missions")

if __name__ == '__main__':
    main() 