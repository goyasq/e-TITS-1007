#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
00_process_original_Copernicus.py: Processes raw Copernicus GLO-30 DEM data by merging overlapping tiles, clipping to the Huangshan boundary, and reprojecting from WGS84 geographic coordinates to UTM projection. This is the first step in preparing terrain data for the multi-UAV coverage routing pipeline.

See README.md for overall project structure and pipeline execution order.
"""

import rasterio
import geopandas as gpd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from rasterio.mask import mask
from rasterio.merge import merge
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio import transform as rio_transform
import json

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YahHei']
plt.rcParams['axes.unicode_minus'] = False

def analyze_coordinate_system():
    """分析原始数据的坐标系统"""
    print("🔍 分析原始哥白尼DEM的坐标系统...")
    
    # 检查一个代表性瓦片
    original_dir = Path("Data/Copernicus_DEM_Original")
    tile_files = list(original_dir.glob("*.tif"))
    
    if not tile_files:
        print("❌ 没有找到原始DEM瓦片")
        return None
    
    sample_tile = tile_files[0]
    print(f"📂 分析瓦片: {sample_tile.name}")
    
    with rasterio.open(sample_tile) as src:
        print(f"\n📊 坐标系统信息:")
        print(f"   CRS: {src.crs}")
        print(f"   CRS类型: {'地理坐标系' if src.crs.is_geographic else '投影坐标系'}")
        print(f"   单位: {src.crs.linear_units if hasattr(src.crs, 'linear_units') else '度'}")
        
        print(f"\n📐 变换矩阵:")
        transform = src.transform
        print(f"   {transform}")
        print(f"   像素大小: {transform.a:.8f}° x {-transform.e:.8f}°")
        
        # 计算中心点的米分辨率
        bounds = src.bounds
        center_lat = (bounds.bottom + bounds.top) / 2
        center_lon = (bounds.left + bounds.right) / 2
        
        # 1度经度在不同纬度的米数 = 111320 * cos(纬度)
        # 1度纬度的米数 ≈ 111320
        lon_meters_per_deg = 111320 * np.cos(np.radians(center_lat))
        lat_meters_per_deg = 111320
        
        x_res_meters = transform.a * lon_meters_per_deg
        y_res_meters = abs(transform.e) * lat_meters_per_deg
        
        print(f"\n📏 分辨率分析:")
        print(f"   中心坐标: {center_lat:.3f}°N, {center_lon:.3f}°E")
        print(f"   在{center_lat:.1f}°N纬度:")
        print(f"     1°经度 = {lon_meters_per_deg:.1f}米")
        print(f"     1°纬度 = {lat_meters_per_deg:.1f}米")
        print(f"   像素分辨率:")
        print(f"     X: {x_res_meters:.1f}米")
        print(f"     Y: {y_res_meters:.1f}米")
        
        return {
            'crs': src.crs,
            'transform': transform,
            'bounds': bounds,
            'resolution_deg': (transform.a, abs(transform.e)),
            'resolution_meters': (x_res_meters, y_res_meters),
            'center': (center_lat, center_lon)
        }

def load_boundary_data():
    """加载黄山市边界数据"""
    print("\n🗺️ 加载黄山市边界数据...")
    
    boundary_file = Path("Data/Huangshan_Boundary/huangshan_boundary.geojson")
    
    if not boundary_file.exists():
        print("❌ 边界文件不存在，请先运行边界下载脚本")
        return None
    
    boundary_gdf = gpd.read_file(boundary_file)
    
    print(f"✅ 边界数据加载成功")
    print(f"   CRS: {boundary_gdf.crs}")
    print(f"   几何类型: {boundary_gdf.geometry.iloc[0].geom_type}")
    
    bounds = boundary_gdf.total_bounds
    print(f"   边界范围:")
    print(f"     西: {bounds[0]:.6f}°")
    print(f"     南: {bounds[1]:.6f}°") 
    print(f"     东: {bounds[2]:.6f}°")
    print(f"     北: {bounds[3]:.6f}°")
    
    return boundary_gdf

def find_overlapping_tiles(boundary_gdf):
    """找到与边界重叠的DEM瓦片"""
    print("\n📦 查找与黄山市重叠的DEM瓦片...")
    
    original_dir = Path("Data/Copernicus_DEM_Original")
    tile_files = list(original_dir.glob("*.tif"))
    
    boundary_bounds = boundary_gdf.total_bounds
    overlapping_tiles = []
    
    for tile_file in tile_files:
        with rasterio.open(tile_file) as src:
            tile_bounds = src.bounds
            
            # 检查重叠 (简单矩形重叠检测)
            if (tile_bounds.left < boundary_bounds[2] and 
                tile_bounds.right > boundary_bounds[0] and
                tile_bounds.bottom < boundary_bounds[3] and 
                tile_bounds.top > boundary_bounds[1]):
                
                overlapping_tiles.append(tile_file)
                print(f"   ✅ {tile_file.name}")
                print(f"      范围: {tile_bounds.left:.1f}°-{tile_bounds.right:.1f}°E, "
                      f"{tile_bounds.bottom:.1f}°-{tile_bounds.top:.1f}°N")
    
    print(f"\n📊 重叠统计: {len(overlapping_tiles)} 个瓦片")
    return overlapping_tiles

def merge_tiles_preserve_original_crs(tile_files):
    """合并瓦片并保持原始坐标系"""
    print(f"\n🔧 合并 {len(tile_files)} 个瓦片...")
    
    # 打开所有瓦片
    datasets = []
    for tile_file in tile_files:
        src = rasterio.open(tile_file)
        datasets.append(src)
    
    # 合并瓦片 (保持原始地理坐标系)
    merged_data, merged_transform = merge(datasets)
    
    # 获取第一个数据集的属性作为模板
    profile = datasets[0].profile.copy()
    profile.update({
        'height': merged_data.shape[1],
        'width': merged_data.shape[2], 
        'transform': merged_transform
    })
    
    # 关闭数据集
    for src in datasets:
        src.close()
    
    print(f"✅ 合并完成")
    print(f"   尺寸: {merged_data.shape[2]} x {merged_data.shape[1]}")
    print(f"   坐标系: {profile['crs']}")
    
    return merged_data[0], profile  # 只返回第一个波段

def clip_dem_with_boundary(merged_data, profile, boundary_gdf):
    """使用边界裁剪DEM (保持地理坐标系)"""
    print(f"\n✂️ 使用黄山市边界裁剪DEM...")
    
    # 确保边界数据与DEM使用相同的CRS
    if boundary_gdf.crs != profile['crs']:
        print(f"🔄 转换边界CRS: {boundary_gdf.crs} -> {profile['crs']}")
        boundary_gdf = boundary_gdf.to_crs(profile['crs'])
    
    # 创建临时文件进行裁剪
    temp_file = "temp_merged_dem.tif"
    
    with rasterio.open(temp_file, 'w', **profile) as dst:
        dst.write(merged_data, 1)
    
    # 使用边界裁剪
    with rasterio.open(temp_file) as src:
        clipped_data, clipped_transform = mask(
            src, 
            boundary_gdf.geometry, 
            crop=True,
            nodata=np.nan
        )
    
    # 更新profile
    clipped_profile = profile.copy()
    clipped_profile.update({
        'height': clipped_data.shape[1],
        'width': clipped_data.shape[2],
        'transform': clipped_transform,
        'nodata': np.nan
    })
    
    # 清理临时文件
    Path(temp_file).unlink()
    
    print(f"✅ 裁剪完成")
    print(f"   裁剪后尺寸: {clipped_data.shape[2]} x {clipped_data.shape[1]}")
    
    return clipped_data[0], clipped_profile

def save_processed_dem(data, profile, output_name="huangshan_original_dem"):
    """保存处理后的DEM"""
    print(f"\n💾 保存处理后的DEM...")
    
    # 创建输出目录
    output_dir = Path("Data/Huangshan_Original_DEM") 
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存为GeoTIFF
    output_file = output_dir / f"{output_name}.tif"
    
    with rasterio.open(output_file, 'w', **profile) as dst:
        dst.write(data, 1)
    
    print(f"✅ DEM保存: {output_file}")
    
    # 保存元数据
    bounds = rio_transform.array_bounds(profile['height'], profile['width'], profile['transform'])
    
    metadata = {
        "name": "黄山市原始DEM",
        "source": "Copernicus DEM GLO-30 DGED (原始)",
        "crs": str(profile['crs']),
        "width": int(profile['width']),
        "height": int(profile['height']),
        "bounds": {
            "west": float(bounds[0]),
            "south": float(bounds[1]), 
            "east": float(bounds[2]),
            "north": float(bounds[3])
        },
        "transform": [float(x) for x in profile['transform'][:6]],
        "nodata": profile.get('nodata'),
        "processing_steps": [
            "1. 下载原始哥白尼DEM DGED瓦片",
            "2. 使用黄山市行政边界裁剪",
            "3. 保持原始地理坐标系 (EPSG:4326)",
            "4. 保持原始1弧秒分辨率"
        ]
    }
    
    metadata_file = output_dir / f"{output_name}_metadata.json"
    with open(metadata_file, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    
    print(f"📋 元数据保存: {metadata_file}")
    
    return output_file, metadata

def visualize_original_vs_processed():
    """对比原始DEM与处理过的DEM"""
    print(f"\n🎨 生成对比可视化...")
    
    # 原始处理的DEM
    original_file = "Data/Huangshan_Original_DEM/huangshan_original_dem.tif"
    processed_file = "processed_dem_data/Copernicus_DEM_GLO30_processed.tif"
    
    if not Path(original_file).exists():
        print("❌ 原始DEM文件不存在")
        return
    
    if not Path(processed_file).exists():
        print("❌ 处理过的DEM文件不存在")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('原始DEM vs 处理过DEM对比', fontsize=16, y=0.95)
    
    # 读取原始DEM
    with rasterio.open(original_file) as src_orig:
        orig_data = src_orig.read(1)
        orig_data[orig_data == src_orig.nodata] = np.nan
        orig_bounds = src_orig.bounds
        orig_crs = src_orig.crs
        
        # 计算坐标
        orig_transform = src_orig.transform
        orig_x = np.arange(src_orig.width) * orig_transform.a + orig_transform.c
        orig_y = np.arange(src_orig.height) * orig_transform.e + orig_transform.f
        
        # 原始DEM地形图
        ax1 = axes[0, 0]
        im1 = ax1.imshow(orig_data, extent=[orig_x[0], orig_x[-1], orig_y[-1], orig_y[0]], 
                        cmap='terrain', aspect='auto')
        ax1.set_title(f'原始DEM (DGED格式)\n{orig_crs}')
        ax1.set_xlabel('经度 (°)')
        ax1.set_ylabel('纬度 (°)')
        plt.colorbar(im1, ax=ax1, label='高程 (m)')
        
        # 原始DEM等高线
        ax2 = axes[0, 1]
        X_orig, Y_orig = np.meshgrid(orig_x, orig_y)
        contours1 = ax2.contour(X_orig, Y_orig, orig_data, levels=20, 
                               colors='red', linewidths=0.8, alpha=0.7)
        ax2.set_title('原始DEM等高线')
        ax2.set_xlabel('经度 (°)')
        ax2.set_ylabel('纬度 (°)')
        ax2.grid(True, alpha=0.3)
    
    # 读取处理过的DEM (需要重投影到地理坐标系进行对比)
    with rasterio.open(processed_file) as src_proc:
        # 获取处理后数据的信息
        proc_bounds = src_proc.bounds
        proc_crs = src_proc.crs
        
        # 如果是投影坐标系，需要转换边界到地理坐标系进行对比
        from rasterio.warp import transform_bounds
        
        if not proc_crs.is_geographic:
            # 转换边界到地理坐标系
            geo_bounds = transform_bounds(proc_crs, 'EPSG:4326', *proc_bounds)
            
            # 读取一个子区域进行对比
            window = rasterio.windows.from_bounds(*geo_bounds, orig_transform)
            
        # 读取处理后的数据 (简化处理，读取中心区域)
        proc_data = src_proc.read(1)
        proc_data[proc_data == src_proc.nodata] = np.nan
        
        # 处理后DEM地形图
        ax3 = axes[1, 0]
        im3 = ax3.imshow(proc_data, cmap='terrain', aspect='auto')
        ax3.set_title(f'处理后DEM\n{proc_crs}')
        ax3.set_xlabel('像素')
        ax3.set_ylabel('像素')
        plt.colorbar(im3, ax=ax3, label='高程 (m)')
        
        # 统计对比
        ax4 = axes[1, 1]
        
        # 计算统计信息
        orig_valid = orig_data[~np.isnan(orig_data)]
        proc_valid = proc_data[~np.isnan(proc_data)]
        
        stats_text = f"""数据统计对比:

原始DEM (DGED):
  尺寸: {orig_data.shape}
  坐标系: 地理坐标 (°)
  分辨率: ~1弧秒
  高程范围: {np.min(orig_valid):.1f} - {np.max(orig_valid):.1f}m
  平均高程: {np.mean(orig_valid):.1f}m

处理后DEM:
  尺寸: {proc_data.shape}
  坐标系: 投影坐标 (m)
  分辨率: 15m
  高程范围: {np.min(proc_valid):.1f} - {np.max(proc_valid):.1f}m
  平均高程: {np.mean(proc_valid):.1f}m

关键差异:
- 坐标系统: 地理 vs 投影
- 网格规律性: 自然 vs 人工等间距
- 数据来源: 官方 vs 重处理"""
        
        ax4.text(0.05, 0.95, stats_text, transform=ax4.transAxes,
                verticalalignment='top', horizontalalignment='left',
                fontsize=10, family='monospace',
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
        ax4.set_xlim(0, 1)
        ax4.set_ylim(0, 1)
        ax4.axis('off')
    
    plt.tight_layout()
    
    output_image = "original_vs_processed_dem_comparison.png"
    plt.savefig(output_image, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ 对比图保存: {output_image}")

def main():
    """主函数"""
    print("🚀 使用黄山市边界处理原始哥白尼DEM")
    print("=" * 60)
    print("📋 处理步骤:")
    print("   1. 分析原始坐标系统")
    print("   2. 加载黄山市边界")
    print("   3. 找到重叠的DEM瓦片") 
    print("   4. 合并瓦片(保持原始坐标系)")
    print("   5. 使用边界裁剪")
    print("   6. 保存结果")
    print("")
    
    # 步骤1: 分析坐标系统
    coord_info = analyze_coordinate_system()
    if not coord_info:
        return
    
    # 步骤2: 加载边界数据
    boundary_gdf = load_boundary_data()
    if boundary_gdf is None:
        return
    
    # 步骤3: 找到重叠瓦片
    overlapping_tiles = find_overlapping_tiles(boundary_gdf)
    if not overlapping_tiles:
        print("❌ 没有找到重叠的瓦片")
        return
    
    # 步骤4: 合并瓦片
    merged_data, profile = merge_tiles_preserve_original_crs(overlapping_tiles)
    
    # 步骤5: 裁剪DEM
    clipped_data, clipped_profile = clip_dem_with_boundary(merged_data, profile, boundary_gdf)
    
    # 步骤6: 保存结果
    output_file, metadata = save_processed_dem(clipped_data, clipped_profile)
    
    # 步骤7: 生成对比可视化
    visualize_original_vs_processed()
    
    print(f"\n✅ 处理完成!")
    print(f"\n🎯 关键成果:")
    print(f"   ✅ 保持了原始DGED格式特征")
    print(f"   ✅ 保持了地理坐标系 (EPSG:4326)")
    print(f"   ✅ 保持了1弧秒自然分辨率")
    print(f"   ✅ 精确裁剪到黄山市边界")
    print(f"\n📂 输出文件:")
    print(f"   DEM: {output_file}")
    print(f"   元数据: {output_file.parent}/{output_file.stem}_metadata.json")
    print(f"   对比图: original_vs_processed_dem_comparison.png")
    print(f"\n🔬 下一步建议:")
    print(f"   1. 使用新的原始DEM重新运行04a等高线质量分析")
    print(f"   2. 对比等高线变形情况")
    print(f"   3. 验证'等间隔变形'是否消失")

if __name__ == "__main__":
    main()