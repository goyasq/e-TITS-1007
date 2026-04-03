#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
下载JRC Global Surface Water数据
Download JRC Global Surface Water Data for Huangshan

数据来源: European Commission Joint Research Centre
网址: https://global-surface-water.appspot.com/
"""

import os
import requests
from pathlib import Path
import geopandas as gpd
import rasterio
from rasterio.mask import mask
import numpy as np
import json
import time

def get_huangshan_bounds():
    """获取黄山市边界范围"""
    print("🔍 读取黄山市边界...")
    
    boundary_file = Path("Data/Huangshan_Boundary/huangshan_boundary.geojson")
    
    if boundary_file.exists():
        gdf = gpd.read_file(boundary_file)
        bounds = gdf.total_bounds
        
        print(f"📍 黄山市范围:")
        print(f"   经度: {bounds[0]:.3f}° - {bounds[2]:.3f}°")
        print(f"   纬度: {bounds[1]:.3f}° - {bounds[3]:.3f}°")
        
        return bounds, gdf
    else:
        print("⚠️  边界文件不存在，使用默认范围")
        # 黄山市大致范围
        return [117.2, 29.4, 118.9, 30.5], None

def download_jrc_tile(lon, lat, output_dir, layer='occurrence'):
    """
    下载JRC水体数据瓦片
    
    参数:
        lon: 经度（整数）
        lat: 纬度（整数）
        output_dir: 输出目录
        layer: 数据层类型
            - 'occurrence': 水体出现频率 (0-100%)
            - 'change': 水体变化
            - 'seasonality': 季节性
            - 'recurrence': 再现性
            - 'transitions': 转换
            - 'extent': 最大范围
    """
    print(f"\n⬇️  下载瓦片: {lat}°N {lon}°E ({layer})")
    
    # JRC数据的下载URL格式
    # 注意：JRC没有直接的HTTP下载链接，需要通过Google Earth Engine
    # 这里提供两种方案
    
    # 方案1：通过Google Earth Engine (需要认证)
    try:
        import ee
        
        # 初始化Earth Engine
        try:
            ee.Initialize()
        except:
            print("⚠️  Google Earth Engine未初始化")
            print("📝 请先运行: earthengine authenticate")
            return False
        
        # 定义区域
        region = ee.Geometry.Rectangle([lon, lat, lon+10, lat+10])
        
        # 加载JRC数据
        jrc = ee.Image('JRC/GSW1_4/GlobalSurfaceWater')
        
        # 选择层
        layer_map = {
            'occurrence': 'occurrence',
            'change': 'change_abs',
            'seasonality': 'seasonality',
            'recurrence': 'recurrence',
            'transitions': 'transition',
            'extent': 'max_extent'
        }
        
        if layer not in layer_map:
            print(f"❌ 未知的数据层: {layer}")
            return False
        
        water_layer = jrc.select(layer_map[layer])
        
        # 输出文件名
        output_file = output_dir / f"JRC_GSW_{layer}_N{lat:02d}E{lon:03d}.tif"
        
        # 导出到Google Drive（因为直接下载有大小限制）
        task = ee.batch.Export.image.toDrive(
            image=water_layer,
            description=f'JRC_water_{layer}_{lat}_{lon}',
            folder='JRC_Water_Data',
            region=region,
            scale=30,  # 30米分辨率
            crs='EPSG:4326',
            maxPixels=1e9
        )
        
        task.start()
        
        print(f"✅ 导出任务已启动")
        print(f"📝 请到Google Drive查看: JRC_Water_Data文件夹")
        print(f"⏳ 任务ID: {task.id}")
        
        return True
        
    except ImportError:
        print("❌ 未安装earthengine-api")
        print("📦 安装命令: pip install earthengine-api")
        return False
    except Exception as e:
        print(f"❌ 下载失败: {e}")
        return False

def download_via_gee_alternative():
    """
    方案2：提供手动下载指南
    """
    print("\n" + "="*70)
    print("📖 JRC Global Surface Water 手动下载指南")
    print("="*70)
    
    bounds, _ = get_huangshan_bounds()
    
    print(f"\n🌐 访问网站:")
    print(f"   https://global-surface-water.appspot.com/")
    
    print(f"\n📍 输入坐标范围:")
    print(f"   西: {bounds[0]:.3f}°")
    print(f"   南: {bounds[1]:.3f}°")
    print(f"   东: {bounds[2]:.3f}°")
    print(f"   北: {bounds[3]:.3f}°")
    
    print(f"\n📊 选择数据层:")
    print(f"   ✅ Occurrence (推荐) - 水体出现频率 0-100%")
    print(f"   ✅ Max Extent - 最大水体范围")
    print(f"   ⚪ Change - 水体变化")
    print(f"   ⚪ Seasonality - 季节性")
    
    print(f"\n⬇️  下载步骤:")
    print(f"   1. 点击 'Download' 按钮")
    print(f"   2. 选择 'GeoTIFF' 格式")
    print(f"   3. 等待生成（可能需要几分钟）")
    print(f"   4. 下载到: Data/JRC_Water/")
    
    print(f"\n💡 或使用Google Earth Engine Code Editor:")
    print(f"   https://code.earthengine.google.com/")
    
    # 生成GEE代码
    gee_code = f"""
// 黄山市JRC水体数据下载
var region = ee.Geometry.Rectangle([{bounds[0]}, {bounds[1]}, {bounds[2]}, {bounds[3]}]);

// 加载JRC Global Surface Water
var jrc = ee.Image('JRC/GSW1_4/GlobalSurfaceWater');

// 选择水体出现频率层
var occurrence = jrc.select('occurrence');

// 可视化
Map.centerObject(region, 10);
Map.addLayer(occurrence, {{min:0, max:100, palette:['white','blue']}}, 'Water Occurrence');

// 导出
Export.image.toDrive({{
  image: occurrence,
  description: 'Huangshan_Water_Occurrence',
  region: region,
  scale: 30,
  crs: 'EPSG:4326',
  maxPixels: 1e9
}});
"""
    
    # 保存GEE代码
    output_dir = Path("Data/JRC_Water")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    code_file = output_dir / "download_gee_code.js"
    with open(code_file, 'w', encoding='utf-8') as f:
        f.write(gee_code)
    
    print(f"\n📝 GEE代码已保存: {code_file}")
    print(f"   复制代码到 Earth Engine Code Editor 运行")

def download_osm_water():
    """
    方案3：下载OpenStreetMap水体数据
    """
    print("\n" + "="*70)
    print("🗺️  下载OpenStreetMap水体数据")
    print("="*70)
    
    try:
        import osmnx as ox
        
        bounds, gdf_boundary = get_huangshan_bounds()
        
        # 如果有边界，用边界
        if gdf_boundary is not None:
            place = gdf_boundary.unary_union
        else:
            # 用范围框
            place = f"{bounds[1]},{bounds[0]},{bounds[3]},{bounds[2]}"
        
        print(f"\n⬇️  下载水体要素...")
        
        # 下载水体
        tags = {
            'natural': ['water'],
            'waterway': ['river', 'stream', 'canal'],
            'landuse': ['reservoir']
        }
        
        water_gdf = ox.features_from_bbox(
            north=bounds[3],
            south=bounds[1],
            east=bounds[2],
            west=bounds[0],
            tags=tags
        )
        
        print(f"✅ 找到 {len(water_gdf)} 个水体要素")
        
        # 保存
        output_dir = Path("Data/OSM_Water")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        output_file = output_dir / "huangshan_osm_water.geojson"
        water_gdf.to_file(output_file, driver='GeoJSON')
        
        print(f"💾 保存: {output_file}")
        
        # 统计
        print(f"\n📊 水体类型统计:")
        if 'natural' in water_gdf.columns:
            natural_counts = water_gdf['natural'].value_counts()
            for water_type, count in natural_counts.items():
                print(f"   {water_type}: {count}")
        
        if 'waterway' in water_gdf.columns:
            waterway_counts = water_gdf['waterway'].value_counts()
            for water_type, count in waterway_counts.items():
                print(f"   {water_type}: {count}")
        
        return True
        
    except ImportError:
        print("❌ 未安装osmnx")
        print("📦 安装命令: pip install osmnx")
        return False
    except Exception as e:
        print(f"❌ 下载失败: {e}")
        return False

def create_download_info():
    """创建下载说明文件"""
    output_dir = Path("Data/JRC_Water")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    info = {
        "数据名称": "JRC Global Surface Water",
        "来源": "European Commission Joint Research Centre",
        "网址": "https://global-surface-water.appspot.com/",
        "分辨率": "30米",
        "时间范围": "1984-2021",
        "推荐下载层": {
            "occurrence": "水体出现频率 (0-100%)",
            "max_extent": "最大水体范围"
        },
        "下载方式": [
            "1. 网页交互式下载",
            "2. Google Earth Engine API",
            "3. Earth Engine Code Editor"
        ],
        "参考文献": "Pekel et al. (2016), Nature"
    }
    
    info_file = output_dir / "download_info.json"
    with open(info_file, 'w', encoding='utf-8') as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    
    print(f"\n📋 下载信息已保存: {info_file}")

def main():
    """主函数"""
    print("🚀 下载JRC Global Surface Water水体数据")
    print("="*70)
    print("📋 目标: 获取黄山市的水体分布数据")
    print("🌐 数据源: JRC Global Surface Water v1.4")
    print("")
    
    # 创建输出目录
    output_dir = Path("Data/JRC_Water")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"📁 输出目录: {output_dir}")
    
    # 方案选择
    print(f"\n📊 可用下载方案:")
    print(f"   1. Google Earth Engine API (自动，需要认证)")
    print(f"   2. 手动下载指南 (推荐)")
    print(f"   3. OpenStreetMap 水体数据 (补充)")
    
    choice = input(f"\n请选择方案 (1/2/3，直接回车选2): ").strip() or "2"
    
    if choice == "1":
        # 尝试GEE API下载
        bounds, _ = get_huangshan_bounds()
        
        # 计算需要的瓦片
        min_lon, min_lat = int(bounds[0]), int(bounds[1])
        max_lon, max_lat = int(bounds[2])+1, int(bounds[3])+1
        
        for lat in range(min_lat, max_lat):
            for lon in range(min_lon, max_lon):
                download_jrc_tile(lon, lat, output_dir, layer='occurrence')
                time.sleep(1)
    
    elif choice == "2":
        # 显示手动下载指南
        download_via_gee_alternative()
        create_download_info()
    
    elif choice == "3":
        # 下载OSM水体
        success = download_osm_water()
        
        if success:
            print(f"\n✅ OSM水体数据下载完成!")
            print(f"💡 注意: OSM数据是矢量格式，需要栅格化才能与DEM叠加")
    
    else:
        print("❌ 无效选择")
    
    print(f"\n{'='*70}")
    print(f"📝 后续步骤:")
    print(f"   1. 下载JRC水体数据 (occurrence层)")
    print(f"   2. 与您的DEM数据对齐")
    print(f"   3. 创建水体掩膜")
    print(f"   4. 对比自己的识别结果")
    print(f"{'='*70}")

if __name__ == "__main__":
    main()

