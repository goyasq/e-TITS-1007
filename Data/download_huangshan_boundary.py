#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
下载并提取安徽省黄山市行政边界GeoJSON
Download and Extract Huangshan City Administrative Boundary GeoJSON from GADM
"""

import geopandas as gpd
from pathlib import Path
import requests
from io import BytesIO
import zipfile
import matplotlib.pyplot as plt
import json

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YahHei']
plt.rcParams['axes.unicode_minus'] = False

def download_huangshan_boundary():
    """下载黄山市行政边界"""
    print("🚀 开始提取黄山市行政边界...")

    # GADM China level 2 GeoJSON ZIP URL (gadm41 version)
    url = "https://geodata.ucdavis.edu/gadm/gadm4.1/json/gadm41_CHN_2.json.zip"

    try:
        # 下载ZIP文件到内存
        print(f"⬇️ 下载GADM数据: {url}")
        response = requests.get(url, timeout=300)
        if response.status_code != 200:
            raise ValueError(f"下载失败，HTTP状态码: {response.status_code}")

        # 检查文件大小
        file_size = len(response.content) / 1024 / 1024
        print(f"📏 下载大小: {file_size:.1f} MB")

        zip_file = zipfile.ZipFile(BytesIO(response.content))

        # 提取GeoJSON文件
        geojson_files = [f for f in zip_file.namelist() if f.endswith('.json')]
        if not geojson_files:
            raise ValueError("ZIP文件中未找到GeoJSON文件")
        
        geojson_file = geojson_files[0]
        print(f"📂 解压文件: {geojson_file}")
        
        with zip_file.open(geojson_file) as f:
            gdf = gpd.read_file(f, driver='GeoJSON')

        print(f"📊 总记录数: {len(gdf)}")
        print(f"📋 字段列表: {list(gdf.columns)}")

        # 显示一些样本数据来帮助调试
        print(f"\n🔍 查找黄山市...")
        print("前5个安徽省的城市:")
        anhui_cities = gdf[gdf['NAME_1'] == 'Anhui']['NAME_2'].unique()[:5]
        for city in anhui_cities:
            print(f"   - {city}")

        # 尝试不同的匹配方式
        possible_names = ['Huangshan', 'Huang Shan', '黄山', 'Huangshan Shi']
        huangshan_gdf = None
        
        for name in possible_names:
            candidates = gdf[(gdf['NAME_2'].str.contains(name, case=False, na=False)) & 
                           (gdf['NAME_1'] == 'Anhui')]
            if not candidates.empty:
                print(f"✅ 找到匹配: '{name}' -> {candidates['NAME_2'].iloc[0]}")
                huangshan_gdf = candidates
                break

        if huangshan_gdf is None or huangshan_gdf.empty:
            print("❌ 未找到黄山市，显示所有安徽省城市:")
            anhui_all = gdf[gdf['NAME_1'] == 'Anhui']['NAME_2'].tolist()
            for i, city in enumerate(anhui_all):
                print(f"   {i+1:2d}. {city}")
            raise ValueError("未找到黄山市数据，请检查名称")

        print(f"✅ 找到黄山市边界，形状: {huangshan_gdf.shape}")
        
        # 显示详细信息
        for idx, row in huangshan_gdf.iterrows():
            print(f"📍 详细信息:")
            print(f"   NAME_0: {row.get('NAME_0', 'N/A')}")
            print(f"   NAME_1: {row.get('NAME_1', 'N/A')}")
            print(f"   NAME_2: {row.get('NAME_2', 'N/A')}")
            print(f"   TYPE_2: {row.get('TYPE_2', 'N/A')}")

        return huangshan_gdf

    except Exception as e:
        print(f"❌ 下载失败: {e}")
        return None

def save_boundary_data(huangshan_gdf):
    """保存边界数据"""
    if huangshan_gdf is None:
        return
    
    # 创建输出目录
    output_dir = Path("Data/Huangshan_Boundary")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 保存为GeoJSON
    output_geojson = output_dir / "huangshan_boundary.geojson"
    huangshan_gdf.to_file(output_geojson, driver='GeoJSON')
    print(f"💾 保存GeoJSON: {output_geojson}")

    # 保存为Shapefile
    output_shp = output_dir / "huangshan_boundary.shp"
    huangshan_gdf.to_file(output_shp, driver='ESRI Shapefile')
    print(f"💾 保存Shapefile: {output_shp}")

    # 保存边界信息
    bounds = huangshan_gdf.total_bounds
    boundary_info = {
        "name": "黄山市行政边界",
        "source": "GADM v4.1",
        "crs": str(huangshan_gdf.crs),
        "bounds": {
            "west": float(bounds[0]),
            "south": float(bounds[1]), 
            "east": float(bounds[2]),
            "north": float(bounds[3])
        },
        "area_sq_deg": float(huangshan_gdf.area.sum()),
        "geometry_type": str(huangshan_gdf.geometry.iloc[0].geom_type)
    }
    
    info_file = output_dir / "boundary_info.json"
    with open(info_file, 'w', encoding='utf-8') as f:
        json.dump(boundary_info, f, indent=2, ensure_ascii=False)
    print(f"📋 保存信息: {info_file}")

    return output_geojson, boundary_info

def visualize_boundary(huangshan_gdf, boundary_info):
    """可视化边界"""
    if huangshan_gdf is None:
        return
    
    print("🎨 生成边界可视化...")
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    
    # 绘制边界
    huangshan_gdf.plot(ax=ax, 
                       facecolor='lightblue', 
                       edgecolor='red', 
                       linewidth=2,
                       alpha=0.7)
    
    # 设置标题和标签
    ax.set_title('黄山市行政边界\n数据来源: GADM v4.1', fontsize=14, pad=20)
    ax.set_xlabel('经度 (°)')
    ax.set_ylabel('纬度 (°)')
    
    # 添加网格
    ax.grid(True, alpha=0.3)
    
    # 添加边界信息文本
    bounds = boundary_info['bounds']
    info_text = f"""边界范围:
西: {bounds['west']:.3f}°
东: {bounds['east']:.3f}°
南: {bounds['south']:.3f}°
北: {bounds['north']:.3f}°
面积: {boundary_info['area_sq_deg']:.3f} 平方度"""
    
    ax.text(0.02, 0.98, info_text, transform=ax.transAxes, 
            verticalalignment='top', horizontalalignment='left',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
            fontsize=10)
    
    plt.tight_layout()
    
    # 保存可视化
    output_image = "huangshan_boundary_visualization.png"
    plt.savefig(output_image, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ 可视化保存: {output_image}")

def check_overlap_with_dem():
    """检查边界与DEM数据的重叠"""
    print("\n🔍 检查与原始DEM数据的重叠...")
    
    boundary_file = Path("Data/Huangshan_Boundary/huangshan_boundary.geojson")
    if not boundary_file.exists():
        print("❌ 边界文件不存在")
        return
    
    # 读取边界
    boundary_gdf = gpd.read_file(boundary_file)
    boundary_bounds = boundary_gdf.total_bounds
    
    print(f"📍 黄山市边界范围:")
    print(f"   经度: {boundary_bounds[0]:.3f}° - {boundary_bounds[2]:.3f}°")
    print(f"   纬度: {boundary_bounds[1]:.3f}° - {boundary_bounds[3]:.3f}°")
    
    # 检查原始DEM瓦片覆盖
    original_dir = Path("Data/Copernicus_DEM_Original")
    if original_dir.exists():
        tile_files = list(original_dir.glob("*.tif"))
        print(f"\n📦 检查 {len(tile_files)} 个原始DEM瓦片的覆盖:")
        
        overlapping_tiles = []
        for tile_file in tile_files:
            # 从文件名解析瓦片范围
            filename = tile_file.name
            if "N" in filename and "E" in filename:
                try:
                    # 解析格式: Copernicus_DSM_COG_10_N30_00_E118_00_DEM.tif
                    parts = filename.split('_')
                    lat_part = next(p for p in parts if p.startswith('N'))
                    lon_part = next(p for p in parts if p.startswith('E'))
                    
                    lat = int(lat_part[1:3])
                    lon = int(lon_part[1:4])
                    
                    # 1°x1°瓦片范围
                    tile_bounds = [lon, lat, lon+1, lat+1]
                    
                    # 检查重叠
                    if (tile_bounds[0] < boundary_bounds[2] and 
                        tile_bounds[2] > boundary_bounds[0] and
                        tile_bounds[1] < boundary_bounds[3] and 
                        tile_bounds[3] > boundary_bounds[1]):
                        overlapping_tiles.append((filename, tile_bounds))
                        print(f"   ✅ {filename}: {lon}°-{lon+1}°E, {lat}°-{lat+1}°N")
                
                except:
                    continue
        
        print(f"\n📊 重叠统计:")
        print(f"   重叠瓦片: {len(overlapping_tiles)}")
        print(f"   总瓦片: {len(tile_files)}")
        print(f"   覆盖率: {len(overlapping_tiles)/len(tile_files)*100:.1f}%")
        
        return overlapping_tiles
    else:
        print("❌ 原始DEM目录不存在")
        return []

def main():
    """主函数"""
    print("🚀 下载黄山市行政边界数据")
    print("=" * 50)
    
    # 下载边界数据
    huangshan_gdf = download_huangshan_boundary()
    
    if huangshan_gdf is not None:
        # 保存数据
        geojson_file, boundary_info = save_boundary_data(huangshan_gdf)
        
        # 可视化
        visualize_boundary(huangshan_gdf, boundary_info)
        
        # 检查与DEM的重叠
        overlapping_tiles = check_overlap_with_dem()
        
        print(f"\n✅ 下载和处理完成!")
        print(f"\n📝 使用建议:")
        print(f"   🔧 GDAL裁剪DEM:")
        print(f"      gdalwarp -cutline {geojson_file} -crop_to_cutline input_dem.tif output_clipped.tif")
        print(f"   🐍 Python裁剪:")
        print(f"      使用rasterio.mask.mask()和geopandas")
        print(f"   📂 文件位置:")
        print(f"      GeoJSON: Data/Huangshan_Boundary/huangshan_boundary.geojson")
        print(f"      Shapefile: Data/Huangshan_Boundary/huangshan_boundary.shp")
        
        if overlapping_tiles:
            print(f"\n🎯 接下来可以:")
            print(f"   1. 使用边界裁剪原始DEM瓦片")
            print(f"   2. 对比裁剪前后的等高线变形")
            print(f"   3. 替换项目中的处理过数据")
    
    else:
        print("❌ 下载失败!")
        print("🔗 手动下载地址: https://gadm.org/download_country.html")
        print("   选择: China -> Level 2 -> GeoJSON")

if __name__ == "__main__":
    main()