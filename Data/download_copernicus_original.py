#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
下载原始哥白尼DEM数据
Download Original Copernicus DEM Data

从AWS S3下载官方DGED格式的哥白尼DEM瓦片
"""

import os
import requests
import numpy as np
from pathlib import Path
import time

def determine_required_tiles():
    """确定研究区域需要的瓦片"""
    print("🔍 分析研究区域范围...")
    
    # 根据你的处理后数据推测研究区域
    # 黄山市大致范围: 117.2°E-118.9°E, 29.4°N-30.5°N
    min_lon, max_lon = 117.0, 119.0  # 稍微扩大范围
    min_lat, max_lat = 29.0, 31.0
    
    print(f"📍 研究区域:")
    print(f"    经度: {min_lon}°E - {max_lon}°E")
    print(f"    纬度: {min_lat}°N - {max_lat}°N")
    
    # 计算需要的瓦片
    required_tiles = []
    
    for lat in range(int(min_lat), int(max_lat) + 1):
        for lon in range(int(min_lon), int(max_lon) + 1):
            # 哥白尼瓦片命名格式: Copernicus_DSM_COG_10_N[lat]_00_E[lon]_00_DEM
            lat_str = f"N{lat:02d}_00" if lat >= 0 else f"S{abs(lat):02d}_00"
            lon_str = f"E{lon:03d}_00" if lon >= 0 else f"W{abs(lon):03d}_00"
            
            tile_name = f"Copernicus_DSM_COG_10_{lat_str}_{lon_str}_DEM"
            required_tiles.append(tile_name)
    
    print(f"\n📦 需要下载的瓦片数量: {len(required_tiles)}")
    for tile in required_tiles:
        print(f"    {tile}")
    
    return required_tiles

def download_tile(tile_name, output_dir):
    """下载单个瓦片"""
    print(f"\n⬇️ 下载瓦片: {tile_name}")
    
    # AWS S3 URL
    base_url = "https://copernicus-dem-30m.s3.amazonaws.com"
    file_url = f"{base_url}/{tile_name}/{tile_name}.tif"
    
    # 输出文件路径
    output_path = output_dir / f"{tile_name}.tif"
    
    try:
        print(f"🌐 URL: {file_url}")
        
        # 使用requests下载
        response = requests.get(file_url, stream=True, timeout=300)
        
        if response.status_code == 200:
            # 检查文件大小
            file_size = int(response.headers.get('Content-Length', 0))
            print(f"📏 文件大小: {file_size / 1024 / 1024:.1f} MB")
            
            # 下载文件
            with open(output_path, 'wb') as f:
                downloaded = 0
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        
                        # 显示进度
                        if file_size > 0:
                            progress = (downloaded / file_size) * 100
                            print(f"\r    进度: {progress:.1f}%", end='', flush=True)
            
            print(f"\n✅ 下载完成: {output_path}")
            return True
            
        elif response.status_code == 404:
            print(f"❌ 瓦片不存在 (可能是海洋区域)")
            return False
        else:
            print(f"❌ 下载失败: HTTP {response.status_code}")
            return False
            
    except requests.exceptions.RequestException as e:
        print(f"❌ 网络错误: {e}")
        return False
    except Exception as e:
        print(f"❌ 下载错误: {e}")
        return False

def check_tile_info(tile_name):
    """检查瓦片信息"""
    base_url = "https://copernicus-dem-30m.s3.amazonaws.com"
    
    # 直接检查.tif文件是否存在
    try:
        file_url = f"{base_url}/{tile_name}/{tile_name}.tif"
        response = requests.head(file_url, timeout=30)
        
        if response.status_code == 200:
            print(f"✅ 瓦片存在: {tile_name}")
            return True
        else:
            print(f"❌ 瓦片不存在: {tile_name} (HTTP {response.status_code})")
            return False
    except Exception as e:
        print(f"❌ 检查失败: {tile_name} - {e}")
        return False

def list_available_tiles():
    """列出可用的瓦片"""
    print("\n🔍 尝试获取瓦片列表...")
    
    # 先尝试一些常见的瓦片格式
    test_patterns = [
        "Copernicus_DSM_COG_10_N30_00_E118_00_DEM",
        "Copernicus_DSM_COG_30_N30_00_E118_00_DEM", 
        "N30E118",
        "Copernicus_DSM_COG_10_N30_E118_DEM"
    ]
    
    base_url = "https://copernicus-dem-30m.s3.amazonaws.com"
    
    for pattern in test_patterns:
        try:
            # 尝试不同的URL格式
            urls_to_try = [
                f"{base_url}/{pattern}/{pattern}.tif",
                f"{base_url}/{pattern}.tif",
                f"{base_url}/Copernicus_DSM_COG_10_{pattern}_DEM/Copernicus_DSM_COG_10_{pattern}_DEM.tif"
            ]
            
            for url in urls_to_try:
                print(f"🔍 测试: {url}")
                response = requests.head(url, timeout=15)
                if response.status_code == 200:
                    print(f"✅ 找到有效格式: {url}")
                    return url
                    
        except Exception as e:
            continue
    
    return None

def main():
    """主函数"""
    print("🚀 下载原始哥白尼DEM数据")
    print("=" * 60)
    print("📋 目标: 下载官方DGED格式的高质量DEM数据")
    print("🌐 数据源: AWS S3 (copernicus-dem-30m)")
    print("")
    
    # 创建下载目录
    output_dir = Path("Data/Copernicus_DEM_Original")
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"📁 下载目录: {output_dir}")
    
    # 首先尝试找到正确的URL格式
    valid_url = list_available_tiles()
    
    if not valid_url:
        print("\n❌ 无法找到有效的瓦片格式!")
        print("🔗 建议手动访问: https://copernicus-dem-30m.s3.amazonaws.com/")
        return
    
    # 确定需要的瓦片
    required_tiles = determine_required_tiles()
    
    # 检查哪些瓦片存在
    print(f"\n🔍 检查瓦片可用性...")
    available_tiles = []
    
    for tile_name in required_tiles:
        if check_tile_info(tile_name):
            available_tiles.append(tile_name)
        time.sleep(0.5)  # 避免请求过快
    
    print(f"\n📊 可用瓦片: {len(available_tiles)}/{len(required_tiles)}")
    
    if not available_tiles:
        print("❌ 没有找到可用的瓦片!")
        return
    
    # 下载可用的瓦片
    print(f"\n⬇️ 开始下载...")
    
    success_count = 0
    for i, tile_name in enumerate(available_tiles, 1):
        print(f"\n[{i}/{len(available_tiles)}] 下载: {tile_name}")
        
        # 检查是否已经下载
        output_path = output_dir / f"{tile_name}.tif"
        if output_path.exists():
            print(f"⏭️ 文件已存在，跳过: {output_path}")
            success_count += 1
            continue
        
        # 下载瓦片
        if download_tile(tile_name, output_dir):
            success_count += 1
        
        # 间隔一下避免请求过快
        time.sleep(1)
    
    # 下载总结
    print(f"\n📈 下载总结:")
    print(f"    成功下载: {success_count}")
    print(f"    总瓦片数: {len(available_tiles)}")
    print(f"    成功率: {success_count/len(available_tiles)*100:.1f}%")
    
    if success_count > 0:
        print(f"\n✅ 下载完成! 文件保存在: {output_dir}")
        print(f"📝 接下来你可以:")
        print(f"   1. 检查下载的.tif文件的元数据")
        print(f"   2. 验证是否为官方DGED格式")
        print(f"   3. 对比与处理后数据的差异")
    else:
        print(f"\n❌ 下载失败!")

if __name__ == "__main__":
    main()