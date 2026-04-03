#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
准备模拟地形数据用于路径基元生成
"""

import numpy as np
import os

def prepare_simulated_terrain_data():
    """将模拟地形数据转换为03脚本需要的格式"""
    
    # 加载模拟地形数据
    try:
        data = np.load('simulated_terrain_data.npz')
        X = data['X']
        Y = data['Y'] 
        Z = data['Z']
        print(f"[OK] loaded simulated terrain data")
        print(f"  shape: {Z.shape}")
        print(f"  X: {X.min():.1f} - {X.max():.1f} m")
        print(f"  Y: {Y.min():.1f} - {Y.max():.1f} m")
        print(f"  Z: {Z.min():.1f} - {Z.max():.1f} m")
    except Exception as e:
        print(f"[FAIL] cannot load simulated terrain data: {e}")
        return False
    
    # 创建任务区域标识符
    elevation_std = np.std(Z)
    task_area_id = f"area_simulated_terrain_01_std_{elevation_std:.1f}"
    
    print(f"[INFO] task area ID: {task_area_id}")
    
    # 确保task_areas目录存在
    task_areas_dir = "task_areas"
    if not os.path.exists(task_areas_dir):
        os.makedirs(task_areas_dir)
    
    # 转换坐标为米制单位（X, Y原本是0-0.5的范围，需要转换为0-500米）
    X_meters = X * 1000  # 转换为米 (0.5 -> 500)
    Y_meters = Y * 1000  # 转换为米 (0.5 -> 500)
    
    # 保存DEM数据
    dem_file = os.path.join(task_areas_dir, f"{task_area_id}_dem.npy")
    x_meters_file = os.path.join(task_areas_dir, f"{task_area_id}_x_meters.npy")
    y_meters_file = os.path.join(task_areas_dir, f"{task_area_id}_y_meters.npy")
    info_file = os.path.join(task_areas_dir, f"{task_area_id}_info.txt")
    
    # 保存数据
    np.save(dem_file, Z)
    np.save(x_meters_file, X_meters)
    np.save(y_meters_file, Y_meters)
    
    # 创建信息文件
    with open(info_file, 'w', encoding='utf-8') as f:
        f.write(f"模拟地形任务区域信息\n")
        f.write(f"{'='*50}\n")
        f.write(f"任务区域ID: {task_area_id}\n")
        f.write(f"地形类型: 双山模拟地形\n")
        f.write(f"数据尺寸: {Z.shape[0]} x {Z.shape[1]} 像素\n")
        f.write(f"X坐标范围: {X_meters.min():.1f} - {X_meters.max():.1f} 米\n")
        f.write(f"Y坐标范围: {Y_meters.min():.1f} - {Y_meters.max():.1f} 米\n")
        f.write(f"高程范围: {Z.min():.1f} - {Z.max():.1f} 米\n")
        f.write(f"高程标准差: {elevation_std:.1f} 米\n")
        f.write(f"地形特征: 两个相似大小的山峰，无噪声\n")
    
    print(f"[OK] data files saved:")
    print(f"  DEM: {dem_file}")
    print(f"  X coords: {x_meters_file}")
    print(f"  Y coords: {y_meters_file}")
    print(f"  Info: {info_file}")
    
    return task_area_id

if __name__ == "__main__":
    result = prepare_simulated_terrain_data()
    if result:
        print(f"\n[OK] Done! task area ID: {result}")
    else:
        print("\n[FAIL] preparation failed")
