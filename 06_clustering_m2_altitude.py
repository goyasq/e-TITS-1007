#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
06_clustering_m2_altitude.py: M2 (CAPG+Altitude) -- altitude-based clustering baseline.
Sorts all primitives by mean elevation, then splits into K equal-size groups.
Ignores spatial proximity and energy balance -- used as an ablation baseline
to isolate the effect of energy-aware multi-objective clustering.
See README.md for overall project structure and pipeline execution order.
"""

"""
06_clustering_m2_altitude.py: M2 altitude-stratified clustering - Partitions primitives into K clusters by sorting them according to average altitude and then dividing into K equal-sized groups. This method exploits the insight that contour-aligned primitives at similar altitudes can be traversed efficiently without excessive vertical flight.

See README.md for overall project structure and pipeline execution order.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.mplot3d import Axes3D
import os
import argparse
from datetime import datetime
from typing import List
import json
import warnings
warnings.filterwarnings('ignore')

from uav_energy_model import UAVEnergyModel

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class PathPrimitive:
    """路径基元类"""
    def __init__(self, primitive_id: int, coordinates: np.ndarray, energy: float, avg_altitude: float):
        self.id = primitive_id
        self.coordinates = coordinates
        self.energy = energy
        self.avg_altitude = avg_altitude
        self.cluster_id = -1
        
    def __repr__(self):
        return f"Primitive({self.id}, alt={self.avg_altitude:.1f}m, energy={self.energy:.0f}J)"

class AltitudeClusteringOptimizer:
    """基于海拔的聚类优化器 - 等数量分割"""
    
    def __init__(self, num_clusters: int = 3, max_iterations: int = 1000, algorithm: str = 'equal_count'):
        self.num_clusters = num_clusters
        self.max_iterations = max_iterations
        self.algorithm = 'equal_count'  # 强制使用equal_count
        self.primitives: List[PathPrimitive] = []
        self.best_split_points: List[float] = []
        self.best_clusters: List[List[PathPrimitive]] = []
        self.best_balance_score = float('inf')
        self.min_altitude = 0.0
        self.max_altitude = 0.0
        self.optimization_history = []
        
        self.energy_model = UAVEnergyModel()
        self.depot_location = None
        
    def _calculate_path_length(self, coords: np.ndarray) -> float:
        """计算路径长度"""
        if len(coords) < 2:
            return 0.0
        diffs = coords[1:] - coords[:-1]
        return float(np.sum(np.sqrt(np.sum(diffs**2, axis=1))))
        
    def load_primitives(self, primitives_dir: str, area_id: str):
        """加载路径基元数据"""
        print(f"Loading path primitives: {area_id}")
        
        area_dir = os.path.join(primitives_dir, area_id)
        optimized_file = os.path.join(area_dir, "optimized_path_primitives.npy")
        
        if not os.path.exists(optimized_file):
            raise FileNotFoundError(f"Optimized primitives file not found: {optimized_file}")
        
        data = np.load(optimized_file, allow_pickle=True)
        if data.shape == ():
            data_dict = data.item()
            optimized_primitives = data_dict['optimized_primitives']
        else:
            optimized_primitives = data
        
        print(f"   Loaded {len(optimized_primitives)} optimized primitives")
        
        # 转换为PathPrimitive对象
        self.primitives = []
        for i, coords in enumerate(optimized_primitives):
            if len(coords) < 2:
                continue
                
            avg_altitude = np.mean(coords[:, 2])
            path_length = self._calculate_path_length(coords)
            altitude_variation = np.std(coords[:, 2])
            energy = path_length * 10 + altitude_variation * 50
            
            primitive = PathPrimitive(i, coords, energy, avg_altitude)
            self.primitives.append(primitive)
        
        if not self.primitives:
            raise ValueError(f"No valid primitives for area {area_id}")
        
        self.min_altitude = min(p.avg_altitude for p in self.primitives)
        self.max_altitude = max(p.avg_altitude for p in self.primitives)
        
        # 设置depot位置
        all_coords = np.vstack([p.coordinates for p in self.primitives])
        min_x, min_y = all_coords[:, 0].min(), all_coords[:, 1].min()
        min_z = all_coords[:, 2].min()
        self.depot_location = np.array([min_x, min_y, min_z])
        
        print(f"   Valid primitives: {len(self.primitives)}")
        print(f"   Altitude range: {self.min_altitude:.1f}m - {self.max_altitude:.1f}m")
        print(f"   Depot location: ({self.depot_location[0]:.1f}, {self.depot_location[1]:.1f}, {self.depot_location[2]:.1f})")
        
    def optimize(self):
        """执行等数量分割聚类"""
        print(f"Clustering optimization (Equal Count Method, target: {self.num_clusters} clusters)")
        print(f"   Using Equal Count Method (altitude-based uniform distribution)")
        
        if self.num_clusters <= 1:
            self.best_clusters = [self.primitives]
            self.best_split_points = []
            self.best_balance_score = 0
            return
        
        # 按海拔排序所有路径基元
        sorted_primitives = sorted(self.primitives, key=lambda p: p.avg_altitude)
        total_primitives = len(sorted_primitives)
        
        print(f"   Sorted by altitude: {total_primitives} primitives")
        print(f"   Altitude range: {sorted_primitives[0].avg_altitude:.1f}m - {sorted_primitives[-1].avg_altitude:.1f}m")
        
        # 按海拔顺序平均分割
        clusters = [[] for _ in range(self.num_clusters)]
        primitives_per_cluster = total_primitives // self.num_clusters
        remainder = total_primitives % self.num_clusters
        
        start_idx = 0
        for i in range(self.num_clusters):
            # 计算当前聚类应该包含的基元数量
            current_cluster_size = primitives_per_cluster + (1 if i < remainder else 0)
            end_idx = start_idx + current_cluster_size
            
            # 分配基元到当前聚类
            clusters[i] = sorted_primitives[start_idx:end_idx]
            
            # 设置cluster_id
            for prim in clusters[i]:
                prim.cluster_id = i
            
            # 打印分配信息
            if clusters[i]:
                cluster_energy = sum(p.energy for p in clusters[i])
                min_alt = min(p.avg_altitude for p in clusters[i])
                max_alt = max(p.avg_altitude for p in clusters[i])
                avg_alt = np.mean([p.avg_altitude for p in clusters[i]])
                print(f"   Cluster {i}: {len(clusters[i])} primitives, energy={cluster_energy:.0f}J, altitude={min_alt:.1f}m-{max_alt:.1f}m (avg {avg_alt:.1f}m)")
            
            start_idx = end_idx
        
        # 计算分割点（相邻聚类边界的海拔中点）
        split_points = []
        for i in range(self.num_clusters - 1):
            if clusters[i] and clusters[i+1]:
                max_alt_current = max(p.avg_altitude for p in clusters[i])
                min_alt_next = min(p.avg_altitude for p in clusters[i+1])
                split_point = (max_alt_current + min_alt_next) / 2
                split_points.append(split_point)
                print(f"   Split point {i+1}: {split_point:.1f}m (between {max_alt_current:.1f}m and {min_alt_next:.1f}m)")
        
        # 计算能耗分布和评分
        cluster_energies = [sum(p.energy for p in cluster) for cluster in clusters]
        balance_score = np.var(cluster_energies) if len(cluster_energies) > 1 else 0.0
        
        # 保存结果
        self.best_balance_score = balance_score
        self.best_split_points = split_points
        self.best_clusters = clusters
        self.optimization_history.append(balance_score)
        
        print(f"\nClustering complete!")
        print(f"   Balance score: {balance_score:.0f}")
        print(f"   Energy distribution: {[int(e) for e in cluster_energies]}")
        
        # 验证海拔分层
        print(f"   Altitude stratification:")
        for i, cluster in enumerate(clusters):
            if cluster:
                alt_range = (min(p.avg_altitude for p in cluster), max(p.avg_altitude for p in cluster))
                print(f"     Cluster {i}: {alt_range[0]:.1f}m - {alt_range[1]:.1f}m")
    
    def save_results(self, area_id: str, output_dir: str):
        """保存聚类结果"""
        os.makedirs(output_dir, exist_ok=True)
        
        results = {
            'area_id': area_id,
            'num_clusters': self.num_clusters,
            'algorithm': 'equal_count',
            'split_points': self.best_split_points,
            'balance_score': float(self.best_balance_score),
            'clustering_timestamp': datetime.now().isoformat(),
            'clusters': []
        }
        
        for i, cluster in enumerate(self.best_clusters):
            task_energy = sum(p.energy for p in cluster)
            results['clusters'].append({
                'cluster_id': i,
                'primitive_count': len(cluster),
                'task_energy': float(task_energy),
                'avg_altitude': float(np.mean([p.avg_altitude for p in cluster])) if cluster else 0,
                'altitude_range': [float(min(p.avg_altitude for p in cluster)), 
                                  float(max(p.avg_altitude for p in cluster))] if cluster else [0, 0],
                'primitive_ids': [p.id for p in cluster]
            })
        
        # 保存为equal_count算法命名的文件
        json_file = os.path.join(output_dir, f'{area_id}_equal_count_clustering_results.json')
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"   Clustering results saved: {json_file}")
    
    def create_visualization(self, area_id: str, output_dir: str):
        """创建聚类可视化（2D和3D）"""
        print(f"   Creating visualization...")
        
        # 设置字体
        plt.rcParams['font.family'] = 'Times New Roman'
        plt.rcParams['font.size'] = 12
        
        # 专业配色
        cluster_colors = ['#E74C3C', '#3498DB', '#2ECC71', '#F39C12', '#9B59B6', 
                         '#E67E22', '#1ABC9C', '#F1C40F', '#34495E', '#8E44AD']
        
        # 收集所有基元坐标
        all_coords = np.vstack([p.coordinates for p in self.primitives])
        x_min, x_max = all_coords[:, 0].min(), all_coords[:, 0].max()
        y_min, y_max = all_coords[:, 1].min(), all_coords[:, 1].max()
        z_min, z_max = all_coords[:, 2].min(), all_coords[:, 2].max()
        
        # 创建自定义地形色彩映射
        terrain_colors_list = ['#2E8B57', '#32CD32', '#ADFF2F', '#FFFF00', '#FFA500', '#FF6347', '#8B4513', '#FFFFFF']
        terrain_cmap = LinearSegmentedColormap.from_list('terrain_custom', terrain_colors_list, N=256)
        
        # ========== 2D可视化 ==========
        fig2d = plt.figure(figsize=(14, 10), dpi=200)
        ax2d = fig2d.add_subplot(111)
        
        # 绘制每个聚类的基元
        for i, cluster in enumerate(self.best_clusters):
            color = cluster_colors[i % len(cluster_colors)]
            for prim in cluster:
                coords = prim.coordinates
                ax2d.plot(coords[:, 0], coords[:, 1], color=color, linewidth=1.5, alpha=0.8, label=f'Cluster {i}' if prim == cluster[0] else '')
                
                # 标记起点和终点
                ax2d.scatter(coords[0, 0], coords[0, 1], color=color, s=30, marker='o', alpha=0.6, zorder=5)
                ax2d.scatter(coords[-1, 0], coords[-1, 1], color=color, s=30, marker='s', alpha=0.6, zorder=5)
        
        # 标记depot
        if self.depot_location is not None:
            ax2d.scatter(self.depot_location[0], self.depot_location[1], color='red', s=200, marker='*', 
                        edgecolors='white', linewidths=2, zorder=10, label='Depot')
        
        ax2d.set_xlabel('X (m)', fontsize=14, fontweight='bold')
        ax2d.set_ylabel('Y (m)', fontsize=14, fontweight='bold')
        ax2d.set_title(f'{area_id} - Equal Count Clustering (2D)', fontsize=16, fontweight='bold', pad=15)
        
        # 去重图例
        handles, labels = ax2d.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax2d.legend(by_label.values(), by_label.keys(), loc='upper right', fontsize=10, frameon=True, shadow=True)
        
        ax2d.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        ax2d.set_aspect('equal', adjustable='box')
        
        plt.tight_layout()
        output_2d = os.path.join(output_dir, f'{area_id}_equal_count_clustering_2d.png')
        plt.savefig(output_2d, dpi=200, bbox_inches='tight')
        plt.close(fig2d)
        print(f"   2D visualization saved: {output_2d}")
        
        # ========== 3D可视化 ==========
        fig3d = plt.figure(figsize=(14, 10), dpi=200)
        ax3d = fig3d.add_subplot(111, projection='3d')
        
        # 绘制每个聚类的3D基元
        for i, cluster in enumerate(self.best_clusters):
            color = cluster_colors[i % len(cluster_colors)]
            for prim in cluster:
                coords = prim.coordinates
                ax3d.plot(coords[:, 0], coords[:, 1], coords[:, 2], color=color, linewidth=2, alpha=0.8, label=f'Cluster {i}' if prim == cluster[0] else '')
                
                # 标记起点和终点
                ax3d.scatter(coords[0, 0], coords[0, 1], coords[0, 2], color=color, s=30, marker='o', alpha=0.6, zorder=5)
                ax3d.scatter(coords[-1, 0], coords[-1, 1], coords[-1, 2], color=color, s=30, marker='s', alpha=0.6, zorder=5)
        
        # 标记depot
        if self.depot_location is not None:
            ax3d.scatter(self.depot_location[0], self.depot_location[1], self.depot_location[2], 
                        color='red', s=250, marker='*', edgecolors='white', linewidths=2, zorder=10, label='Depot')
        
        ax3d.set_xlabel('X (m)', fontsize=12, fontweight='bold', labelpad=10)
        ax3d.set_ylabel('Y (m)', fontsize=12, fontweight='bold', labelpad=10)
        ax3d.set_zlabel('Altitude (m)', fontsize=12, fontweight='bold', labelpad=10)
        ax3d.set_title(f'{area_id} - Equal Count Clustering (3D)', fontsize=16, fontweight='bold', pad=20)
        
        # 设置Z轴范围
        ax3d.set_zlim([z_min - 50, z_max + 100])
        
        # 去重图例
        handles, labels = ax3d.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax3d.legend(by_label.values(), by_label.keys(), loc='upper left', fontsize=10, frameon=True, shadow=True)
        
        # 设置视角
        ax3d.view_init(elev=25, azim=45)
        
        plt.tight_layout()
        output_3d = os.path.join(output_dir, f'{area_id}_equal_count_clustering_3d.png')
        plt.savefig(output_3d, dpi=200, bbox_inches='tight')
        plt.close(fig3d)
        print(f"   3D visualization saved: {output_3d}")

def main():
    parser = argparse.ArgumentParser(description='Equal Count Clustering for Path Primitives')
    parser.add_argument('--primitives-dir', type=str, default='optimized_path_primitives', help='Path primitives directory')
    parser.add_argument('--output-dir', type=str, default='clustered_path_primitives', help='Output directory')
    parser.add_argument('--area-id', type=str, default=None, help='Specific task area ID')
    parser.add_argument('--num-clusters', type=int, default=5, help='Number of clusters')
    parser.add_argument('--algorithm', type=str, default='equal_count', help='Clustering algorithm (only equal_count supported)')
    
    args = parser.parse_args()
    
    print(f"\nPath Primitive Equal Count Clustering")
    print(f"="*60)
    print(f"Parameters:")
    print(f"   Number of clusters: {args.num_clusters}")
    print(f"   Method: Equal Count (altitude-based uniform distribution)")
    
    # 发现任务区域
    if args.area_id:
        task_areas = [args.area_id]
    else:
        task_areas = sorted([d for d in os.listdir(args.primitives_dir) 
                           if os.path.isdir(os.path.join(args.primitives_dir, d))])
    
    print(f"\nProcessing {len(task_areas)} task areas")
    
    for area_id in task_areas:
        print(f"\n{'='*60}")
        print(f"Processing task area: {area_id}")
        print(f"{'='*60}")
        
        optimizer = AltitudeClusteringOptimizer(args.num_clusters, algorithm='equal_count')
        
        try:
            optimizer.load_primitives(args.primitives_dir, area_id)
            optimizer.optimize()
            
            # 保存到equal_count子目录
            output_dir = os.path.join(args.output_dir, 'equal_count', area_id)
            optimizer.save_results(area_id, output_dir)
            optimizer.create_visualization(area_id, output_dir)
            
            print(f"Completed: {area_id}")
        except Exception as e:
            print(f"Failed: {area_id} - {e}")
            import traceback
            traceback.print_exc()
    
    print(f"\n{'='*60}")
    print(f"All processing complete!")
    print(f"Results saved to: {args.output_dir}/equal_count/")

if __name__ == '__main__':
    main()
