#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
01_data_processing.py: Preprocesses Copernicus GLO-30 DEM data by re-projecting,
re-sampling, and filling holes to produce a clean 30m grid elevation surface.
See README.md for overall project structure and pipeline execution order.
"""

"""
01_data_processing.py: Preprocesses DEM data by reprojecting from WGS84 geographic coordinates to UTM 50N (EPSG:32650) with 30-meter resolution. Converts raster data to NumPy arrays with coordinate arrays for downstream processing. This step prepares the terrain data for task area extraction and path planning.

See README.md for overall project structure and pipeline execution order.
"""

import os
import numpy as np
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.transform import from_bounds
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import geopandas as gpd
import json
from datetime import datetime
import gc

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class SimplifiedDSMProcessor:
    """简化版DSM数据处理器 - 仅处理Copernicus数据"""
    
    def __init__(self):
        """初始化处理器"""
        print("🔧 简化版Copernicus DSM处理器 v2.0")
        print("="*60)
        
        self.copernicus_file = 'processed_Copernicus_DEM/huangshan_original_dem.tif'
        self.output_dir = 'final_dsm_output'
        self.target_crs = 'EPSG:32650'  # UTM 50N
        
        # 创建输出目录
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 检查输入文件
        if not os.path.exists(self.copernicus_file):
            raise FileNotFoundError(f"❌ 未找到Copernicus DEM文件: {self.copernicus_file}")
        
        print(f"📂 输入数据: {self.copernicus_file}")
        print(f"📁 输出目录: {self.output_dir}")
        print(f"🎯 目标坐标系: {self.target_crs}")
        
    def process_copernicus_dsm(self):
        """处理Copernicus DSM数据"""
        print(f"\n🔄 处理Copernicus DSM数据...")
        
        try:
            with rasterio.open(self.copernicus_file) as src:
                # 打印原始数据信息
                print(f"\n📊 原始数据信息:")
                print(f"   坐标系: {src.crs}")
                print(f"   尺寸: {src.width} x {src.height}")
                print(f"   分辨率: ~30米 (1弧秒)")
                print(f"   范围: {src.bounds}")
                
                # 读取数据
                src_data = src.read(1, masked=True)
                src_data = np.ma.filled(src_data, np.nan)
                
                # 计算目标转换参数（保持原始分辨率）
                target_resolution = 30.0  # 保持30米分辨率
                
                # 计算目标边界（UTM坐标）
                dst_transform, dst_width, dst_height = calculate_default_transform(
                    src.crs, self.target_crs, src.width, src.height,
                    *src.bounds, resolution=target_resolution
                )
                
                print(f"\n🎯 目标数据信息:")
                print(f"   坐标系: {self.target_crs}")
                print(f"   尺寸: {dst_width} x {dst_height}")
                print(f"   分辨率: {target_resolution}米")
                
                # 创建目标数组
                dst_data = np.empty((dst_height, dst_width), dtype=np.float32)
                
                # 执行坐标转换和重投影
                print(f"\n🔄 执行坐标转换...")
                print(f"   重采样方法: nearest (保留NoData空洞，不进行插值填充)")
                reproject(
                    source=rasterio.band(src, 1),
                    destination=dst_data,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=dst_transform,
                    dst_crs=self.target_crs,
                    resampling=Resampling.nearest,  # 改用最近邻，避免NoData填充
                    src_nodata=src.nodata,
                    dst_nodata=np.nan
                )
                
                # 计算统计信息
                valid_data = dst_data[~np.isnan(dst_data)]
                print(f"\n✅ 转换完成:")
                print(f"   数据形状: {dst_data.shape}")
                print(f"   有效像素: {len(valid_data):,} / {dst_data.size:,} ({len(valid_data)/dst_data.size*100:.1f}%)")
                print(f"   高度范围: {valid_data.min():.1f} - {valid_data.max():.1f}m")
                print(f"   平均高度: {valid_data.mean():.1f}m")
                
                # 生成坐标数组
                print(f"\n📐 生成坐标数组...")
                
                # 计算UTM坐标边界
                from rasterio import transform as rio_transform
                bounds = rio_transform.array_bounds(dst_height, dst_width, dst_transform)
                
                # 生成像素中心坐标
                x_coords = dst_transform.c + (np.arange(dst_width) + 0.5) * dst_transform.a
                y_coords = dst_transform.f + (np.arange(dst_height) + 0.5) * dst_transform.e
                
                print(f"   X坐标范围: {x_coords.min():.2f} - {x_coords.max():.2f}m")
                print(f"   Y坐标范围: {y_coords.min():.2f} - {y_coords.max():.2f}m")
                print(f"   实际分辨率: X={abs(dst_transform.a):.3f}m, Y={abs(dst_transform.e):.3f}m")
                
                # 保存数据
                self._save_results(dst_data, x_coords, y_coords, dst_transform, bounds)
                
                # 生成可视化
                self._create_visualizations(dst_data)
                
                return True
                
        except Exception as e:
            print(f"❌ 数据处理失败: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def _save_results(self, dsm_data, x_coords, y_coords, transform, bounds):
        """保存处理结果"""
        print(f"\n💾 保存处理结果...")
        
        # 1. 保存DSM数据
        dsm_file = os.path.join(self.output_dir, 'flight_safe_dsm_advanced.npy')
        np.save(dsm_file, dsm_data)
        file_size = os.path.getsize(dsm_file) / (1024*1024)
        print(f"   ✅ DSM数据: {dsm_file} ({file_size:.1f}MB)")
        
        # 2. 保存坐标数组
        x_file = os.path.join(self.output_dir, 'dsm_x_coords_utm.npy')
        y_file = os.path.join(self.output_dir, 'dsm_y_coords_utm.npy')
        np.save(x_file, x_coords)
        np.save(y_file, y_coords)
        print(f"   ✅ X坐标: {x_file}")
        print(f"   ✅ Y坐标: {y_file}")
        
        # 2.5 保存NoData掩膜（新增）
        nodata_mask = np.isnan(dsm_data)
        mask_file = os.path.join(self.output_dir, 'nodata_mask.npy')
        np.save(mask_file, nodata_mask)
        nodata_count = np.sum(nodata_mask)
        nodata_percent = 100 * nodata_count / nodata_mask.size
        print(f"   ✅ NoData掩膜: {mask_file} ({nodata_count:,} pixels, {nodata_percent:.1f}%)")
        
        # 3. 保存元数据
        valid_data = dsm_data[~np.isnan(dsm_data)]
        metadata = {
            'processing_date': datetime.now().isoformat(),
            'data_shape': [int(dsm_data.shape[0]), int(dsm_data.shape[1])],
            'coordinate_system': self.target_crs,
            'resolution_meters': float(abs(transform.a)),
            'height_range': [float(valid_data.min()), float(valid_data.max())],
            'mean_height': float(valid_data.mean()),
            'std_height': float(valid_data.std()),
            'valid_pixels': int(len(valid_data)),
            'total_pixels': int(dsm_data.size),
            'coverage_percent': float(len(valid_data) / dsm_data.size * 100),
            'data_source': 'Copernicus DEM GLO-30 (DSM)',
            'processing_notes': [
                '仅使用Copernicus DSM，无额外叠加',
                '坐标系转换：WGS84 → UTM 50N',
                '保持30米原始分辨率',
                '无质量优化、无安全缓冲',
                'DSM已包含地表所有特征（植被、建筑）'
            ]
        }
        
        metadata_file = os.path.join(self.output_dir, 'dsm_metadata_advanced.json')
        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        print(f"   ✅ 元数据: {metadata_file}")
        
        # 4. 创建处理报告
        self._create_report(metadata, bounds)
    
    def _create_report(self, metadata, bounds):
        """创建处理报告"""
        report_content = f"""# Copernicus DSM处理报告 (简化版)

## 处理概况
- **处理时间**: {metadata['processing_date']}
- **数据尺寸**: {metadata['data_shape'][1]} × {metadata['data_shape'][0]} 像素
- **坐标系统**: {metadata['coordinate_system']}
- **分辨率**: {metadata['resolution_meters']:.1f} 米/像素
- **数据源**: {metadata['data_source']}

## 高度统计
- **高度范围**: {metadata['height_range'][0]:.1f} - {metadata['height_range'][1]:.1f} 米
- **平均高度**: {metadata['mean_height']:.1f} 米
- **标准差**: {metadata['std_height']:.1f} 米
- **有效像素**: {metadata['valid_pixels']:,} / {metadata['total_pixels']:,} ({metadata['coverage_percent']:.1f}%)

## UTM坐标边界
- **X范围**: {bounds[0]:.2f} - {bounds[2]:.2f} 米
- **Y范围**: {bounds[1]:.2f} - {bounds[3]:.2f} 米

## 处理说明
{chr(10).join('- ' + note for note in metadata['processing_notes'])}

## 输出文件
- `flight_safe_dsm_advanced.npy`: 主要DSM数据（NumPy数组）
- `dsm_x_coords_utm.npy`: X坐标数组（UTM，米）
- `dsm_y_coords_utm.npy`: Y坐标数组（UTM，米）
- `dsm_metadata_advanced.json`: 元数据（JSON）
- `copernicus_dsm_visualization.png`: 数据可视化

## 数据特性
- **Copernicus DEM GLO-30 是 DSM**（数字表面模型）
- **已包含**：地面高程 + 植被顶部 + 建筑顶部
- **基于**：TanDEM-X InSAR 任务（2011-2015）
- **优势**：无需额外叠加，避免重复计算

---
*报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""
        
        report_file = os.path.join(self.output_dir, 'processing_report.md')
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report_content)
        print(f"   ✅ 处理报告: {report_file}")
    
    def _create_visualizations(self, dsm_data):
        """创建可视化图表"""
        print(f"\n🎨 生成可视化图表...")
        
        try:
            # 内存优化：降采样大数据
            max_display_size = 2000
            if max(dsm_data.shape) > max_display_size:
                downsample_factor = max(dsm_data.shape) // max_display_size + 1
                display_data = dsm_data[::downsample_factor, ::downsample_factor]
                print(f"   🔍 使用 {downsample_factor}x 降采样显示（节省内存）")
            else:
                display_data = dsm_data
            
            # 计算有效数据范围
            valid_data = display_data[~np.isnan(display_data)]
            if len(valid_data) == 0:
                print("   ⚠️ 无有效数据用于可视化")
                return
            
            vmin, vmax = valid_data.min(), valid_data.max()
            
            # 创建综合可视化图（2x2布局）
            fig = plt.figure(figsize=(16, 14))
            
            # 1. 主要地形图
            ax1 = plt.subplot(2, 2, 1)
            im1 = ax1.imshow(display_data, cmap='terrain', vmin=vmin, vmax=vmax, aspect='equal')
            ax1.set_title('Copernicus DSM (地形配色)', fontsize=14, fontweight='bold')
            ax1.set_xlabel('像素 (东向)')
            ax1.set_ylabel('像素 (北向)')
            cbar1 = plt.colorbar(im1, ax=ax1, shrink=0.8)
            cbar1.set_label('高程 (米)', fontsize=12)
            
            # 添加统计信息
            stats_text = f'尺寸: {dsm_data.shape[1]} × {dsm_data.shape[0]}\n'
            stats_text += f'分辨率: 30米\n'
            stats_text += f'范围: {vmin:.0f} - {vmax:.0f}m\n'
            stats_text += f'平均: {valid_data.mean():.0f}m'
            ax1.text(0.02, 0.98, stats_text, transform=ax1.transAxes,
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.9),
                    verticalalignment='top', fontsize=10)
            
            # 2. 高程分布直方图
            ax2 = plt.subplot(2, 2, 2)
            # 采样数据（避免内存问题）
            sample_size = min(len(valid_data), 100000)
            if len(valid_data) > sample_size:
                sample_indices = np.random.choice(len(valid_data), sample_size, replace=False)
                hist_data = valid_data[sample_indices]
            else:
                hist_data = valid_data
            
            ax2.hist(hist_data, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
            ax2.axvline(valid_data.mean(), color='red', linestyle='--', linewidth=2, 
                       label=f'平均: {valid_data.mean():.1f}m')
            ax2.axvline(np.median(valid_data), color='green', linestyle='--', linewidth=2,
                       label=f'中位数: {np.median(valid_data):.1f}m')
            ax2.set_xlabel('高程 (米)', fontsize=12)
            ax2.set_ylabel('频数', fontsize=12)
            ax2.set_title('高程分布直方图', fontsize=14, fontweight='bold')
            ax2.legend(fontsize=10)
            ax2.grid(True, alpha=0.3)
            
            # 3. 等高线图
            ax3 = plt.subplot(2, 2, 3)
            # 进一步降采样用于等高线（避免过于密集）
            contour_factor = max(1, display_data.shape[0] // 500)
            contour_data = display_data[::contour_factor, ::contour_factor]
            
            contour = ax3.contourf(contour_data, levels=20, cmap='terrain', vmin=vmin, vmax=vmax)
            ax3.contour(contour_data, levels=20, colors='black', linewidths=0.5, alpha=0.3)
            ax3.set_title('等高线图', fontsize=14, fontweight='bold')
            ax3.set_xlabel('像素 (东向)')
            ax3.set_ylabel('像素 (北向)')
            cbar3 = plt.colorbar(contour, ax=ax3, shrink=0.8)
            cbar3.set_label('高程 (米)', fontsize=12)
            ax3.set_aspect('equal')
            
            # 4. 分位数分析
            ax4 = plt.subplot(2, 2, 4)
            percentiles = [10, 25, 50, 75, 90, 95, 99]
            values = [np.percentile(valid_data, p) for p in percentiles]
            bars = ax4.bar(range(len(percentiles)), values, color='coral', alpha=0.7, edgecolor='black')
            ax4.set_xticks(range(len(percentiles)))
            ax4.set_xticklabels([f'{p}%' for p in percentiles])
            ax4.set_ylabel('高程 (米)', fontsize=12)
            ax4.set_title('高程分位数分析', fontsize=14, fontweight='bold')
            ax4.grid(True, alpha=0.3, axis='y')
            
            # 添加数值标签
            for i, v in enumerate(values):
                ax4.text(i, v + 5, f'{v:.0f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
            
            # 总标题
            fig.suptitle('黄山市Copernicus DSM数据分析\n(30米分辨率，UTM投影)', 
                        fontsize=16, fontweight='bold', y=0.995)
            
            plt.tight_layout(rect=[0, 0, 1, 0.99])
            
            # 保存可视化
            viz_file = os.path.join(self.output_dir, 'copernicus_dsm_visualization.png')
            plt.savefig(viz_file, dpi=200, bbox_inches='tight', facecolor='white')
            plt.close()
            
            print(f"   ✅ 可视化已保存: {viz_file}")
            
            # 清理内存
            del display_data, valid_data, hist_data
            gc.collect()
            
        except Exception as e:
            print(f"   ❌ 可视化生成失败: {e}")
            import traceback
            traceback.print_exc()
    
    def _create_3d_preview(self, dsm_data):
        """创建3D预览图（可选）"""
        print(f"\n🎨 生成3D预览...")
        
        try:
            # 大幅降采样用于3D显示
            downsample_3d = max(1, max(dsm_data.shape) // 200)
            data_3d = dsm_data[::downsample_3d, ::downsample_3d]
            
            fig = plt.figure(figsize=(12, 9))
            ax = fig.add_subplot(111, projection='3d')
            
            # 创建网格
            X, Y = np.meshgrid(range(data_3d.shape[1]), range(data_3d.shape[0]))
            
            # 绘制表面
            surf = ax.plot_surface(X, Y, data_3d, cmap='terrain', 
                                  linewidth=0, antialiased=True, alpha=0.9)
            
            ax.set_title('Copernicus DSM 3D视图', fontsize=14, fontweight='bold')
            ax.set_xlabel('X (像素)')
            ax.set_ylabel('Y (像素)')
            ax.set_zlabel('高程 (米)')
            
            # 添加颜色条
            fig.colorbar(surf, ax=ax, shrink=0.6, label='高程 (米)')
            
            # 保存3D图
            viz_3d_file = os.path.join(self.output_dir, 'copernicus_dsm_3d_view.png')
            plt.savefig(viz_3d_file, dpi=150, bbox_inches='tight', facecolor='white')
            plt.close()
            
            print(f"   ✅ 3D预览已保存: {viz_3d_file}")
            
            # 清理内存
            del data_3d
            gc.collect()
            
        except Exception as e:
            print(f"   ⚠️ 3D预览生成失败: {e}")


def main():
    """主函数"""
    print("🚀 简化版Copernicus DSM处理与可视化")
    print("="*60)
    print("🎯 设计理念:")
    print("   ✅ 仅使用Copernicus DEM GLO-30")
    print("   ✅ 保持30米原始分辨率")
    print("   ✅ 无多源叠加（避免重复计算）")
    print("   ✅ 无额外处理（保持原始数据特性）")
    print("   ✅ 集成可视化功能")
    print("")
    
    try:
        # 创建处理器
        processor = SimplifiedDSMProcessor()
        
        # 处理数据
        success = processor.process_copernicus_dsm()
        
        if success:
            print("\n🎉 处理完成！")
            print("\n📁 输出文件:")
            print("   📊 final_dsm_output/flight_safe_dsm_advanced.npy - DSM数据")
            print("   📐 final_dsm_output/dsm_x_coords_utm.npy - X坐标")
            print("   📐 final_dsm_output/dsm_y_coords_utm.npy - Y坐标")
            print("   📄 final_dsm_output/dsm_metadata_advanced.json - 元数据")
            print("   📝 final_dsm_output/processing_report.md - 处理报告")
            print("   🎨 final_dsm_output/copernicus_dsm_visualization.png - 可视化")
            print("\n💡 下一步:")
            print("   python 02_extract_task_areas.py  # 提取任务区域")
        else:
            print("\n❌ 处理失败")
    
    except Exception as e:
        print(f"\n❌ 发生错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
