#!/usr/bin/env python3
"""
Interactive Terrain Visualizer
Advanced 3D terrain visualization with real-time color control and multi-view screenshot capture

Features:
- 2 optimized color schemes (Viridis standard + Terrain Geological custom)
- Real-time color range and transformation controls
- Interactive sliders for all parameters
- Load and display UAV flight path primitives from 03_generate script
- Generate and customize terrain contour lines with adjustable levels and colors
- Manual camera control with instant screenshot capture
- High-quality rendering with Polyscope engine
- Professional terrain rendering with optimized color palettes
"""

import numpy as np
import polyscope as ps
import polyscope.imgui as psim
import matplotlib.pyplot as plt

class InteractiveTerrainVisualizer:
    def __init__(self):
        self.terrain_mesh = None
        self.uav_paths = {}  # 存储多条路径
        self.waypoints = {}  # 存储航点
        self.terrain_data = None
        self.vertices = None  # 存储顶点数据
        self.path_counter = 0
        
        # 颜色控制参数
        self.current_colormap = "viridis"
        self.color_min = 0.0
        self.color_max = 150.0
        self.color_offset = 0.0
        self.color_scale = 1.0
        self.invert_colors = False
        self.use_terrain_custom = False  # 是否使用自定义地形着色
        self.custom_color_scheme = "terrain_geological"  # 当前自定义配色方案
        
        # 视角保存参数
        self.screenshot_counter = 0
        
        # 路径基元参数
        self.path_primitives = []
        self.path_primitives_loaded = False
        self.show_path_primitives = False
        
        # 等高线参数
        self.contour_lines = []
        self.show_contour_lines = False
        self.contour_levels = 10  # 等高线层数
        self.contour_color = [0.7, 0.7, 0.7]  # 浅灰色
        
        # VRP路径参数
        self.vrp_paths = {}  # 存储VRP多无人机路径
        self.vrp_paths_loaded = False
        self.show_vrp_paths = False
        self.vrp_colors = [
            [0.8, 0.0, 0.0],  # UAV 1: 深红色
            [0.2, 0.2, 1.0],  # UAV 2: 深蓝色  
            [0.0, 0.0, 0.0],  # UAV 3: 深紫色
        ]
        
        # 显示控制参数
        self.show_terrain = True  # 控制地形显示/隐藏
        self.background_color = [0.8, 0.8, 0.8]  # 背景颜色 (浅灰)
        self.path_only_mode = False  # 仅路径模式
        self.line_mode = True  # True=线条模式, False=圆柱模式
        self.line_thickness = 0.0005  # 线条粗细控制（很细的线条效果）
        
    def load_terrain_data(self):
        """加载地形数据"""
        try:
            data = np.load('simulated_terrain_data.npz')
            return data['X'], data['Y'], data['Z']
        except:
            print("未找到地形数据，生成示例数据...")
            x = np.linspace(0, 0.5, 50)
            y = np.linspace(0, 0.5, 50)
            X, Y = np.meshgrid(x, y)
            Z = 130 * np.exp(-((X - 0.15)**2 / (2 * 0.1**2) + (Y - 0.2)**2 / (2 * 0.09**2))) + \
                120 * np.exp(-((X - 0.35)**2 / (2 * 0.095**2) + (Y - 0.3)**2 / (2 * 0.105**2)))
            return X, Y, Z
    
    def save_current_view_screenshot(self):
        """保存当前视角截图"""
        try:
            # 保存当前视角
            filename = f"terrain_view_{self.screenshot_counter:03d}.png"
            ps.screenshot(filename)
            self.screenshot_counter += 1
            print(f"✓ 当前视角已保存: {filename}")
            return filename
        except Exception as e:
            print(f"❌ 保存截图失败: {e}")
            return None
    
    def save_high_quality_screenshot(self):
        """保存高质量截图"""
        try:
            # 使用时间戳生成唯一文件名
            import time
            timestamp = int(time.time())
            filename = f"terrain_hq_{timestamp}.png"
            ps.screenshot(filename)
            self.screenshot_counter += 1
            print(f"✓ 高质量截图已保存: {filename}")
            return filename
        except Exception as e:
            print(f"❌ 保存高质量截图失败: {e}")
            return None
    
    def load_path_primitives(self):
        """加载优化后的路径基元数据"""
        try:
            # 使用优化后的路径基元文件夹
            primitives_dir = "optimized_simulated_terrain_primitives/area_simulated_terrain_01_std_40.9/"
            
            self.path_primitives = []
            primitive_count = 0
            
            # 加载所有的primitive_XXX.npy文件
            import os
            while True:
                primitive_file = os.path.join(primitives_dir, f"primitive_{primitive_count:03d}.npy")
                if not os.path.exists(primitive_file):
                    break
                
                try:
                    # 加载单个基元数据
                    points_data = np.load(primitive_file)
                    
                    # 转换为原有格式
                    primitive = {
                        'points': points_data.tolist(),
                        'id': primitive_count
                    }
                    self.path_primitives.append(primitive)
                    primitive_count += 1
                    
                except Exception as e:
                    print(f"  警告: 无法加载基元 {primitive_count}: {e}")
                    break
            
            print(f"✓ 加载了 {len(self.path_primitives)} 个优化后的路径基元")
            
            # 获取路径基元统计信息
            if self.path_primitives:
                total_points = sum(len(p['points']) for p in self.path_primitives)
                avg_points = total_points / len(self.path_primitives)
                print(f"  📊 总航点数: {total_points}, 平均每基元: {avg_points:.1f} 点")
            
            self.path_primitives_loaded = True
            return True
            
        except Exception as e:
            print(f"❌ 加载优化后的路径基元失败: {e}")
            self.path_primitives_loaded = False
            return False
    
    def display_path_primitives(self):
        """在地形上显示路径基元"""
        if not self.path_primitives_loaded or not self.path_primitives:
            return
        
        try:
            # 清除之前的路径显示
            self.clear_path_primitives()
            
            if not self.show_path_primitives:
                return
            
            # 为每个路径基元创建不同颜色
            colors = [
                [1.0, 0.0, 0.0],  # 红色
                [0.0, 1.0, 0.0],  # 绿色
                [0.0, 0.0, 1.0],  # 蓝色
                [1.0, 1.0, 0.0],  # 黄色
                [1.0, 0.0, 1.0],  # 洋红
                [0.0, 1.0, 1.0],  # 青色
                [1.0, 0.5, 0.0],  # 橙色
                [0.5, 0.0, 1.0],  # 紫色
                [0.0, 0.5, 0.0],  # 深绿
                [0.5, 0.5, 0.5],  # 灰色
            ]
            
            for i, primitive in enumerate(self.path_primitives):
                if 'points' in primitive and len(primitive['points']) > 1:
                    points = np.array(primitive['points'])
                    
                    # 确保点数据格式正确
                    if points.ndim == 2 and points.shape[1] >= 3:
                        # 给路径基元增加50米悬空高度
                        points_elevated = points.copy()
                        points_elevated[:, 2] += 50.0  # Z坐标增加50米
                        
                        # 创建路径连接
                        edges = [[j, j+1] for j in range(len(points_elevated)-1)]
                        
                        # 选择颜色
                        color = colors[i % len(colors)]
                        
                        # 注册路径基元
                        curve_name = f"primitive_{i:03d}"
                        try:
                            curve = ps.register_curve_network(curve_name, points_elevated, np.array(edges))
                            curve.set_color(color)
                            
                            # 根据线条模式设置半径
                            if self.line_mode:
                                curve.set_radius(self.line_thickness)  # 线条模式
                            else:
                                curve.set_radius(0.008)  # 圆柱模式
                            
                            # 添加起点和终点标记（也悬空50米）
                            start_name = f"start_{i:03d}"
                            end_name = f"end_{i:03d}"
                            
                            start_point = ps.register_point_cloud(start_name, points_elevated[0:1])
                            start_point.set_color([0.0, 1.0, 0.0])  # 绿色起点
                            start_point.set_radius(0.008)
                            
                            end_point = ps.register_point_cloud(end_name, points_elevated[-1:])
                            end_point.set_color([1.0, 0.0, 0.0])  # 红色终点
                            end_point.set_radius(0.008)
                            
                        except Exception as e:
                            print(f"    警告: 无法显示基元 {i}: {e}")
            
            print(f"✓ 显示了 {len(self.path_primitives)} 个路径基元")
            
        except Exception as e:
            print(f"❌ 显示路径基元失败: {e}")
    
    def clear_path_primitives(self):
        """清除路径基元显示"""
        try:
            # 清除所有路径基元相关对象
            for i in range(100):  # 假设最多100个基元
                try:
                    ps.remove_curve_network(f"primitive_{i:03d}")
                except:
                    pass
                try:
                    ps.remove_point_cloud(f"start_{i:03d}")
                except:
                    pass
                try:
                    ps.remove_point_cloud(f"end_{i:03d}")
                except:
                    pass
        except Exception as e:
            print(f"警告: 清除路径基元时出错: {e}")
    
    def calculate_contour_lines(self):
        """计算地形等高线"""
        try:
            if self.terrain_data is None:
                return False
            
            X, Y, Z = self.terrain_data
            
            # 计算等高线级别
            z_min, z_max = np.min(Z), np.max(Z)
            levels = np.linspace(z_min, z_max, self.contour_levels + 2)[1:-1]  # 排除最高和最低点
            
            # 使用matplotlib计算等高线
            plt.figure(figsize=(1, 1))  # 小图，仅用于计算
            contour_set = plt.contour(X, Y, Z, levels=levels)
            plt.close()  # 立即关闭图形
            
            # 提取等高线数据 - 兼容新版matplotlib
            self.contour_lines = []
            
            # 尝试新的API方式
            try:
                # 新版matplotlib使用不同的方式获取路径
                for level_idx, level in enumerate(levels):
                    # 获取该级别的所有路径
                    if hasattr(contour_set, 'collections') and len(contour_set.collections) > level_idx:
                        collection = contour_set.collections[level_idx]
                        for path in collection.get_paths():
                            vertices = path.vertices
                            if len(vertices) > 1:
                                # 转换为3D坐标 (添加高度)
                                contour_3d = np.column_stack([
                                    vertices[:, 0] * 1000,  # X坐标转换为米
                                    vertices[:, 1] * 1000,  # Y坐标转换为米
                                    np.full(len(vertices), level)  # Z坐标 (高度)
                                ])
                                self.contour_lines.append(contour_3d)
                    elif hasattr(contour_set, 'allsegs'):
                        # 备用方式：直接从allsegs获取
                        if level_idx < len(contour_set.allsegs):
                            for segment in contour_set.allsegs[level_idx]:
                                if len(segment) > 1:
                                    contour_3d = np.column_stack([
                                        segment[:, 0] * 1000,  # X坐标转换为米
                                        segment[:, 1] * 1000,  # Y坐标转换为米
                                        np.full(len(segment), level)  # Z坐标 (高度)
                                    ])
                                    self.contour_lines.append(contour_3d)
                        
            except Exception as api_error:
                print(f"警告: 等高线提取API错误: {api_error}")
                # 如果上述方法都失败，尝试简单网格采样方法
                self.contour_lines = self._fallback_contour_calculation(X, Y, Z, levels)
            
            print(f"✓ 计算了 {len(self.contour_lines)} 条等高线 (共 {self.contour_levels} 个级别)")
            return True
            
        except Exception as e:
            print(f"❌ 计算等高线失败: {e}")
            return False
    
    def _fallback_contour_calculation(self, X, Y, Z, levels):
        """备用等高线计算方法"""
        contour_lines = []
        try:
            # 简单的网格边缘检测方法
            for level in levels:
                # 找到接近该高度的点
                tolerance = (np.max(Z) - np.min(Z)) / (self.contour_levels * 4)
                mask = np.abs(Z - level) < tolerance
                
                if np.any(mask):
                    # 获取符合条件的点
                    y_indices, x_indices = np.where(mask)
                    if len(x_indices) > 2:
                        # 创建简单的连接路径
                        points = []
                        for i in range(min(len(x_indices), 50)):  # 限制点数
                            x_coord = X[y_indices[i], x_indices[i]] * 1000
                            y_coord = Y[y_indices[i], x_indices[i]] * 1000
                            points.append([x_coord, y_coord, level])
                        
                        if len(points) > 1:
                            contour_lines.append(np.array(points))
            
            return contour_lines
        except Exception as e:
            print(f"警告: 备用等高线计算失败: {e}")
            return []
    
    def display_contour_lines(self):
        """显示等高线"""
        try:
            # 清除之前的等高线
            self.clear_contour_lines()
            
            if not self.show_contour_lines or not self.contour_lines:
                return
            
            # 显示每条等高线
            for i, contour_3d in enumerate(self.contour_lines):
                if len(contour_3d) > 1:
                    # 创建线段连接
                    edges = [[j, j+1] for j in range(len(contour_3d)-1)]
                    
                    # 注册等高线
                    contour_name = f"contour_{i:03d}"
                    try:
                        curve = ps.register_curve_network(contour_name, contour_3d, np.array(edges))
                        curve.set_color(self.contour_color)
                        curve.set_radius(0.001)  # 细的等高线
                    except Exception as e:
                        print(f"    警告: 无法显示等高线 {i}: {e}")
            
            print(f"✓ 显示了 {len(self.contour_lines)} 条等高线")
            
        except Exception as e:
            print(f"❌ 显示等高线失败: {e}")
    
    def load_vrp_paths(self):
        """加载VRP多无人机路径"""
        try:
            vrp_dir = "optimized_simulated_vrp_results/area_simulated_terrain_01_std_40.9_pci_gls"
            
            # 加载每架无人机的路径
            for uav_id in range(1, 4):  # UAV 1, 2, 3
                path_file = f"{vrp_dir}/uav_{uav_id}_flight_path.npy"
                path_data = np.load(path_file)
                
                # VRP路径数据已经是以米为单位，无需转换坐标系
                # 地形网格的坐标系也是以米为单位 (setup_terrain中X_m = X * 1000)
                path_converted = path_data.copy()
                
                self.vrp_paths[f"UAV_{uav_id}"] = path_converted
                print(f"✓ 加载 UAV {uav_id} 路径: {len(path_data)} 个点")
                print(f"  坐标范围: X({np.min(path_data[:,0]):.1f}-{np.max(path_data[:,0]):.1f}m), Y({np.min(path_data[:,1]):.1f}-{np.max(path_data[:,1]):.1f}m), Z({np.min(path_data[:,2]):.1f}-{np.max(path_data[:,2]):.1f}m)")
            
            self.vrp_paths_loaded = True
            print(f"✓ VRP路径加载成功，共 {len(self.vrp_paths)} 架无人机")
            return True
            
        except Exception as e:
            print(f"❌ VRP路径加载失败: {e}")
            return False
    
    def display_vrp_paths(self):
        """显示VRP多无人机路径"""
        print("🚁 开始显示VRP路径...")
        
        if not self.vrp_paths_loaded:
            print("⚠️ 请先加载VRP路径")
            return
        
        if not self.vrp_paths:
            print("⚠️ VRP路径数据为空")
            return
            
        try:
            # 首先清除之前的显示（不改变show_vrp_paths状态）
            print("🧹 清除之前的路径显示...")
            self._force_clear_vrp_objects()
            
            # 检查是否应该显示
            if not self.show_vrp_paths:
                print("ℹ️ show_vrp_paths 为 False，跳过显示")
                return
            
            print(f"📊 准备显示 {len(self.vrp_paths)} 架无人机的路径")
            
            for i, (uav_name, path) in enumerate(self.vrp_paths.items()):
                if len(path) < 2:
                    print(f"⚠️ {uav_name} 路径点数不足")
                    continue
                
                # 创建路径连接
                edges = np.array([[j, j+1] for j in range(len(path)-1)])
                color = self.vrp_colors[i % len(self.vrp_colors)]
                
                # 注册路径曲线 - 使用线条模式而非圆柱
                curve_name = f"vrp_path_{uav_name.lower()}"
                try:
                    curve = ps.register_curve_network(curve_name, path, edges)
                    curve.set_color(color)
                    
                    if self.line_mode:
                        # 线条模式：使用用户控制的线条粗细
                        curve.set_radius(self.line_thickness)
                    else:
                        # 圆柱模式：使用明显的半径
                        curve.set_radius(0.008)
                    
                    curve.set_enabled(True)
                    
                    # 标记起点和终点
                    start_name = f"vrp_start_{uav_name.lower()}"
                    end_name = f"vrp_end_{uav_name.lower()}"
                    
                    start_cloud = ps.register_point_cloud(start_name, path[0:1])
                    start_cloud.set_color([0.0, 1.0, 0.0])  # 绿色起点
                    start_cloud.set_radius(0.010)
                    start_cloud.set_enabled(True)
                    
                    end_cloud = ps.register_point_cloud(end_name, path[-1:])
                    end_cloud.set_color([1.0, 0.0, 0.0])  # 红色终点  
                    end_cloud.set_radius(0.010)
                    end_cloud.set_enabled(True)
                    
                    print(f"✓ 显示 {uav_name} 路径 ({len(path)} 点) - 颜色: RGB({color[0]:.1f}, {color[1]:.1f}, {color[2]:.1f})")
                    
                except Exception as e:
                    print(f"❌ 显示 {uav_name} 路径失败: {e}")
            
            self.show_vrp_paths = True
            print(f"✓ VRP路径显示完成")
            
        except Exception as e:
            print(f"❌ 显示VRP路径失败: {e}")
    
    def _force_clear_vrp_objects(self):
        """强制清除VRP路径对象（不改变状态）"""
        try:
            cleared_count = 0
            for uav_name in self.vrp_paths.keys():
                curve_name = f"vrp_path_{uav_name.lower()}"
                start_name = f"vrp_start_{uav_name.lower()}"
                end_name = f"vrp_end_{uav_name.lower()}"
                
                # 检查对象是否存在后再删除
                if ps.has_curve_network(curve_name):
                    ps.remove_curve_network(curve_name)
                    cleared_count += 1
                if ps.has_point_cloud(start_name):
                    ps.remove_point_cloud(start_name)
                    cleared_count += 1
                if ps.has_point_cloud(end_name):
                    ps.remove_point_cloud(end_name)
                    cleared_count += 1
            
            if cleared_count > 0:
                print(f"✓ 清除了 {cleared_count} 个VRP对象")
            else:
                print("ℹ️ 没有VRP路径对象需要清除")
        except Exception as e:
            print(f"❌ 强制清除VRP对象失败: {e}")

    def clear_vrp_paths(self):
        """清除VRP路径显示"""
        try:
            # 使用强制清除函数
            self._force_clear_vrp_objects()
            
            # 设置状态为不显示
            self.show_vrp_paths = False
            print("✓ VRP路径已清除")
        except Exception as e:
            print(f"❌ 清除VRP路径失败: {e}")
    
    def clear_contour_lines(self):
        """清除等高线显示"""
        try:
            # 清除所有等高线对象
            for i in range(200):  # 假设最多200条等高线
                try:
                    ps.remove_curve_network(f"contour_{i:03d}")
                except:
                    pass
        except Exception as e:
            print(f"警告: 清除等高线时出错: {e}")
    
    def toggle_terrain_display(self):
        """切换地形显示/隐藏"""
        try:
            if self.terrain_mesh is not None:
                self.terrain_mesh.set_enabled(self.show_terrain)
                status = "显示" if self.show_terrain else "隐藏"
                print(f"✓ 地形{status}")
        except Exception as e:
            print(f"❌ 切换地形显示失败: {e}")
    
    def set_background_color(self, color):
        """设置背景颜色"""
        try:
            # Polyscope设置背景颜色
            ps.set_background_color(color)
            self.background_color = color
            print(f"✓ 背景颜色已设置为: RGB({color[0]:.2f}, {color[1]:.2f}, {color[2]:.2f})")
        except Exception as e:
            print(f"❌ 设置背景颜色失败: {e}")
    
    def enable_path_only_mode(self):
        """启用仅路径模式（隐藏地形和等高线）"""
        self.path_only_mode = True
        self.show_terrain = False
        self.show_contour_lines = False
        
        # 应用设置
        self.toggle_terrain_display()
        self.clear_contour_lines()
        
        # 设置纯色背景
        self.set_background_color([1.0, 1.0, 1.0])  # 白色背景
        print("✓ 仅路径模式已启用")
    
    def disable_path_only_mode(self):
        """禁用仅路径模式（恢复正常显示）"""
        self.path_only_mode = False
        self.show_terrain = True
        
        # 应用设置
        self.toggle_terrain_display()
        
        # 恢复默认背景
        self.set_background_color([0.8, 0.8, 0.8])  # 浅灰背景
        print("✓ 正常显示模式已恢复")
    
    def save_path_only_screenshot(self):
        """保存仅显示路径的截图"""
        try:
            # 暂时启用仅路径模式
            original_path_only = self.path_only_mode
            original_show_terrain = self.show_terrain
            
            if not self.path_only_mode:
                self.enable_path_only_mode()
            
            # 保存截图
            filename = f"path_only_view_{self.screenshot_counter:03d}.png"
            ps.screenshot(filename)
            self.screenshot_counter += 1
            print(f"✓ 仅路径截图已保存: {filename}")
            
            # 恢复原始设置
            if not original_path_only:
                self.show_terrain = original_show_terrain
                self.toggle_terrain_display()
                if original_show_terrain:
                    self.set_background_color([0.8, 0.8, 0.8])
            
            return filename
        except Exception as e:
            print(f"❌ 保存仅路径截图失败: {e}")
            return None

    def setup_terrain(self):
        """设置地形显示"""
        X, Y, Z = self.load_terrain_data()
        self.terrain_data = (X, Y, Z)
        X_m = X * 1000
        Y_m = Y * 1000
        
        # 创建地形网格
        vertices = []
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                vertices.append([X_m[i, j], Y_m[i, j], Z[i, j]])
        vertices = np.array(vertices)
        
        faces = []
        rows, cols = X.shape
        for i in range(rows - 1):
            for j in range(cols - 1):
                idx = i * cols + j
                faces.append([idx, idx + 1, idx + cols])
                faces.append([idx + 1, idx + cols + 1, idx + cols])
        faces = np.array(faces)
        
        # 保存顶点数据
        self.vertices = vertices
        
        # 注册地形网格
        self.terrain_mesh = ps.register_surface_mesh("terrain", vertices, faces)
        
        # === COLOR SCHEME SELECTION ===
        # Uncomment the color scheme you want, comment out others
        # Note: Only using Polyscope-supported colormaps
        
        # 使用自然地形配色作为默认方案
        self.use_terrain_custom = True
        self.custom_color_scheme = "topographic_natural"
        self.apply_terrain_custom_coloring()
        
        # Option 1: Classic elevation (blue-green-yellow) - COMMENTED OUT
        # self.terrain_mesh.add_scalar_quantity("elevation", vertices[:, 2], 
        #                                     enabled=True, cmap='viridis')
        
        # Option 2: Plasma (purple-pink-yellow) - uncomment to use
        # self.terrain_mesh.add_scalar_quantity("elevation", vertices[:, 2], 
        #                                     enabled=True, cmap='plasma')
        
        # Option 3: Inferno (black-purple-yellow) - uncomment to use
        # self.terrain_mesh.add_scalar_quantity("elevation", vertices[:, 2], 
        #                                     enabled=True, cmap='inferno')
        
        # Option 4: Magma (black-purple-white) - uncomment to use
        # self.terrain_mesh.add_scalar_quantity("elevation", vertices[:, 2], 
        #                                     enabled=True, cmap='magma')
        
        # Option 5: Cool-warm (blue-white-red) - uncomment to use
        # self.terrain_mesh.add_scalar_quantity("elevation", vertices[:, 2], 
        #                                     enabled=True, cmap='coolwarm')
        
        # Option 6: Red-Blue diverging - uncomment to use
        # self.terrain_mesh.add_scalar_quantity("elevation", vertices[:, 2], 
        #                                     enabled=True, cmap='RdBu')
        
        # === DIFFERENT DATA TYPES ===
        # To show slope instead of elevation, uncomment below:
        # X, Y, Z = self.terrain_data
        # gradients = np.gradient(Z)
        # slope = np.sqrt(gradients[0]**2 + gradients[1]**2).flatten()
        # self.terrain_mesh.add_scalar_quantity("slope", slope, enabled=True, cmap='plasma')
        
        # 初始化颜色范围
        elevation_data = vertices[:, 2]
        self.color_min = float(np.min(elevation_data))
        self.color_max = float(np.max(elevation_data))
        
        print("Terrain loaded with elevation coloring")
    
    def get_custom_color_schemes(self):
        """Get simplified custom color schemes (only terrain geological)"""
        return {
            "terrain_geological": {
                "name": "Terrain Geological",
                "colors": ['#0F4C29', '#228B22', '#7CFC00', '#FFFF00', '#FFA500', '#CD853F', '#8B4513', '#696969'],
                "description": "Geological terrain classification colors"
            }
        }
    
    def apply_terrain_custom_coloring(self):
        """应用自定义地形着色方案"""
        if self.terrain_mesh is None or self.vertices is None:
            return
        
        # 获取当前选择的颜色方案
        color_schemes = self.get_custom_color_schemes()
        if self.custom_color_scheme not in color_schemes:
            self.custom_color_scheme = "terrain_geological"  # 默认方案
        
        terrain_hex_colors = color_schemes[self.custom_color_scheme]["colors"]
        
        # 将十六进制颜色转换为RGB
        terrain_rgb_colors = []
        for hex_color in terrain_hex_colors:
            # 移除#号并转换为RGB
            hex_color = hex_color.lstrip('#')
            rgb = [int(hex_color[i:i+2], 16) / 255.0 for i in (0, 2, 4)]
            terrain_rgb_colors.append(rgb)
        
        # 获取高程数据
        elevation_data = self.vertices[:, 2].copy()
        
        # 应用偏移和缩放
        elevation_data = (elevation_data + self.color_offset) * self.color_scale
        
        # 应用颜色反转
        if self.invert_colors:
            elevation_data = -elevation_data
        
        # 归一化高程数据到[0,1]范围
        min_elev = self.color_min
        max_elev = self.color_max
        normalized_elevation = np.clip((elevation_data - min_elev) / (max_elev - min_elev), 0, 1)
        
        # 创建自定义颜色映射
        num_colors = len(terrain_rgb_colors)
        vertex_colors = np.zeros((len(elevation_data), 3))
        
        for i, norm_elev in enumerate(normalized_elevation):
            # 计算在颜色序列中的位置
            color_pos = norm_elev * (num_colors - 1)
            
            # 获取两个相邻颜色的索引
            color_idx1 = int(np.floor(color_pos))
            color_idx2 = min(color_idx1 + 1, num_colors - 1)
            
            # 计算插值权重
            weight = color_pos - color_idx1
            
            # 线性插值两个颜色
            color1 = np.array(terrain_rgb_colors[color_idx1])
            color2 = np.array(terrain_rgb_colors[color_idx2])
            vertex_colors[i] = color1 * (1 - weight) + color2 * weight
        
        # 应用自定义颜色到地形网格
        self.terrain_mesh.add_color_quantity("terrain_custom", vertex_colors, enabled=True)
    
    def update_color_mapping(self):
        """更新颜色映射"""
        if self.terrain_mesh is None or self.vertices is None:
            return
        
        # 选择使用哪种着色方案
        if self.use_terrain_custom:
            # 使用04脚本的自定义地形着色
            self.apply_terrain_custom_coloring()
        else:
            # 使用标准的Polyscope颜色映射
            # 获取高程数据
            elevation_data = self.vertices[:, 2].copy()
            
            # 应用偏移和缩放
            elevation_data = (elevation_data + self.color_offset) * self.color_scale
            
            # 应用颜色反转
            if self.invert_colors:
                elevation_data = -elevation_data
            
            # 更新颜色映射
            self.terrain_mesh.add_scalar_quantity(
                "elevation", 
                elevation_data, 
                enabled=True, 
                cmap=self.current_colormap,
                vminmax=[self.color_min, self.color_max]
            )
    
    def add_uav_path(self, name, waypoints, color=[1.0, 0.2, 0.2], flight_height=50):
        """
        添加无人机路径
        
        参数:
        name: 路径名称
        waypoints: 航点列表 [(x1, y1), (x2, y2), ...]，单位为米
        color: 路径颜色 [R, G, B]
        flight_height: 飞行高度（米）
        """
        # 将2D航点转换为3D，添加飞行高度
        path_3d = []
        for x, y in waypoints:
            # 获取地面高度
            ground_height = self.get_ground_height(x, y)
            flight_z = ground_height + flight_height
            path_3d.append([x, y, flight_z])
        
        path_3d = np.array(path_3d)
        
        # 创建路径连接
        edges = [[i, i+1] for i in range(len(path_3d)-1)]
        
        # 注册路径
        path_name = f"路径_{name}"
        waypoint_name = f"航点_{name}"
        
        if path_name in self.uav_paths:
            ps.remove_curve_network(path_name)
        if waypoint_name in self.waypoints:
            ps.remove_point_cloud(waypoint_name)
        
        # 添加路径线
        path_curve = ps.register_curve_network(path_name, path_3d, np.array(edges))
        path_curve.set_radius(self.line_thickness)  # 使用统一的线条粗细
        path_curve.set_color(color)
        
        # 添加航点
        waypoint_cloud = ps.register_point_cloud(waypoint_name, path_3d)
        waypoint_cloud.set_radius(0.005)
        waypoint_cloud.set_color([color[0]*0.8, color[1]*0.8, color[2]*0.8])
        
        # 存储路径信息
        self.uav_paths[name] = {
            'path': path_curve,
            'waypoints': waypoint_cloud,
            'data': path_3d,
            'color': color
        }
        
        print(f"✓ 已添加无人机路径: {name}")
        return path_3d
    
    def get_ground_height(self, x, y):
        """获取指定位置的地面高度"""
        if self.terrain_data is None:
            return 0
        
        X, Y, Z = self.terrain_data
        X_m = X * 1000
        Y_m = Y * 1000
        
        # 简单的最近邻插值
        distances = (X_m - x)**2 + (Y_m - y)**2
        min_idx = np.unravel_index(np.argmin(distances), distances.shape)
        return Z[min_idx]
    
    def add_surveillance_pattern(self, center, size, altitude=80):
        """添加监视巡逻模式"""
        cx, cy = center
        # 创建方形巡逻路径
        pattern = [
            (cx - size/2, cy - size/2),
            (cx + size/2, cy - size/2),
            (cx + size/2, cy + size/2),
            (cx - size/2, cy + size/2),
            (cx - size/2, cy - size/2)  # 回到起点
        ]
        return self.add_uav_path("巡逻", pattern, [0.2, 0.8, 0.2], altitude)
    
    def add_survey_grid(self, bounds, spacing=50, altitude=60):
        """添加测绘网格模式"""
        x_min, x_max, y_min, y_max = bounds
        
        grid_points = []
        y = y_min
        going_right = True
        
        while y <= y_max:
            if going_right:
                for x in range(int(x_min), int(x_max + spacing), spacing):
                    grid_points.append((x, y))
            else:
                for x in range(int(x_max), int(x_min - spacing), -spacing):
                    grid_points.append((x, y))
            
            y += spacing
            going_right = not going_right
        
        return self.add_uav_path("测绘", grid_points, [0.8, 0.2, 0.8], altitude)
    
    def add_mountain_avoidance_path(self, start, end, altitude=100):
        """添加避障路径"""
        sx, sy = start
        ex, ey = end
        
        # 简单的避障策略：绕过高地
        mid_x = (sx + ex) / 2
        mid_y = (sy + ey) / 2
        
        # 检查中点地形高度，如果太高就绕路
        ground_height = self.get_ground_height(mid_x, mid_y)
        if ground_height > 100:  # 如果中点地形太高
            # 选择绕路点
            detour_points = [
                start,
                (sx + (mid_x - sx) * 0.3, sy + (mid_y - sy) * 0.3 + 100),  # 绕路点1
                (sx + (mid_x - sx) * 0.7, sy + (mid_y - sy) * 0.7 + 100),  # 绕路点2
                end
            ]
        else:
            detour_points = [start, (mid_x, mid_y), end]
        
        return self.add_uav_path("避障", detour_points, [1.0, 0.8, 0.2], altitude)
    
    def create_interactive_ui(self):
        """高级颜色控制UI - 包含滑块和细节调整"""
        def callback():
            # 颜色方案选择
            if psim.TreeNode("Color Scheme"):
                # 简化颜色方案选择
                psim.Text("Available Color Schemes:")
                
                # Viridis (标准方案)
                if psim.Button("Viridis (Standard)"):
                    self.current_colormap = "viridis"
                    self.use_terrain_custom = False
                    self.update_color_mapping()
                
                # Terrain Geological (唯一的自定义方案)
                if psim.Button("Terrain Geological"):
                    self.custom_color_scheme = "terrain_geological"
                    self.use_terrain_custom = True
                    self.update_color_mapping()
                
                psim.Separator()
                psim.Text("Current scheme:")
                if self.use_terrain_custom:
                    psim.Text("✓ Terrain Geological (Custom)")
                    psim.Text("  Geological terrain colors")
                else:
                    psim.Text("✓ Viridis (Standard)")
                    psim.Text("  Perceptually uniform colormap")
                
                psim.TreePop()
            
            # 颜色范围控制
            if psim.TreeNode("Color Range Control"):
                original_min = float(np.min(self.vertices[:, 2]))
                original_max = float(np.max(self.vertices[:, 2]))
                
                # 最小值滑块
                changed_min, new_min = psim.SliderFloat(
                    "Min Value", 
                    self.color_min, 
                    v_min=original_min - 50, 
                    v_max=original_max + 50
                )
                if changed_min:
                    self.color_min = new_min
                    self.update_color_mapping()
                
                # 最大值滑块
                changed_max, new_max = psim.SliderFloat(
                    "Max Value", 
                    self.color_max, 
                    v_min=original_min - 50, 
                    v_max=original_max + 50
                )
                if changed_max:
                    self.color_max = new_max
                    self.update_color_mapping()
                
                # 重置按钮
                if psim.Button("Reset Range"):
                    self.color_min = original_min
                    self.color_max = original_max
                    self.update_color_mapping()
                
                psim.TreePop()
            
            # 颜色变换控制
            if psim.TreeNode("Color Transform"):
                # 偏移控制
                changed_offset, new_offset = psim.SliderFloat(
                    "Offset", 
                    self.color_offset, 
                    v_min=-100.0, 
                    v_max=100.0
                )
                if changed_offset:
                    self.color_offset = new_offset
                    self.update_color_mapping()
                
                # 缩放控制
                changed_scale, new_scale = psim.SliderFloat(
                    "Scale", 
                    self.color_scale, 
                    v_min=0.1, 
                    v_max=3.0
                )
                if changed_scale:
                    self.color_scale = new_scale
                    self.update_color_mapping()
                
                # 颜色反转
                changed_invert, new_invert = psim.Checkbox("Invert Colors", self.invert_colors)
                if changed_invert:
                    self.invert_colors = new_invert
                    self.update_color_mapping()
                
                # 重置变换
                if psim.Button("Reset Transform"):
                    self.color_offset = 0.0
                    self.color_scale = 1.0
                    self.invert_colors = False
                    self.update_color_mapping()
                
                psim.TreePop()
            
            # 快速预设
            if psim.TreeNode("Quick Presets"):
                if psim.Button("High Contrast"):
                    self.color_min = float(np.min(self.vertices[:, 2])) + 20
                    self.color_max = float(np.max(self.vertices[:, 2])) - 20
                    self.color_scale = 1.5
                    self.update_color_mapping()
                
                if psim.Button("Soft Gradient"):
                    self.color_min = float(np.min(self.vertices[:, 2])) - 30
                    self.color_max = float(np.max(self.vertices[:, 2])) + 30
                    self.color_scale = 0.8
                    self.update_color_mapping()
                
                if psim.Button("Focus Peaks"):
                    peak_threshold = float(np.max(self.vertices[:, 2])) * 0.7
                    self.color_min = peak_threshold
                    self.color_max = float(np.max(self.vertices[:, 2]))
                    self.update_color_mapping()
                
                if psim.Button("Focus Valleys"):
                    valley_threshold = float(np.max(self.vertices[:, 2])) * 0.3
                    self.color_min = float(np.min(self.vertices[:, 2]))
                    self.color_max = valley_threshold
                    self.update_color_mapping()
                
                psim.TreePop()
            
            # 路径基元控制
            if psim.TreeNode("Path Primitives Controls"):
                if not self.path_primitives_loaded:
                    if psim.Button("Load Path Primitives"):
                        self.load_path_primitives()
                        if self.path_primitives_loaded:
                            self.show_path_primitives = True
                            self.display_path_primitives()
                else:
                    psim.Text(f"Loaded: {len(self.path_primitives)} primitives")
                    
                    # 显示/隐藏开关
                    changed, new_show = psim.Checkbox("Show Path Primitives", self.show_path_primitives)
                    if changed:
                        self.show_path_primitives = new_show
                        self.display_path_primitives()
                    
                    if psim.Button("Clear All Paths"):
                        self.show_path_primitives = False
                        self.clear_path_primitives()
                    
                    if self.path_primitives_loaded:
                        psim.Separator()
                        psim.Text("Path colors:")
                        psim.Text("- Red/Green/Blue/Yellow lines")
                        psim.Text("- Green dots: start points")
                        psim.Text("- Red dots: end points")
                
                psim.TreePop()
            
            # 等高线控制
            if psim.TreeNode("Contour Lines Controls"):
                # 等高线级别调整
                changed, new_levels = psim.SliderInt("Contour Levels", self.contour_levels, 3, 20)
                if changed:
                    self.contour_levels = new_levels
                    if self.show_contour_lines:
                        # 重新计算和显示等高线
                        if self.calculate_contour_lines():
                            self.display_contour_lines()
                
                # 显示/隐藏开关
                changed, new_show = psim.Checkbox("Show Contour Lines", self.show_contour_lines)
                if changed:
                    self.show_contour_lines = new_show
                    if self.show_contour_lines:
                        # 如果没有计算过等高线，先计算
                        if not self.contour_lines:
                            self.calculate_contour_lines()
                        self.display_contour_lines()
                    else:
                        self.clear_contour_lines()
                
                # 颜色调整
                psim.Separator()
                psim.Text("Contour Color (RGB):")
                
                changed_r, new_r = psim.SliderFloat("Red##contour", self.contour_color[0], 0.0, 1.0)
                changed_g, new_g = psim.SliderFloat("Green##contour", self.contour_color[1], 0.0, 1.0)
                changed_b, new_b = psim.SliderFloat("Blue##contour", self.contour_color[2], 0.0, 1.0)
                
                if changed_r or changed_g or changed_b:
                    self.contour_color = [new_r, new_g, new_b]
                    if self.show_contour_lines:
                        self.display_contour_lines()
                
                # 预设颜色按钮
                psim.Separator()
                psim.Text("Color Presets:")
                
                if psim.Button("Light Gray"):
                    self.contour_color = [0.7, 0.7, 0.7]
                    if self.show_contour_lines:
                        self.display_contour_lines()
                psim.SameLine()
                if psim.Button("Dark Gray"):
                    self.contour_color = [0.3, 0.3, 0.3]
                    if self.show_contour_lines:
                        self.display_contour_lines()
                
                if psim.Button("White"):
                    self.contour_color = [1.0, 1.0, 1.0]
                    if self.show_contour_lines:
                        self.display_contour_lines()
                psim.SameLine()
                if psim.Button("Black"):
                    self.contour_color = [0.0, 0.0, 0.0]
                    if self.show_contour_lines:
                        self.display_contour_lines()
                
                # 统计信息
                if self.contour_lines:
                    psim.Separator()
                    psim.Text(f"Generated: {len(self.contour_lines)} contour lines")
                    psim.Text(f"Levels: {self.contour_levels}")
                
                psim.TreePop()
            
            # VRP路径控制面板
            if psim.TreeNode("VRP Multi-UAV Paths"):
                psim.Text("Multi-UAV Vehicle Routing Problem Results")
                
                # 显示当前状态
                if not self.vrp_paths_loaded:
                    psim.Text("Status: 路径未加载")
                else:
                    psim.Text(f"Status: 已加载 {len(self.vrp_paths)} 架无人机路径")
                
                # 加载VRP路径
                if psim.Button("Load VRP Paths"):
                    print("🔄 正在加载VRP路径...")
                    if self.load_vrp_paths():
                        print("✅ VRP路径加载成功，复选框应该可用了")
                    else:
                        print("❌ VRP路径加载失败")
                
                psim.Separator()
                
                # 显示/隐藏VRP路径 - 总是显示复选框但根据状态启用/禁用
                if self.vrp_paths_loaded:
                    changed, new_show = psim.Checkbox("Show VRP Paths", self.show_vrp_paths)
                    if changed:
                        print(f"🎛️ 复选框状态改变: {self.show_vrp_paths} -> {new_show}")
                        self.show_vrp_paths = new_show
                        if self.show_vrp_paths:
                            self.display_vrp_paths()
                        else:
                            self.clear_vrp_paths()
                else:
                    # 显示禁用状态的复选框
                    psim.Text("Show VRP Paths: (需要先加载路径)")
                    if psim.Button("Click to Load First"):
                        if self.load_vrp_paths():
                            print("✅ 路径加载成功，现在可以显示路径了")
                
                # 显示路径信息 - 只有在路径加载后才显示
                if self.vrp_paths_loaded and self.vrp_paths:
                    psim.Separator()
                    psim.Text("UAV Assignment:")
                    for i, (uav_name, path) in enumerate(self.vrp_paths.items()):
                        color_rgb = self.vrp_colors[i % len(self.vrp_colors)]
                        color_text = f"RGB({color_rgb[0]:.1f}, {color_rgb[1]:.1f}, {color_rgb[2]:.1f})"
                        psim.Text(f"  {uav_name}: {len(path)} waypoints")
                        psim.Text(f"    Color: {color_text}")
                    
                    psim.Separator()
                    psim.Text("VRP Solution Summary:")
                    psim.Text("  Total Energy: 1.36MJ")
                    psim.Text("  Total Distance: 7.19km")
                    psim.Text("  Load Balance Ratio: 0.936")
                    psim.Text("  UAVs Used: 3")
                
                psim.TreePop()
            
            # 显示控制面板
            if psim.TreeNode("Display Controls"):
                # 地形显示控制
                changed_terrain, new_terrain = psim.Checkbox("Show Terrain", self.show_terrain)
                if changed_terrain:
                    self.show_terrain = new_terrain
                    self.toggle_terrain_display()
                
                # 路径渲染模式控制
                changed_line_mode, new_line_mode = psim.Checkbox("Line Mode (vs Cylinder)", self.line_mode)
                if changed_line_mode:
                    self.line_mode = new_line_mode
                    # 如果有已显示的路径，重新显示以应用新模式
                    if self.show_vrp_paths and self.vrp_paths_loaded:
                        self.display_vrp_paths()
                    # 如果有已显示的路径基元，也重新显示
                    if self.show_path_primitives and self.path_primitives_loaded:
                        self.display_path_primitives()
                    print(f"✓ 路径渲染模式: {'线条' if self.line_mode else '圆柱'}")
                
                # 线条粗细控制
                if self.line_mode:
                    changed_thickness, new_thickness = psim.SliderFloat(
                        "Line Thickness", 
                        self.line_thickness, 
                        v_min=0.0001, 
                        v_max=0.01
                    )
                    if changed_thickness:
                        self.line_thickness = new_thickness
                        # 如果有已显示的路径，重新显示以应用新粗细
                        if self.show_vrp_paths and self.vrp_paths_loaded:
                            self.display_vrp_paths()
                        # 如果有已显示的路径基元，也重新显示
                        if self.show_path_primitives and self.path_primitives_loaded:
                            self.display_path_primitives()
                        print(f"✓ 线条粗细: {self.line_thickness:.4f}")
                    
                    # 粗细预设
                    psim.Text("Line Thickness Presets:")
                    if psim.Button("Ultra Thin"):
                        self.line_thickness = 0.0001
                        if self.show_vrp_paths and self.vrp_paths_loaded:
                            self.display_vrp_paths()
                        if self.show_path_primitives and self.path_primitives_loaded:
                            self.display_path_primitives()
                    psim.SameLine()
                    if psim.Button("Thin"):
                        self.line_thickness = 0.0005
                        if self.show_vrp_paths and self.vrp_paths_loaded:
                            self.display_vrp_paths()
                        if self.show_path_primitives and self.path_primitives_loaded:
                            self.display_path_primitives()
                    
                    if psim.Button("Medium"):
                        self.line_thickness = 0.002
                        if self.show_vrp_paths and self.vrp_paths_loaded:
                            self.display_vrp_paths()
                        if self.show_path_primitives and self.path_primitives_loaded:
                            self.display_path_primitives()
                    psim.SameLine()
                    if psim.Button("Thick"):
                        self.line_thickness = 0.005
                        if self.show_vrp_paths and self.vrp_paths_loaded:
                            self.display_vrp_paths()
                        if self.show_path_primitives and self.path_primitives_loaded:
                            self.display_path_primitives()
                
                # 强制重新显示路径（调试用）
                if psim.Button("Force Refresh VRP Paths"):
                    if self.vrp_paths_loaded:
                        print("🔄 强制刷新VRP路径显示...")
                        self.show_vrp_paths = True
                        self.display_vrp_paths()
                    else:
                        print("⚠️ 请先加载VRP路径")
                
                psim.Separator()
                
                # 仅路径模式
                if psim.Button("Path Only Mode (No Terrain)"):
                    self.enable_path_only_mode()
                
                psim.SameLine()
                if psim.Button("Normal Mode"):
                    self.disable_path_only_mode()
                
                psim.Separator()
                
                # 背景颜色预设
                psim.Text("Background Color Presets:")
                
                if psim.Button("White Background"):
                    self.set_background_color([1.0, 1.0, 1.0])
                psim.SameLine()
                if psim.Button("Black Background"):
                    self.set_background_color([0.0, 0.0, 0.0])
                
                if psim.Button("Light Gray"):
                    self.set_background_color([0.8, 0.8, 0.8])
                psim.SameLine()
                if psim.Button("Dark Gray"):
                    self.set_background_color([0.2, 0.2, 0.2])
                
                # 自定义背景颜色
                psim.Separator()
                psim.Text("Custom Background Color:")
                
                changed_r, new_r = psim.SliderFloat("Red##bg", self.background_color[0], 0.0, 1.0)
                changed_g, new_g = psim.SliderFloat("Green##bg", self.background_color[1], 0.0, 1.0)
                changed_b, new_b = psim.SliderFloat("Blue##bg", self.background_color[2], 0.0, 1.0)
                
                if changed_r or changed_g or changed_b:
                    new_color = [new_r, new_g, new_b]
                    self.set_background_color(new_color)
                
                psim.TreePop()
            
            # 截图保存控制
            if psim.TreeNode("Screenshot Controls"):
                if psim.Button("Save Current View"):
                    self.save_current_view_screenshot()
                
                if psim.Button("Save High Quality"):
                    self.save_high_quality_screenshot()
                
                psim.Separator()
                
                # 新增：仅路径截图
                if psim.Button("Save Path Only (No Terrain)"):
                    self.save_path_only_screenshot()
                
                psim.Separator()
                
                psim.Text("Instructions:")
                psim.Text("1. Rotate/zoom to desired angle")
                psim.Text("2. Adjust display settings")
                psim.Text("3. Choose screenshot type")
                psim.Text("4. Files saved to current folder")
                
                psim.Separator()
                
                psim.Text("Screenshot Types:")
                psim.Text("• Current View: With current settings")
                psim.Text("• Path Only: White bg, no terrain")
                psim.Text("• High Quality: Enhanced resolution")
                
                psim.Separator()
                
                psim.Text(f"Screenshots saved: {self.screenshot_counter}")
                
                psim.TreePop()
            
            # 显示当前参数
            if psim.TreeNode("Current Settings"):
                if self.use_terrain_custom:
                    color_schemes = self.get_custom_color_schemes()
                    current_scheme = color_schemes.get(self.custom_color_scheme, {})
                    scheme_name = current_scheme.get("name", "Unknown")
                    scheme_desc = current_scheme.get("description", "")
                    psim.Text(f"Colormap: {scheme_name}")
                    psim.Text(f"Style: {scheme_desc}")
                else:
                    psim.Text(f"Colormap: {self.current_colormap}")
                psim.Text(f"Range: {self.color_min:.1f} - {self.color_max:.1f}")
                psim.Text(f"Offset: {self.color_offset:.1f}")
                psim.Text(f"Scale: {self.color_scale:.2f}")
                psim.Text(f"Inverted: {self.invert_colors}")
                psim.TreePop()
        
        ps.set_user_callback(callback)
    
    def clear_all_paths(self):
        """清除所有路径"""
        for name in list(self.uav_paths.keys()):
            try:
                ps.remove_curve_network(f"路径_{name}")
                ps.remove_point_cloud(f"航点_{name}")
            except:
                pass
        self.uav_paths.clear()
        print("✓ 已清除所有路径")
    
    def run(self):
        """运行路径规划器"""
        # 初始化Polyscope
        ps.init()
        ps.set_program_name("Terrain Color Visualizer")
        ps.set_up_dir("z_up")
        
        # 隐藏默认的地面网格
        try:
            ps.set_ground_plane_mode("none")  # 隐藏地面网格
        except:
            print("警告: 无法设置地面网格模式")
        
        try:
            ps.set_ground_plane_height_factor(0.0)  # 隐藏地面高度
        except:
            print("警告: 无法设置地面高度")
        
        # 优化显示设置
        try:
            ps.set_background_color([0.95, 0.95, 0.95])  # 浅灰背景
        except:
            print("警告: 无法设置背景颜色")
        
        # 注意：某些Polyscope版本可能不支持所有API
        
        # 设置地形
        self.setup_terrain()
        
        # Path functions commented out - focusing on terrain visualization
        # print("\nAdding example paths...")
        # self.add_uav_path("mission1", [(50, 50), (200, 150), (350, 250), (450, 350)], 
        #                  [1.0, 0.2, 0.2], 60)
        # self.add_uav_path("mission2", [(100, 400), (200, 350), (300, 200), (400, 100)], 
        #                  [0.2, 0.8, 0.2], 80)
        
        # Create simple UI
        self.create_interactive_ui()
        
        print("\n=== Interactive Terrain Visualizer ===")
        print("🎨 Advanced 3D terrain visualization with real-time color control")      
        print("✨ Drag sliders to adjust colors instantly!")
        print("📸 Save any angle with instant screenshot capture!")
        print("🛤️ Load and display path primitives from 03_generate script!")
        print("📈 Generate terrain contour lines with customizable colors!")
        
        print("\n🎛️ Available Controls:")
        print("📁 Color Scheme - 2 optimized schemes (Viridis + Terrain Geological)")
        print("📊 Color Range Control - Drag min/max sliders")
        print("🔄 Color Transform - Offset, scale, and invert")
        print("⚡ Quick Presets - One-click professional looks")
        print("🛤️ Path Primitives Controls - Load and display flight paths")
        print("📈 Contour Lines Controls - Generate and customize terrain contours")
        print("🚁 VRP Multi-UAV Paths - Display vehicle routing problem solutions")
        print("📸 Screenshot Controls - Save current view anytime")
        print("📋 Current Settings - See all parameters")
        
        print("\n🌈 Available Color Schemes:")
        print("  🎨 Viridis: Perceptually uniform standard colormap")
        print("  🎨 Terrain Geological: Geological terrain classification colors")
        
        print("\n🌈 Interactive Features:")
        print("- Real-time slider controls (no code editing!)")
        print("- Live color preview while dragging")
        print("- Professional preset configurations")
        print("- Advanced color transformation options")
        print("- Manual camera control for perfect angles")
        print("- Instant screenshot capture at any view")
        print("- Load and display UAV flight path primitives")
        print("- Interactive path primitive visualization")
        print("- Generate and customize terrain contour lines")
        print("- Adjustable contour levels and colors")
        
        print("\n🖱️ Controls:")
        print("- Mouse: left=rotate, wheel=zoom, right=pan")
        print("- Left panel: expand sections and drag sliders")
        print("- Path Primitives Controls: load/show flight paths")
        print("- Contour Lines Controls: generate/customize contours")
        print("- Screenshot Controls: save current camera view")
        print("- All changes apply instantly!")
        
        # 保存截图
        ps.screenshot("terrain_color_visualizer.png")
        print("\nScreenshot saved: terrain_color_visualizer.png")
        
        # 显示界面
        ps.show()

def main():
    """主函数"""
    visualizer = InteractiveTerrainVisualizer()
    visualizer.run()

# 示例：如何程序化添加路径
def add_custom_path_example():
    """展示如何添加自定义路径"""
    visualizer = InteractiveTerrainVisualizer()
    visualizer.setup_terrain()
    
    # 方法1：手动指定航点
    custom_waypoints = [
        (100, 100),  # 起点
        (200, 150),  # 航点1
        (300, 200),  # 航点2  
        (400, 250),  # 航点3
        (450, 300)   # 终点
    ]
    visualizer.add_uav_path("自定义路径", custom_waypoints, [1.0, 0.5, 0.0], 75)
    
    # 方法2：使用预设模式
    visualizer.add_surveillance_pattern(center=(250, 250), size=150, altitude=90)
    visualizer.add_survey_grid(bounds=(50, 450, 50, 450), spacing=80, altitude=65)
    
    return visualizer

if __name__ == "__main__":
    main()
