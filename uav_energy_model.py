#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
uav_energy_model.py: Multi-rotor UAV energy consumption model for the DJI Matrice 300 RTK. Computes energy for three flight modes: hover (stationary), horizontal cruise flight, and vertical ascent/descent. The model uses physics-based parameters including mass, gravity, drag coefficients, and motor power ratings validated against flight test data.

See README.md for overall project structure and pipeline execution order.
"""
import math

class UAVEnergyModel:
    """
    UAV能量消耗模型 - DJI Matrice 300 RTK
    
    基于以下文献的能量消耗模型：
    - Gong et al. (2022): 多旋翼UAV功率消耗建模和实验验证
    - 技术规格：DJI Matrice 300 RTK (6.3kg, TB60电池 274Wh, 55分钟飞行时间)
    - Liu et al. (2017): 多旋翼小型无人机系统功率消耗模型理论框架
    
    参数基于实际飞行测试数据和DJI Matrice 300 RTK技术规格标定。
    设计决策说明：
    - 采用分层能量模型：基础功率 + 速度相关增量 + 加减速损耗
    - 水平与垂直运动解耦计算，便于独立分析和优化
    - 转弯能耗采用倾角模型而非简单叠加，考虑了倾斜飞行时的额外功耗
    - 引入物理约束验证，确保计算结果在实际飞行可行范围内
    """
    
    def __init__(self, 
                 m=6.3,                # 无人机总质量 (kg) - DJI M300 RTK + 双TB60电池
                 g=9.8,                # 重力加速度 (m/s^2)
                 P_hover=600.0,        # 悬停功率基线 (W) - 对齐submit2无载荷档
                 k_h=5.5,              # 水平速度系数 (W·s²/m²) - 对齐submit2无载荷档
                 P_asc=250.0,          # 上升功率系数 (W·s/m) - 对齐submit2无载荷档
                 P_desc=130.0,         # 下降功率系数 (W·s/m) - 对齐submit2无载荷档
                 v_xy=5.0,             # 水平飞行速度 (m/s) - 巡航最优速度
                 v_z_asc=3.0,          # 上升速度 (m/s)
                 v_z_desc=2.0,         # 下降速度 (m/s)
                 accel_time_xy=1.0,    # 水平加速时间 (s)
                 accel_time_z=0.5,     # 垂直加速时间 (s)
                 # 新增物理约束参数
                 max_lateral_accel=5.0,    # 最大横向加速度 (m/s²) - 基于多旋翼性能规范
                 max_roll_angle=30.0,      # 最大滚转角 (度) - 基于DJI M300 RTK技术规格
                 max_jerk=10.0,            # 最大急动度 (m/s³) - 基于舒适度和稳定性要求
                 max_climb_angle=45.0,     # 最大爬升角 (度) - 基于无人机性能限制
                 trajectory_smoothing=True, # 启用轨迹平滑
                 curvature_continuity=True,  # 启用曲率连续性
                 # —— 新增：转弯能耗模型（默认关闭，保持与既有结果一致） ——
                 turning_energy_mode='off',   # 'off' | 'cos_bank'（基于倾角的功率放大）
                 turn_rate_deg_s=60.0,        # 典型航向转速 (°/s)
                 bank_angle_mapping_k=0.3,    # 航向角→等效滚转角 映射系数 k
                 turning_energy_scale=1.0     # 转弯能耗缩放（校准用）
                ):
        """
        初始化UAV能量模型参数
        
        参数说明：
        - P_hover: 300W基于Gong et al. (2022)对DJI M210的实验数据，
                   考虑M300 RTK更大重量调整得出
        - k_h: 水平速度系数基于多旋翼气动理论，参考相关文献估算
        - P_asc/P_desc: 基于Liu et al. (2017)的理论框架，
                        根据M300 RTK规格调整的垂直飞行功率系数
        - max_lateral_accel: 基于多旋翼横向机动性能，参考DJI M300 RTK最大倾斜角能力
        - max_roll_angle: 基于DJI M300 RTK技术规格，确保飞行安全性
        - max_jerk: 基于操控舒适性和载荷保护要求
        - max_climb_angle: 基于无人机爬升性能和能耗优化
        """
        # 原有参数
        self.m = m
        self.g = g
        self.P_hover = P_hover
        self.k_h = k_h
        self.P_asc = P_asc
        self.P_desc = P_desc
        self.v_xy = v_xy
        self.v_z_asc = v_z_asc
        self.v_z_desc = v_z_desc
        self.accel_time_xy = accel_time_xy
        self.accel_time_z = accel_time_z
        
        # 新增物理约束参数
        self.max_lateral_accel = max_lateral_accel
        self.max_roll_angle = math.radians(max_roll_angle)  # 转换为弧度
        self.max_jerk = max_jerk
        self.max_climb_angle = math.radians(max_climb_angle)
        self.trajectory_smoothing = trajectory_smoothing
        self.curvature_continuity = curvature_continuity
        # 转弯能耗模型参数
        self.turning_energy_mode = str(turning_energy_mode).lower()
        self.turn_rate_rad_s = math.radians(turn_rate_deg_s)
        self.bank_angle_mapping_k = float(bank_angle_mapping_k)
        self.turning_energy_scale = float(turning_energy_scale)
        
        # 计算派生约束参数
        self.min_turning_radius = self.calculate_min_turning_radius()
        self.max_curvature = 1.0 / self.min_turning_radius
        
        # 轨迹平滑参数
        self.bezier_smoothing_factor = 0.3  # 贝塞尔平滑强度
        self.spline_smoothing_factor = 0.5  # 样条平滑强度
    
    def calculate_min_turning_radius(self):
        """
        计算最小转弯半径
        
        基于两个独立的物理约束，取保守值（较大值）：
        1. 横向加速度约束：R_min = v² / a_lateral_max
           这是为了限制转弯时产生的离心加速度，保护机体结构和飞行安全
        2. 滚转角约束：R_min = v² / (g * tan(φ_max))
           这是基于无人机实际可达到的最大倾斜角度，受限于机械结构和气动性能
        
        返回:
            最小转弯半径 (m)
        """
        # 基于横向加速度的最小转弯半径
        # 公式推导：a = v²/R → R = v²/a
        R_accel = self.v_xy**2 / self.max_lateral_accel
        
        # 基于滚转角的最小转弯半径
        # 公式推导：tan(φ) = a/g = v²/(gR) → R = v²/(g*tan(φ))
        R_roll = self.v_xy**2 / (self.g * math.tan(self.max_roll_angle))
        
        # 取两者中的较大值作为安全约束
        # 这确保了无论从加速度还是倾斜角的角度，路径都是安全的
        min_radius = max(R_accel, R_roll)
        
        return min_radius
    
    def validate_path_curvature(self, path):
        """
        验证路径曲率是否满足物理约束
        
        通过检查路径中每三个连续点的曲率，判断路径是否能在无人机物理限制内执行。
        曲率过大会导致：1) 所需滚转角超过机体限制 2) 横向加速度超过安全阈值
        
        参数:
            path: 路径点列表 [x, y, z]
            
        返回:
            is_valid: 是否满足曲率约束
            violations: 违反约束的点索引列表（便于定位和修复问题区域）
        """
        if len(path) < 3:
            return True, []
        
        violations = []
        
        for i in range(1, len(path) - 1):
            # 计算三点曲率
            p1, p2, p3 = path[i-1], path[i], path[i+1]
            curvature = self.calculate_curvature_at_point(p1, p2, p3)
            
            # 检查是否超过最大允许曲率
            if curvature > self.max_curvature:
                violations.append(i)
        
        return len(violations) == 0, violations
    
    def calculate_curvature_at_point(self, p1, p2, p3):
        """
        计算三点间的曲率
        
        使用向量叉积法计算曲率：κ = |v1 × v2| / |v1|³
        其中 v1 = p2 - p1, v2 = p3 - p2
        
        原理说明：
        - 叉积的模代表两个向量张成的平行四边形面积
        - 面积与|v1|²成正比，曲率与|v1 × v2|/|v1|²成正比
        - 归一化分母|v1||v2|(|v1|+|v2|)使得结果在不同步长下可比较
        
        设计决策：只考虑水平(xy)曲率，忽略垂直(z)方向的曲率变化。
        原因：多旋翼的水平机动主要由横向加速度驱动，而垂直运动受爬升/下降速度主导。

        参数:
            p1, p2, p3: 连续三个路径点
            
        返回:
            曲率值 (1/m)
        """
        # 只考虑水平曲率，z轴变化不计入
        v1 = np.array(p2[:2]) - np.array(p1[:2])
        v2 = np.array(p3[:2]) - np.array(p2[:2])
        
        # 计算向量模长，避免除零
        len_v1 = np.linalg.norm(v1)
        len_v2 = np.linalg.norm(v2)
        
        if len_v1 < 1e-6 or len_v2 < 1e-6:
            return 0.0
        
        # 计算叉积（2D情况下为标量，表示平行四边形有向面积）
        cross_product = v1[0] * v2[1] - v1[1] * v2[0]
        
        # 计算曲率：取绝对值使曲率为正（不考虑转向方向）
        curvature = abs(cross_product) / (len_v1 * len_v2 * (len_v1 + len_v2))
        
        return curvature
    
    def validate_jerk_constraints(self, path, dt=1.0):
        """
        验证路径急动度约束
        
        急动度(jerk)是加速度的时间导数，反映运动平滑程度。
        急动度过大的危害：
        1. 对机体结构产生冲击载荷，缩短使用寿命
        2. 影响搭载设备的稳定性（如相机、传感器）
        3. 降低飞行舒适度（对于载人场景）
        
        计算方法：使用离散差分近似jerk = d(a)/dt
        通过比较连续段加速度变化率来判断平滑性

        参数:
            path: 路径点列表
            dt: 时间步长 (s)，假设各点间时间均匀分布
            
        返回:
            is_valid: 是否满足急动度约束
            violations: 违反约束的点索引列表
        """
        if len(path) < 4:
            return True, []
        
        violations = []
        
        for i in range(2, len(path) - 1):
            # 获取连续四个点
            p1, p2, p3, p4 = path[i-2], path[i-1], path[i], path[i+1]
            
            # 使用二阶中心差分计算两段加速度
            # a = d²p/dt² ≈ (p_{n+1} - 2p_n + p_{n-1}) / dt²
            a1 = (np.array(p2) - 2*np.array(p1) + np.array(p3)) / (dt**2)
            a2 = (np.array(p3) - 2*np.array(p2) + np.array(p4)) / (dt**2)
            
            # 急动度 = 加速度变化率 / dt
            jerk = np.linalg.norm(a2 - a1) / dt
            
            if jerk > self.max_jerk:
                violations.append(i)
        
        return len(violations) == 0, violations
    
    def smooth_path_bezier(self, path, smoothing_factor=None):
        """
        使用贝塞尔曲线平滑路径
        
        方法说明：对于每个中间路径点，将其沿切线方向偏移一小段距离，
        生成更平滑的曲线路径。这种方法保持端点不变，仅调整中间点。
        
        设计决策：采用简化的贝塞尔控制点计算（而非完整贝塞尔曲线拟合），
        在计算效率和 smoothness 之间取得平衡。

        参数:
            path: 原始路径点（numpy数组）
            smoothing_factor: 平滑强度 (0-1)，值越大调整幅度越大
            
        返回:
            平滑后的路径点（numpy数组）
        """
        if smoothing_factor is None:
            smoothing_factor = self.bezier_smoothing_factor
        
        if len(path) < 3:
            return path
        
        smoothed_path = []
        
        for i in range(len(path)):
            if i == 0 or i == len(path) - 1:
                # 端点保持不变，保证边界条件
                smoothed_path.append(path[i])
            else:
                # 计算贝塞尔控制点
                p_prev = np.array(path[i-1])
                p_curr = np.array(path[i])
                p_next = np.array(path[i+1])
                
                # 切线方向 = (后点 - 前点)，反映局部走向
                tangent = (p_next - p_prev) / 2
                # 控制点沿切线偏移，偏移量由平滑因子决定
                control_point = p_curr + smoothing_factor * tangent
                
                # 简化的贝塞尔插值：原始点与控制点的加权平均
                smoothed_point = (1 - smoothing_factor) * p_curr + smoothing_factor * control_point
                smoothed_path.append(smoothed_point)
        
        return np.array(smoothed_path)
    
    def enforce_curvature_constraints(self, path):
        """
        强制执行曲率约束，调整违反约束的路径点
        
        采用迭代调整策略：
        1. 逐次检查路径曲率，找出所有违反约束的点
        2. 对违规点进行修正（在前后点之间重新定位）
        3. 重复直到所有点满足约束或达到最大迭代次数
        
        设计决策：使用迭代而非一次调整的原因
        - 修改一个点会影响其相邻点的曲率
        - 迭代方法能逐步收敛到可行解

        参数:
            path: 原始路径点
            
        返回:
            调整后的路径点
        """
        if len(path) < 3:
            return path
        
        adjusted_path = path.copy()
        # 限制迭代次数防止无限循环，同时保证收敛性
        max_iterations = 10
        
        for iteration in range(max_iterations):
            is_valid, violations = self.validate_path_curvature(adjusted_path)
            
            if is_valid:
                break
            
            # 对每个违规点进行调整
            for idx in violations:
                if idx > 0 and idx < len(adjusted_path) - 1:
                    p1 = adjusted_path[idx-1]
                    p3 = adjusted_path[idx+1]
                    
                    # 在前后点之间寻找满足曲率约束的位置
                    adjusted_path[idx] = self.find_valid_intermediate_point(p1, p3, self.max_curvature)
        
        return adjusted_path
    
    def find_valid_intermediate_point(self, p1, p3, max_curvature):
        """
        在两点间找到满足曲率约束的中间点
        
        当前实现采用简化策略：直接在p1和p3的中点放置p2。
        这在大多数情况下有效，但对于极端情况可能需要更复杂的优化。
        
        设计决策说明：
        - 简化实现避免了数值优化的计算开销
        - 线性插值保证了z轴约束（如果存在）
        - 更精确的实现可考虑曲率约束的解析解或使用梯度下降

        参数:
            p1, p3: 起点和终点
            max_curvature: 最大允许曲率
            
        返回:
            调整后的中间点
        """
        # 简化实现：在直线上找中点
        # 注：此处max_curvature参数预留但未使用，可扩展为更精确的算法
        p2_candidate = (np.array(p1) + np.array(p3)) / 2
        
        # 保持z轴为前后点高度的均值（如果存在z坐标）
        if len(p1) > 2 and len(p3) > 2:
            p2_candidate[2] = (p1[2] + p3[2]) / 2
        
        return p2_candidate
    
    def calculate_banking_angle(self, velocity, curvature):
        """
        计算给定速度和曲率下的倾斜角（银行角）
        
        物理原理：多旋翼转弯时需要倾斜产生横向分力来抵消离心力。
        力的平衡：tan(φ) = F_centrifugal / F_gravity = a_lateral / g
        
        其中横向加速度 a_lateral = v² * κ（κ为曲率）
        
        设计决策：
        - 倾斜角取绝对值并限幅，确保不超过机体最大倾斜能力
        - 返回值包含符号信息，表示转弯方向

        参数:
            velocity: 飞行速度 (m/s)
            curvature: 路径曲率 (1/m)
            
        返回:
            倾斜角 (弧度)，正值表示右转，负值表示左转
        """
        if curvature == 0:
            return 0.0
        
        # 横向加速度 = 速度² × 曲率
        lateral_accel = velocity**2 * curvature
        
        # 计算理论倾斜角：tan(φ) = a_lateral / g
        banking_angle = math.atan(lateral_accel / self.g)
        
        # 限幅：实际倾斜角不能超过机体限制
        # 符号保留以表示转弯方向
        return min(abs(banking_angle), self.max_roll_angle) * (1 if banking_angle >= 0 else -1)
    
    def calculate_drag_v(self, velocity):
        """
        计算垂直空气阻力
        
        简化阻力模型：阻力与速度平方成正比 (F ∝ v²)
        这是基于湍流理论的标准近似，适用于中高速度范围。
        
        设计决策说明：
        - 仅作为预留方法，当前能量计算未使用此函数
        - 完整模型应考虑阻力系数随速度的变化

        参数:
            velocity: 垂直速度 (m/s)
            
        返回:
            阻力值 (N)
        """
        # 简化阻力系数，实际应通过风洞实验标定
        drag_coefficient = 0.1
        return drag_coefficient * velocity**2
    
    def calculate_P_d_xy(self, v_xy):
        """
        计算水平恒速飞行所需功率
        
        模型公式：P = P_hover + k_h * v²
        
        物理解释：
        - P_hover：悬停功率，用于克服重力维持高度
        - k_h * v²：诱导功率增量，随速度平方增长
          主要来自旋翼桨盘面积变化和气动阻力增加
        
        设计决策：速度项使用平方而非线性关系，
        因为多旋翼的功率-速度关系在巡航范围接近平方关系。

        参数:
            v_xy: 水平飞行速度 (m/s)
            
        返回:
            恒速水平飞行功率 (W)
        """
        return self.P_hover + self.k_h * v_xy**2
    
    def calculate_P_a_xy(self, v_xy):
        """
        计算水平加速/减速所需功率
        
        设计决策：使用固定倍率(1.2)而非精确计算
        原因：
        1. 简化计算复杂度，适合实时应用
        2. 倍率基于经验值，覆盖大多数加速场景
        3. 加速时间通常较短，精确建模的收益有限

        参数:
            v_xy: 水平飞行速度 (m/s)
            
        返回:
            水平加速功率 (W)
        """
        # 加速时功率增加约20%
        acceleration_factor = 1.2
        return acceleration_factor * self.calculate_P_d_xy(v_xy)
    
    def calculate_P_d_z_asc(self, v_z):
        """
        计算恒速上升所需功率
        
        模型公式：P = P_hover + P_asc * v_z
        
        物理解释：
        - 上升需要额外功率对抗重力势能增加
        - 功率增量与上升速度呈线性关系
        
        注：此线性模型是近似，实际关系因机型而异

        参数:
            v_z: 上升速度 (m/s)
            
        返回:
            上升功率 (W)
        """
        return self.P_hover + self.P_asc * v_z
    
    def calculate_P_d_z_desc(self, v_z):
        """
        计算恒速下降所需功率
        
        模型公式：P = P_hover - P_desc * v_z
        
        物理解释：
        - 下降时重力势能可部分转化为动能，减少电机做功
        - 但不能完全回收（存在能量损耗），因此使用P_desc < P_hover
        
        设计决策：设置功率下限为P_hover * 0.5
        原因：旋翼的下洗气流在下降时可能不稳定，需要额外功率维持控制

        参数:
            v_z: 下降速度 (m/s) (应为正值)
            
        返回:
            下降功率 (W)
        """
        power = self.P_hover - self.P_desc * v_z
        # 确保功率不会低于基本维持功率
        return max(power, self.P_hover * 0.5)
    
    def calculate_P_a_z(self, v_z, is_ascending=True):
        """
        计算垂直加速/减速所需功率
        
        设计决策：使用固定倍率(1.15)，低于水平加速倍率(1.2)
        原因：垂直方向的加速能量主要用于克服惯性，
        而电机响应通常足够快，不需要像水平那样大的功率储备

        参数:
            v_z: 垂直速度 (m/s)
            is_ascending: 是否为上升状态
            
        返回:
            垂直加速功率 (W)
        """
        # 垂直加速时功率增加约15%
        acceleration_factor = 1.15
        if is_ascending:
            return acceleration_factor * self.calculate_P_d_z_asc(v_z)
        else:
            return acceleration_factor * self.calculate_P_d_z_desc(v_z)
    
    def calculate_K_xy(self, theta):
        """
        计算水平加速度的缩放因子K_xy
        
        参数:
            theta: 两段位移之间的夹角 (弧度)
            
        返回:
            缩放因子 K_xy
        """
        theta_abs = abs(theta)
        
        if theta_abs == 0:
            return 0.0
        elif 0 < theta_abs < math.pi/2:
            return 1.0 - math.sqrt(1.0 - (2.0 * theta_abs / math.pi)**2)
        else:  # theta_abs >= math.pi/2
            return 1.0
    
    def calculate_K_z(self, prev_z_velocity, curr_z_velocity):
        """
        计算垂直加速度的缩放因子K_z
        
        参数:
            prev_z_velocity: 前一段垂直速度 (m/s)
            curr_z_velocity: 当前段垂直速度 (m/s)
            
        返回:
            缩放因子 K_z
        """
        # 如果垂直速度状态发生变化，则K_z为1
        if (prev_z_velocity > 0 and curr_z_velocity <= 0) or \
           (prev_z_velocity < 0 and curr_z_velocity >= 0) or \
           (prev_z_velocity == 0 and curr_z_velocity != 0):
            return 1.0
        else:
            return 0.0
    
    def calculate_energy_between_points(self, point1, point2, prev_point=None):
        """
        计算两个3D点之间的能量消耗
        
        参数:
            point1: 起点坐标 [x, y, z]
            point2: 终点坐标 [x, y, z]
            prev_point: 前一点坐标 [x, y, z]，用于计算转向角和速度变化（可选）
            
        返回:
            总能量消耗 (焦耳)
        """
        # 计算水平能量
        E_d_xy, E_a_xy = self.calculate_horizontal_energy(point1, point2, prev_point)
        
        # 计算垂直能量
        E_d_z, E_a_z = self.calculate_vertical_energy(point1, point2, prev_point)
        
        # 返回总能量（取整）
        total_energy = E_d_xy + E_a_xy + E_d_z + E_a_z
        return int(round(total_energy))
    
    def calculate_horizontal_energy(self, point1, point2, prev_point=None):
        """
        计算两点间水平运动能量消耗
        
        参数:
            point1: 起点坐标 [x, y, z]
            point2: 终点坐标 [x, y, z]
            prev_point: 前一点坐标 [x, y, z]，用于计算转向角
            
        返回:
            水平位移能量 E_d_xy
            水平加速能量 E_a_xy
        """
        # 计算水平距离
        d_xy = math.sqrt((point2[0] - point1[0])**2 + (point2[1] - point1[1])**2)
        
        # 计算水平位移能量
        P_d_xy = self.calculate_P_d_xy(self.v_xy)
        E_d_xy = P_d_xy * (d_xy / self.v_xy)
        
        # 转弯能耗（可选）：基于银行角的功率放大模型
        # P_extra ≈ P_base * (1/cos(phi))^(3/2) - P_base，其中 phi ≈ k * theta，上限为 max_roll_angle
        # turn_time ≈ theta / turn_rate
        E_a_xy = 0.0
        if self.turning_energy_mode != 'off' and prev_point is not None:
            v1 = [point1[0] - prev_point[0], point1[1] - prev_point[1]]
            v2 = [point2[0] - point1[0], point2[1] - point1[1]]
            len_v1 = math.hypot(v1[0], v1[1])
            len_v2 = math.hypot(v2[0], v2[1])
            if len_v1 > 1e-3 and len_v2 > 1e-3 and self.turn_rate_rad_s > 1e-6:
                dot_product = v1[0] * v2[0] + v1[1] * v2[1]
                cos_theta = max(min(dot_product / (len_v1 * len_v2), 1.0), -1.0)
                theta = abs(math.acos(cos_theta))  # 航向转角（弧度）
                if theta > 1e-3:
                    # 映射到等效滚转角并限幅
                    phi = min(self.bank_angle_mapping_k * theta, self.max_roll_angle)
                    # 选择基准功率：使用水平恒速功率作为基（更保守）
                    P_base = self.calculate_P_d_xy(self.v_xy)
                    if self.turning_energy_mode == 'cos_bank':
                        power_scale = (1.0 / max(math.cos(phi), 1e-4)) ** 1.5
                        P_extra = (power_scale - 1.0) * P_base
                    else:
                        P_extra = 0.0
                    turn_time = theta / self.turn_rate_rad_s
                    E_a_xy = max(0.0, self.turning_energy_scale * P_extra * turn_time)
        
        return E_d_xy, E_a_xy
    
    def calculate_vertical_energy(self, point1, point2, prev_point=None):
        """
        计算两点间垂直运动能量消耗
        
        参数:
            point1: 起点坐标 [x, y, z]
            point2: 终点坐标 [x, y, z]
            prev_point: 前一点坐标 [x, y, z]，用于计算垂直速度变化
            
        返回:
            垂直位移能量 E_d_z
            垂直加速能量 E_a_z
        """
        # 计算高度差
        delta_z = point2[2] - point1[2]
        
        # 初始化能量值
        E_d_z_asc = 0.0
        E_d_z_desc = 0.0
        E_a_z = 0.0
        
        # 计算当前段的垂直速度方向 (正值表示上升，负值表示下降，0表示水平)
        curr_z_velocity = 0
        if delta_z > 0.001:
            curr_z_velocity = self.v_z_asc
        elif delta_z < -0.001:
            curr_z_velocity = -self.v_z_desc
        
        # 计算垂直位移能量
        if delta_z > 0:  # 上升
            E_d_z_asc = self.calculate_P_d_z_asc(self.v_z_asc) * (delta_z / self.v_z_asc)
        elif delta_z < 0:  # 下降
            E_d_z_desc = self.calculate_P_d_z_desc(self.v_z_desc) * (abs(delta_z) / self.v_z_desc)
        
        # 计算垂直加速能量
        if prev_point is not None:
            # 计算前一段的垂直速度方向
            prev_delta_z = point1[2] - prev_point[2]
            prev_z_velocity = 0
            if prev_delta_z > 0.001:
                prev_z_velocity = self.v_z_asc
            elif prev_delta_z < -0.001:
                prev_z_velocity = -self.v_z_desc
            
            # 计算垂直加速度缩放因子
            K_z = self.calculate_K_z(prev_z_velocity, curr_z_velocity)
            
            # 根据当前垂直运动方向计算加速度能量
            if curr_z_velocity > 0:  # 上升
                P_a_z = self.calculate_P_a_z(self.v_z_asc, True)
                E_a_z = K_z * P_a_z * self.accel_time_z
            elif curr_z_velocity < 0:  # 下降
                P_a_z = self.calculate_P_a_z(self.v_z_desc, False)
                E_a_z = K_z * P_a_z * self.accel_time_z
        
        return E_d_z_asc + E_d_z_desc, E_a_z
    
    def calculate_path_energy(self, path):
        """
        计算整条路径的能量消耗
        
        参数:
            path: 路径点列表，每个点为 [x, y, z]
            
        返回:
            总能量消耗 E_total
            水平位移能量 E_d_xy
            水平加速能量 E_a_xy
            垂直位移能量 E_d_z
            垂直加速能量 E_a_z
        """
        # 初始化能量计数器
        E_d_xy_total = 0.0
        E_a_xy_total = 0.0
        E_d_z_total = 0.0
        E_a_z_total = 0.0
        
        # 遍历路径点
        for i in range(1, len(path)):
            prev_point = path[i-2] if i > 1 else None
            curr_point = path[i-1]
            next_point = path[i]
            
            # 计算水平能量
            E_d_xy, E_a_xy = self.calculate_horizontal_energy(curr_point, next_point, prev_point)
            E_d_xy_total += E_d_xy
            E_a_xy_total += E_a_xy
            
            # 计算垂直能量
            E_d_z, E_a_z = self.calculate_vertical_energy(curr_point, next_point, prev_point)
            E_d_z_total += E_d_z
            E_a_z_total += E_a_z
        
        # 计算总能量
        E_horizontal = E_d_xy_total + E_a_xy_total
        E_vertical = E_d_z_total + E_a_z_total
        E_total = E_horizontal + E_vertical
        
        return {
            'E_total': int(round(E_total)),
            'E_horizontal': int(round(E_horizontal)),
            'E_d_xy': int(round(E_d_xy_total)),
            'E_a_xy': int(round(E_a_xy_total)),
            'E_vertical': int(round(E_vertical)),
            'E_d_z': int(round(E_d_z_total)),
            'E_a_z': int(round(E_a_z_total))
        }

    def calculate_enhanced_energy_between_points(self, point1, point2, prev_point=None):
        """
        计算考虑物理约束的两点间能量消耗
        
        参数:
            point1: 起点坐标 [x, y, z]
            point2: 终点坐标 [x, y, z]
            prev_point: 前一点坐标 [x, y, z]
            
        返回:
            增强的能量消耗 (焦耳)
        """
        # 基础能量计算
        base_energy = self.calculate_energy_between_points(point1, point2, prev_point)
        
        # 物理约束惩罚
        constraint_penalty = 0.0
        
        if prev_point is not None:
            # 曲率约束惩罚
            curvature = self.calculate_curvature_at_point(prev_point, point1, point2)
            if curvature > self.max_curvature:
                constraint_penalty += (curvature - self.max_curvature) * 1000  # 惩罚系数
            
            # 银行角约束惩罚
            banking_angle = self.calculate_banking_angle(self.v_xy, curvature)
            if abs(banking_angle) > self.max_roll_angle:
                constraint_penalty += (abs(banking_angle) - self.max_roll_angle) * 500
        
        # 爬升角约束惩罚
        horizontal_dist = math.sqrt((point2[0] - point1[0])**2 + (point2[1] - point1[1])**2)
        if horizontal_dist > 0:
            climb_angle = math.atan(abs(point2[2] - point1[2]) / horizontal_dist)
            if climb_angle > self.max_climb_angle:
                constraint_penalty += (climb_angle - self.max_climb_angle) * 800
        
        return int(round(base_energy + constraint_penalty))
    
    def calculate_enhanced_path_energy(self, path):
        """
        计算考虑物理约束的整条路径能量消耗
        
        参数:
            path: 路径点列表，每个点为 [x, y, z]
            
        返回:
            增强的能量消耗字典
        """
        # 应用轨迹平滑
        if self.trajectory_smoothing:
            smoothed_path = self.smooth_path_bezier(path)
            if self.curvature_continuity:
                smoothed_path = self.enforce_curvature_constraints(smoothed_path)
        else:
            smoothed_path = path
        
        # 计算基础能量
        base_energy = self.calculate_path_energy(smoothed_path)
        
        # 计算物理约束惩罚
        constraint_penalty = 0.0
        
        # 验证曲率约束
        curvature_valid, curvature_violations = self.validate_path_curvature(smoothed_path)
        if not curvature_valid:
            constraint_penalty += len(curvature_violations) * 500
        
        # 验证急动度约束
        jerk_valid, jerk_violations = self.validate_jerk_constraints(smoothed_path)
        if not jerk_valid:
            constraint_penalty += len(jerk_violations) * 300
        
        # 计算物理可行性评分 (0-1, 1为完全可行)
        total_violations = len(curvature_violations) + len(jerk_violations)
        feasibility_score = max(0, 1 - total_violations / max(1, len(smoothed_path)))
        
        return {
            'E_total': int(round(base_energy['E_total'] + constraint_penalty)),
            'E_horizontal': base_energy['E_horizontal'],
            'E_d_xy': base_energy['E_d_xy'],
            'E_a_xy': base_energy['E_a_xy'],
            'E_vertical': base_energy['E_vertical'],
            'E_d_z': base_energy['E_d_z'],
            'E_a_z': base_energy['E_a_z'],
            'constraint_penalty': int(round(constraint_penalty)),
            'feasibility_score': feasibility_score,
            'curvature_valid': curvature_valid,
            'jerk_valid': jerk_valid,
            'smoothed_path': smoothed_path
        }
    
    def smooth_path_spline(self, path, smoothing_factor=None):
        """
        使用样条曲线平滑路径
        
        参数:
            path: 原始路径点
            smoothing_factor: 平滑强度
            
        返回:
            平滑后的路径点
        """
        if smoothing_factor is None:
            smoothing_factor = self.spline_smoothing_factor
        
        if len(path) < 4:
            return path
        
        try:
            from scipy.interpolate import splprep, splev
            import numpy as np
            
            # 准备数据
            x = path[:, 0]
            y = path[:, 1]
            z = path[:, 2] if path.shape[1] > 2 else np.zeros(len(path))
            
            # 计算参数化曲线
            tck, u = splprep([x, y, z], s=smoothing_factor, k=3)
            
            # 生成平滑路径
            u_new = np.linspace(0, 1, len(path))
            smoothed_coords = splev(u_new, tck)
            
            smoothed_path = np.column_stack(smoothed_coords)
            
            return smoothed_path
            
        except ImportError:
            # 如果scipy不可用，使用贝塞尔平滑作为后备
            return self.smooth_path_bezier(path, smoothing_factor)
    
    def generate_physics_compliant_path(self, waypoints):
        """
        生成符合物理约束的完整路径
        
        参数:
            waypoints: 关键航点列表
            
        返回:
            符合物理约束的详细路径
        """
        if len(waypoints) < 2:
            return waypoints
        
        # 1. 在航点间插入中间点确保曲率约束
        detailed_path = []
        
        for i in range(len(waypoints) - 1):
            start_point = waypoints[i]
            end_point = waypoints[i + 1]
            
            # 计算所需的中间点数量
            distance = np.linalg.norm(np.array(end_point) - np.array(start_point))
            required_points = max(1, int(distance / (self.min_turning_radius * 0.5)))
            
            # 生成中间点
            segment_points = []
            for j in range(required_points + 1):
                t = j / required_points
                interpolated_point = (1 - t) * np.array(start_point) + t * np.array(end_point)
                segment_points.append(interpolated_point)
            
            if i == 0:
                detailed_path.extend(segment_points)
            else:
                detailed_path.extend(segment_points[1:])  # 避免重复点
        
        detailed_path = np.array(detailed_path)
        
        # 2. 应用轨迹平滑
        if self.trajectory_smoothing:
            detailed_path = self.smooth_path_bezier(detailed_path)
        
        # 3. 强制执行曲率约束
        if self.curvature_continuity:
            detailed_path = self.enforce_curvature_constraints(detailed_path)
        
        return detailed_path
    
    def validate_path_physics(self, path):
        """
        全面验证路径的物理约束
        
        参数:
            path: 路径点列表
            
        返回:
            验证结果字典
        """
        results = {
            'is_valid': True,
            'violations': {
                'curvature': [],
                'jerk': [],
                'banking_angle': [],
                'climb_angle': []
            },
            'metrics': {
                'max_curvature': 0,
                'max_jerk': 0,
                'max_banking_angle': 0,
                'max_climb_angle': 0
            }
        }
        
        # 验证曲率约束
        curvature_valid, curvature_violations = self.validate_path_curvature(path)
        results['violations']['curvature'] = curvature_violations
        if not curvature_valid:
            results['is_valid'] = False
        
        # 验证急动度约束
        jerk_valid, jerk_violations = self.validate_jerk_constraints(path)
        results['violations']['jerk'] = jerk_violations
        if not jerk_valid:
            results['is_valid'] = False
        
        # 计算路径指标
        max_curvature = 0
        max_banking_angle = 0
        max_climb_angle = 0
        
        for i in range(1, len(path) - 1):
            # 曲率
            curvature = self.calculate_curvature_at_point(path[i-1], path[i], path[i+1])
            max_curvature = max(max_curvature, curvature)
            
            # 银行角
            banking_angle = self.calculate_banking_angle(self.v_xy, curvature)
            max_banking_angle = max(max_banking_angle, abs(banking_angle))
            
            # 爬升角
            if i < len(path) - 1:
                horizontal_dist = math.sqrt((path[i+1][0] - path[i][0])**2 + (path[i+1][1] - path[i][1])**2)
                if horizontal_dist > 0:
                    climb_angle = math.atan(abs(path[i+1][2] - path[i][2]) / horizontal_dist)
                    max_climb_angle = max(max_climb_angle, climb_angle)
        
        results['metrics']['max_curvature'] = max_curvature
        results['metrics']['max_banking_angle'] = max_banking_angle
        results['metrics']['max_climb_angle'] = max_climb_angle
        
        # 检查银行角和爬升角违规
        if max_banking_angle > self.max_roll_angle:
            results['is_valid'] = False
            results['violations']['banking_angle'] = [i for i in range(len(path)) 
                                                    if i > 0 and i < len(path) - 1]
        
        if max_climb_angle > self.max_climb_angle:
            results['is_valid'] = False
            results['violations']['climb_angle'] = [i for i in range(len(path) - 1)]
        
        return results
 
# 测试代码
if __name__ == "__main__":
    # 创建能量模型实例
    model = UAVEnergyModel()
    
    # 创建一个测试路径
    test_path = np.array([
        [0, 0, 10],
        [10, 0, 10],
        [20, 10, 15],
        [30, 10, 5],
        [40, 0, 0]
    ])
    
    # 计算能量消耗
    energy = model.calculate_path_energy(test_path)
    
    print("能量消耗计算结果:")
    print(f"总能量: {energy['E_total']:.2f} J")
    print(f"水平能量: {energy['E_horizontal']:.2f} J (位移: {energy['E_d_xy']:.2f} J, 加速: {energy['E_a_xy']:.2f} J)")
    print(f"垂直能量: {energy['E_vertical']:.2f} J (位移: {energy['E_d_z']:.2f} J, 加速: {energy['E_a_z']:.2f} J)")
    
    # 测试两点间能量计算
    point1 = [0, 0, 10]
    point2 = [10, 10, 15]
    energy_between = model.calculate_energy_between_points(point1, point2)
    print(f"\n两点间能量消耗: {energy_between:.2f} J") 
    
    # 测试物理约束
    print(f"\n物理约束参数:")
    print(f"最小转弯半径: {model.min_turning_radius:.2f} m")
    print(f"最大曲率: {model.max_curvature:.6f} 1/m")
    print(f"最大横向加速度: {model.max_lateral_accel:.2f} m/s²")
    print(f"最大滚转角: {math.degrees(model.max_roll_angle):.1f}°")
    
    # 测试路径曲率验证
    is_valid, violations = model.validate_path_curvature(test_path)
    print(f"\n路径曲率验证: {'有效' if is_valid else '无效'}")
    if violations:
        print(f"违反约束的点: {violations}")
    
    # 测试路径平滑
    smoothed_path = model.smooth_path_bezier(test_path)
    print(f"\n原始路径点数: {len(test_path)}")
    print(f"平滑后路径点数: {len(smoothed_path)}")
    
    # 测试增强能量计算
    enhanced_energy = model.calculate_enhanced_path_energy(test_path)
    print(f"\n增强能量计算结果:")
    print(f"总能量: {enhanced_energy['E_total']:.2f} J")
    print(f"约束惩罚: {enhanced_energy['constraint_penalty']:.2f} J")
    print(f"物理可行性评分: {enhanced_energy['feasibility_score']:.2f}") 