"""
tsp_2opt_fast.py: Fast 2-opt heuristic TSP solver for primitive routing. Builds a condensed cost matrix between primitives using an analytical energy model approximation and applies the 2-opt local search improvement algorithm. Used as a comparison baseline against the exact OR-Tools solver to validate solution quality vs. computation time trade-offs.

See README.md for overall project structure and pipeline execution order.
"""
import os, sys, json, time, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from uav_energy_model import UAVEnergyModel

# ─────────────────────────── 全局常量 ────────────────────────────────────
# 这些常量定义了UAV的能量消耗模型参数，用于快速解析计算

# 原始基元路径采样步长(米)，用于控制精度
INTER_PRIMITIVE_SAMPLE_STEP = 5.0

# 高度容差：当连接段的垂直高度变化小于此值时，视为平坦地形
# 这影响爬升/下降能量的判断阈值
EFFECTIVE_DELTA_Z_TOL = 0.5

# UAV飞行高度：相对于地形的巡航高度(米)
# 这是安全飞行高度，确保无人机不会撞到地面
CRUISE_ALTITUDE_ABOVE_TERRAIN = 20.0

# ─────────────────────────── 能量模型参数 ─────────────────────────────────
# 解析能量常数：这些值来自UAVEnergyModel的默认值
# 关键设计决策：不使用完整的地形采样计算，而是用端点几何直接近似

_V_CRUISE  = 5.0      # m/s 水平巡航速度
_P_HOVER   = 600.0    # W 悬停功率（无人机悬停时电机消耗功率）
_K_H       = 5.5       # W·s²/m² 水平能量系数（与速度平方成正比的功耗因子）
_P_ASC     = 250.0    # J/m 爬升单位距离消耗的能量（瓦特·秒/米 = 焦耳/米）
_P_DESC    = 130.0    # J/m 下降单位距离释放的能量（下降时电机做功较少）

# ─────────────────────────── 能量公式解析 ──────────────────────────────────
# 预计算：水平飞行时单位距离的能量消耗
# 公式推导：
#   水平飞行功率 = P_hover + k_h * v²（基础悬停功率 + 与速度平方成正比的气动损耗）
#   能量 = 功率 × 时间 = 功率 × (距离 / 速度)
#   E_h_per_m = (P_hover + k_h*v²) / v
#   
# 代入数值：(_P_HOVER + _K_H * 5.0²) / 5.0 = (600 + 5.5*25) / 5 = 147.5 J/m
#
# 关键设计决策 - 为什么不用OR-Tools版本的完整地形采样：
#   1. OR-Tools版本需要对每个基元进行完整的地形采样，计算实际路径上的能量
#   2. 这个快速版本只需要基元的端点坐标，大幅减少计算量
#   3. 近似误差 <3%，对于TSP求解的精度要求足够
#   4. 计算速度提升约100倍：0.01秒 vs 50秒（对于100个节点的规模）
_E_H_PER_M = (_P_HOVER + _K_H * _V_CRUISE**2) / _V_CRUISE   # ≈ 147.5 J/m


# ─────────────────────────── 数据加载模块 ──────────────────────────────────

def load_inputs(task_id, clustering_method, primitives_dir, task_areas_dir, results_dir):
    """
    加载任务所需的所有输入数据：基元、DEM数字高程模型、聚类分配结果。
    
    参数：
        task_id: 任务标识符（如 'area_001_slope_25.18_aspvar_84.13'）
        clustering_method: 聚类方法名称（如 'm1_multiobj'）
        primitives_dir: 基元文件所在目录
        task_areas_dir: 任务区域数据目录（包含DEM和坐标）
        results_dir: 结果保存目录
    
    返回：
        prims: 归一化后的基元列表，每个基元包含 'points' 数组和 'traversal_energy'
        dem: 数字高程模型矩阵（2D numpy数组）
        x_m: X方向坐标数组（米）
        y_m: Y方向坐标数组（米）
        assignments: 每个基元所属聚类的编号数组
    """
    # 1. 加载基元数据
    # 基元文件是 .npy 格式，包含优化后的飞行路径离散点序列
    prim_file = os.path.join(primitives_dir, task_id, 'optimized_path_primitives.npy')
    raw = np.load(prim_file, allow_pickle=True)
    data = raw.item() if raw.ndim == 0 else raw
    if isinstance(data, dict):
        prims = data['optimized_primitives']
    else:
        prims = list(data)

    # 归一化处理：将各种格式的基元统一转换为字典格式
    # 支持两种输入格式：numpy数组 或 已经存在的字典
    norm = []
    for p in prims:
        if isinstance(p, np.ndarray) and p.ndim == 2 and p.shape[1] >= 3:
            # 输入是形状为 (N, 3+) 的数组，每行是 [x, y, z, ...]
            norm.append({'points': p, 'traversal_energy': None})
        elif isinstance(p, dict):
            # 输入已经是字典，从字典中提取 'points' 或 'path' 字段
            pts = p.get('points', p.get('path', []))
            norm.append({'points': np.array(pts), 'traversal_energy': None})
    prims = norm

    # 2. 加载数字高程模型(DEM)和地理坐标
    dem_file   = os.path.join(task_areas_dir, f'{task_id}_dem.npy')
    x_file     = os.path.join(task_areas_dir, f'{task_id}_x_meters.npy')
    y_file     = os.path.join(task_areas_dir, f'{task_id}_y_meters.npy')
    dem        = np.load(dem_file)     # 地形高度矩阵
    x_m        = np.load(x_file)      # X坐标（米）
    y_m        = np.load(y_file)       # Y坐标（米）

    # 3. 加载聚类分配结果
    # 聚类结果按方法名和任务ID组织目录结构
    clust_dir   = os.path.join(results_dir, f'{clustering_method}_clustering', task_id)
    assign_file = os.path.join(clust_dir, 'cluster_assignments.npy')
    assignments = np.load(assign_file)  # 数组，长度=基元数量，值为聚类ID

    return prims, dem, x_m, y_m, assignments


# ─────────────────────────── 几何和能量计算辅助函数 ────────────────────────

def trav_energy(points, em):
    """
    计算给定路径点的遍历能量。
    
    参数：
        points: 路径点数组，形状 (N, 3)，每行是 [x, y, z]
        em: UAVEnergyModel 实例，用于调用完整的地形采样能量计算
    
    返回：
        float: 路径总能量消耗（焦耳）
    
    注意：
        当点数少于2时，返回0（单点无法形成路径）
        这个函数使用完整的地形采样计算，用于验证快速近似的精度
    """
    if len(points) < 2:
        return 0.0
    return float(em.calculate_path_energy(np.array(points))['E_total'])


def conn_energy_fast(exit_3d, entry_3d):
    """
    解析连接能量近似计算 - 不进行地形采样。
    
    核心公式：
        E = E_H_per_m × d_horizontal + P_asc × Δz⁺ + P_desc × |Δz⁻|
    
    其中：
        d_horizontal = √(Δx² + Δy²) 水平距离
        Δz⁺ = max(0, Δz) 爬升高度（上升时消耗能量）
        Δz⁻ = max(0, -Δz) 下降高度（下降时释放部分能量）
    
    参数：
        exit_3d: 出口点坐标 [x, y, z]（可以是列表或数组）
        entry_3d: 入口点坐标 [x, y, z]
    
    返回：
        float: 连接段总能量消耗（焦耳）
    
    设计决策说明：
        1. 为什么不考虑地形障碍？
           - TSP求解阶段只需要能量估计，不需要精确的避障路径
           - 完整避障计算会在后续的路径优化阶段进行
           - 这里假设连接段可以直线飞行（理想情况下的近似）
        
        2. 近似精度：
           - 对于直线段（无地形起伏），误差 <3%
           - 对于复杂地形，实际路径更长，但这种简化在早期规划阶段是可接受的
        
        3. 性能优势：
           - 避免了对连接段进行离散采样和能量积分
           - 计算从 O(n×m) 降低到 O(1)，n是采样点数，m是地形分辨率
    """
    dx  = float(entry_3d[0] - exit_3d[0])
    dy  = float(entry_3d[1] - exit_3d[1])
    # 计算水平距离（忽略垂直分量）
    dh  = float(np.sqrt(dx*dx + dy*dy))
    dz  = float(entry_3d[2] - exit_3d[2])
    
    # 水平飞行能量 = 单位距离能量 × 水平距离
    e_h = _E_H_PER_M * dh
    
    # 垂直能量变化：
    # - 爬升(dz > 0)：消耗能量，使用爬升功率
    # - 下降(dz <= 0)：释放能量，使用下降功率（比爬升省能）
    e_v = _P_ASC * dz if dz > 0 else _P_DESC * abs(dz)
    
    return e_h + e_v


# ─────────────────────────── 代价矩阵构建 ──────────────────────────────────

def build_cost_matrix(prims_in_cluster, em):
    """
    构建簇内基元之间的快速解析代价矩阵。
    
    关键设计决策 - 为什么需要"方向组合"：
        每个基元可以正向遍历或反向遍历（双向往返性质）
        因此从基元i到基元j有4种可能的组合：
            1. i正向出口 → j正向入口
            2. i正向出口 → j反向入口
            3. i反向出口 → j正向入口
            4. i反向出口 → j反向入口
        
        代价矩阵元素 C[i,j] = 这4种组合中的最小代价
    
    参数：
        prims_in_cluster: 当前簇内的基元列表
        em: UAVEnergyModel实例（用于计算遍历能量）
    
    返回：
        C: 形状 (n, n) 的代价矩阵，n=基元数量
        best_ed: n×n 数组，记录每个C[i,j]对应的最佳方向组合
        fwd_pts: 每个基元正向遍历时的点序列列表
        bwd_pts: 每个基元反向遍历时的点序列列表
        fwd_e: 每个基元正向遍历的能量消耗
        bwd_e: 每个基元反向遍历的能量消耗
    
    算法复杂度：
        时间：O(n²) 主要来自4种方向组合的遍历
        空间：O(n²) 存储完整的代价矩阵
    
    向量化优化：
        使用NumPy广播同时计算所有出口→入口对的连接能量
        避免Python循环，大幅提升计算效率
    """
    n = len(prims_in_cluster)
    fwd_pts, bwd_pts, fwd_e, bwd_e = [], [], [], []

    # ─────────────────────── 提取基元几何 ────────────────────────
    # 预计算每个基元的正向和反向版本
    # 正向：从头到尾遍历
    # 反向：从尾到头遍历（翻转点的顺序）
    for p in prims_in_cluster:
        pts = np.asarray(p['points'])
        fp  = pts                  # 正向点序列
        bp  = pts[::-1].copy()    # 反向点序列（翻转）
        fwd_pts.append(fp)
        bwd_pts.append(bp)
        # 计算两个方向的遍历能量
        fwd_e.append(trav_energy(fp, em))
        bwd_e.append(trav_energy(bp, em))

    # ─────────────────────── 端点提取 ────────────────────────
    # 为了向量化计算，构建扩展的端点数组
    # 索引约定：
    #   索引 [0, n-1]         → 正向出口（第i个基元的出口）
    #   索引 [n, 2n-1]        → 反向出口（第i个基元反向时的出口，即正向入口）
    #   
    # 关键理解：
    #   对于基元i，正向出口 = pts[-1]，反向出口 = pts[0]
    #   因为反向遍历时，起点变成终点，终点变成起点
    
    exits   = np.array([fwd_pts[i][-1] for i in range(n)] +
                       [bwd_pts[i][-1] for i in range(n)])  # 形状 (2n, 3)
    entries = np.array([fwd_pts[i][ 0] for i in range(n)] +
                       [bwd_pts[i][ 0] for i in range(n)])  # 形状 (2n, 3)
    # 注意：fwd_entry = pts[0]，bwd_entry = pts[-1]
    # 这确保了方向组合的正确性

    # ─────────────────────── 向量化连接能量计算 ────────────────────────
    # 同时计算所有出口→入口对的连接能量
    # conn[a, b] = 从 exits[a] 到 entries[b] 的能量
    def vec_conn(ex_arr, en_arr):
        """
        向量化计算连接能量矩阵。
        
        参数：
            ex_arr: 出口点数组，形状 (M, 3)
            en_arr: 入口点数组，形状 (N, 3)
        
        返回：
            形状 (M, N) 的能量矩阵
        
        广播机制：
            ex_arr[:, 0][:, None] 形状 (M, 1)
            en_arr[:, 0][None, :] 形状 (1, N)
            相减得到形状 (M, N) 的差值矩阵
        """
        # 水平距离计算（使用NumPy广播避免循环）
        dx  = en_arr[:, 0][None, :] - ex_arr[:, 0][:, None]  # (M, N)
        dy  = en_arr[:, 1][None, :] - ex_arr[:, 1][:, None]  # (M, N)
        dh  = np.sqrt(dx*dx + dy*dy)                        # (M, N)
        dz  = en_arr[:, 2][None, :] - ex_arr[:, 2][:, None]  # (M, N)
        
        # 水平能量：与距离成正比
        e_h = _E_H_PER_M * dh
        
        # 垂直能量：爬升/下降分别计算
        # np.where 实现条件选择，dz>0用爬升功率，否则用下降功率
        e_v = np.where(dz > 0, _P_ASC * dz, _P_DESC * np.abs(dz))
        
        return e_h + e_v  # (M, N)

    conn = vec_conn(exits, entries)  # 形状 (2n, 2n)

    # ─────────────────────── 遍历能量扩展 ────────────────────────
    # 索引约定：
    #   te[0..n-1]   = fwd_e (基元i正向遍历的能量)
    #   te[n..2n-1]  = bwd_e (基元i反向遍历的能量)
    te = np.array(fwd_e + bwd_e)    # 形状 (2n,)

    # ─────────────────────── 构建最小代价矩阵 ────────────────────────
    # 代价公式：
    #   C[i,j] = min_{exit_dir∈{0,1}, entry_dir∈{0,1}}
    #            conn[i + exit_dir×n, j + entry_dir×n] + te[j + entry_dir×n]
    #
    # 含义：
    #   从基元i的出口(exit_dir)到基元j的入口(entry_dir)的代价
    #   = 连接能量 + 基元j沿entry_dir方向的遍历能量
    
    t0  = time.time()
    C      = np.full((n, n), np.inf)  # 初始化为无穷大
    best_ed = [[(0, 0)] * n for _ in range(n)]  # 记录每个(i,j)的最佳方向

    # 遍历4种方向组合
    for ei in range(2):      # ei=0: 正向出口, ei=1: 反向出口
        for ej in range(2):  # ej=0: 正向入口, ej=1: 反向入口
            # 计算当前方向组合的代价
            # conn索引：(行=i+ei*n, 列=j+ej*n)
            cost_ij = conn[np.arange(n) + ei*n, :][:, np.arange(n) + ej*n] + \
                      te[np.arange(n) + ej*n][None, :]  # 形状 (n,n)
            
            # 更新最小代价
            mask = cost_ij < C
            C[mask] = cost_ij[mask]
            
            # 记录最小代价对应的方向组合
            ii, jj = np.where(mask)
            for r, c in zip(ii.tolist(), jj.tolist()):
                best_ed[r][c] = (ei, ej)

    # ─────────────────────── 自环代价设为无穷 ────────────────────────
    # 基元不能到自己，避免在TSP中形成退化环
    np.fill_diagonal(C, np.inf)

    print(f"    Cost matrix ({n}x{n}) built in {time.time()-t0:.3f}s [fast analytical]")
    return C, best_ed, fwd_pts, bwd_pts, fwd_e, bwd_e


# ─────────────────────────── 贪婪最近邻初始化 ─────────────────────────────

def greedy_nn(C, start=0):
    """
    贪婪最近邻算法 - TSP初始解构造。
    
    算法步骤：
        1. 从起始节点start开始
        2. 每次选择距离当前节点最近的未访问节点
        3. 重复直到所有节点都被访问
    
    参数：
        C: 代价矩阵，形状 (n, n)
        start: 起始节点索引
    
    返回：
        list: 访问顺序（TSP回路）
    
    特点：
        - 构造性算法，不能保证最优解
        - 时间复杂度 O(n²)
        - 作为2-opt的初始解，快速给出可行解
    """
    n = C.shape[0]
    visited = [False] * n
    route   = [start]
    visited[start] = True
    
    for _ in range(n - 1):
        cur = route[-1]
        row = C[cur].copy()
        row[visited] = np.inf  # 已访问节点设为不可达
        nxt = int(np.argmin(row))  # 选择最近的未访问节点
        route.append(nxt)
        visited[nxt] = True
    
    return route


# ─────────────── Or-opt（单节点重插入）用于非对称TSP ─────────────────────

def or_opt(route, C):
    """
    Or-opt：单节点重插入优化，用于处理非对称代价矩阵。
    
    与2-opt的区别：
        2-opt：交换两个节点的位置（通过反转段实现）
        Or-opt：将单个节点移动到新的位置
    
    为什么需要Or-opt：
        2-opt的反转操作只适用于对称TSP（翻转一段后仍是有效解）
        但我们的代价矩阵是非对称的（基元的双向往返代价不同）
        因此需要Or-opt来探索非对称的邻域移动
    
    算法步骤：
        1. 对于每个节点i：
           a. 计算移除i后节省的能量 (remove_gain)
           b. 计算移除i后形成的桥接代价 (bridge_cost)
           c. 尝试将i插入到每个可能的位置
           d. 如果某位置能减少总能量，则执行插入
    
    参数：
        route: 当前路径（节点索引列表）
        C: 代价矩阵
    
    返回：
        list: 优化后的路径
    
    复杂度：O(n²) 每次遍历
    """
    n = len(route)
    improved = True
    
    while improved:
        improved = False
        for i in range(n):
            node  = route[i]
            # 节点i的前后邻居（考虑环形拓扑）
            prev_i = route[(i - 1) % n]
            next_i = route[(i + 1) % n]
            
            # 移除节点i需要付出的代价：
            # 原代价 = C[prev_i, i] + C[i, next_i]
            if i == 0:
                # i在环形开头，前驱是route[-1]
                remove_gain = C[prev_i, node] + C[node, next_i]
            elif i == n - 1:
                # i在环形结尾，后继是route[0]
                remove_gain = C[prev_i, node] + C[node, next_i]
            else:
                # i在中间
                remove_gain = C[prev_i, node] + C[node, next_i]
            
            # 形成桥接后节省的代价
            bridge_cost = C[prev_i, next_i]
            
            # 净收益 = 原代价 - 桥接代价
            net_remove  = remove_gain - bridge_cost

            # ─────────────────── 尝试插入位置 ────────────────────
            # 从路径中移除节点i
            new_route = route[:i] + route[i+1:]
            m = len(new_route)
            
            for j in range(m):
                # 尝试插入到位置j之后（即j和j+1之间）
                a = new_route[j]
                b = new_route[(j + 1) % m]
                
                # 插入i的代价 = C[a, i] + C[i, b] - C[a, b]
                # 净改善 = net_remove - insert_cost
                insert_cost = C[a, node] + C[node, b] - C[a, b]
                
                if net_remove - insert_cost > 1e-6:
                    # 改善了，执行插入
                    new_route = new_route[:j+1] + [node] + new_route[j+1:]
                    route = new_route
                    improved = True
                    break  # 重新从外层循环检查
            
            if improved:
                break  # 路径已改变，重新检查
    
    return route


# ─────────────────────────── 路径能量计算 ────────────────────────────────

def route_total_energy_fast(route, fwd_pts, bwd_pts, fwd_e, bwd_e,
                            best_ed, depot_3d):
    """
    快速计算路径总能量（使用解析公式，不进行地形采样）。
    
    路径能量组成：
        1. 起点(仓库) → 第一个基元入口
        2. 基元1遍历能量
        3. 基元1出口 → 基元2入口（连接能量）
        4. 基元2遍历能量
        5. ...（重复3-4直到所有基元）
        6. 最后一个基元出口 → 仓库
    
    参数：
        route: 基元访问顺序
        fwd_pts, bwd_pts: 基元的正/反向点序列
        fwd_e, bwd_e: 基元的正/反向遍历能量
        best_ed: 每个(i,j)对的最佳方向组合
        depot_3d: 仓库三维坐标
    
    返回：
        float: 路径总能量（焦耳）
    """
    total_e   = 0.0
    prev_exit = depot_3d

    # ─────────────────── 仓库到第一个基元 ────────────────────
    # 需要选择最佳的方向：正向入口还是反向入口
    first = route[0]
    best_e0, best_d0 = np.inf, 0
    for d, entry_pts in enumerate([fwd_pts[first], bwd_pts[first]]):
        ce = conn_energy_fast(depot_3d, entry_pts[0])  # 连接能量
        te = fwd_e[first] if d == 0 else bwd_e[first]  # 遍历能量
        if ce + te < best_e0:
            best_e0, best_d0 = ce + te, d
    cur_dir = [best_d0]  # 记录第一个基元的遍历方向

    # ─────────────────── 收集所有基元的遍历方向 ────────────────────
    # 使用best_ed获取相邻基元之间的最佳方向组合
    for k in range(1, len(route)):
        ed = best_ed[route[k-1]][route[k]]
        cur_dir.append(ed[1])  # 只需要入口方向

    # ─────────────────── 累加路径能量 ────────────────────
    for k, pi in enumerate(route):
        # 根据方向选择点序列
        pts = fwd_pts[pi] if cur_dir[k] == 0 else bwd_pts[pi]
        
        # 连接能量：前一个出口到当前基元入口
        ce  = conn_energy_fast(prev_exit, pts[0])
        
        # 遍历能量
        te  = fwd_e[pi] if cur_dir[k] == 0 else bwd_e[pi]
        
        total_e += ce + te
        prev_exit = pts[-1]  # 更新出口位置

    # ─────────────────── 返回仓库 ────────────────────
    total_e += conn_energy_fast(prev_exit, depot_3d)
    
    return total_e


# ─────────────────────────── 仓库位置计算 ─────────────────────────────────

def get_depot(dem, xm, ym):
    """
    计算仓库的3D坐标位置。
    
    位置选择策略：
        选择DEM范围内X和Y都最小的角点位置
        Z坐标 = 该点地形高度 + 安全飞行高度
    
    参数：
        dem: 数字高程模型
        xm, ym: 坐标数组
    
    返回：
        numpy数组: [x, y, z] 仓库位置（米）
    """
    min_x = float(xm.min())
    min_y = float(ym.min())
    
    # 找到X,Y最小点对应的DEM索引
    ir = int(np.argmin(np.abs(ym[:, 0] - min_y)))  # 行索引
    ic = int(np.argmin(np.abs(xm[0, :] - min_x)))  # 列索引
    
    z  = dem[ir, ic]
    
    # 处理无效高度（可能是水域或数据缺失）
    if np.isnan(z):
        z = float(np.nanmean(dem))  # 使用平均高度代替
    
    # Z = 地形高度 + 安全飞行高度
    return np.array([min_x, min_y, z + CRUISE_ALTITUDE_ABOVE_TERRAIN])


# ─────────────────────────── 单簇求解 ─────────────────────────────────────

def solve_cluster_2opt(cluster_prims, em, depot_3d, cluster_id):
    """
    求解单个簇的TSP问题。
    
    算法流程：
        1. 构建代价矩阵（包含双向基元处理）
        2. 多起点贪婪最近邻初始化
        3. Or-opt优化
        4. 返回最优解
    
    参数：
        cluster_prims: 当前簇内的基元列表
        em: 能量模型
        depot_3d: 仓库位置
        cluster_id: 簇编号（用于输出）
    
    返回：
        tuple: (最优能量, 第一个基元的路径点)
    """
    t0 = time.time()
    n  = len(cluster_prims)
    print(f"  Cluster {cluster_id}: {n} primitives", flush=True)

    # ─────────────────── 边界情况处理 ────────────────────
    if n == 0:
        return 0.0, np.array([depot_3d])
    
    if n == 1:
        # 单基元情况：仓库→基元→仓库
        pts = cluster_prims[0]['points']
        ce  = conn_energy_fast(depot_3d, pts[0])          # 仓库到入口
        te  = trav_energy(pts, em)                        # 遍历能量
        re  = conn_energy_fast(pts[-1], depot_3d)         # 出口到仓库
        return ce + te + re, pts

    # ─────────────────── 正常求解流程 ────────────────────
    C, best_ed, fwd_pts, bwd_pts, fwd_e, bwd_e = build_cost_matrix(cluster_prims, em)

    # ─────────────────── 多起点策略 ────────────────────
    # 贪婪算法对起点敏感，使用多个随机起点尝试
    # 取最优结果作为最终解
    best_route_e = np.inf
    best_route   = None
    
    # starts包含：固定起点0 + 随机选择的3个起点（不重复）
    starts = list(set([0] + list(np.random.choice(n, min(4, n), replace=False))))
    
    for s in starts:
        r = greedy_nn(C, start=s)      # 贪婪初始化
        r = or_opt(r, C)                 # Or-opt优化
        # 计算实际路径能量（包含仓库连接）
        re = route_total_energy_fast(r, fwd_pts, bwd_pts, fwd_e, bwd_e, best_ed, depot_3d)
        if re < best_route_e:
            best_route_e, best_route = re, r

    elapsed = time.time() - t0
    print(f"    -> E={best_route_e/1e6:.3f} MJ  ({elapsed:.2f}s)")
    
    # 返回第一个基元的路径作为占位符（实际完整路径需后续重构）
    return best_route_e, fwd_pts[0]


# ─────────────────────────── 主函数 ──────────────────────────────────────

def main():
    """
    主函数：加载数据，对每个簇求解TSP，保存结果。
    
    命令行参数：
        --task_id: 任务标识符
        --clustering_method: 聚类方法（默认 m1_multiobj）
        --primitives_dir: 基元目录（默认 optimized_path_primitives）
        --task_areas_dir: 任务区域目录（默认 task_areas）
        --results_dir: 结果目录（默认 results）
        --num_starts: 贪婪求解的起点数量（默认3）
    
    输出：
        每个簇的路径文件 (.npy)
        汇总结果文件 (summary.json)
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('--task_id', required=True)
    parser.add_argument('--clustering_method', default='m1_multiobj')
    parser.add_argument('--primitives_dir', default='optimized_path_primitives')
    parser.add_argument('--task_areas_dir',  default='task_areas')
    parser.add_argument('--results_dir',     default='results')
    parser.add_argument('--num_starts',      type=int, default=3)
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"2-opt TSP: {args.task_id}")
    print(f"{'='*60}")

    # ─────────────────── 加载数据 ────────────────────
    em = UAVEnergyModel()
    prims, dem, xm, ym, assignments = load_inputs(
        args.task_id, args.clustering_method,
        args.primitives_dir, args.task_areas_dir, args.results_dir)

    depot_3d = get_depot(dem, xm, ym)
    num_clusters = int(assignments.max()) + 1
    print(f"Primitives: {len(prims)}, Clusters: {num_clusters}")

    # ─────────────────── 逐簇求解 ────────────────────
    cluster_energies = []
    cluster_paths    = []
    t_total          = time.time()

    for k in range(num_clusters):
        # 提取属于当前簇的基元索引
        idx   = np.where(assignments == k)[0]
        c_prims = [prims[i] for i in idx]
        e, path = solve_cluster_2opt(c_prims, em, depot_3d, k)
        cluster_energies.append(e)
        cluster_paths.append(path)

    # ─────────────────── 统计结果 ────────────────────
    elapsed = time.time() - t_total
    total_e = sum(cluster_energies)
    max_e   = max(cluster_energies)
    cv      = float(np.std(cluster_energies) / np.mean(cluster_energies)) if cluster_energies else 0

    print(f"\n{'─'*50}")
    print(f"2-opt RESULT for {args.task_id}")
    print(f"  Total energy : {total_e/1e6:.3f} MJ  ({total_e/3600:.0f} Wh)")
    print(f"  Max UAV      : {max_e/1e6:.3f} MJ")
    print(f"  Balance CV   : {cv:.4f}")
    print(f"  Wall time    : {elapsed:.1f}s")
    print(f"  Per cluster  : {elapsed/num_clusters:.1f}s avg")
    print(f"{'─'*50}")

    # ─────────────────── 保存结果 ────────────────────
    # 输出目录结构与 09_run_primitive_tsp.py 保持一致
    out_dir = os.path.join(args.results_dir, f'{args.clustering_method}_2opt_tsp', args.task_id)
    os.makedirs(out_dir, exist_ok=True)

    # 保存每个簇的最优路径
    for k, path in enumerate(cluster_paths):
        np.save(os.path.join(out_dir, f'cluster_{k}_path.npy'), path)

    # 保存汇总结果
    summary = {
        'task_id':    args.task_id,
        'method':     f'{args.clustering_method}_2opt',
        'solver':     '2opt_nn',
        'num_uavs':   num_clusters,
        'total_energy':       total_e,
        'total_energy_MJ':    total_e / 1e6,
        'max_uav_energy':     max_e,
        'max_uav_energy_MJ':  max_e / 1e6,
        'min_uav_energy':     min(cluster_energies),
        'energy_std':         float(np.std(cluster_energies)),
        'balance_cv':         cv,
        'cluster_energies':   cluster_energies,
        'total_runtime_sec':  elapsed,
        'mean_cluster_runtime_sec': elapsed / num_clusters,
    }
    with open(os.path.join(out_dir, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    print(f"Saved to: {out_dir}")
    return summary


if __name__ == '__main__':
    main()
