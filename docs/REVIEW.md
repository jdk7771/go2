# 项目技术审视与改进建议

> 审视基准：基于当前工作区全部源码与文档（含旧线 `terrain_friction_segment` / `trajopt_cpp` / `seg_trajopt_cpp` / `lift_leg_trajopt_cpp`，以及新线 `3d_ability`、`SupportGrid` 桥接与 `docs/planning.md`、`docs/foothold_planning.md`）。

---

## 1. 总体评价

项目正处于一次**方向非常正确的架构转型期**：从早期的「全局 2.5D 高斯 RBF + 双轮简化模型 + C++/Ipopt」逐步转向「多层有界分片二次曲面 + 3D 障碍 ESDF + 四轮足（M20）分层局部规划」。

当前工作中做得非常扎实的部分包括：

1. **用定量实验驱动地图选型**：`seg_trajopt_cpp/tests/compare_stair_maps.py` 清晰暴露了全局 RBF / 全局 B-spline 在台阶边缘的振铃误差（73–79 mm）与单值性缺陷，为转向「有界支撑面 + 拓扑过渡边 + 3D 障碍层」提供了直接依据。
2. **语义解耦清晰**：在 `3d_ability` 四轮局部规划中，将「下方可落地（`available`）」与「计划接触（`contact`）」解耦，支持跨多格点的单轮悬空摆动；同时在文档中明确标注输出为 `GEOMETRIC_CANDIDATE`，没有混淆几何可行性与动力学可行性。
3. **高工程质量的新增桥接模块**：`seg_trajopt_cpp` 新接入的 `HeightField` / `SupportGrid` / `SupportDomainConstraint`（含全局 Lipschitz 常数估计 + Chebyshev 导数界递归二分认证 + `check_support_grids.py` 内的 Ipopt 一阶导数自检与窄缝反例测试）是目前仓库里数学严谨性和测试完备度最高的模块。

但整体审视下来，项目当前同时存在 **架构双轨割裂**、**若干潜伏的确定性代码 Bug**、**四轮规划的核心几何/物理假设瓶颈** 以及 **通向真机/仿真闭环的工程断层**。下文按优先级逐项列出并给出改进建议。

---

## 2. 确定性代码 Bug 与数值隐患（高优先）

以下问题均为对照源码直接确认的实现错误或严重隐患：

### 2.1 `lift_leg_trajopt_cpp` 边界约束 Jacobian 严重错位（P0）
- **位置**：`lift_leg_trajopt_cpp/src/constraints/boundary_constraint_10var.cpp`（`eval_jac_g` 第 177–222 行 vs `getJacobianStructure` 第 264–289 行）
- **问题**：
  - `getJacobianStructure()` 中第 0–7 行（base 起终点 `x,y,z,yaw`）宽度均为 `n_coeff_`，第 10/13/16/19 行（左右轮起终点 `z`）的 `clz`/`crz` 块宽度为 `n_coeff_z_ = n_coeff_ * n_seg_z_`。
  - 但 `eval_jac_g()` 中第 1、2、4、5 行错写了 `n_coeff_z_` 长度的 `Phi0z_`/`Phi1z_`，而第 10、13、16、19 行反而错写了 `n_coeff_` 长度的 `Phi0_`/`Phi1_`。
  - 由于总元素数恰好一增一减抵消，程序不会越界崩溃，但**只要 `N_SEG_Z > 1`（即总爬升超过 20 cm 的任何多级台阶场景），第 1–19 行的全部稀疏 Jacobian 数值都会发生错行错列**，给 Ipopt 喂入完全错误的导数。
- **建议**：修正 `eval_jac_g()` 与 `getJacobianStructure()` 的逐行宽度一致，并仿照 `seg_trajopt_cpp/tests/check_support_grids.py` 接入 Ipopt `derivative_test first-order` 自动化测试。

### 2.2 `lift_leg_trajopt_cpp` 轨迹范围约束变量索引错位（P0）
- **位置**：`lift_leg_trajopt_cpp/src/constraints/trajectory_bounds_constraint_8var.cpp`（第 10–15 行）
- **问题**：
  - 直接沿用了 8 变量偏移 `idx_crx_ = 6 * n_coeff_`、`idx_cry_ = 7 * n_coeff_`，忽略了 10 变量布局中插在 `cly` 与 `crx` 之间的 `clz`（长度 `N_SEG_Z * n_coeff`）。
  - 导致 `N_SEG_Z == 1` 时用 `[xmin, xmax]` 错约束了左轮高度 `clz`、用 `[ymin, ymax]` 错约束了 `crx`，而 **`cry` 完全不受约束**；`N_SEG_Z >= 2` 时左右轮右半侧 `crx/cry` 全部漏控，反而把 `clz` 当成平面坐标限幅。
- **建议**：将 `n_seg_z` 传入该约束，按 `idx_crx_ = 6 * n_coeff_ + n_coeff_z_` 修正偏移（或改名为 `TrajectoryBoundsConstraint10Var` 以免与 8 变量版混淆）。

### 2.3 `trajopt_cpp` 防交叉约束 Jacobian 计算错误（P1）
- **位置**：`trajopt_cpp/src/constraints/anti_crossing_constraint.cpp`（第 129–137 行）
- **问题**：
  - 约束定义为 $g = ((p_l - p_b) - (p_r - p_b)) \cdot u_{\text{lat}} = (p_l - p_r) \cdot u_{\text{lat}}$，基座位置 $p_b$ 已经抵消，$\partial g/\partial c_{bx} = 0$、$\partial g/\partial c_{by} = 0$。
  - 代码却写入了 `-u_lat_x * Phi_row[j]` 和 `-u_lat_y * Phi_row[j]`（遗漏了 `-yR_base` 贡献的正号项）。
- **建议**：将 `cbx`/`cby` 的偏导置零，甚至直接从稀疏结构中移除这两个无关变量块。

### 2.4 `trajopt_cpp` 离地惩罚目标函数值与梯度不自洽（P1）
- **位置**：`trajopt_cpp/src/objectives/wheel_airborne_penalty_objective.cpp`（第 77–78 行 vs 第 126–127 行）
- **问题**：`eval_f()` 计算 `smoothPos(Zl - Hl - threshold_)`，而 `eval_grad_f()` 漏减了 `threshold_`，直接算了 `smoothPos(Zl - Hl)`。当轮子离地处于 $(0, 0.05]\text{ m}$ 时，目标值为 0 但梯度非零，会误导 Ipopt 线搜索。
- **建议**：在 `eval_grad_f()` 补上 `- threshold_`。

### 2.5 `seg_trajopt_cpp` 旧 RBF 模式的可滚动硬约束实际失效（P1）
- **位置**：`seg_trajopt_cpp/main.cpp`（第 151–152 行）与 `rollable_region_constraint.cpp`（第 48、106 行）
- **问题**：约束形式为 `threshold - S(x,y) <= buffer`，默认 `threshold = 0.1`、`buffer = 0.1`，等价于 $S(x,y) \ge 0$。由于标签本身在 $[0, 1]$ 内，该硬约束恒成立，完全不阻止轨迹进入 `label = 0`（需抬腿）区域。
- **建议**：明确设计意图——若需排除 `label = 0`，应将 `threshold - buffer` 设为严格正值（如 `0.5` 以上）；若该旧 RBF 路径即将退役，应在文档中明确标为 deprecated。

### 2.6 `seg_trajopt_cpp` / `lift_leg_trajopt_cpp` 偏航角初值未做 `unwrap`（P1）
- **位置**：`seg_trajopt_cpp/main.cpp`（第 237 行）、`lift_leg_trajopt_cpp/main.cpp`（第 267 行）
- **问题**：直接用 `std::atan2(dy, dx)` 生成 `psi_wp[i]` 后做 Chebyshev 最小二乘拟合。一旦路径航向跨越 $\pm\pi$（例如沿 $-x$ 方向行驶并有轻微波动），`psi_wp` 会在 $+\pi$ 与 $-\pi$ 之间跳变 $2\pi$，拟合出的多项式初值会出现剧烈振荡或原地转圈。
- **建议**：像 `3d_ability/src/quadric_map/trajectory.py` 一样，在拟合前对 `psi_wp` 执行连续角度展开（unwrap）。

### 2.7 `export_support_grid.py` 对实测点云中相同 XY 多点的容错不足（P1）
- **位置**：`seg_trajopt_cpp/scripts/export_support_grid.py`（第 70–73 行）
- **问题**：`if len(np.unique(xy, axis=0)) != len(xy): raise ValueError(...)`。实测 LiDAR 点云（或定点量化后的点云）在同一个支撑面片内极易出现 XY 相同而 Z 差几毫米的点，直接抛异常会导致该可用支撑面整块被判定为 `unavailable`。
- **建议**：对相同 XY 且 Z 极差在噪声容限内的点按均值/中位数聚合，仅在 Z 差显著超过阈值（真正垂面/双层误并）时拒绝。

### 2.8 若干历史遗留工程问题（P2）
- **硬编码绝对路径与阻塞弹窗**：`rrt_star_main.cpp`、`terrain_friction_segment/src/main.cpp`、`trajopt_cpp/main.cpp`、`terrain_visualizer.cpp` 中仍有 `/home/yizhe/trajopt/...` 路径，且默认调用弹窗可视化阻塞批量运行。
- **力相关导数省略**：`trajopt_cpp` 的 `NormalForceUpperBoundConstraint`、`FrictionConeObjective`、`ContactStiffnessObjective` 均将地形法向对轮位置的导数置 0，在陡坡或高曲率地形上会导致 Ipopt 局部不可行或收敛缓慢。
- **`rrt_star_region` 重连不更新子树代价**：`rewire` 更新父节点后未递归刷新后代累计代价，且重连半径固定。

---

## 3. 架构与路线层面的核心问题

### 3.1 双轨并行与机器人模型割裂
目前仓库同时维护着两套彼此无法直接对接的体系：

| 维度 | 旧 C++/Ipopt 体系 (`trajopt_cpp` / `seg_*` / `lift_*`) | 新 Python 体系 (`3d_ability`) |
|---|---|---|
| 机器人模型 | **2 轮**（`CLEAR_Z = 0.8 m`，`WHEELS_NOMINAL = 0.5 m`） | **4 轮足 M20**（`nominal_height = 0.4 m`，`wheel_xy = [±0.314, ±0.227]`） |
| 地形表示 | 全局 2.5D RBF（仅 `seg_trajopt_cpp` 刚接入 `SupportGrid`） | 多层有界分片二次曲面 + 拓扑 Portal + 4 cm 障碍 ESDF |
| 规划形态 | 单段优化、无多段调度与拼接 | 帧内四轮 A* + 局部单轮接触搜索 + 分段 B 样条 |
| 动力学/力 | 仅 `trajopt_cpp` 有准静态软力平衡；`seg`/`lift` 无完整动力学 | 纯几何候选（`GEOMETRIC_CANDIDATE`），无时间与力 |

**问题在于**：虽然最近把 `3d_ability` 的 `SupportGrid` 接进了 `seg_trajopt_cpp`，验证了“有界支撑面 + 连续轨迹优化”的可行性，但 **`seg_trajopt_cpp` 仍是两轮模型**，无法直接承接 `3d_ability/scripts/plan_route.py` 产出的 `five_point_v1` 四轮规划结果。如果不尽早明确主线收口策略，两边各自迭代只会增加维护负担。

### 3.2 文档主线叙事不同步
- 根目录 `README.md`、`AGENTS.md`、`docs/ARCHITECTURE.md`、`docs/HANDOFF.md` 仍以“RBF JSON → CUDA 分区 → RRT* → 双轮 C++”作为主流程描述；
- 而实际最新推进集中在 `3d_ability/`、`docs/planning.md`、`docs/foothold_planning.md` 和 `SupportGrid` 桥接；
- `docs/todo.md` 仍为 9 行草稿。建议统一一份顶层架构路线图，明确哪些旧目录进入维护/归档态、哪些模块是当前主线。

---

## 4. 新主线（`3d_ability` 建图 + 四轮规划 + `SupportGrid`）的深层问题与改进方向

### 4.1 为什么 6 份真实/采样 PCD 目前仅通过 2 份？
`docs/planning.md` 指出按同一规则测试 6 份 PCD 仅 `hill.pcd` 和 `quick.pcd` 通过，`desert / forest / mountain / vocano` 失败。`docs/foothold_planning.md` 已经正确定位到**固定标称轮位过严**，但结合源码还能看到另外两个重要限制：

1. **机身强制水平假设（零 Roll / Pitch）**：
   - `stance.py` 中 `footprint()` 和 `body_options()` 将机身完全固定为水平姿态（仅搜索 `(x, y, yaw)` + `z`）。
   - 在 `mountain.pcd`、`vocano.pcd` 或较大斜坡上，前后/左右轮高差很容易逼近甚至超出水平机身允许的 `[min_body_height, max_body_height]`（0.22–0.52 m）交集，同时水平包络盒子在斜坡上更容易与坡面发生“虚报碰撞”。
   - 事实上 `3d_ability` 的 `q_geo` 已经基于四轮拟合支撑面法向计算姿态，建议在 `stance.py` 中引入**由四轮支撑点平面决定的名义 pitch/roll**（或至少允许小幅俯仰/横滚随坡适配）。
2. **`Atlas` 默认从全图最低支撑层建连通分量 & `contacts()` 全局取最低面**：
   - `stance.py`（第 98–108 行）在未指定 `seed_layer` 时默认选择 `min(usable, key=lambda p: p.origin[2])` 作为种子层扩展连通分量；
   - `contacts()`（第 146–147 行）在同一 XY 存在多层支撑时始终取最低 `z`。
   - 如果真实点云（如 `forest / mountain`）在窗底存在一块孤立低矮面片或噪点层，或者起终点位于较高层且与最低层无 Portal 连通，整张图会直接判无解。
   - **建议**：改为按**起点（或起终点共同所在）支撑层**初始化连通分量，并在 `contacts()` 中支持按目标/当前 `layer_id` 优先查询，而不是全局无条件取最低 `z`。

### 4.2 轮足非完整约束（侧滑）与运动学近似
1. **缺少轮向滚动约束**：
   - `route.py` 允许 8 邻域平移（含侧向平移）与原地转向，且 `trajectory.py` 对 `(x, y, yaw)` 独立做三次 B 样条插值。
   - 对于轮足机器人，轮子滚动方向受轮轴朝向约束（除非具备全向舵轮或依靠步态横向迈步），纯插值容易产生较大的横向滑动速度。`foothold_planning.md` 结尾也提到了这一点，建议在滚动段边代价与样条复检中加入**轮端速度与航向夹角（侧滑角）约束**。
2. **用球体腿长（`reach = 0.54 m`）替代真实逆运动学（IK）与自碰撞**：
   - 当前 `stance.py` 仅用 `sqrt(reach^2 - lateral^2)` 近似单腿可达空间，未检查真实 M20 髋/大腿/小腿关节限位、奇异位形与膝盖/大腿碰撞。
   - 随着下一步做 `foothold_planning.md` 中的独立落足域采样（如半径 8 cm 试探），如果仍用球近似，选出的候选点在真实腿部运动学下可能不可达。**尽早接入 M20 解析 IK + 关节限位校验**，比在球近似上继续精调启发式参数更有价值。

### 4.3 `ContactSearch` 与摆动腿建模的改进空间
1. **三轮支撑稳定性未考虑坡度与动力学**：
   - `contact_search.py` 的 `support_margin()` 在水平 XY 投影中检查机身中心到支撑三角形三边距离 ≥ 1.5 cm，未包含坡度下的重心偏移（尤其引入 pitch/roll 后）、惯性力或单轮摩擦锥限制。在平地/水平台阶上可用，在斜坡跨障时风险较高。
2. **平顶门形摆动轨迹在受限净空下过于保守**：
   - 当前摆轮先垂直抬升到 `top[w] = max(z0, z1) + crest + swing_clearance`，水平移动全程保持该最高高度，再垂直下降。在矮梁下方（如 `low_beam_042` 叠加台阶/凸起）时，容易触发不必要的顶碰或腿长超限；且上升/下降两段仅依赖 2 cm 离散点检测，未对摆动包络做连续扫掠检查。可改为分段抛物线/样条抬腿剖面，并根据障碍位置局部抬高。
3. **跨格点移重过程中的支撑轮连续性**：
   - `ContactSearch` 在移重和跨格点期间，对未换层的轮子允许沿 `nominal[s]` 滚动，但移重引起的 `q[:2]` 变化与站间推进耦合后，建议在 `_validate()` 中补充检查接触轮在移重瞬间的位移连续性，避免出现“支撑轮原地跳变”。

### 4.4 `SupportGrid` + 连续优化层的平滑性与扩展性
1. **双线性插值在格点线处的 $C^0$ 非光滑性**：
   - `SupportGrid::interpolate()` 是双线性插值，梯度在网格线处跳跃；支撑域外使用最近邻高度延拓，外推区梯度为 0 且在 Voronoi 脊线不连续。
   - 虽然 `check_support_grids.py` 避开格点通过了导数测试，但在复杂轨迹上 Ipopt 的 L-BFGS 跨格点时容易出现步长缩短或迭代次数上升。
   - **建议**：平面面片直接解析求值；曲面面片在有效域内直接保存样条系数（或在格点上做双三次插值），使高度与梯度达到 $C^1/C^2$ 光滑。
2. **`SupportDomainConstraint::coversTrajectory()` 的递归复杂度防护**：
   - 当前利用 Chebyshev 导数界 $|dT_k(2s-1)/ds| \le 2k^2$ 做深度上限 20 的二分验证，数学上非常严谨；但当最优轨迹紧贴安全边界（`margin` 略大于 0，例如 `1e-4 m`）时，多个区间可能同时递归到很深，最坏耗时呈指数增长。
   - **建议**：增加最大区间评估节点上限（超预算则直接判未认证），并用导数多项式系数的紧致界替代粗放的 $2k^2$ 放缩。
3. **多支撑面导出与可视化不完整**：
   - `seg_trajopt_cpp/main.cpp` 在 `--support-grids` 模式下 `writeTerrainGrid()` 只写出 `grids[0]`，当左/右轮在不同支撑面时，结果图看不到轮子对应的支撑面。

### 4.5 实时性预算风险
- 当前 `3d_ability` 在纯 Python 下：单帧预计算 66–106 ms，单次规划 8–68 ms（尚不含点云建图与 IO）。
- 一旦进入 `docs/foothold_planning.md` 的条件落足域搜索（每腿 25 个候选），即便做剪枝，纯 Python 在线搜索也很可能超出 100 ms（10 Hz）控制重规划周期。
- **建议**：
  1. **惰性采样策略**：默认先查标称落点；仅当某轮边界裕度不足、碰撞或三轮支撑裕度不够时，才对该受限轮触发局部条件候选采样（与 `desert.pcd` 的实际需求高度吻合，能把 90% 以上格点的开销降回标称查询）。
  2. **热点下沉 C++**：仿照已有的 `3d_ability/src/quadric_map/accel/fast_kernels.cpp`，把高频批量查询（`contacts`、三轮支撑裕度、条件落足筛选）下沉到 C++ 扩展。

### 4.6 从“几何候选”到“可执行轨迹”的闭环缺口
目前无论旧线还是新线，都停留在**几何路径**层，缺少通往 M20 真机/仿真的最后三公里：
1. **时间参数化**：尚无基于速度、加速度、轮速与摆腿周期的时间分配（所有 `s` 或样本编号均非物理时间）。
2. **四轮连续轨迹优化器**：当前 `seg_trajopt_cpp` 是 2 轮版，`3d_ability` 是分段三次 B 样条；二者尚未合并成面向四轮足的固定模式内平滑/动力学优化器。
3. **仿真闭环标定**：`Limits` 中的 17 个阈值（如 `margin=2.5 cm`、`step=17 cm`、`reach=54 cm`、`tripod_margin=1.5 cm`）均为原型经验值。在投入复杂 RL 成功率预测器之前，先在物理仿真（如 Isaac/MuJoCo）里跑通 M20 对 `five_point_v1` 的跟踪回放，标定真实失败原因（滑移、关节限位、足端误差还是碰撞），收益最高。

---

## 5. 推荐改进路线图（按优先级排序）

### 第一阶段（短期 P0：止血与对齐，1–3 天）
1. **明确主线与归档边界**：确认以 `3d_ability`（多层有界分片地图 + M20 四轮规划）为主线；对旧双轮 RBF 代码决定“修 bug 保留对照”还是“冻结归档”，避免重复投入。
2. **修复已定位的确定性 Bug**（若仍使用对应模块）：
   - 修复 `lift_leg_trajopt_cpp` 的 `BoundaryConstraint10Var::eval_jac_g` 错位和 `TrajectoryBoundsConstraint8Var` 索引错位，并补齐 Ipopt `derivative_test` 回归测试；
   - 修复 `trajopt_cpp` 的 `AntiCrossingConstraint` 与 `WheelAirbornePenaltyObjective` 导数错误；
   - 修复 `seg_trajopt_cpp` / `lift_leg_trajopt_cpp` 的 `psi_wp` 角度 unwrap，以及 `export_support_grid.py` 同 XY 点云去重聚合；
   - 给 `SupportDomainConstraint::coversTrajectory()` 增加节点访问预算保护。

### 第二阶段（中期 P1：打通复杂点云与四轮运动学，1–2 周）
1. **攻克 PCD 通过率瓶颈（按 `desert -> mountain -> forest -> vocano` 推进）**：
   - 将 `Atlas` 的种子层改为按起点/起终点连通分量选择，修复多层查询永远取最低面的假设；
   - 实现 `docs/foothold_planning.md` 中的**惰性条件落足域采样**（先单轮局部调整、再移重、必要时多轮联合），在 `desert.pcd` 上实现零手工干预自动通过；
   - 为 `stance.py` 引入基于四轮支撑面的 **pitch/roll 机身姿态适配**，解决斜坡/山地高度交集为空和机身虚报碰撞问题。
2. **接入 M20 真实单腿 IK 与轮向侧滑检查**：
   - 用真实腿部 IK + 关节限位替换（或嵌套校验）`reach = 0.54 m` 球近似；
   - 在滚动边和样条复检中加入轮向侧滑角指标，评估是否需要限制侧移/原地转向。

### 第三阶段（长期 P2：优化器合流与仿真/RL 闭环）
1. **将四轮轨迹接入连续优化与时间参数化**：
   - 把 `SupportGrid` / `SupportDomainConstraint` 的优秀架构升级到 **四轮足（base 6D 或 xyz+rpy + 4 轮）**，对 `3d_ability` 产出的每个固定接触模式段做连续平滑、动力学/准静态摩擦约束与时间分配，并实现段间 $C^1$ 连续拼接。
2. **建立仿真验证闭环与数据驱动代价**：
   - 在仿真中批量回放 `five_point_v1`（及优化后轨迹），量化标定 `Limits` 阈值；
   - 收集边级执行成功率数据，再接入 `Planner(..., success_probability=fn)`，形成“几何硬约束保底 + 策略成功率引导选路”的完整闭环。
