# seg_trajopt_cpp：第一段 Rollable 路径轨迹优化

## 1. 路径参数与基函数

- 归一化路径参数 `s ∈ [0,1]`，在 `N_SAMPLE` 个均匀采样点上施加约束与目标。  
- 每一标量轨迹表示为  
`q(s) = sum_{k=0}^{N_COEFF-1} c_k * T_k(2s-1)`  
其中 `T_k` 为第一类切比雪夫多项式，自变量 `x = 2s-1 ∈ [-1,1]`。  
- 实现上通过 `BasisFunction::computeBasisMatrix` 与 `SegTrajOptNLP` 中存储的布局一致。

当前默认：`N_COEFF = 5`，`N_SAMPLE = 15`。

---

## 2. 决策变量（8 × N_COEFF 维）

向量 `x` 按块排列：

1. `cbx`, `cby`, `cbz`：基座位置 `(x_b, y_b, z_b)` 的系数
2. `cpsi`：偏航 `psi` 的系数
3. `clx`, `cly`：左轮接触点水平位置 `(x_l, y_l)` 的系数
4. `crx`, `cry`：右轮接触点水平位置 `(x_r, y_r)` 的系数

**轮地接触点高度**由所选支撑面给定：`z_l = h(x_l, y_l)`，`z_r = h(x_r, y_r)`。

---

## 3. 初始猜测

1. 从 `waypoints_segmented.txt` 读取第一段 rollable 的 `(x,y)`。
2. `z_b = h(x,y) + CLEAR_Z`（默认 `CLEAR_Z = 0.8`）。
3. `psi` 由相邻 waypoint 差分方向得到：`atan2(dy, dx)`。
4. 左右轮：在垂直于前进方向的两侧偏移 `WHEELS_NOMINAL/2`（默认轮距名义 0.5 m）。
5. 对每个分量在 waypoints 上做**最小二乘**拟合切比雪夫系数（与优化用同一基矩阵）。

---

## 4. 目标函数

1. **InitialGuessProximity**
  `J_1 = w_x0 * ||x - x0||^2`  
   `w_x0 = 1e-2`（`x0` 为上一节系数向量）。
2. **BaseHeightStability**
  在采样点 `s_i`：  
   `e_i = z_b(s_i) - h(x_b(s_i), y_b(s_i)) - CLEAR_Z`  
   `J_2 = w_h * sum_i e_i^2`，`w_h = 2 / N_SAMPLE`。
3. **YawPathAlignment**（来自 `trajopt_cpp`）
  用 `(x_b,y_b)` 的离散切向与 `psi` 对齐，惩罚 `(1 - cos_alignment)^2` 的加权和，权重 `w_yaw = 10 / N_SAMPLE`。  
   注：该目标内部用 `Polynomial::vandermonde` 与主问题切比雪夫基混用时，仅作**近似一致**；若需严格同一基，需在源码中改为 Chebyshev 基矩阵。

**总目标**：`J = J_1 + J_2 + J_3`（各模块梯度相加，由 Ipopt 求和）。

---

## 5. 硬约束

### 1 BoundaryConstraint8Var（16 维，区间形式）

在 `s=0` 与 `s=1` 上：

- 基座：`x_b,y_b,z_b,psi` 与由端点 waypoint 与 `CLEAR_Z`、地形决定的期望值之差，限制在容差内（基座位置/偏航 `1e-3`，轮端 `(x,y)` 几何 `5e-2`）。  
- 轮心 `(x_l,y_l)`、`(x_r,y_r)` 与由基座、`psi` 及 `WHEELS_NOMINAL` 推出的几何目标之差，同上轮端容差。

`z` 端点目标为 `h(x_endpoint, y_endpoint) + CLEAR_Z`。

### 2 TrajectoryBoundsConstraint8Var

所有采样点的基座和轮端 XY 都受矩形边界约束。RBF 模式使用中心包围盒加 `TERRAIN_MARGIN`，观测栅格模式使用三个输入网格的联合包围盒，并单独检查各自有效域。

### 3 CoefficientNormConstraint（1 维）

`g = (1 / n_vars) * sum_k x_k^2 <= COEFF_NORM_MAX^2`  

默认 `COEFF_NORM_MAX = 10000`，`n_vars = 8 * N_COEFF`。

### 4 RollableRegionConstraint（若成功读取分割文件）

在采样点上对分割标签 `ell(x,y)`（双线性插值）施加：  
`ell >= threshold - buffer`（默认 `threshold = buffer = 0.1`）。  
默认 **基座 + 左右轮** 均约束（`ROLLABLE_INCLUDE_WHEELS = true`）。

### 5 WheelBaseDistanceTerrainConstraint

对每个采样点、左右两侧：

`d^2 = ||p_b - p_w||^2`（含 `z`，轮用 `h(x_w,y_w)`）  

`WHEEL_BASE_MIN^2 <= d^2 <= WHEEL_BASE_MAX^2`  

默认 `0.2 <= d <= 1.2`（米）。

### 6 WheelsDistanceTerrainConstraint

`d_{lr}^2 = ||p_r - p_l||^2`（含 `z_l, z_r` 由地形）  

`WHEELS_MIN^2 <= d_{lr}^2 <= WHEELS_MAX^2`  

默认 `sqrt(0.1) <= d_{lr} <= 1.0`（即平方在 `[0.1, 1]`）。

## 6. 按观测支撑面求解滚动段

默认命令继续读取 `data_dir/rbf.json`。新增的 `--support-grids BASE LEFT RIGHT` 显式指定基座高度参考面、左轮接触面、右轮接触面；三个参数可以指向同一文件。一个文件只描述一张固定的、能在世界 XY 平面上单值投影的支撑面。一段求解内不切层。基座投影也要求在其参考面有效域内，因此本模式适用于有连续基座参考面的滚动段。

从仓库根目录运行，以下相对路径假定两个工程同级。导出器使用 NumPy、SciPy 和 `3d_ability` 的 Python 建图后端。先用世界坐标（米）给出建图窗口中心、列出候选支撑面的 ID，再选择对应面片。点云、窗口、视点和建图配置需一致。

```bash
export PYTHONPATH="../3d_ability/src${PYTHONPATH:+:$PYTHONPATH}"
python3 seg_trajopt_cpp/scripts/export_support_grid.py scan.pcd --center 0 0 0.3
python3 seg_trajopt_cpp/scripts/export_support_grid.py scan.pcd --center 0 0 0.3 \
  --patch 0 --output ground.grid --resolution 0.04 --max-edge 0.08 --mu 0.3

./seg_trajopt_cpp/build/seg_trajopt_cpp data_dir new_results \
  --support-grids ground.grid ground.grid ground.grid
```

也可以一次导出整帧地图。单层与多层使用相同的文件结构。

```bash
python3 seg_trajopt_cpp/scripts/export_support_grid.py scan.pcd --center 0 0 0.3 \
  --map-dir scan-map --height-model auto --resolution 0.04 --max-edge 0.08 --mu 0.3
```

`scan-map/map.json` 记录本帧世界坐标窗口、面片与层 ID、角色、拟合误差、支撑置信度、射线验证标志及相邻面片间的候选过渡。每个可用支撑面对应一个 `support-ID.grid`，不可生成网格的候选面保留原因。候选过渡记录两侧端点、落差、间隙及净空，净空无有限观测值时为 JSON null。ID 仅在这一帧内有效。`obstacles.npz` 保存世界轴对齐体素的首节点中心、分辨率、占据掩码、障碍有符号距离场及观测 log-odds，数组索引为 x、y、z。三维避障与跨阶调度可以读取这些数据；当前滚动求解器消费选定的三个支撑栅格。

`geometry.npz` 保留建图窗口内的体素质心、每个体素的点数、所有面片的点索引和局部有效域有符号距离（索引顺序为 u、v）。`map.json` 中每个面片的 `chart` 给出局部坐标轴、域原点、分辨率、观测边界、数组键及上游拟合系数。用 `w = a + bu + cv + du² + euv + fv²` 和 `p_world = origin + frame @ [u, v, w]` 可以恢复几何，包括未通过滚动筛选的面片。绘图时三个视图共用世界坐标范围与高度色标。中图是上游分片几何，右图是对应轮地查询模型的正裕量节点。

```bash
python3 seg_trajopt_cpp/scripts/plot_support_map.py scan-map comparison.png
```

默认 `--height-model auto` 对通过原建图器残差阈值的平面采用面片平面高度。其他面片比较局部三次张量积 B 样条与观测线性插值，在固定留出的 20% 点上检验 P95 高度残差。至少有 20 个可比较的留出点，且样条误差低于插值误差并满足建图器的 `split_p95` 阈值时，才用全片观测重拟合样条。其余情况使用观测插值。也可指定 `--height-model observed` 或 `spline --knot-spacing 0.18` 做对照；结点间距单位为米。平滑结果与局部观测不一致的节点会被剔除。最终 NLP 查询的是导出栅格的双线性高度与梯度。

- `--patch 0` 和参数数值是示例；按点云覆盖、采样间距及地面摩擦选择。可通过 `--viewpoint X Y Z` 传入已知传感器原点。高度样本取自该面片的观测点（体素质心）。在 XY 上三角剖分并插值到规则网格，剔除过长边和超出上游面片有效域的采样点。仅保留四角都有支撑且双线性高度的最大坡度满足 `||∇h|| ≤ μ` 的单元，有效域在边缘再保守收缩。小于采样分辨率的几何细节仍可能丢失。
- 新文件首行为 `SUPPORT_GRID_V1 nx ny x0 y0 spacing`，后续每行是节点的高度和有效域裕量（米）。节点按 y 行、x 列递增，从世界坐标 `(x0,y0)` 开始。边框裕量为负。域外的有限高度仅供求解器试探，正裕量才可作为最终支撑。双线性插值在网格线处使用单侧导数。
- `data_dir` 提供同一世界坐标系下的 `waypoints_segmented.txt`，照常选取首段标签 1。此模式使用各面的有效域与坡度筛选，不读取旧二维 RBF 分区。NLP 使用采样点处的域约束，导出最终轨迹前按 Chebyshev 导数上界递归检查整个区间；若无法确认正裕量，返回失败。机身三维净空、动力学可行性及跨面切换仍需单独处理。
- `terrain_grid.txt` 展示基座参考面，其有效域外为 NaN。左右轮输出的 z 分别来自各自支撑面。`initial_trajectory.txt` 是初值，`final_trajectory.txt` 是本次求解和域检查都成功后的结果；运行比较请使用各自的输出目录。

可用含噪楼梯和弯坡验证建图，并对不同左右支撑面及缺测条带运行有限差分与端到端回归：

```bash
python3 seg_trajopt_cpp/tests/check_support_grids.py seg_trajopt_cpp/build/seg_trajopt_cpp
python3 seg_trajopt_cpp/tests/compare_stair_maps.py --seed 42 --figure stair-comparison.png
python3 seg_trajopt_cpp/tests/compare_spline_normals.py --seed 42 --figure spline-normals.png
```
