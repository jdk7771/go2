# 从点云到 M20 路线：FSGP、曲面分层与三维机身规划

对应 `go2` 仓库的 `3DPlanner` 分支，源码版本 `4adf458`。下文的长度单位为米，点云采用重力对齐的世界坐标，(x, y) 表示水平位置，z 表示高度。

## 1. 三个入口怎样关联

**仓库内已经打通的主线是“点云 → 局部二次曲面 → 多层图 → M20 四轮支撑与机身姿态检查 → 路线”。** 这条链在 `fsgp_bgk_repro` 内运行。目录下还保留了 FSGP-BGK 论文算法的单层地图复现。`m20_3d_planner` 则从点云独立求解六自由度机身轨迹。两套规划器都使用 M20 几何，但当前分层 A* 的调用链止于自身的姿态检查和结果导出。将分层路线送入连续机身优化器属于后续联合规划设计。[默认入口](fsgp_bgk_repro/surface_astar.py#L631) · [分层主流程](fsgp_bgk_repro/layer_projection_planner.py#L502) · [机身规划入口](m20_3d_planner/__main__.py#L7) · [联合规划设计](docs/multilayer-planning-directions.md)

```mermaid
flowchart TD
    P["输入类型：重力对齐的 XYZ 点云"]
    P --> G["FSGP-BGK：稀疏 GP 高度预测与历史代价融合"]
    G --> GM["单层栅格：高度、方差、通行代价"]
    P --> Q["局部二次曲面拟合与凸包导出"]
    Q --> L["曲面查询、连续区域和边界入口"]
    L --> A["分层 A*：位置、朝向、中心曲面片"]
    M["M20 模型：轮端运动学、机身、质心"] --> A
    A --> V["滚动段采样验证，跨层段记录端点"]
    V --> O["路线、接触帧、跨层事件和审计"]
    P --> B["m20_3d_planner：连续机身位姿求解"]
    B --> T["整段机身轨迹或滚动规划的已检查前缀"]
```

图中点云表示各实验接受的输入类型。三个入口可以使用不同场景文件。要追踪当前多层规划，代码阅读顺序是 `export_scene → SurfaceMap → LayerGraph → run_scene → search_projection → validate_projection → audit_scene`。

## 2. 点云怎样变成地图

### 2.1 FSGP-BGK 的单层栅格

`TraversabilityMapper` 在默认 5 m × 5 m 局部窗口内，以 0.2 m 分辨率生成查询格。对每个点取 3D 近邻，用协方差最小特征值占比估计曲率，用邻域平均绝对高差描述起伏。保留特征点与其余点的体素代表，再采样到默认最多 125 个诱导点。稀疏 GP 以 `(x, y, 曲率, 起伏)` 预测一个地形高度、后验方差及水平梯度。[点特征与 GP](fsgp_bgk_repro/core.py#L74) · [单帧评估](fsgp_bgk_repro/core.py#L230)

单帧代价由曲率、起伏和梯度模长加权得到。最近观测距离和预测方差决定哪些格子具有观测支持。跨帧处理按世界栅格 ID 融合，旧代价的权重为 `exp(-decay_rate × Δt) / (旧方差 + ε)`，最后在已知区域做归一化平滑。CLI 的 `map` 对一帧调用一次 `assess` 和 `fuse`，导出 `map.npz`。这个产物每格只有一个预测高度；多层规划从下面的曲面文件读取几何。[历史融合](fsgp_bgk_repro/core.py#L174) · [地图命令](fsgp_bgk_repro/__main__.py#L53)

### 2.2 多层规划实际使用的曲面

默认配置为 `qcircle-adaptive`。`convex_surface_assessment.export_scene()` 从场景的原始 XYZ 读取点，调用 `AdaptiveCircularSurface`。生成场景时可以附带“地面、平台”等标签，拟合和建图只使用点坐标。[数据入口](fsgp_bgk_repro/convex_surface_assessment.py#L124)

1. 在 XY 平面布置交错的采样中心，按点密度选中心间距。在每个中心附近按原始点的高度排序，相邻高度差超过 1.2 cm 时切组。优先保留至少 15 点且有二维展开的组；没有合格分组时，足够大的邻域整体进入后续拟合。这样同一平面位置可以产生多个不同高度的种子。[高度分组](fsgp_bgk_repro/adaptive_circular_surfaces.py#L34)
2. 对每个种子依次尝试 7、8.5、10、12、15 cm 半径，用局部切平面的残差筛选邻点。目标为 24 点并满足覆盖半径，达不到目标时可回退到有效拟合。以种子为原点，令 `u=x−x₀, v=y−y₀`，拟合 `z=z₀+c₀+c₁u+c₂v+c₃u²+c₄uv+c₅v²`。求解使用尺度归一化、微小岭正则和秩检查；默认自适应配置要求 RMSE ≤ 8 mm，并检查中心高度偏差。[半径选择](fsgp_bgk_repro/adaptive_circular_surfaces.py#L68) · [拟合求解](fsgp_bgk_repro/terrain_assessment.py#L63)
3. 每个有效函数的定义域取**实际参与拟合的点在 XY 平面的凸包**。导出目录为 `fsgp_bgk_repro/outputs/visualization/convex-assessment/qcircle-adaptive/<scene>/`。`models.bin` 保存种子、系数和指标，`polygons.bin` 与 `polygon-offsets.bin` 保存凸包，`points.bin` 提供原始 XYZ，`data.json` 保存字段与场景范围。规划器按凸包和解析函数查询高度，并用原始点复核接触和碰撞。[曲面导出](fsgp_bgk_repro/convex_surface_assessment.py#L174) · [规划器读取](fsgp_bgk_repro/surface_astar.py#L75)

## 3. “几层地形”怎样计算

代码里有三个不同的标识。`owner` 是一个局部曲面片的索引，`layer_index` 是某一 XY 位置的高度排序，`region_id` 是全图中的一个连续曲面区域。理解桥下通道需要同时看后两者。

| 问题 | 实际计算 | 怎样读结果 |
|---|---|---|
| 某个 XY 有几张表面？ | 找出凸包覆盖该点的所有有效曲面，计算各自的 z。优先保留有原始点支持、代价较低的候选，高度与已保留项相差 **小于 1.2 cm** 时去重，再按 z 升序编号。 | `len(surface.query(xy, occupied=True))` 给出局部表面数，包含可充当顶板的表面。 |
| 哪些表面可作支撑候选？ | 最近原始点须在 3 cm 内。每张表面向上寻找高出 **超过 2 cm** 的最近曲面，得到顶板净空；上方没有这样的曲面时取无穷大。默认最小通行净空为 **41.5 cm**。 | 默认 `query(xy)` 返回通过筛选的候选。投影图再按允许的区域筛选，四轮和机身可行性在姿态阶段检查。 |
| 全图有几个连续区域？ | 对邻近曲面，在两中心和中点这三个相同 XY 处比较两张曲面的预测高度。最大预测差 ≤ 2 cm 且凸包间距 ≤ 2.5 cm 时连边，取无向连通分量，保留至少含三张曲面片的分量。再检查相邻分量的观测边界，对近邻边界采样最大高差 ≤ 2 cm 的区域对做合并。 | `len(graph.regions)` 是保留区域总数。`graph.labels[owner]` 给出片的归属；实际搜索使用从起始区域可达且姿态可行的部分。 |

例如，一条平地接长坡，即使坡顶比坡底高 1 m，只要交界连续，也可以属于同一区域。在悬空平台内部的同一 XY，地面、板底和板顶则可形成三张表面。板底决定地面的头顶净空，板顶另有自己的支撑候选。几何层数、可选支撑数、全图连通区域数分别回答三个问题。[局部去重](fsgp_bgk_repro/surface_astar.py#L161) · [顶板与净空](fsgp_bgk_repro/surface_layers.py#L4) · [连通分量](fsgp_bgk_repro/boundary_heights.py#L36) · [交界合并](fsgp_bgk_repro/layer_projection_planner.py#L56)

## 4. 如何选跨层位置与全局路线

### 边界入口

`boundary_heights.extract()` 沿区域轮廓约每 2 cm 采样，向外寻找邻近区域。对一对相邻边界，取中间位置 q，计算同一 XY 的预测高差 `|fᵢ(q)−fⱼ(q)|`。完成区域合并后，剩余不同区域之间，满足**边界水平间距 ≤ 2.5 cm 且高差严格小于 40 cm** 的记录成为候选入口（portal）。40 cm 是人为配置的候选上限。两个区域即便在俯视图中重叠，轮端换区时仍须匹配指定区域对的一条边界入口。[边界采样](fsgp_bgk_repro/boundary_heights.py#L73) · [入口阈值](fsgp_bgk_repro/layer_projection_planner.py#L22)

### 搜索状态、邻居和代价

1. 找到起点附近满足指定支撑高度的四轮姿态，用中心曲面片确定起始区域。`base` 只允许此区域；若图上还可达其他区域，再独立运行 `overlay` 搜索，允许所有边界连通的区域。即使第一遍成功，也会执行满足条件的第二遍。投影保留各曲面的真实 z 和归属。[搜索调度](fsgp_bgk_repro/layer_projection_planner.py#L502)
2. A* 状态键为 `(i, j, heading, center_owner)`，默认 XY 网格 16 cm、8 个朝向。四个轮端各自的 `owners`、接触位置、法向、关节和机身姿态保存在节点内。邻居包含八方向移动及原地转向。入口附近额外沿边界法向向对侧探测 0.32、0.48、0.64 m 的栅格，以找到机身和轮端均能放下的对侧姿态。[节点构造](fsgp_bgk_repro/surface_astar.py#L362) · [跨层邻居](fsgp_bgk_repro/layer_projection_planner.py#L189)
3. 逐轮比较边两端的区域标签。四轮均留在各自原区域时，边标记为 `rolling`。每个换区轮端的 XY 移动线段都须在 8 cm 内匹配该区域对的入口；有任一轮匹配失败就丢弃边。匹配成功后记录轮号、入口 ID、起止区域。一个姿态可以让前后轮分别落在不同区域。[入口匹配](fsgp_bgk_repro/layer_projection_planner.py#L111) · [边分类](fsgp_bgk_repro/layer_projection_planner.py#L173)
4. 从目标在简化的 `(i,j,region_id)` 图上反向运行 Dijkstra，得到剩余平移距离估计。完整搜索先按下界将候选入队，再延迟计算昂贵的四轮姿态。边的实际代价为 `d × (1 + 2 × C目标姿态) + 0.015 × 转向档数`，其中 d 为 XY 距离，每档为 45°。默认启发权重为 1。到达判据含水平距离（默认 ≤ 0.128 m），指定目标支撑高度时还须满足 4 cm 高度容差。[启发函数](fsgp_bgk_repro/layer_projection_planner.py#L232) · [搜索循环](fsgp_bgk_repro/layer_projection_planner.py#L327)

### 一个候选姿态怎样通过检查

| 步骤 | 源码中的检查 |
|---|---|
| 四轮找支撑 | 按候选偏航旋转四个名义轮位。在各轮名义 XY 查询曲面，必要时沿网格轴偏移 3.5 cm 尝试附近落点。候选须有原始点支持、轮心净空合格，且与中心曲面在该处预测的高度差 ≤ 18 cm。 |
| 机身姿态与净空 | 对支撑点拟合平面，平面法向与偏航共同确定机身旋转矩阵。相对地面依次尝试 0.40、0.36、0.44、0.32、0.48、0.52 m 六个机身高度。机身半尺寸为 (0.375, 0.115, 0.07) m，按姿态计算竖直投影并预留 2.5 cm 净空，同时用膨胀后的有向包围盒检查点云碰撞。 |
| 逆运动学与接触 | 目标轮心为接触点加 9 cm 轮半径乘曲面单位法向。解析 IK 求每腿三个关节，限位后用正运动学复算轮心，最大误差 ≤ 1.2 cm。实际接触点须留在所属凸包内并有原始点支持，轮心到最近原始点至少 7.8 cm。 |
| 准静态稳定性 | 根据机器人模型质量计算质心，检查其水平投影到目标与实际支撑多边形边界的有符号距离，两者均须 ≥ 1 cm。输出字段称为 ZMP 裕量，这里按准静态质心投影计算。 |
| 达标姿态的代价 | 每个轮端按坡度、法向角离散度、拟合 RMSE、最大拟合误差、预测均值标准差五项评分。各项分别除以 45°、15°、2 cm、2 cm、1 cm 并截断到 [0,1]，权重为 0.30、0.20、0.15、0.10、0.10。姿态代价取四轮地形分均值，加 0.15 倍的 IK 与机身高度惩罚，再对小于 5 cm 的稳定裕量加罚。 |

这些检查将 M20 机身和腿部几何引入了地形搜索。例如降低机身能通过顶板约束，但若降身后轮端超出关节可达范围，节点仍会被拒绝。[接触与机身碰撞](fsgp_bgk_repro/surface_astar.py#L221) · [姿态评估和代价](fsgp_bgk_repro/surface_astar.py#L296) · [机器人模型与 IK](fsgp_bgk_repro/surface_robot.py#L84)

## 5. 从 A* 节点到轨迹帧

**同层滚动。** `rolling_edge()` 按平移最多 2 cm、偏航最多 7.5° 的间隔插值。每个中间轮位都回到该轮原区域查询支撑，重新求机身姿态、IK 和稳定裕量。降身安排在前一支撑位置，升身安排在后一支撑位置，高度以最多 1 cm 的增量检查。失败时把具体有向边 `(a.key,b.key)` 列入禁用集合并重搜。默认最多 16 轮搜索，每轮默认扩展上限为 22,000。[滚动插值](fsgp_bgk_repro/layer_projection_planner.py#L440) · [重规划](fsgp_bgk_repro/layer_projection_planner.py#L483)

**跨层切换。** 当前 `validate_projection()` 写入两个四轮支撑帧 `layer_exit` 和 `layer_entry`，并导出 `requires_layer_transition=true`、`motion_validated=false`。经过验证的是两端姿态和换区轮端与入口的匹配。摆腿次序、中间支撑转移、连续扫掠与动力学跟踪仍待求解。旧版 `Planner.lift_edge()` 有移重心、三轮支撑和逐腿抛物线采样逻辑，旧版也有迎面障碍局部姿态修正。默认投影入口使用自己的 `validate_projection()`。[默认跨层处理](fsgp_bgk_repro/layer_projection_planner.py#L468) · [旧版摆腿](fsgp_bgk_repro/surface_astar.py#L479) · [旧版障碍修正](fsgp_bgk_repro/surface_obstacles.py#L65)

**输出与审计。** `results/<scene>/result.json` 中的 `layer_graph` 存区域和入口，`projection_maps` 存每遍搜索的允许区域和状态，`routes` 存节点、时序帧和事件。返回的路线中，代价最低者的地图 ID 写入 `recommended_map_id`。独立审计读取导出文件，用 MuJoCo 模型复算轮心和质心，并复查凸包、原始点、净空和换层记录。审计通过时，`motion_validated` 仍保留自己的含义。[结果导出](fsgp_bgk_repro/layer_projection_planner.py#L527) · [审计实现](fsgp_bgk_repro/layer_projection_audit.py#L13)

## 6. 三维机身规划器怎样工作

`m20_3d_planner` 求解一串位姿 `(x,y,z,roll,pitch,yaw)`。输入包括点云、机身有向包围盒半尺寸、初始轨迹和位姿约束。整段实验可从 URDF 与配置提取机身参数，也可读取保存的机器人几何。机身轨迹本身没有四轮接触点或曲面归属字段。[机器人参数](m20_3d_planner/experiment.py#L93) · [轨迹问题](m20_3d_planner/core.py#L231)

**点云怎样使机身下蹲或侧倾。** 对障碍点 p 计算到机身盒的有符号距离 d、盒上最近点 q 和外法向。给定安全距离 s，激活量为 `δ=max(0,s−d)`，单点碰撞势能为 `½ k w δ²`。点对机身施加沿外法向反向的排斥力 F，关于机身中心 c 的力矩为 `(q−c) × F`。顶板点可以对机身产生向下的合力，偏向一侧的障碍还可产生横滚力矩。轨迹目标同时考虑参考位置、名义高度、姿态和相邻节点的一阶、二阶平滑项。[点到盒距离与力矩](m20_3d_planner/core.py#L119) · [轨迹上的合力](m20_3d_planner/virtual_wrench.py#L59)

| 实验入口 | 求解和输出 |
|---|---|
| `run` 整段规划 | 默认求解器为 `lbfgsb`，在位姿边界内优化整段轨迹。`virtual_wrench` 用虚拟力与力矩松弛轨迹节点。`ray_dynamics` 用射线方向选点，推进带阻尼的 Newton–Euler 虚拟刚体状态，在 SO(3) 上更新旋转。输出包含位姿序列、求解记录和独立稠密几何验证。 |
| `rolling` 局部规划 | 从当前位置截取默认 1.4 m 感知球，在 0.65 m 视距内做局部位姿格搜索选子目标，用 9 节点局部轨迹和射线动力学松弛。以完整局部点云做机身扫掠检查，每轮提交最多 0.10 m 的轨迹前缀，再从新位姿重新规划。失败时可缩短子目标重试。输出是几何位姿命令和状态记录。 |

滚动求解器的 `plan(cloud,start,goal,half,config)` 从局部点云自行选子目标。若以后接入分层路线，接口需要显式传入参考走廊、各轮所属曲面及跨层事件，机身位姿每次更新后还要复核轮端可达性、接触和净空；跨层段另需接触切换验证。现有两个入口可以分别对照这些接口需求。[整段求解分派](m20_3d_planner/experiment.py#L131) · [旋转与积分](m20_3d_planner/ray_dynamics.py#L255) · [滚动规划循环](m20_3d_planner/rolling_planner.py#L246)

## 7. 用 42 cm 平台读一遍结果

`platform-underpass-042` 的第二个平台有地面、距地 42 cm 的板底和距地 52 cm 的板顶。任务从 `(−3.2,−1.6)` 到 `(3.2,−1.6)`，起终点支撑高度均为 0。以平台内部的水平地面为例，名义机身高度 40 cm 加上机身半高 7 cm 和安全余量 2.5 cm，需要 49.5 cm；降到 32 cm 后需要 41.5 cm，可以通过。模型上方到板底的实际几何间隙为 `42−32−7=3 cm`。[场景几何](fsgp_bgk_repro/platform_underpass_scene.py#L13)

| 已保存的结果 | 本层搜索 base | 可达层搜索 overlay |
|---|---:|---:|
| 路线节点间累计 XY 长度 | 7.383 m | 6.411 m |
| 下穿区最低机身高度 | 0.32 m | 0.32 m |
| 下穿区最小顶板间隙 | 0.030 m | 0.030 m |
| 跨层事件 / 生成的摆腿帧数 | 0 / 0 | 2 / 0 |

两条路线都在第二个平台下方保持地面接触。overlay 全程另外出现两次换区，较短的路线包含这两条高层连接。因此“从板下通过”和“发生跨层”要分别看下穿帧的轮端高度与路线的事件表。以上数字来自仓库已保存的审计，代表该次实验。[42 cm 场景审计](fsgp_bgk_repro/outputs/visualization/surface-planner/results/platform-underpass-042/audit.json) · [路线汇总](fsgp_bgk_repro/outputs/visualization/surface-planner/summary.csv)

## 8. 入口、运行条件与复核

从仓库根目录执行以下命令可按顺序重建上述场景、预计算曲面、求解和审计。场景生成器会一并写出 42 cm 和 70 cm 两个版本，后三条命令只选 42 cm。脚本将产物写入 `fsgp_bgk_repro/outputs/visualization/`。

```bash
python3 -m fsgp_bgk_repro.platform_underpass_scene
python3 -m fsgp_bgk_repro.convex_surface_assessment --scenes platform-underpass-042 --profiles qcircle-adaptive
python3 -m fsgp_bgk_repro.layer_projection_planner --scenes platform-underpass-042
python3 -m fsgp_bgk_repro.surface_planner_audit --scenes platform-underpass-042
```

分层建图需要系统 GEOS C 库。姿态规划和审计需要 Python MuJoCo，以及 `m20_policy.DEFAULT_XML` 指向的 M20 MJCF 和配套 meshes。当前工作区缺少该常量指定的外部模型，本说明中的数值取自保存的审计记录。各包的 Python 科学计算依赖另有清单。[GEOS 接口](fsgp_bgk_repro/polygon_topology.py#L11) · [模型路径](fsgp_bgk_repro/m20_policy.py#L17) · [曲面依赖](fsgp_bgk_repro/requirements.txt) · [机身规划依赖](m20_3d_planner/requirements.txt)

独立复核几个典型问题时，可分别调用以下入口。`cloud.xyz` 替换为实际 XYZ 文件路径。滚动规划的 `--source` 指向包含 `scenes/*.npz` 和同名 JSON 的整段实验输出，`--output` 使用新目录。

```bash
python3 -m unittest fsgp_bgk_repro.tests.test_layer_projection
python3 -m fsgp_bgk_repro map --input cloud.xyz --output /tmp/go2-gp-map
python3 -m m20_3d_planner run --suite synthetic --scenes open_entry_flat_floor_channel_30deg --modes full --solver virtual_wrench --output /tmp/go2-body-run
python3 -m m20_3d_planner rolling --source /tmp/go2-body-run --scenes open_entry_flat_floor_channel_30deg --output /tmp/go2-body-rolling
```

分层单元测试覆盖连续斜坡、平地接坡、39 cm 与 40 cm 的入口边界，以及 XY 重叠但远离入口时禁止换区。定位“为什么规划出了这条路”时，可依次查 `projection_maps[].allowed_layers`、`routes[].nodes[].owners` 和 `routes[].events`，再用对应审计中的支撑、净空与跨层验证字段解释路线。[分层测试](fsgp_bgk_repro/tests/test_layer_projection.py) · [滚动规划数据加载](m20_3d_planner/rolling_planner.py#L332)
