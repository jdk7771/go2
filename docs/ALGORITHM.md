# M20 四轮足规划算法 · 从点云到接触切换与闭环跟踪

本文依据 `3d_ability` 当前源码编写，以[第七轮地形实验](../3d_ability/scripts/probe_terrain.py)为主线，说明规划器如何从点云构建有界地形、规划四轮支撑与抬轮顺序、生成五点联合 B 样条，并在 MuJoCo 中完成自由基座力矩跟踪验收。

> **一句话主线**：**有界多面片拓扑建图**确定“哪儿能滚、哪儿必须抬、哪儿限高” → **上层加权 A\*** 规划四轮支撑位姿与跨越边 → **局部 `ContactSearch`** 决策抬轮次序与三足移重 → **五点三次 B 样条 + M20 逆解**在统一时间轴上联合优化机身与四轮 → **三级筛选与自由基座力矩闭环**验收。
>
> **关键约束边界**：当前主线中，**粗搜索端点决定各轮的标称起落点**；样条层默认仅允许各轮沿航向微调 `±4 mm`（开启自适应时按地图收紧）。四腿独立采样二维落足点的多构型方案仍在[几何试验阶段](foothold_planning.md)，尚未并入默认主干。

---

## 1. 算法总览、入口与数据约定

### 1.1 四阶段流水线

```mermaid
flowchart TD
    subgraph S1["1. 有界地形建图"]
        P["世界系点云 / 窗口中心 / 起终位姿"] --> M["有界面片 + 拓扑关系 + 障碍点 + 4 cm ESDF"]
        M --> A["Atlas 缓存支撑层、轮位净空与机身高度区间"]
    end

    subgraph S2["2. 分层接触搜索"]
        A --> G["上层加权 A* 搜索四轮支撑节点"]
        G --> C{"路径边类型"}
        C -->|跨层 / 同层跨障| L["局部 A* (ContactSearch) 选抬轮次序与三足移重"]
        C -->|连续滚动| V["trajectory.refine 2 cm 加密采样与机身高度 DP"]
        L --> V
        L -->|无三轮序列| X["禁用该有向边"]
        V -->|几何复核失败| X
        X -->|尚有预算| G
    end

    subgraph S3["3. 连续轨迹优化"]
        V -->|GEOMETRIC_CANDIDATE| B["定时五点三次 B 样条 + M20 精确轮缘逆解"]
        B --> E["可选扩展: 纯滚动高度/轮缘修正、连杆选高"]
    end

    subgraph S4["4. 三级检查与闭环"]
        E --> MS["50 Hz 地图筛选 (map_screen)"]
        MS --> K["2 ms 场景碰撞体逐帧审计 (audit_reference)"]
        K -->|无拒绝标志| T["MuJoCo 自由基座力矩跟踪与指标验收"]
    end
```

> **回退边界**：失败重试仅发生在**几何规划内部**（禁用失败有向边并重搜）。进入样条、地图筛选、参考审计或动力学跟踪后的失败会直接记录阶段并终止，仿真碰撞结果不会反馈给上层重规划。

### 1.2 代码入口对照

| 使用场景 | 入口与默认行为 |
|---|---|
| 纯几何路径规划 | [plan_route.py](../3d_ability/scripts/plan_route.py)：支持 `--cloud` 或内置场景，默认允许原地转向与滚动段平滑，输出 `five_point_v1`。 |
| 单场景 M20 闭环 | [plan_m20.py](../3d_ability/scripts/plan_m20.py)：支持内置场景或外部 `--route`；自行规划时允许转向、关闭粗平滑；`--adaptive-wheel-bounds` 控制是否按地图限幅。 |
| 第七轮综合评测（本文主线） | [probe_terrain.py](../3d_ability/scripts/probe_terrain.py)：固定航向（`allow_pivot=False`）、关闭粗平滑、启用自适应轮位与纯滚动重投影；组合版另开第 5.3 节五个扩展开关。 |
| 绕行与缩轴距对照 | [map_plan.py](../3d_ability/src/m20/map_plan.py)：第五轮平地曲线库对照；第七轮仅复用其中的 `plan_screen`。 |
| 连续滚动可达性研究 | [viability.py](../3d_ability/src/m20/viability.py)：反推连续滚动可达集（见[第六轮说明](rolling_viability.md)），尚未接入格点搜索。 |
| 历史双轮 RBF/Ipopt 子工程 | [terrain_friction_segment](../terrain_friction_segment/README.md)、[seg_trajopt_cpp](../seg_trajopt_cpp/README.md)、[lift_leg_trajopt_cpp](../lift_leg_trajopt_cpp/README.md)：独立维护，M20 入口不依赖旧分区文件。 |

### 1.3 坐标系、核心状态与三层尺度

- **单位与坐标系**：统一采用 SI 单位（`m, rad, s, N, N·m`），世界系与点云同系、Z 向上；机身局部 X 向前、Y 向左。轮序固定为 `FL (0), FR (1), RL (2), RR (3)`（MJCF 后轮名为 `hl, hr`，顺序一致）。
- **三层空间/时间尺度**：**`5 cm`** 为上层搜索格距，**`2 cm`** 为几何引导采样间距，**`2 ms`**（500 Hz）为 MuJoCo 仿真与逐帧审计步长。单次摆动可跨多个 5 cm 格点，相邻格点间也可包含完整的三轮移重相位。

| 状态 / 标记 | 精确语义（避免混淆） |
|---|---|
| `start, goal` | 世界系 $(x,y,\psi)$。当前格点搜索不以完整关节角、速度或实测轮载为初值。 |
| `nodes[k]` | 上层状态：机身 `xyyaw`、四轮 `patch / layer / wheel_z` 及邻域有效格点数 `joint_count`。 |
| `samples[k].body` | 几何引导为 $(x,y,z,\psi)$；进入样条后扩展为 6 维 $(x,y,z,\phi,\theta,\psi)$（滚转/俯仰/偏航）。 |
| `feet[k, i]` | 第 $i$ 轮的轮心 XY 与轮底 Z（摆动时为离地轮底高度）；倾斜圆柱的真实轮缘接触点由模型另算。 |
| `available / contact / measured` | **三个独立量**：`available` 表示地图投影有支撑；`contact` 表示计划接触掩码（1=支撑，0=摆动，悬空轮下方有地也可保持 0）；`measured / normal_load` 为 MuJoCo 实际碰撞与法向载荷。 |
| `mode` | 边级标记：`1 = rollable`，`0 = lift`。跨越边内部仍含四轮接地移重帧，不能用 `mode` 反推具体离地时刻。 |

---

## 2. 地形表示：有界面片、拓扑与支撑查询

入口为 [PiecewiseQuadricMap.build](../3d_ability/src/quadric_map/map_builder.py)（参数见 [MapConfig](../3d_ability/src/quadric_map/config.py)），输入世界系对齐的 $N\times 3$ 点云（上游负责定位与配准）。

### 2.1 分割、二次曲面拟合与有界域

1. **裁剪与体素降采样**：过滤非有限点，按窗口中心裁剪默认 $3\times 3\text{ m}$、相对 Z 范围 $[-0.65, 1.45]\text{ m}$；用 `2 cm` 体素质心降采样并保留原始点映射。
2. **法向估计与区域生长**：邻域 PCA（半径 `12 cm`，最多 `16` 邻居）求法向与变化率；区域生长半径 `10 cm`、法向夹角 `≤ 14°`、相互法向距离 `≤ 2.2 cm`、最少 `18` 点（稀疏点云按近邻间距自适应放大尺度）。
3. **平面优先、按需升级二次曲面**：在局部切平面 $(u,v,w)$ 先拟合平面；仅当 `RMS > 6.5 mm` 或 `P95 > 13 mm` 且正则化二次拟合使 RMS 至少改善 `1.8 mm` 时才采用二次项。随后做一致性分裂、吸收邻近回波与相容合并。世界系隐式表达与解析法向（[fitting.py](../3d_ability/src/quadric_map/fitting.py)、[types.py](../3d_ability/src/quadric_map/types.py)）：

$$
w=a_0+a_1u+a_2v+a_3u^2+a_4uv+a_5v^2,\qquad
F(p)=p^\top A p+2b^\top p+c=0,\qquad
n(p)=\frac{2(Ap+b)}{\|2(Ap+b)\|}.
$$

4. **朝向判定与有界域**：利用射线证据或离线几何区分支撑面、墙面与下表面。默认支撑面要求朝向满足 `38°` 倾角条件、域宽 `≥ 6 cm`、置信度 `≥ 0.65`（`strict=True` 时要求射线验证且置信度 `≥ 0.85`）。[有效域](../3d_ability/src/quadric_map/domain.py)在切平面上以基础 `3.5 cm` 栅格记录观测掩码、孔洞和带符号边界距离（稀疏点云按 `d2_p75` 量化自适应放大）。同一 XY 可对应多个 Z 交点，从而支持真 3D 多层地形。

### 2.2 拓扑关系、障碍场与 `Atlas` 联合查询

[topology.py](../3d_ability/src/quadric_map/topology.py) 在面片与孔洞边界采样构建四类关系，[occupancy.py](../3d_ability/src/quadric_map/occupancy.py) 以 `4 cm` 体素构建占据场、3D ESDF 和原始障碍点 KD 树（墙、悬挑与未被地面解释的回波进入障碍集）：

| 拓扑关系 | 地图表达 | 规划器用途 |
|---|---|---|
| `CONTINUOUS` | 相邻面片连续衔接 | 归入同一 `layer_id`，允许跨面片滚动，并合并同层观测掩码以消除拟合接缝误拒。 |
| `STEP` | 不同高度踏面边界 | 生成局部 `portal`（起落点、高差、水平间隙、`crest` 与净空），触发换层摆动。 |
| `GAP` | 相向边界存在缺口 | 提供跨越候选，规划器按默认限制过滤（地图枚举高差至 `40 cm`，规划器默认限高差 `≤ 17 cm`、间隙 `≤ 21 cm`）。 |
| `OVERHEAD` | 上方悬挑 / 低梁 | 仅用于机身净空与障碍判定，不产生轮间转移。 |

[Atlas](../3d_ability/src/quadric_map/stance.py) 针对单帧不可变地图预计算并缓存四轮与机身可行性（地图更新后旧实例拒绝复用）：

1. **标称轮位模板与支撑筛选**：给定 $q=(x,y,\psi)$，生成四轮水平目标

$$
p_i^{xy}=(x,y)^\top + R_z^{2D}(\psi)d_i,\qquad
d_i=(\pm0.3141,\ \pm0.226576)^\top.
$$

   `Atlas.contacts` 沿 Z 求交并要求落入有效面片、局部法向与边界裕度同时满足：

$$
n_z\geq \frac{1}{\sqrt{1+\mu^2}}\quad(\mu=0.5\Rightarrow\text{约 }26.6^\circ),\qquad m_i\geq 0.025\ \mathrm{m}.
$$

   其中 $m_i$ 默认取单面裕度与同 `CONTINUOUS` 层 `1.5 cm` 合并观测掩码 EDT 裕度的较大值（仍要求落入实际面片）。多交点并存时优先低层，等高时优先大裕度；规划坡度参数 $\mu=0.5$ 与仿真摩擦系数（默认 `1.0`）独立设置。
2. **轮障净空（`wheel_ok`）**：以轮底上方 `9 cm` 为球心、半径 `9 cm` 的球近似轮子，要求在窗口内且距最近障碍回波至少 `9 + 2 = 11 cm`。
3. **四轮-机身联合高度区间（`body_options`）**：令 $z_i$ 为轮底高度、$\rho_i$ 为相对标称轮位水平偏移，简化可达半径 $L=0.54\text{ m}$、机身半高 $h_b=0.07\text{ m}$：

$$
I_i=\left[z_i+0.22,\ z_i+\min\left(0.52,\sqrt{L^2-\rho_i^2}+h_b\right)\right],\qquad
\mathcal H(q)=\mathcal H_{\rm free}(q)\cap\bigcap_{i=1}^{4} I_i.
$$

   摆动轮下界放宽为 $z_i+r+h_b$、上界仅保留腿长项；$\mathcal H_{\rm free}$ 由机身纵轴采样查询膨胀体素（4 cm 层高）得到。四轮各自合格但 $\mathcal H(q)=\varnothing$ 时节点仍无效。`joint_count` 为同航向 $3\times 3$ 平移邻域内的有效节点数，衡量局部机身平移余量。

---

## 3. 分层搜索：上层加权 A* 与局部接触搜索

### 3.1 上层加权 A*（[route.py](../3d_ability/src/quadric_map/route.py)）

在 `5 cm` XY 栅格 × `8` 航向（`45°` 一档）上搜索四轮均有支撑的节点（起终点在 `1.5×grid`、半档航向内以短滚动边接入；第七轮设 `allow_pivot=False` 禁止转向）。沿前后方向可搜索最远 `36 cm`（轴向 7 格 / 斜向 5 格），保留先找到的合格连接：

| 边类型 | 触发与判定条件 |
|---|---|
| **相邻滚动** | 四轮 `layer` 均不变，最大轮底高差 $\le 0.025 + \mu\|\Delta p_b^{xy}\|$。 |
| **跨层跨越** | 航向不变；端点各轮高差 $\le 17\text{ cm}$，未换层轮高差 $\le 2.5\text{ cm}$；每个换层轮的源/目标面片存在 `portal` 且中点距轮轨迹 $\le 18\text{ cm}$。全部换层轮构成待摆动集合 $S$。 |
| **同层跨障** | 起终点四轮同层但中间轮道受阻；在受阻轮道 `r + 2 cm` 范围内存在实测障碍回波且相对高端点凸起 $0 < h_{\rm crest} \le 17\text{ cm}$。默认仅处理单轮受阻（纯缺测本身不触发；扩展见第 5.3 节）。 |

等效长度代价与加权启发式（权重 `1.2`，默认首轮 + 最多 `12` 次重试，共享 `12,000` 展开预算）：

$$
\begin{aligned}
C(i,j)={}&d+0.32|\Delta\psi|+0.25|S|
+0.1d\left(\frac{[0.10-m_j]_+}{0.10}+1-\frac{N_j}{9}\right)+C_{\rm policy},\\
h(j)={}&\|p_j^{xy}-p_g^{xy}\|+0.32|\operatorname{wrap}(\psi_j-\psi_g)|,\qquad
f(j)=g(j)+1.2h(j).
\end{aligned}
$$

其中每抬一次轮等效 `25 cm` 惩罚；$C_{\rm policy}=0.25(1-p)$ 仅在显式传入冻结策略估计器时启用（当前实验为零）。采用**懒惰边验证**：先出整条候选路线，再仅对路线上的跨越边求解局部接触序列并做几何细化；任一边失败则加入禁用边集并重搜。

### 3.2 局部接触搜索 `ContactSearch`（[contact_search.py](../3d_ability/src/quadric_map/contact_search.py)）

针对单条跨越边，将机身起终点等分为 $K$ 个格点间隔，搜索抬轮顺序与各轮摆动跨度。状态为 $X=(s,D,w,s_{\rm lift},s_{\rm land},\chi)$，其中 $s$ 为机身站点，$D$ 为已跨越轮位掩码，$w=-1$ 表示四轮支撑（否则为唯一摆动轮），$\chi$ 区分原地摆动起落侧。

- **各轮坐标规则**：非跨越轮随站点取地图标称位 $\bar p_i(s)$ 接地滚动；待抬轮暂锚定源端 $\bar p_i(0)$；已落轮暂锚定目标端 $\bar p_i(K)$；摆动轮水平插值，顶高为：

$$
z_i^{\rm top}=\max(\bar z_i(0),\bar z_i(K))+h_{\rm crest}+0.055.
$$

- **抬轮顺序代价**：剩余 $R$ 轮、本次分配 $\ell$ 格、起脚前四轮均高 $\bar z$ 时，每次起脚增加：

$$
C_{\rm lift}=0.25+0.05\left|\ell-\frac{K-s}{R}\right|+|\bar z_w(K)-\bar z|.
$$

- **三轮支撑移重**：抬起第 $w$ 轮后，沿机身中心 $b$ 到其余三轮支撑三角形质心 $c_T$ 的线段等分 17 点 $b_j = b + \frac{j}{16}(c_T - b)$，剔除三角形内距 `< 15 mm` 的点，优先取首个 `≥ 22.5 mm` 的点（否则取最深合格点），再核对三轮支撑、摆动净空与共同机身高度。

典型前双轮跨越接触掩码（`FL, FR, RL, RR`）：`1111（移重前）→ 0111（FL 摆动）→ 1111（落地换重心）→ 1011（FR 摆动）→ 1111（结束）`。

### 3.3 几何引导细化与高度连通 DP（[trajectory.py](../3d_ability/src/quadric_map/trajectory.py)）

`trajectory.refine` 将滚动段与移重/抬升/越障/下降/恢复段拼成 `2 cm` 间距的五点几何路径（跨越小段用 $3u^2-2u^3$ 过渡），复查轮位步长（`≤ 3.2 cm`）、同层连续性、摆动净空及轮心到简化髋连线的直线防碰。最后对每帧可用高度格集合 $\mathcal{H}_k$ 做前向可达传播：

$$
R_0=\mathcal H_0,\qquad R_k=\mathcal H_k\cap\{j:\exists i\in R_{k-1},\ |i-j|\leq 1\},
$$

若出现空集即拒绝对应边；否则回溯最接近“支撑均高 + 40 cm”的连通分支并平滑裁剪。

---

## 4. 五点联合 B 样条与 M20 精确轮缘逆解

### 4.1 定时、变量与自适应轮位限幅（[spline.py](../3d_ability/src/m20/spline.py)）

1. **启发式定时与接触掩码**：相邻几何样本时长取机身平移（四轮 `0.45 m/s` / 三轮 `0.24 m/s`）、偏航（`0.5 rad/s`）与四轮三维位移（`0.42 m/s`）对应时长的最大值：

$$
\Delta t_k=\max\left(10^{-4},\frac{\|\Delta p_b\|}{v_b},\frac{|\Delta\psi|}{0.5},\max_i\frac{\|\Delta p_i\|}{0.42}\right).
$$

   每次起轮前与落轮后各插 `0.32 s` 四轮停留。以 `0.10 s` 间隔采样构建均匀三次 B 样条控制点，按基函数支撑区间判定接触，避免轮已抬起仍要求接地：

$$
Y(t)=\sum_k B_{k,3}(t)P_k,\qquad c_i(t)=\mathbf 1\left[\sum_k B_{k,3}(t)A_{ki}\leq 10^{-9}\right].
$$

2. **优化变量与自适应箱约束**：每个控制点优化 8 维增量 $x_k=(\delta x_b,\delta y_b,\delta z_b,0.30\delta\theta,\delta s_{FL},\delta s_{FR},\delta s_{RL},\delta s_{RR})$，滚转（初值 0）、偏航、轮横向位置、轮底 Z 与接触掩码固定，首尾各 3 个控制点锁零。默认箱约束：机身 XYZ 为 `±9.5 / ±10 / ±6.5 cm`，俯仰 `±0.20 rad`，各轮沿航向 `±4 mm`。
   - **自适应限幅（传入 `atlas` 时）**：沿每轮前后方向以 `0.5 mm` 步长探测连续可行支撑（高差 `≤ 1 mm`）与轮障净空，遇边界内缩 `1 mm`；求解后按 `2 ms` 复查，仅对违规处关联的 4 个控制点做最多两轮定点回缩（`25% → 0%`）并重解。

### 4.2 联合目标函数与迭代求解

以当前迭代点线性化余量残差 $r_k$ 及中心差分雅可比 $J_k$（步长 $10^{-5}$），外层最多重线性化 `3` 次（最大增量变化 `< 0.3 mm` 提前停），内层 L-BFGS-B 最多 `150` 次迭代：

$$
\min_{x}\ \frac12\sum_k \left(
 x_k^\top W x_k
 +12\|\Delta^2(u+x)_k\|^2
 +180\|[r_k(\bar x_k)+J_k(x_k-\bar x_k)]_+\|^2
\right),\qquad W=\operatorname{diag}(1,1,1,1,3,3,3,3).
$$

| 软余量残差项 | 优化目标（推动移重/避限位） | 与最终验收硬门限的区别 |
|---|---|---|
| 质心支撑裕度 | 整机估算质心投影到轮位多边形内距 `≥ 60 mm` | 验收改用物理轮缘多边形，硬门限 `≥ 10 mm` |
| 腿长可达余量 | IK 可达余量 `≥ 22 mm` | 验收要求非负（`≥ 0`） |
| 腿关节限位 | 12 腿关节余量 `≥ 0.10 rad`（× `0.10 m`） | 验收硬门限 `≥ 0.02 rad` |
| 髋外展角 | $|q_{\rm hipx}| \le 0.23\text{ rad}$（超出 × `0.10 m`） | 避免过度外展导致轮缘倾翻 |

### 4.3 M20 倾斜圆柱轮缘逆解（[model.py](../3d_ability/src/m20/model.py)）

自由基座 + 16 关节（23 维位置 / 22 维速度 / 16 路电机）。圆柱轮半径 $r$、半宽 $b$、世界系轮轴单位向量 $a$ 时，轮心相对竖直最低轮缘的高度为：

$$
h_z=r\sqrt{1-a_z^2}+b|a_z|.
$$

逆解用 6 轮不动点迭代同步更新 $h_z$ 与髋外展角，再在矢状面解两连杆：

$$
q_{\rm knee}=\sigma_i\arccos\left(\operatorname{clip}\left(\frac{d^2-l_1^2-l_2^2}{2l_1l_2},-1,1\right)\right),\ \sigma=(+1,+1,-1,-1),\qquad
q_{{\rm wheel},i}=\theta-q_{{\rm hipy},i}-q_{{\rm knee},i}-\frac{s_i}{r_i}.
$$

轮自转用累计前向投影 $s_i$ 近似（未按接触掩码分段积分，不严格强制无滑移纯滚动）。`timed_reference` 在首尾各加 `0.4 s` 静置，并由 MuJoCo 切空间差分生成 $\dot q_r,\ddot q_r$。

---

## 5. 三级检查、力矩跟踪与第七轮扩展

### 5.1 三级检查与自由基座力矩跟踪（[simulation.py](../3d_ability/src/m20/simulation.py)、[safety.py](../3d_ability/src/m20/safety.py)）

| 检查阶段 | 频率 / 信息源 | 核心门限与作用 |
|---|---|---|
| **1. 地图筛选** (`map_screen`) | ~50 Hz + 切换帧 / 仅观测地图 | 校验支撑（`≤ 1 mm`）、轮障、IK、关节 `≥ 0.02 rad`、轮缘内距 `≥ 10 mm`、机身球包络 ESDF 净空（`+2 cm`）；通过后锁定 `selection.json`。 |
| **2. 参考审计** (`audit_reference`) | 2 ms 逐帧 / 独立场景碰撞体 | FK `≤ 1e-5 m`、可达非负、关节 `≥ 0.02 rad`、轮缘内距 `≥ 10 mm`、非轮与摆动触碰均 `= 0`、穿透 `≤ 1 mm`（PCD 高度场 `≤ 15 mm`）。任一违规即拒绝，不进动力学。 |
| **3. 闭环跟踪与验收** (`track`) | 2 ms 逐帧 / MuJoCo 自由基座 | **立即中止**：非预期碰撞、穿透 `> 5 mm`、关节越限、机身误差 `> 50 mm`、或 `<3 轮承载 (>1 N)` / 力矩截断连续 `≥ 50 ms`。<br>**完工验收**：完整跑完且机身与轮心最大误差均 `≤ 50 mm`、关节 `≥ 0.02 rad`、**零**饱和采样。 |

闭环控制采用临界阻尼期望加速度（$\omega=42\text{ rad/s}$）与正则化接触力分配（按计划接触轮堆叠接触雅可比 $J=[J_b\ J_a]$）：

$$
a^*=\ddot q_r+2\omega(\dot q_r-\dot q)+\omega^2 e_q,\qquad
f^*=M(q)a^*+f_{\rm bias},\qquad
\lambda=J_b(J_b^\top J_b+10^{-6}I_6)^{-1} f^*_{1:6},\qquad
\tau=f^*_{7:22}-J_a^\top\lambda.
$$

电机力矩按 MJCF 限幅截断。当前力控**未加入法向力非负、摩擦锥、无侧滑约束或提前触地重排**。

### 5.2 第七轮按需扩展开关（非默认主干，仅 [probe_terrain.py](../3d_ability/scripts/probe_terrain.py) 显式开启）

为验证特定压力场景，第七轮组合版在主干之外叠加了五项局部扩展（直接调用 `Planner(mapping)` 或 `plan_m20.py` 不会自动开启）：

| 开关 | 作用阶段 | 机制与适用边界 |
|---|---|---|
| `--paired` | 同层跨障 | 放开同轴双轮（`FL+FR` 或 `RL+RR`）同时受阻时的跨障边（仍逐轮单抬）。 |
| `--occluded` | 同层跨障 | 允许摆动途中有缺测格，但要求起落有支撑且缺测轮 `11 cm` 内存在高出高端点 `> 2.5 cm` 的实测障碍回波。 |
| `--plane` | 纯滚动后处理 | 仅当可用集恰含单一平面时，按有限圆柱到斜面法向距离 $d_n=r\sqrt{1-(a^\top n)^2}+b|a^\top n|$ 迭代修正轮底 Z（[plane_contact.py](../3d_ability/src/m20/plane_contact.py)）。 |
| `--smooth-ms 4` | 纯滚动后处理 | 未启用 `--plane` 时，对全程四轮支撑重投影后的 Z 做 `4 ms` 高斯平滑（单帧限幅 `±0.95 mm`）。 |
| `--posture` | 跨越后处理 | 固定轮迹和相位，依次试探机身 Z 增量 `0, +2, +4, +6 cm`（约 1 s 五次多项式过渡），选首个使髋/膝碰撞体距障碍回波 `≥ 5 mm` 的高度（[link_clearance.py](../3d_ability/src/m20/link_clearance.py)）。 |

### 5.3 实例解读：10 cm 与 13 cm 通长横槛如何体现三层分工

- **10 cm 通长横槛**（起终 `±0.85 m`，厚 `4 cm` 位于 `x=0`）：组合版生成 2 条跨越边（`[0,1]` 与 `[2,3]`，共 4 次单轮抬腿），总参考时长 `12.6 s`，摆动最高轮底 `15.5 cm`：

| 轮子 | 离地前末支撑 / 恢复支撑 | 轮底起点 X → 落点 X | 最高轮底 Z |
|---|---:|---:|---:|
| `FL` / `FR` | `1.70 → 3.40 s` / `4.00 → 5.70 s` | `-13.23 → 16.30 cm` / `-13.61 → 16.04 cm` | `15.5 cm` |
| `RL` / `RR` | `6.90 → 8.60 s` / `9.20 → 10.90 s` | `-16.05 → 13.61 cm` / `-16.31 → 13.23 cm` | `15.5 cm` |

- **13 cm 通长横槛（为何还需调机身）**：同样规则给出 `18.5 cm` 轮底顶高，轮子本身无碰，但左前/右后膝部穿透横槛 `16.83 mm`；抬高 `+2 cm` 仍穿透 `4.78 mm`；`--posture` 选中 `+4 cm` 后全部通过审计与闭环（最大轮心误差 `19.71 mm`；`+8 cm` 则超出腿长/关节余量）。这直观说明：**面片决定落点，接触序列保证三足支撑，机身姿态决定连杆能否无碰通过**。

---

## 6. 能力边界、工程冗余盘点与演进方向

第七轮压力测试将主实验通过数从 `13/53` 提至 `28/53`（8/8 凸块与横槛、8/8 正向坡面通过；详见[地形实验报告](terrain_stress.md)、[第二轮记录](m20_experiments.md)与[接触转换分析](contact_transitions.md)），同时也清晰暴露了当前实现的结构性局限：

1. **支撑证据存在根本歧义**：`3.5 cm` 有效域栅格与闭运算会把 **4–7 cm 真实窄沟**误补成连续支撑（滚动进入即触发穿透中止）；离线点云下无法区分真沟与等宽雷达缺测，必须依赖上游视点射线自由空间证据（`strict=True`）。
2. **对接触与拟合误差高度敏感**：加噪楼梯 `0/9`、PCD 中线 `1/6`、额外偏移路线 `0/6`。根因在于两点叠加：(a) 建图拟合残差未透传给下游自适应放宽净空/容差；(b) 下层刚性逆动力学缺少摩擦锥与早触地顺应，逼迫规划层硬扛 1 mm 精度。
3. **搜索仍受标称足印与短视决策限制**：标称轮位仅差几厘米踩空即被上层拒收（2C 已验证主动调腿可恢复），且主干尚未集成 3A 验证过的**多出口兼容性推理**与禁原地 ±45° 滑移转向；此外 16° 横坡即使通过门限，单轮带载侧滑仍达 `~61 mm`。
4. **后续架构瘦身建议（去补丁化）**：第 5.2 节的五个开关及多层重复近似本质上是“上游锁死自由度 + 下层控制器过脆”引发的补丁堆叠。下一步应优先二选一收敛：
   - **连续优化收拢**：将站立轮直接参数化在支撑面流形 $(u,v)$ 上，并用统一 3D ESDF 约束替代 `--plane / --smooth-ms 4 / --posture`；
   - **上下层解耦**：用带摩擦锥的 QP-WBC 或带接触相位/轮端参考的 RL 策略替代刚性 ID 控制器，将规划层从 1 mm 审计（~1 s 耗时）中解放出来，专注于拓扑、多出口与在线接触模式切换。

---

## 7. 复现、输出与排障速查

### 7.1 复现命令

```bash
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=3d_ability/src:3d_ability/scripts
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export M20_MJCF=../M20_rl_training/deep_robotics_model/M20/mjcf/M20.xml
out=$(mktemp -d)

# 1. 纯几何路径规划（替换 --scene 为 --cloud FILE --center X Y Z 可测自定义点云）
python 3d_ability/scripts/plan_route.py --scene flat_3m \
  --start -0.7 0 0 --goal 0.7 0 0 --linear --output "$out/flat.json"

# 2. 第七轮横槛/凸块完整闭环评测
python 3d_ability/scripts/probe_terrain.py --model "$M20_MJCF" \
  --groups bar --jobs 4 --paired --plane --smooth-ms 4 --posture --occluded \
  --save-trajectories --output "$out/bar"
```

> **计时口径**：`plan_route.py` 的 `planning_ms` 仅计建好格点后的查询；`probe_terrain.py` 的 `planning_ms` 从建图结束后起算，含规划器初始化、搜索、样条、选高与地图筛选，不含后续仿真。

### 7.2 输出文件与起落提取脚本

| 输出文件 | 内容与用途 |
|---|---|
| `protocol.json` / `results.json` | 批处理参数、门限与逐例汇总，先看 `stage` 定位最远到达阶段。 |
| `<案例>/report.json` | 单例阶段、拒绝标志、参考审计与跟踪指标（提前拒绝时缺失字段不记作 0）。 |
| `<案例>/selection.json` / `guide.json` | 地图筛选锁定记录，以及全支撑节点 `nodes`、跨越次序 `transfers`、局部状态 `contact_nodes` 与引导 `samples`。 |
| `<案例>/trajectory.npz` | 完整参考（`time, pose, feet, contact, reference`）与仿真轨迹（`q, dq, motors, measured, normal_load, lateral`）；中止时按 `time[:len(q)]` 对齐。 |

读取单次实验的四轮计划起落时刻与 X 坐标：

```bash
python - "$out/bar/bar_10/trajectory.npz" <<'PY'
import sys, numpy as np
with np.load(sys.argv[1], allow_pickle=False) as d:
    t, feet = d["time"], d["feet"]
    for i, w in enumerate(("FL", "FR", "RL", "RR")):
        for a, b in np.flatnonzero(np.diff(d["contact"][:, i])).reshape(-1, 2):
            print(w, "t [s]", t[[a, b + 1]], "x [cm]", feet[[a, b + 1], i, 0] * 100)
PY
```

### 7.3 按失败阶段排障

| `stage` | 优先检查项 |
|---|---|
| `mapping / search` | 裁剪窗口、初始支撑层、25 mm 边界裕度、起终点合法性、`portal` 距离与受阻轮道（预算耗尽不等于物理不可通行）。 |
| `spline / posture` | 接触相位重叠、IK/关节余量、自适应轮位限幅，以及 `posture_trials` 各高度增量被拒原因。 |
| `map_screen` | 支撑高差（1 mm）、轮障净空、关节余量、轮缘多边形内距与机身 ESDF 净空。 |
| `reference` | 查看 `flags`，拆分最大穿透、非轮碰撞、摆动轮触地与支撑缺失。 |
| `aborted / tracking_rejected` | 对照 `stop_reason`、`tracking_flags`、轮心最大误差、电机饱和与连续 `<3 轮承载` 时长（前者提前截断，后者跑完未达标）。 |
