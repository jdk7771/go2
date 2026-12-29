# M20 轮足机器人 CASSR 连续落足规划复现与 Isaac Sim 3D 可视化

> 参考论文：J. Wang and S. Tonneau, **"CASSR: Continuous A-Star Search through Reachability for real time footstep planning"**, arXiv:2603.02989, 2026.

本目录包含在 **Deep Robotics M20** 轮足机器人上完整实现的 **CASSR 连续落足规划框架**，涵盖 URDF 解析逆运动学（IK）与工作空间标定、四轮连续可达域 A\* 搜索、联合安全边距二次规划（QP）轨迹提取，以及 **Isaac Sim 6.2 RTX** 真实 `M20.usd` 全关节联动视频渲染。

---

## 1. 系统总览

```mermaid
flowchart LR
    A["M20.urdf 参数与关节限位"] --> B["闭式 3-DOF 解析 IK<br/>(误差 < 1.5e-16 m)"]
    B --> C["四腿 IK 可达域标定<br/>W_fl, W_fr, W_hl, W_hr"]
    D["3D 凸平面接触面集合<br/>(台阶 / 梅花桩 / 绕行桥)"] --> E["表面拓扑图 Dijkstra 启发式"]
    C --> F["四轮连续可达域 A*<br/>Minkowski 和 + 凸多边形裁剪"]
    E --> F
    F --> G["联合安全边距 QP<br/>(Chebyshev 中心 + 站姿对称 + 机身平滑)"]
    G --> H["3D 轮足落点 + 机身位姿轨迹<br/>(全步态 IK 误差 0.00 mm)"]
    H --> I["Isaac Sim 6.2 RTX 渲染<br/>真实 M20.usd + 实时 2D 连续域小地图"]
```

### 目录结构

| 文件 | 职责 |
| :--- | :--- |
| [src/cassr_m20/m20_kinematics.py](src/cassr_m20/m20_kinematics.py) | M20 闭式 3-DOF 腿部 FK/IK、机身四腿联合 IK、垂直高度带内凸多边形可达域标定 |
| [src/cassr_m20/quadruped_cassr.py](src/cassr_m20/quadruped_cassr.py) | 四轮连续可达域 A\* 传播、$O(n+m)$ Minkowski 和、表面拓扑图启发式、联合安全边距 QP 提取 |
| [src/cassr_m20/cassr.py](src/cassr_m20/cassr.py) | 基础凸多边形几何操作、接触面/可达域定义与单链 CASSR 兼容接口 |
| [scripts/cassr_m20_demo.py](scripts/cassr_m20_demo.py) | `stairs`、`stepping_stones`、`local_minima` 三个 M20 尺度 3D 场景与 JSON 导出入口 |
| [scripts/benchmark_cassr_m20.py](scripts/benchmark_cassr_m20.py) | 连续 CASSR 与 5 cm 离散网格 A\* 对照基准脚本 |
| [scripts/render_cassr_isaac_video.py](scripts/render_cassr_isaac_video.py) | Isaac Sim 6.2 RTX 渲染脚本（真实 `M20.usd` 16 关节联动 + 实时 2D 连续域小地图） |
| [tests/test_cassr.py](tests/test_cassr.py) | FK/IK、工作空间标定、楼梯、倾斜接触面与死胡同绕行测试 |
| `videos/` | 已渲染的 1280×720 30fps H.264 演示视频（含三场景合集 `cassr_m20_showcase.mp4`） |

---

## 2. 核心算法与数学细节

### 2.1 M20 闭式 3-DOF 解析 IK 与工作空间标定

依据 M20 URDF 真实尺寸：四髋原点 `(±0.3141, ±0.0685, 0.0)` m，侧向偏置 $d_y = \pm 0.158076\text{ m}$，大腿与小腿 $L_1 = L_2 = 0.25\text{ m}$，车轮半径 $R = 0.09\text{ m}$；`hipx` 绕 `(-1, 0, 0)`，`hipy` 与 `knee` 绕 `(0, -1, 0)`，默认 X 型屈膝（前腿 `knee > 0`，后腿 `knee < 0`）。

对机体系下相对髋原点的目标轮心 $(x, y, z)$：
1. 由 $y^2 + z^2 = d_y^2 + {z'}^2$ 得 $z' = -\sqrt{y^2 + z^2 - d_y^2}$，解析解得 `hipx`：
   $$q_0 = \operatorname{atan2}(z' y - d_y z,\; d_y y + z' z)$$
2. 在矢状面 $(x, z')$ 内按二连杆余弦定理解得 `knee` 与 `hipy`：
   $$q_2 = s_k \arccos\!\left(\frac{x^2 + {z'}^2 - L_1^2 - L_2^2}{2 L_1 L_2}\right), \quad q_1 = \operatorname{atan2}(x, -z') - \operatorname{atan2}(L_2 \sin q_2,\; L_1 + L_2 \cos q_2)$$

997 组随机姿态实测：解析 FK 与 URDF 4×4 链式变换误差 `< 1.42e-16 m`，`FK → IK → FK` 闭环误差 `< 1.27e-16 m`。在机身高度 `0.48 m`、高差 `[-0.05, +0.12] m` 区间内射线采样标定四条腿各自的凸八边形可达域 $\mathcal{W}_e$（含中线防自碰撞保护）。

### 2.2 四轮连续可达域 A\* 传播（Quadruped CASSR）

采用对角静态爬行步序 `fl → hr → fr → hl`。每个搜索节点维护四轮所在接触面、各自连续可行落足块 $\mathcal{P}_j$、连续机身可行区域 $\mathcal{B}_k$、离散偏航角 $\theta_k$ 及每条腿的表面非重入集合。当抬起摆动轮 $e$ 并尝试偏航 $\theta'$ 与候选表面 $\mathcal{S}$ 时：

1. **三轮支撑时的连续机身可行域**：
   $$\mathcal{B}_3 = \big(\mathcal{B}_k \oplus \mathcal{D}_{\text{shift}}\big) \cap \bigcap_{j \neq e} \Big(\mathcal{P}_j \oplus \big(-R(\theta')\mathcal{W}_j\big)\Big)$$
2. **摆动轮连续落足区域**（$O(n+m)$ 旋转卡壳 Minkowski 和 + 凸多边形裁剪）：
   $$\mathcal{P}_e' = \big(\mathcal{B}_3 \oplus R(\theta')\mathcal{W}_e\big) \cap \mathcal{S}$$
3. **落足后的四轮连续机身可行域**：
   $$\mathcal{B}_{k+1} = \mathcal{B}_3 \cap \Big(\mathcal{P}_e' \oplus \big(-R(\theta')\mathcal{W}_e\big)\Big)$$

搜索前预先对接触面集合建一步可达拓扑图并用 Dijkstra 计算各面到终点的最短测地距离，结合欧氏距离作为启发函数，使 A\* 在死胡同局部极小场景中自动带偏航角绕行。

### 2.3 联合安全边距二次规划（QP）提取

在 A\* 确定的接触面与偏航序列上，对全部落足点 $\{p_k\}_{k=1}^K$ 与机身中心 $\{b_k\}_{k=1}^K$ 联合优化：

$$\min_{\{p_k, b_k\}} \sum_{k=1}^K \Big[ w_{\text{safe}} \|p_k - c_{\text{cheb}}(\mathcal{P}_k)\|^2 + w_{\text{nom}} \sum_{j=1}^4 \|p_{k,j} - (b_k + R(\theta_k) o_j)\|^2 + w_{\text{smooth}} \|b_k - 2 b_{k-1} + b_{k-2}\|^2 \Big] + w_{\text{goal}} \|b_K - g_{\text{xy}}\|^2$$

满足线性半空间硬约束：所有落足点位于缩进 `3.0 cm` 安全边距的接触面内部，且每一步四轮均在机身旋转可达域内。短序列用 SciPy `SLSQP` + 凸投影精修，长序列及无 SciPy 环境使用纯 NumPy 交替凸投影求解。

### 2.4 Isaac Sim 6.2 RTX 渲染关键点

- 三个支撑轮严格锁死在各自 3D 接触面上，唯一摆动轮走平滑抬腿弧线跨过台阶立面与沟壑，车轮按位移自转，每帧通过 `solve_body_ik` 写入 16 关节状态；
- 使用 `--viz kit` + `omni.replicator.core` 离屏抓取 1280×720 RGB，并同步调用 `set_joint_position_target` 与渲染前二次姿态锁定，避免 PD 控制器下拉导致轮底穿模；
- 右下角实时叠加俯视 2D 连续可达域小地图（琥珀色 $\mathcal{P}_k$、青色 $\mathcal{B}_k$、机身轨迹与四轮位置）。

---

## 3. 实验结果与预览

| 场景 | 步数 | 扩展节点数 | 规划耗时（含 QP） | 最小边缘安全裕度 | 全步态最大 IK 误差 | 视频 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `stairs`（5 × 11 cm 阶梯） | 37 | 174 | ~0.96 s | `≥ 3.0 cm` | `0.00 mm` | [cassr_m20_stairs.mp4](videos/cassr_m20_stairs.mp4) |
| `stepping_stones`（12 块梅花桩） | 47 | 211 | ~1.63 s | `≥ 3.0 cm` | `0.00 mm` | [cassr_m20_stepping_stones.mp4](videos/cassr_m20_stepping_stones.mp4) |
| `local_minima`（死胡同绕行） | 52 | 379 | ~1.49 s（QP `154 ms`） | `≥ 3.0 cm` | `0.00 mm` | [cassr_m20_local_minima.mp4](videos/cassr_m20_local_minima.mp4) |
| **三场景合集** | — | — | — | — | — | [cassr_m20_showcase.mp4](videos/cassr_m20_showcase.mp4) |

**1. 多级阶梯攀爬（`stairs`）**
![M20 CASSR Ascending Stairs](images/cassr_m20_stairs.png)

**2. 离散交错梅花桩（`stepping_stones`）**
![M20 CASSR Staggered Stepping Stones](images/cassr_m20_stepping_stones.png)

**3. 死胡同局部极小绕行与偏航转向（`local_minima`）**
![M20 CASSR Local Minima Detour](images/cassr_m20_local_minima.png)

---

## 4. 快速运行

### 带重力的梅花桩跟踪试验

四轮规划器接受可表示为 `z = ax + by + c` 的凸平面。搜索仍在 XY 投影中传播可达域，高差剪枝和启发式采用各桩代表高度。提取时按实际落点的 XY 求 Z。旧版单链搜索仍限定水平面。

沿用 12 块梅花桩的 XY 布局和中心高度，只调整桩顶坡度。MuJoCo 使用自由基座模型、重力和轮地接触。跟踪器从起点初始化一次，之后由关节力矩驱动。报告还包含从 CASSR 第一次上桩后的站姿初始化的一秒站立试验。

```bash
PYTHONPATH=cassr/src:3d_ability/src OPENBLAS_NUM_THREADS=1 \
  python3 -B cassr/scripts/run_m20_stones_mujoco.py \
  --model "$M20_MJCF" --output outputs/cassr-stones-new \
  --angles 0 5 10 15 -10
```

`--model` 指向 M20 MJCF，需保留其关联的网格文件。`--output` 使用新目录，生成 `report.json` 和各角度的跟踪记录。

添加 `--keep-running` 可在离线仿真中记录跟踪失败并继续观察后续运动。报告保留首个故障时刻，失败轨迹仍记为失败。积分器报数值错误时保存此前有效的样本。

添加 `--weight-transfer` 会保留 CASSR 落点和抬轮次序，在抬轮前调整机身位置，并使用带单向力约束的摩擦锥近似分配接触力。该选项还按 Isaac 演示在桩顶基准以下 4 cm 放置地面。力分配模型沿用世界 Z 作为竖向，MuJoCo 的接触求解使用实际地形几何。

### CASSR 规划与 Isaac Sim 渲染

从仓库根目录执行。规划测试仅需 Python 3.10+ 和 NumPy。

```bash
# 运行全部单元测试
PYTHONPATH=cassr/src python3 -m unittest discover -s cassr/tests -v

# 运行四轮 CASSR 规划并输出 JSON
PYTHONPATH=cassr/src python3 cassr/scripts/cassr_m20_demo.py --scenario stairs
PYTHONPATH=cassr/src python3 cassr/scripts/cassr_m20_demo.py --scenario stepping_stones
PYTHONPATH=cassr/src python3 cassr/scripts/cassr_m20_demo.py --scenario local_minima
```

在安装有 Isaac Sim 6.2 / `rl_training`（M20 USD 资源）的 `m20-rl` 环境中重渲 3D 视频：

```bash
python cassr/scripts/render_cassr_isaac_video.py --scenario all --viz kit
```
