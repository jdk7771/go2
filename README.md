# M20 三维运动规划

`clean` 分支保留一条可独立验证的研究基线。输入点云和起终位姿，先查找四轮支撑与抬轮次序，再为机身和四轮生成连续参考，用 MuJoCo 检查跟踪结果。旧双轮优化器、历轮专项实验、网页和历史输出可在 `trajot` 的 `7e8e42a` 中查阅。

## 从哪里读

| 研究问题 | 主要代码 | 当前能力 |
|---|---|---|
| 地形能提供哪些支撑和净空？ | [quadric_map](3d_ability/src/quadric_map) · [feasibility.py](3d_ability/src/planning/feasibility.py) | 有界曲面、支撑层、三维占据与障碍距离、机身可行姿态查询 |
| 如何降低规划维度？ | [route.py](3d_ability/src/quadric_map/route.py) · [contact_search.py](3d_ability/src/quadric_map/contact_search.py) | 以机身位置和航向做粗搜索，局部展开单轮摆动和三轮支撑 |
| 如何生成可执行参考？ | [model.py](3d_ability/src/m20/model.py) · [spline.py](3d_ability/src/m20/spline.py) | 从 MJCF 读取几何和关节限位，固定接触顺序，优化机身位置、俯仰与轮位 |
| 执行结果是否可信？ | [map_plan.py](3d_ability/src/m20/map_plan.py) · [simulation.py](3d_ability/src/m20/simulation.py) · [safety.py](3d_ability/src/m20/safety.py) | 地图筛选、参考审计、力矩跟踪和失败原因记录。地图筛选用于压力测试入口 |

## 最小运行

从仓库根目录执行。基础依赖为 Python 3.10+、NumPy 和 SciPy，版本见 [pyproject.toml](3d_ability/pyproject.toml)。第一步只生成几何候选，无需 MuJoCo。

```bash
export PYTHONPATH=3d_ability/src PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
work=$(mktemp -d)
python 3d_ability/scripts/plan_route.py --scene flat_3m \
  --start -0.7 0 0 --goal 0.7 0 0 --linear --output "$work/guide.json"
```

跟踪需要 MuJoCo 3.8.x 与外部 M20 XML 和配套网格资源。先将 `M20_MJCF` 设为模型 XML 路径。在同一个终端中运行下列命令。

```bash
python 3d_ability/scripts/plan_m20.py --model "$M20_MJCF" \
  --scene flat --route "$work/guide.json" --output "$work/flat"
python 3d_ability/scripts/plan_m20.py --model "$M20_MJCF" \
  --scene stairs --adaptive-wheel-bounds --output "$work/stairs"
python 3d_ability/scripts/probe_terrain.py --model "$M20_MJCF" \
  --groups control gap pcd --output "$work/probe"
```

外部引导与仿真场景必须匹配。省略 `--route` 时使用内置起终点重新规划。`five_point_v1` 使用世界系、米和弧度，轮序为 FL、FR、RL、RR。`available` 表示可用支撑，`contact` 表示计划接地。查看 `report.json` 的 `reference_flags`、`simulation.tracking_flags` 与 `passed`，批量实验查看 `results.json` 的每项 `stage`。

## 测试与局限

```bash
python -m unittest discover -s 3d_ability/tests
```

完整测试需要上述 M20 模型和 MuJoCo，还会编译可选的 C++17 加速后端，需要 Eigen3、OpenMP 和 C++ 编译器。可通过 `EIGEN3_INCLUDE_DIR` 和 `CXX` 指定头文件目录和编译器。部分模型测试在缺少模型时会跳过。

- 低维粗搜索可能合并不同身体构型。自适应选择全身自由度、预测出口状态与在线重规划仍待研究。
- 多帧建图从第一帧起连续调用 `integrate_scan`。先调用 `build` 再融合时，首帧原始点没有进入累积点集。
- 窄沟可能被拟合为连续支撑。PCD 仿真高度场从观测点插值得到，只能检验一致性。仿真通过不能替代实机验证。

## CASSR 连续落足规划（M20 复现）

[cassr/](cassr/README.md) 目录包含基于 M20 轮足机器人的 **CASSR**（arXiv:2603.02989）四轮连续落足规划复现，涵盖闭式 3-DOF 解析 IK 与工作空间标定、四轮连续可达域 A\* 传播、联合安全边距 QP 提取，以及 Isaac Sim 6.2 RTX 三场景 3D 联动演示视频（见 [cassr/videos/cassr_m20_showcase.mp4](cassr/videos/cassr_m20_showcase.mp4)）。

```bash
PYTHONPATH=cassr/src python3 -m unittest discover -s cassr/tests -v
PYTHONPATH=cassr/src python3 cassr/scripts/cassr_m20_demo.py --scenario stairs
```
