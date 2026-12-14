# 3 m 多层有界分片二次曲面地图

从 LiDAR 点云构建以机器人为中心的局部地图。每个面片包含全局隐式二次型、带孔有效域、拟合误差与参数协方差，以及相邻面片关系。支撑面、悬挑下表面和立面分别建模，墙面、下表面与未拟合回波同时进入 4 cm 障碍 ESDF。

## 安装与运行

需要 Python 3.10 或更新版本。C++ 后端在首次选择时使用 C++17、Eigen3 和 OpenMP 构建动态库，默认编译器为 `g++`，可用 `CXX` 与 `EIGEN3_INCLUDE_DIR` 覆盖。Python 后端依赖 NumPy 和 SciPy，出图需要 Matplotlib。

```bash
python -m pip install -e '.[demo,test]'
python -m pytest -q
python scripts/run_mapping_demo.py --backend cpp --threads 4
OPENBLAS_NUM_THREADS=1 python scripts/benchmark_speed_and_quality.py --threads 4
```

也可以在已安装相关依赖的解释器下直接用源代码运行。

```bash
PYTHONPATH=src python -m unittest discover -s tests
PYTHONPATH=src python scripts/run_mapping_demo.py --backend python --scene low_beam_042
```

演示默认处理全部 10 个合成场景和 6 个本地点云样本。可重复传入 `--scene` 选择多个场景，或传入 `--samples` 读取其他目录里的 PCD。点云读取接口支持 ASCII 和未压缩 binary PCD、NPY、包含 `points` 的 NPZ、CSV 以及空白分隔文本。

| 交付物 | 内容 |
| --- | --- |
| [建图报告](docs/mapping_report.md) | 算法、验收结果、耗时及模块三和模块四的接入示例 |
| [建图参数](configs/default_3m.json) · [M20 几何参数](configs/robot_m20.json) | 以米为单位的窗口、分割、有效域、ESDF 和机器人包络 |
| [质量 CSV](outputs/quality.csv) · [质量 JSON](outputs/quality.json) | 16 个场景的面片数、拟合残差、净空和覆盖率 |
| [基准 CSV](outputs/benchmark.csv) · [基准 JSON](outputs/benchmark.json) · [后端对拍](outputs/backend_parity.csv) | 预热后的分项耗时中位数与 P95、几何结果对比 |
| [矮梁侧视](outputs/figures-single/low_beam_042.png) · [沟壑俯视](outputs/figures-single/gap_and_rail.png) · [山地三维](outputs/figures-single/mountain.png) | 每个场景一张图，可从[单图图集](docs/mapping_report.md#单图图集)打开其余场景 |
| [复审优化结果](docs/mapping_report.md#复审优化结果) · [前后对照 CSV](outputs/refinement_comparison.csv) | 斜坡和矮梁姿态包络、跨越边数量及分项耗时 |

## 浏览器查看器

第七轮规划实验另有[实验看板](web/experiments/index.html)，支持通过率对照、失败定位、逐例筛选及仿真轨迹回放。在仓库根目录运行下列命令，打开 <http://127.0.0.1:8765/web/experiments/>。数据更新方法见[看板说明](web/experiments/README.md)。

```bash
python -m http.server 8765 --bind 127.0.0.1 --directory 3d_ability
```

用浏览器打开 [web/index.html](web/index.html) 即可浏览已导出的地图。页面一次显示三维、俯视、侧剖面或 ESDF 中的一种视图，并列出场景指标和本轮优化前后的建图耗时。

也可从项目根目录启动本地服务，再打开 `http://127.0.0.1:8000/`。

```bash
python -m http.server 8000 --bind 127.0.0.1 --directory web
```

算法或场景更新后，重新导出网页数据。

```bash
PYTHONPATH=src python scripts/export_web_demo.py --backend cpp --threads 4
```

## API

```python
from quadric_map import MapConfig, PiecewiseQuadricMap, RobotEnvelopeConfig, read_cloud

config = MapConfig.from_json("configs/default_3m.json")
robot = RobotEnvelopeConfig.from_json("configs/robot_m20.json")
mapping = PiecewiseQuadricMap(config, robot, backend="cpp", threads=4)
mapping.build(read_cloud("data/samples/hill.pcd"), center=(0., 0., .30))

supports = mapping.supports_at(0., 0.)
poses = mapping.q_geo(0., 0., yaw=0.)
if supports:
    hit = supports[0]
    patch = mapping.patches[hit.patch_id]
    headroom = mapping.clearance_at(*hit.point)
    distance, grad, margin, margin_grad = patch.bounded_distance(hit.point)
    curvature_min, curvature_max, gaussian, mean = patch.curvatures(patch.local(hit.point)[:2])
    obstacle_distance, obstacle_grad = mapping.esdf.distance_gradient(hit.point + (0, 0, .25))
```

`build` 用点云世界坐标构建一帧。已知坐标系一致的传感器原点时可传入 `viewpoints`。查询沿竖直线检查实际有效域，按高度返回支撑，航向角以弧度输入。无有效支撑时 `clearance_at` 返回 `None`，有支撑且其上方无面片回波时返回 `inf`。

`q_geo` 返回各支撑层的世界 Z 高度区间、标称姿态、四轮接触裕量和机身障碍裕量。机器人配置中的机身高沿四轮拟合支撑面的法向计量。包络用有界曲面筛选高度，再用原始障碍回波和机身 OBB 检查碰撞。跨越边记录几何候选，ESDF 提供栅格障碍距离与梯度。
