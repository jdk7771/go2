# M20 实验看板

无需 Node.js、打包工具或外部 CDN。统计使用第七轮实验的实际报告快照，视频和原始报告从本机实验目录读取。

在仓库根目录启动后，打开 <http://127.0.0.1:8765/web/experiments/>。

```bash
python -m http.server 8765 --bind 127.0.0.1 --directory 3d_ability
```

也可直接用浏览器打开 `index.html`。视频和原始报告需要保留 `3d_ability/simulation_runs/stress-QokXqkKk` 目录。统计快照不依赖服务，轨迹图表由导出时保存的约 400 帧采样记录绘制，不能用于替代逐帧审计。视频和图表的播放进度独立。

更新实验后，在仓库根目录重新导出。NumPy 可用时还会导出视频对应的五点参考路径、实际机身位置和接触力。

```bash
python 3d_ability/scripts/export_experiment_dashboard.py \
  3d_ability/simulation_runs/stress-QokXqkKk
```

- 主实验、补充请求和平移横槛调试可分开查看。全部请求只供浏览，不构成独立成功率估计。
- 基线由 `base`、`holdout_base`、`sills` 的对应请求组成。第一组改动由 `improved`、`holdout_new` 组成。组合版读取 `combined`。38 mm 半径消融读取 `fine`。
- 基线通过数只统计与当前方案共同运行的请求。未运行项不计入通过率分母。
- 点击地形对照条可筛选表格，点击记录可查看失败原因、穿透、关节选高试探和原始报告。
- 规划时间来自并行实验。侧滑、执行器饱和和穿透分别保留，不能只根据通过率评估实机可用性。

已用无窗口 Chrome 检查桌面与手机布局、各组分母、方案切换、搜索、案例选择、视频加载、图表拖动及播放，未发现浏览器脚本异常。
