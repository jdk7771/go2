(() => {
  const element = id => document.getElementById(id);
  const manifest = window.quadricManifest;
  const catalog = manifest?.scenes ?? [];
  const byId = new Map(catalog.map(scene => [scene.id, scene]));
  const groupNames = {synthetic:"合成", pcd:"PCD"};
  const roleNames = {SUPPORT:"支撑面", CEILING:"上方下表面", WALL:"墙面", UNCERTAIN:"朝向待确认"};
  const modeNames = {orbit:"三维", plan:"俯视", profile:"侧剖面", esdf:"ESDF"};
  const help = {
    orbit:"拖动旋转，滚轮缩放。点击面片查看细节。",
    plan:"从上往下看，虚线围起未观测的孔洞。",
    profile:"沿固定 Y 切开，查看同一位置的各层高度。",
    esdf:"滑动选择剖面。悬停或移动指针查看距离。",
  };
  const number = new Intl.NumberFormat("zh-CN");
  const fixed = value => (Math.abs(value) < .0005 ? 0 : value).toFixed(3);
  const viewport = element("viewport");
  const plotMessage = element("plot-message");
  const sceneSelect = element("scene-select");
  const slicePosition = element("slice-position");
  const layerControls = [...element("view-layers").querySelectorAll("input")];
  const pending = new Map();
  window.quadricScenes = {};

  let active = null, data = null, group = "synthetic", mode = "orbit", selection = null;

  function node(tag, text, className) {
    const result = document.createElement(tag);
    if (text !== undefined) result.textContent = text;
    if (className) result.className = className;
    return result;
  }

  function showMessage(text) {
    plotMessage.textContent = text ?? "";
    plotMessage.hidden = !text;
  }

  if (!catalog.length) {
    showMessage("地图数据未载入。请运行项目的导出脚本后刷新。");
    return;
  }
  element("comparison-download").hidden = !manifest.hasComparison;

  let viewer;
  try {
    viewer = window.QuadricViewer.create(viewport, {
      onSelect(patch) { selection = patch; updateResults(); },
      onProbe(point) {
        if (!point || mode !== "esdf") {
          element("viewport-help").textContent = help[mode];
          return;
        }
        const distance = point.sample >= point.clipCm ?
          `≥ ${(point.clipCm/100).toFixed(2)} m` : `${(point.sample/100).toFixed(2)} m`;
        element("viewport-help").textContent =
          `X ${point.x.toFixed(2)} m · Z ${point.z.toFixed(2)} m · 障碍距离 ${distance}`;
      },
    });
  } catch (error) {
    showMessage(error.message);
    return;
  }

  function loadGeometry(id) {
    if (window.quadricScenes[id]) return Promise.resolve(window.quadricScenes[id]);
    if (pending.has(id)) return pending.get(id);
    // A static script works over both local file URLs and an HTTP server.
    const promise = new Promise((resolve, reject) => {
      const script = node("script");
      script.src = `data/${id}.js`;
      script.onload = () => {
        script.remove();
        if (window.quadricScenes[id]) resolve(window.quadricScenes[id]);
        else reject(new Error("场景数据为空"));
      };
      script.onerror = () => {
        script.remove();
        reject(new Error("场景文件读取失败"));
      };
      document.head.append(script);
    }).finally(() => pending.delete(id));
    pending.set(id, promise);
    return promise;
  }

  function renderNavigation() {
    for (const button of element("scene-groups").querySelectorAll("button")) {
      button.setAttribute("aria-pressed", String(button.dataset.group === group));
    }
    const entries = catalog.filter(scene => scene.kind === group).map(scene => {
      const button = node("button",scene.title,"scene-button");
      button.type = "button";
      button.setAttribute("aria-current",String(scene.id === active));
      button.addEventListener("click", () => {
        if (scene.id === active && data) return;
        window.location.hash = scene.id;
        selectScene(scene.id);
        if (document.activeElement === document.body) {
          const selected = element("scene-list").querySelector('[aria-current="true"]');
          selected?.focus({preventScroll:true});
        }
      });
      return button;
    });
    element("scene-list").replaceChildren(...entries);
    sceneSelect.value = active;
  }

  for (const [kind, label] of Object.entries(groupNames)) {
    const button = node("button",label);
    button.type = "button";
    button.dataset.group = kind;
    button.addEventListener("click", () => { group = kind; renderNavigation(); });
    element("scene-groups").append(button);
    const options = node("optgroup");
    options.label = label;
    for (const scene of catalog.filter(item => item.kind === kind)) {
      const option = node("option", scene.title);
      option.value = scene.id;
      options.append(option);
    }
    sceneSelect.append(options);
  }
  sceneSelect.addEventListener("change", () => {
    const id = sceneSelect.value;
    window.location.hash = id;
    selectScene(id);
  });

  async function selectScene(id) {
    const scene = byId.get(id);
    if (!scene || id === active && data) return;
    active = id;
    group = scene.kind;
    data = null;
    selection = null;
    element("scene-title").textContent = scene.title;
    element("scene-description").textContent = scene.description;
    element("scene-context").replaceChildren(
      document.createTextNode(scene.kind === "pcd" ? "PCD 切片 " : "合成场景 "),
      node("span","3 m × 3 m"),
    );
    document.title = `${scene.title} · 地形建图查看器`;
    renderNavigation();
    viewport.setAttribute("aria-busy","true");
    showMessage("正在载入地图…");
    updateResults();
    try {
      const geometry = await loadGeometry(id);
      if (active !== id) return;
      data = geometry;
      const {slice,y} = viewer.setScene(geometry);
      slicePosition.max = data.field.shape[1]-1;
      slicePosition.value = slice;
      setSliceLabel(y);
      showMessage(null);
      updateMode();
      updateResults();
    } catch (error) {
      if (active === id) showMessage(`${error.message}，可切换场景后重试。`);
    } finally {
      if (active === id) viewport.setAttribute("aria-busy","false");
    }
  }

  function setSliceLabel(y) {
    element("slice-value").textContent = `Y = ${Math.abs(y) < 1e-5 ? "0.00" : y.toFixed(2)} m`;
    element("slice-position").setAttribute("aria-valuetext",element("slice-value").textContent);
  }

  function legendFor(view) {
    if (view === "esdf") return [
      ["occupied","占据体素"], ["support","距障碍近"], ["far","距障碍远"], ["points","剖面回波"],
    ];
    return [
      ["support","支撑面"], ["ceiling","上方下表面"], ["wall","侧壁"],
      ...(data.counts.uncertain ? [["uncertain","朝向待确认"]] : []),
      ...(view === "profile" ? [] : [["links","拓扑边"]]), ["points","观测点"],
    ];
  }

  function updateMode() {
    viewer.setMode(mode);
    const spatial = mode === "orbit" || mode === "plan";
    element("reset-camera").hidden = !spatial;
    element("zoom-controls").hidden = !spatial;
    element("slice-controls").hidden = spatial;
    element("viewport-help").textContent = help[mode];
    viewport.setAttribute("aria-label",`${byId.get(active).title}的${modeNames[mode]}视图`);
    for (const button of element("view-switch").querySelectorAll("button")) {
      button.setAttribute("aria-pressed",String(button.dataset.mode === mode));
    }
    for (const input of layerControls) {
      input.parentElement.hidden = (input.dataset.layer === "links" && !spatial) ||
        (input.dataset.layer === "surfaces" && mode === "esdf");
    }
    element("plot-legend").replaceChildren(...legendFor(mode).map(([key,title]) =>
      node("span",title,`legend-item ${key}`)));
  }

  function updateView(next) {
    if (!data || !(next in modeNames)) return;
    mode = next;
    updateMode();
  }

  for (const button of element("view-switch").querySelectorAll("button")) {
    button.addEventListener("click", () => updateView(button.dataset.mode));
  }
  for (const input of layerControls) {
    input.addEventListener("change", () => viewer.show(input.dataset.layer,input.checked));
  }
  for (const button of element("zoom-controls").querySelectorAll("button")) {
    button.addEventListener("click", () => viewer.zoom(button.dataset.zoom === "in" ? 1.2 : 1/1.2));
  }
  slicePosition.addEventListener("input", () => {
    if (data) setSliceLabel(viewer.setSlice(Number(slicePosition.value)));
  });
  element("reset-camera").addEventListener("click", viewer.reset);

  function facts(rows) {
    const list = node("dl",undefined,"fact-list");
    for (const [label,value] of rows) {
      const row = node("div");
      row.append(node("dt",label),node("dd",value));
      list.append(row);
    }
    return list;
  }

  function setInsight(label, value, unit, detail = "", action = null) {
    element("insight-label").textContent = label;
    const metric = element("insight-value");
    metric.replaceChildren(document.createTextNode(value));
    if (unit) metric.append(node("span",unit,"unit"));
    element("insight-detail").textContent = detail;
    element("insight-detail").hidden = !detail;
    const button = element("insight-action");
    button.hidden = !action;
    if (action) {
      button.textContent = action === "profile" ? "查看侧剖面" : "查看俯视图";
      button.onclick = () => {
        updateView(action);
        if (action === "profile") {
          const index = Math.round(-data.field.origin[1]/data.field.step);
          slicePosition.value = index;
          setSliceLabel(viewer.setSlice(index));
        }
      };
    }
  }

  function renderBenchmark(metrics) {
    const section = element("benchmark");
    section.hidden = !metrics;
    if (!metrics) return;
    const top = Math.max(metrics.before,metrics.after,1e-9);
    const bars = Object.entries({before:"V1 优化前",after:"V1 优化后"}).map(([key,name]) => {
      const row = node("div",undefined,`benchmark-row ${key}`);
      const label = node("div",undefined,"benchmark-label");
      label.append(node("span",name),node("strong",`${metrics[key].toFixed(2)} ms`));
      const bar = node("div",undefined,"bar");
      bar.setAttribute("aria-hidden","true");
      const fill = node("span");
      fill.style.width = `${metrics[key]/top*100}%`;
      bar.append(fill);
      row.append(label,bar);
      return row;
    });
    element("benchmark-bars").replaceChildren(...bars);
    element("benchmark-detail").textContent = `V1 优化后 P95 · ${metrics.p95.toFixed(2)} ms`;
  }

  function updateResults() {
    if (!data) {
      setInsight("场景结果","—");
      element("scene-facts").replaceChildren();
      renderBenchmark(null);
      return;
    }
    const {counts, center, benchmark} = data;
    const groundPose = center.poses[0];
    const range = groundPose ? groundPose.heights.map(fixed).join("–") : null;
    if (center.clearance !== null) {
      setInsight("中心净空",fixed(center.clearance),"m",range ? `机身高度 ${range} m` : "", "profile");
    } else if (active === "slope_30deg" && range) {
      setInsight("30° 坡面机身高度",range,"m","以建图中心为高程原点", "profile");
    } else if (active === "gap_and_rail" && counts.gapCrest !== null) {
      setInsight("横杆凸起",fixed(counts.gapCrest),"m",`${counts.gap} 条沟壑跨越候选`,"plan");
    } else if (active === "multi_steps") {
      setInsight("台阶跨越候选",number.format(counts.step),"条",
        benchmark ? `V1 优化前 ${number.format(benchmark.beforeStep)} 条` : "", "plan");
    } else {
      setInsight("拟合面片",number.format(counts.patches),"片",
        counts.patches === 0 ? "稀疏回波进入障碍场，当前没有支撑面。" : "",
        ["l_shape_with_hole","lidar_occluded_noisy"].includes(active) ? "plan" : null);
    }
    const rows = [
      ["支撑面 · 下表面 · 墙面",`${counts.support} · ${counts.ceiling} · ${counts.wall}`],
      ...(counts.uncertain ? [["朝向待确认", number.format(counts.uncertain)]] : []),
      ["体素质心",number.format(counts.points)],
      ["障碍体素",number.format(data.field.occupied)],
    ];
    if (counts.rmseMm !== null) rows.push(["拟合内点 RMSE",`${counts.rmseMm.toFixed(2)} mm`]);
    const blocks = [facts(rows)];
    if (selection) {
      const patch = node("div",undefined,"patch-selection");
      patch.append(node("strong",`面片 ${selection.id} · ${roleNames[selection.role]}`),
                   node("p",`${selection.model === "PLANE" ? "平面" : "二次曲面"} · ${number.format(selection.inliers)} 个内点 · ${selection.rmseMm.toFixed(2)} mm`,"section-meta"));
      if (selection.role === "SUPPORT" && selection.densityConfidence < 1) {
        patch.append(node("p",`采样密度置信度 ${selection.densityConfidence.toFixed(2)}`,"section-meta"));
      }
      blocks.push(patch);
    }
    element("scene-facts").replaceChildren(...blocks);
    renderBenchmark(benchmark);
  }

  function sceneInHash() {
    const id = window.location.hash.slice(1);
    return byId.has(id) ? id : catalog[0].id;
  }
  window.addEventListener("hashchange", () => {
    const id = sceneInHash();
    if (id !== active) selectScene(id);
  });
  selectScene(sceneInHash());
})();
