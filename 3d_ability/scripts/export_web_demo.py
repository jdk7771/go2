#!/usr/bin/env python3
"""Export current local maps for the buildless browser viewer."""

import argparse
import base64
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from quadric_map import MapConfig, PiecewiseQuadricMap, RobotEnvelopeConfig
from quadric_map.audit import audit_map
from quadric_map.scenes import Scene, blind_beam_scene, sample_scenes, synthetic_scenes, xy_grid
from quadric_map.visualization import _patch_faces


ROOT = Path(__file__).resolve().parents[1]
SCENES = {
    "low_beam_042": ("矮梁净空", "同一位置的地面、梁底和梁顶"),
    "blind_beam_042": ("单层梁底", "紫色为朝向待确认的梁底，限制地面净空"),
    "multi_steps": ("三级台阶", "查看踏面、立面和跨级候选"),
    "gap_and_rail": ("沟壑与横杆", "俯视可看到无支撑的沟壑与横杆回波"),
    "l_shape_with_hole": ("L 形地面与孔洞", "查看内部孔洞和外侧凹口"),
    "slope_30deg": ("30° 空旷坡", "四轮随坡面倾斜，机身高度区间沿世界 Z 返回"),
    "table_multilayer": ("桌面与桌底", "在同一水平位置查看三层交点"),
    "tilted_channel_30deg": ("斜顶通道", "改变 Y 剖面位置可比较顶板高度"),
    "lidar_occluded_noisy": ("激光遮挡", "从俯视观察遮挡造成的未知区域"),
    "arched_ramp_and_dome": ("弯拱坡道与鼓包", "查看二次曲面的连续起伏"),
    "wavy_terrain": ("起伏地形", "同一地形由相邻曲面片拼接"),
    "flat_3m": ("平整地面", "检查 3 m 窗口中的单个支撑面"),
    "hill": ("丘陵", "丘陵 PCD 局部切片"),
    "mountain": ("山地", "山地 PCD 中的坡面和陡壁"),
    "forest": ("林地", "林地 PCD 中的支撑与未拟合回波"),
    "desert": ("沙地", "沙地 PCD 局部切片"),
    "vocano": ("火山地形", "火山地形 PCD 局部切片"),
    "quick": ("稀疏点云", "自适应邻域恢复缓坡支撑"),
}


def read_comparison(path):
    if not path.is_file():
        return {}
    fields = {
        "before": "before_total_median_ms",
        "after": "after_total_median_ms",
        "p95": "after_total_p95_ms",
        "beforeStep": "before_step",
        "beforeGap": "before_gap",
    }
    with path.open(encoding="utf-8", newline="") as stream:
        return {
            row["scene"]: {name: float(row[column]) for name, column in fields.items()}
            for row in csv.DictReader(stream)
        }


def encode_field(esdf, center):
    clip_cm = 45
    occupied = int(esdf.occupied.sum())
    values = None
    if occupied:
        # Keep entire Y slices contiguous. The visualization limits the color range.
        cells = np.clip(np.round(esdf.signed_distance * 100), -clip_cm, clip_cm)
        cells = np.ascontiguousarray(cells.transpose(1, 2, 0), dtype=np.int8)
        values = base64.b64encode(cells.tobytes()).decode("ascii")
    return {
        "origin": np.round(esdf.origin-center, 6).tolist(),
        "shape": esdf.occupied.shape,
        "step": esdf.resolution,
        "clipCm": clip_cm,
        "data": values,
        "occupied": occupied,
    }


def encode_geometry(mapping, center):
    vertices, lookup, patches = [], {}, []

    def vertex(point):
        key = tuple(np.rint((point-center)*1000).astype(int).tolist())
        index = lookup.get(key)
        if index is None:
            index = len(lookup)
            lookup[key] = index
            vertices.append(key)
        return index

    for patch in mapping.patches:
        faces = [vertex(point) for face in _patch_faces(patch) for point in face]
        boundaries = [(False, ring) for ring in patch.domain.outer_contours_uv]
        boundaries.extend((True, ring) for ring in patch.domain.hole_contours_uv)
        rings = [[hole, [vertex(point) for point in patch.surface_points(ring)]]
                 for hole, ring in boundaries]
        patches.append({
            "id": patch.id,
            "layer": patch.layer_id,
            "role": patch.role.value,
            "model": patch.model.value,
            "inliers": patch.error.inlier_count,
            "rmseMm": round(patch.error.rmse_m*1000, 3),
            "supportConfidence": round(patch.support_confidence, 3),
            "densityConfidence": round(patch.density_confidence, 3),
            "faces": faces,
            "rings": rings,
        })
    links = [[portal.relation.value, vertex(portal.src_point), vertex(portal.dst_point)]
             for portal in mapping.portals]
    stride = max(1, int(np.ceil(len(mapping.points)/3200)))
    points = np.rint((mapping.points[::stride]-center)*1000).astype(int).tolist()
    return {"vertices": vertices, "patches": patches, "links": links, "points": points}


def encode_center(mapping, center):
    hits = mapping.supports_at(*center[:2])
    clearance = mapping.clearance_at(*hits[0].point) if hits else None
    return {
        "supports": [round(float(hit.point[2]-center[2]), 5) for hit in hits],
        "clearance": round(float(clearance), 6) if clearance is not None and np.isfinite(clearance) else None,
        "poses": [{"layer": pose.layer_id,
                   "heights": [round(h-center[2], 6) for h in pose.height_interval]}
                  for pose in mapping.q_geo(*center[:2], 0.)],
    }


def write_script(path, prefix, payload):
    pending = path.with_suffix(".tmp")
    content = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    pending.write_text(prefix + content + ";\n", encoding="utf-8")
    pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"web/data")
    parser.add_argument("--backend", choices=("python", "cpp"), default="cpp")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    comparison_path = ROOT/"outputs/refinement_comparison.csv"
    comparison = read_comparison(comparison_path)
    config = MapConfig.from_json(ROOT/"configs/default_3m.json")
    robot = RobotEnvelopeConfig.from_json(ROOT/"configs/robot_m20.json")
    mapping = PiecewiseQuadricMap(config, robot, backend=args.backend, threads=args.threads)
    generated = {scene.name: scene for scene in (*synthetic_scenes(), *sample_scenes(ROOT/"data/samples"))}
    generated["blind_beam_042"] = blind_beam_scene()
    xx = xy_grid((-1.5, 1.5, -1.5, 1.5), .03)
    generated["slope_30deg"] = Scene("slope_30deg", np.column_stack((xx, xx[:, 0]/np.sqrt(3))))
    catalog = []
    for name, (title, description) in SCENES.items():
        scene = generated[name]
        center = np.asarray(scene.center)
        mapping.build(scene.points, center=center)
        audit = audit_map(mapping, scene)
        low, high = mapping.window
        z = mapping.points[:, 2]-center[2]
        bottom = max(float(low[2]-center[2]), float(z.min())-.1)
        top = min(float(high[2]-center[2]), max(float(z.max())+.14, bottom+.47))
        relation = Counter(edge.relation.value for edge in mapping.portals)
        catalog.append({
            "id": name,
            "title": title,
            "description": description,
            "kind": "pcd" if name in ("hill", "mountain", "forest", "desert", "vocano", "quick") else "synthetic",
        })
        payload = {
            **encode_geometry(mapping, center),
            "limits": [np.round(low-center, 5).tolist(), np.round(high-center, 5).tolist()],
            "zLimits": np.round([bottom, top], 5).tolist(),
            "field": encode_field(mapping.esdf, center),
            "center": encode_center(mapping, center),
            "counts": {
                "points": len(mapping.points),
                "patches": len(mapping.patches),
                "support": audit["supports"],
                "ceiling": audit["ceilings"],
                "wall": audit["walls"],
                "uncertain": audit["uncertain"],
                "step": relation["STEP"],
                "gap": relation["GAP"],
                "rmseMm": None if audit["inlier_rmse_m"] is None else round(1000*audit["inlier_rmse_m"], 3),
                "gapCrest": audit["max_gap_crest_m"],
            },
            "benchmark": comparison.get(name),
        }
        write_script(args.output/f"{name}.js", f"window.quadricScenes[{json.dumps(name)}] = ", payload)
        print(f"{name}: {len(mapping.patches)} patches", flush=True)
    if comparison:
        pending = args.output/"refinement_comparison.tmp"
        pending.write_bytes(comparison_path.read_bytes())
        pending.replace(args.output/"refinement_comparison.csv")
    write_script(args.output/"catalog.js", "window.quadricManifest = ", {
        "scenes": catalog, "hasComparison": bool(comparison),
    })


if __name__ == "__main__":
    main()
