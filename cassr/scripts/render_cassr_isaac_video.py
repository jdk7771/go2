#!/usr/bin/env python3
"""Render photorealistic 3-D articulated M20 CASSR videos in Isaac Sim.

Runs the 4-wheel M20 ``QuadrupedCASSRPlanner`` (IK-calibrated workspaces +
continuous Minkowski-sum reachability + Safety-Margin QP), drives the real
``M20.usd`` articulation via exact closed-form 3-DOF leg IK, captures 1280x720
frames from an Isaac Sim ``Camera`` sensor, composites a live 2-D CASSR
continuous-reachability minimap + HUD, and encodes H.264 MP4 videos.

Example
-------
python scripts/planning/render_cassr_isaac_video.py --scenario stairs --headless --viz kit
python scripts/planning/render_cassr_isaac_video.py --scenario all --headless --viz kit
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation

SCRIPT_DIR = Path(__file__).resolve().parent
CASSR_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(CASSR_DIR / "src"))

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--scenario",
    choices=("stairs", "stepping_stones", "local_minima", "all"),
    default="all",
    help="Scenario(s) to render.",
)
parser.add_argument("--fps", type=int, default=30)
parser.add_argument("--frames-per-step", type=int, default=9, help="Animation frames per single-wheel step.")
parser.add_argument("--hold-frames", type=int, default=24, help="Pause frames at start and goal.")
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--out-dir", type=Path, default=CASSR_DIR / "videos")
add_launcher_args(parser)
args_cli = parser.parse_args()
# Enable Kit RTX rendering for the Camera sensor.
if args_cli.visualizer is None:
    args_cli.visualizer = ["kit"]
if "omni.replicator.core" not in args_cli.kit_args:
    args_cli.kit_args = f"{args_cli.kit_args} --enable omni.replicator.core".strip()

import isaaclab.sim as sim_utils  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from cassr_m20 import (  # noqa: E402
    M20_EFFECTORS,
    M20_WHEEL_RADIUS,
    QuadrupedCASSRPlanner,
    QuadrupedFootstepPlan,
    solve_body_ik,
)
from cassr_m20_demo import QUADRUPED_SCENARIOS, QuadrupedScenario  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

EFF_RGB = {
    "fl": (59, 130, 246),   # blue
    "fr": (34, 197, 94),    # green
    "hl": (168, 85, 247),   # purple
    "hr": (249, 115, 22),   # orange
}
EFF_RGB_NORM = {k: tuple(c / 255.0 for c in v) for k, v in EFF_RGB.items()}

SURFACE_PALETTE = (
    (0.26, 0.45, 0.68),  # steel blue
    (0.20, 0.56, 0.58),  # teal
    (0.36, 0.44, 0.66),  # slate indigo
    (0.24, 0.52, 0.46),  # sea green
    (0.42, 0.48, 0.60),  # cool gray-blue
)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _rpy_to_quat_xyzw(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """Convert ZYX Euler (roll, pitch, yaw) to quaternion in Isaac Lab 3.0 (x, y, z, w) order."""
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    qw = cr * cp * cy + sr * sp * sy
    return (qx, qy, qz, qw)


def _wrap_angle_diff(target: float, source: float) -> float:
    return math.atan2(math.sin(target - source), math.cos(target - source))


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _build_joint_index_map(robot: Articulation) -> dict[str, int]:
    return {name: idx for idx, name in enumerate(robot.joint_names)}


def _write_m20_state(
    robot: Articulation,
    joint_map: dict[str, int],
    body_pos: np.ndarray,
    roll: float,
    pitch: float,
    yaw: float,
    leg_angles: dict[str, tuple[float, float, float]],
    wheel_spins: dict[str, float],
) -> None:
    device = robot.data.default_root_pose.torch.device
    dtype = robot.data.default_root_pose.torch.dtype
    root_pose = robot.data.default_root_pose.torch.clone()
    root_vel = torch.zeros_like(robot.data.default_root_vel.torch)
    joint_pos = robot.data.default_joint_pos.torch.clone()
    joint_vel = torch.zeros_like(robot.data.default_joint_vel.torch)

    root_pose[0, 0:3] = torch.as_tensor(body_pos, device=device, dtype=dtype)
    root_pose[0, 3:7] = torch.as_tensor(_rpy_to_quat_xyzw(roll, pitch, yaw), device=device, dtype=dtype)

    for eff in M20_EFFECTORS:
        q0, q1, q2 = leg_angles[eff]
        joint_pos[0, joint_map[f"{eff}_hipx_joint"]] = q0
        joint_pos[0, joint_map[f"{eff}_hipy_joint"]] = q1
        joint_pos[0, joint_map[f"{eff}_knee_joint"]] = q2
        joint_pos[0, joint_map[f"{eff}_wheel_joint"]] = wheel_spins[eff]

    robot.set_joint_position_target(joint_pos)
    robot.write_root_pose_to_sim_index(root_pose=root_pose)
    robot.write_root_velocity_to_sim_index(root_velocity=root_vel)
    robot.write_joint_position_to_sim_index(position=joint_pos)
    robot.write_joint_velocity_to_sim_index(velocity=joint_vel)
    robot.write_data_to_sim()


def _spawn_scenario_scene(scenario: QuadrupedScenario, plan: QuadrupedFootstepPlan) -> None:
    """Populate a clean, high-contrast Isaac Sim stage for one CASSR scenario."""
    ground_cfg = sim_utils.GroundPlaneCfg(
        size=(40.0, 40.0),
        color=(0.34, 0.38, 0.44),
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0, restitution=0.0),
    )
    ground_cfg.func("/World/Ground", ground_cfg, translation=(0.0, 0.0, -0.04))

    dome_cfg = sim_utils.DomeLightCfg(intensity=1100.0, color=(0.90, 0.94, 1.0))
    dome_cfg.func("/World/DomeLight", dome_cfg)

    sun_cfg = sim_utils.DistantLightCfg(intensity=1700.0, color=(1.0, 0.97, 0.92), angle=1.2)
    sun_cfg.func("/World/SunLight", sun_cfg, orientation=(0.82, 0.35, -0.30, 0.34))

    floor_z = -0.04
    goal_sid = plan.swing_surface_ids[-1] if plan.swing_surface_ids else scenario.surfaces[-1].surface_id
    for idx, surface in enumerate(scenario.surfaces):
        x_min, x_max = float(surface.vertices[:, 0].min()), float(surface.vertices[:, 0].max())
        y_min, y_max = float(surface.vertices[:, 1].min()), float(surface.vertices[:, 1].max())
        sx, sy = x_max - x_min, y_max - y_min
        sz = max(0.06, surface.height - floor_z)
        cx, cy = 0.5 * (x_min + x_max), 0.5 * (y_min + y_max)
        cz = surface.height - 0.5 * sz

        if surface.surface_id == 0:
            color = (0.30, 0.42, 0.56)
        elif surface.surface_id == goal_sid:
            color = (0.16, 0.62, 0.38)
        elif surface.surface_id in scenario.dead_end_ids:
            color = (0.58, 0.36, 0.36)
        else:
            color = SURFACE_PALETTE[idx % len(SURFACE_PALETTE)]

        block = sim_utils.CuboidCfg(
            size=(sx, sy, sz),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=0.45, metallic=0.05),
        )
        block.func(f"/World/Surface_{surface.surface_id}", block, translation=(cx, cy, cz))

        # Subtle bright top bevel plate for sharp edge contrast
        bevel = sim_utils.CuboidCfg(
            size=(max(sx - 0.02, 0.02), max(sy - 0.02, 0.02), 0.008),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=tuple(min(1.0, c + 0.14) for c in color),
                roughness=0.35,
            ),
        )
        bevel.func(f"/World/SurfaceTop_{surface.surface_id}", bevel, translation=(cx, cy, surface.height - 0.003))

    # Decorative obstacle walls (e.g. local-minima chasm barrier)
    for obs_idx, (center, size) in enumerate(scenario.obstacles):
        obs = sim_utils.CuboidCfg(
            size=size,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.78, 0.20, 0.20), roughness=0.4),
        )
        obs.func(f"/World/Obstacle_{obs_idx}", obs, translation=center)

    # Planned wheel contact pads (color-coded by wheel effector) & amber continuous patches
    surfaces_by_id = {s.surface_id: s for s in scenario.surfaces}
    for step_idx, (eff, sid, patch) in enumerate(
        zip(plan.swing_effectors, plan.swing_surface_ids, plan.reachable_patches)
    ):
        eff_i = M20_EFFECTORS.index(eff)
        pos = plan.wheel_contacts[step_idx + 1, eff_i]
        disc = sim_utils.CylinderCfg(
            radius=0.042,
            height=0.012,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=EFF_RGB_NORM[eff], roughness=0.25),
        )
        disc.func(
            f"/World/Contact_{step_idx:03d}",
            disc,
            translation=(float(pos[0]), float(pos[1]), float(pos[2]) + 0.006),
        )

        # Render the AABB footprint of the continuous reachable patch as a thin amber highlight
        if len(patch) >= 3:
            px_min, px_max = float(patch[:, 0].min()), float(patch[:, 0].max())
            py_min, py_max = float(patch[:, 1].min()), float(patch[:, 1].max())
            pw = max(0.03, (px_max - px_min) * 0.85)
            pd = max(0.03, (py_max - py_min) * 0.85)
            surf_z = surfaces_by_id[sid].height
            patch_slab = sim_utils.CuboidCfg(
                size=(pw, pd, 0.004),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.68, 0.14), roughness=0.3),
            )
            patch_slab.func(
                f"/World/Patch_{step_idx:03d}",
                patch_slab,
                translation=(0.5 * (px_min + px_max), 0.5 * (py_min + py_max), surf_z + 0.0025),
            )

    # Goal beacon ring
    gx, gy, gz = scenario.target_xyz
    goal_marker = sim_utils.CylinderCfg(
        radius=0.14,
        height=0.016,
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.15, 0.92, 0.42),
            emissive_color=(0.05, 0.45, 0.18),
            roughness=0.2,
        ),
    )
    goal_marker.func("/World/GoalMarker", goal_marker, translation=(gx, gy, gz + 0.008))


def _draw_hud_and_minimap(
    rgb: np.ndarray,
    scenario: QuadrupedScenario,
    plan: QuadrupedFootstepPlan,
    step_idx: int,
    active_eff: str | None,
    body_pos: np.ndarray,
    yaw: float,
    cur_wheels: dict[str, np.ndarray],
    progress: float,
) -> Image.Image:
    """Composite a crisp HUD banner and live 2-D CASSR continuous-reachability minimap."""
    base = Image.fromarray(rgb, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = base.size

    f_title = _load_font(24)
    f_sub = _load_font(15)
    f_mono = _load_font(16)
    f_small = _load_font(13)

    # Top-left HUD card
    draw.rounded_rectangle((22, 18, 720, 124), radius=12, fill=(15, 23, 42, 205), outline=(71, 85, 105, 220), width=2)
    draw.text((38, 28), scenario.title, fill=(248, 250, 252, 255), font=f_title)
    draw.text((38, 60), scenario.subtitle, fill=(148, 163, 184, 255), font=f_sub)
    stats = (
        f"Plan: {plan.elapsed_s * 1000.0:.0f} ms (QP {plan.qp_elapsed_s * 1000.0:.0f} ms)  |  "
        f"Nodes: {plan.expanded_nodes}  |  IK err: {plan.max_ik_error * 1000.0:.2f} mm"
    )
    draw.text((38, 90), stats, fill=(56, 189, 248, 255), font=f_small)

    # Top-right step & active wheel badge
    draw.rounded_rectangle((w - 310, 18, w - 22, 124), radius=12, fill=(15, 23, 42, 205), outline=(71, 85, 105, 220), width=2)
    draw.text((w - 292, 28), f"Step  {step_idx:02d} / {plan.steps:02d}", fill=(248, 250, 252, 255), font=f_title)
    if active_eff is not None:
        badge_rgb = EFF_RGB[active_eff]
        draw.rounded_rectangle((w - 292, 64, w - 160, 92), radius=6, fill=(*badge_rgb, 235))
        draw.text((w - 280, 69), f"SWING: {active_eff.upper()}", fill=(255, 255, 255, 255), font=f_mono)
    else:
        draw.text((w - 292, 68), "STANCE · READY", fill=(74, 222, 128, 255), font=f_mono)
    # Progress bar
    bar_x0, bar_x1, bar_y = w - 292, w - 40, 104
    draw.rounded_rectangle((bar_x0, bar_y, bar_x1, bar_y + 8), radius=4, fill=(51, 65, 85, 220))
    fill_x = bar_x0 + int((bar_x1 - bar_x0) * max(0.0, min(1.0, progress)))
    draw.rounded_rectangle((bar_x0, bar_y, max(bar_x0 + 6, fill_x), bar_y + 8), radius=4, fill=(34, 197, 94, 255))

    # Bottom-right 2-D CASSR Continuous Reachability Minimap
    mw, mh = 380, 225
    mx0, my0 = w - mw - 22, h - mh - 22
    draw.rounded_rectangle((mx0, my0, mx0 + mw, my0 + mh), radius=12, fill=(15, 23, 42, 215), outline=(71, 85, 105, 220), width=2)
    draw.text((mx0 + 14, my0 + 10), "CASSR Continuous Reachability (Top-Down)", fill=(226, 232, 240, 255), font=f_small)

    all_xy = np.concatenate([s.footprint for s in scenario.surfaces])
    xmin, ymin = float(all_xy[:, 0].min()) - 0.35, float(all_xy[:, 1].min()) - 0.35
    xmax, ymax = float(all_xy[:, 0].max()) + 0.35, float(all_xy[:, 1].max()) + 0.35
    pad_l, pad_t, pad_r, pad_b = 18, 34, 18, 28
    plot_w, plot_h = mw - pad_l - pad_r, mh - pad_t - pad_b
    scale = min(plot_w / max(xmax - xmin, 1.0), plot_h / max(ymax - ymin, 1.0))
    ox = mx0 + pad_l + 0.5 * (plot_w - (xmax - xmin) * scale)
    oy = my0 + pad_t + 0.5 * (plot_h - (ymax - ymin) * scale)

    def _map_xy(pt: np.ndarray) -> tuple[float, float]:
        return (ox + (float(pt[0]) - xmin) * scale, oy + (ymax - float(pt[1])) * scale)

    # Draw contact surfaces
    for s in scenario.surfaces:
        poly = [_map_xy(v) for v in s.footprint]
        fill = (127, 45, 45, 180) if s.surface_id in scenario.dead_end_ids else (51, 65, 85, 200)
        draw.polygon(poly, fill=fill, outline=(148, 163, 184, 220))

    # Draw obstacle boxes on minimap
    for (oc, osz) in scenario.obstacles:
        corners = np.asarray(
            [
                (oc[0] - osz[0] * 0.5, oc[1] - osz[1] * 0.5),
                (oc[0] + osz[0] * 0.5, oc[1] - osz[1] * 0.5),
                (oc[0] + osz[0] * 0.5, oc[1] + osz[1] * 0.5),
                (oc[0] - osz[0] * 0.5, oc[1] + osz[1] * 0.5),
            ]
        )
        draw.polygon([_map_xy(v) for v in corners], fill=(220, 38, 38, 220), outline=(254, 202, 202, 255))

    # Draw continuous feasible body region B_k (cyan)
    reg_idx = min(step_idx, len(plan.body_regions) - 1)
    b_reg = plan.body_regions[reg_idx]
    if len(b_reg) >= 3:
        draw.polygon([_map_xy(v) for v in b_reg], fill=(6, 182, 212, 95), outline=(34, 211, 238, 235))

    # Draw current continuous reachable wheel patch P_k (amber)
    if 1 <= step_idx <= len(plan.reachable_patches):
        patch = plan.reachable_patches[step_idx - 1]
        if len(patch) >= 3:
            draw.polygon([_map_xy(v) for v in patch], fill=(245, 158, 11, 165), outline=(253, 224, 71, 255))

    # Planned body trajectory line
    traj_pts = [_map_xy(p[:2]) for p in plan.body_positions]
    if len(traj_pts) >= 2:
        draw.line(traj_pts, fill=(226, 232, 240, 175), width=2)

    # Goal dot
    gx, gy = _map_xy(np.asarray(scenario.target_xyz[:2]))
    draw.ellipse((gx - 5, gy - 5, gx + 5, gy + 5), fill=(34, 197, 94, 255), outline=(255, 255, 255, 255))

    # Live 4 wheels & body heading arrow
    for eff in M20_EFFECTORS:
        wx, wy = _map_xy(cur_wheels[eff][:2])
        r = 5 if eff == active_eff else 4
        draw.ellipse((wx - r, wy - r, wx + r, wy + r), fill=(*EFF_RGB[eff], 255), outline=(255, 255, 255, 230))
    bx, by = _map_xy(body_pos[:2])
    hx, hy = _map_xy(body_pos[:2] + 0.24 * np.asarray((math.cos(yaw), math.sin(yaw))))
    draw.line(((bx, by), (hx, hy)), fill=(255, 255, 255, 255), width=2)
    draw.ellipse((bx - 3, by - 3, bx + 3, by + 3), fill=(255, 255, 255, 255))

    # Minimap legend
    draw.text((mx0 + 14, my0 + mh - 20), "amber=wheel patch P_k   cyan=body region B_k", fill=(148, 163, 184, 255), font=f_small)

    # Bottom-left wheel colour legend
    draw.rounded_rectangle((22, h - 54, 480, h - 22), radius=8, fill=(15, 23, 42, 200))
    lx = 36
    for eff in M20_EFFECTORS:
        draw.ellipse((lx, h - 44, lx + 12, h - 32), fill=(*EFF_RGB[eff], 255))
        draw.text((lx + 18, h - 46), eff.upper(), fill=(241, 245, 249, 255), font=f_small)
        lx += 70
    draw.text((lx + 6, h - 46), f"margin ≥ {plan.safety_margins.min() * 100.0:.1f} cm", fill=(74, 222, 128, 255), font=f_small)

    return Image.alpha_composite(base, overlay).convert("RGB")


def render_one_scenario(sim: SimulationContext, scenario: QuadrupedScenario, out_mp4: Path) -> QuadrupedFootstepPlan:
    from isaaclab.assets import Articulation
    from isaaclab.sensors import Camera, CameraCfg
    from rl_training.assets.deeprobotics import DEEPROBOTICS_M20_CFG

    planner = QuadrupedCASSRPlanner(scenario.surfaces, config=scenario.config)
    plan = planner.plan(scenario.start_body_xy, scenario.target_xyz, start_yaw=scenario.start_yaw)
    if not plan.success:
        raise RuntimeError(f"QuadrupedCASSRPlanner failed on {scenario.name}: {plan.reason}")

    print(
        f"[CASSR] {scenario.name}: steps={plan.steps}, nodes={plan.expanded_nodes}, "
        f"total={plan.elapsed_s*1000:.1f}ms (QP {plan.qp_elapsed_s*1000:.1f}ms), "
        f"min_margin={plan.safety_margins.min()*100:.1f}cm, max_ik_err={plan.max_ik_error:.2e}m",
        flush=True,
    )

    _spawn_scenario_scene(scenario, plan)

    robot_cfg = DEEPROBOTICS_M20_CFG.replace(prim_path="/World/M20")
    robot_cfg.spawn.rigid_props.disable_gravity = True
    robot = Articulation(robot_cfg)

    cam_cfg = CameraCfg(
        prim_path="/World/RenderCamera",
        update_period=0.0,
        width=args_cli.width,
        height=args_cli.height,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=26.0,
            focus_distance=400.0,
            horizontal_aperture=24.0,
            clipping_range=(0.05, 80.0),
        ),
    )
    camera = Camera(cam_cfg)

    sim.reset()
    robot.reset()
    camera.reset()
    joint_map = _build_joint_index_map(robot)

    # Pre-warm renderer for crisp shadows & lighting
    init_wheels = {eff: plan.wheel_contacts[0, i].copy() for i, eff in enumerate(M20_EFFECTORS)}
    init_angles, _ = solve_body_ik(plan.body_positions[0], *plan.body_rpy[0], init_wheels)
    wheel_spins = {eff: 0.0 for eff in M20_EFFECTORS}
    _write_m20_state(robot, joint_map, plan.body_positions[0], *plan.body_rpy[0], init_angles, wheel_spins)

    # Smooth tracking camera offset relative to scenario overview
    eye_base = np.asarray(scenario.camera_eye, dtype=float)
    tgt_base = np.asarray(scenario.camera_target, dtype=float)
    cam_offset = eye_base - tgt_base
    cam_target_smooth = plan.body_positions[0].copy()

    def _update_camera(body_pos: np.ndarray, snap: bool = False) -> None:
        nonlocal cam_target_smooth
        desired_target = 0.65 * body_pos + 0.35 * tgt_base
        desired_target[2] = max(0.18, body_pos[2] - 0.12)
        if snap:
            cam_target_smooth = desired_target.copy()
        else:
            cam_target_smooth = 0.88 * cam_target_smooth + 0.12 * desired_target
        eye = cam_target_smooth + cam_offset
        device = robot.data.default_root_pose.torch.device
        camera.set_world_poses_from_view(
            eyes=torch.as_tensor(eye[None, :], device=device, dtype=torch.float32),
            targets=torch.as_tensor(cam_target_smooth[None, :], device=device, dtype=torch.float32),
        )

    _update_camera(plan.body_positions[0], snap=True)
    for _ in range(10):
        _write_m20_state(robot, joint_map, plan.body_positions[0], *plan.body_rpy[0], init_angles, wheel_spins)
        sim.step(render=True)
        camera.update(1.0 / args_cli.fps, force_recompute=True)

    # Build frame schedule: hold at start -> animate each step -> hold at goal
    fps = args_cli.fps
    f_step = args_cli.frames_per_step
    hold = args_cli.hold_frames
    total_anim = plan.steps * f_step

    prev_wheels = {eff: plan.wheel_contacts[0, i].copy() for i, eff in enumerate(M20_EFFECTORS)}
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f"cassr_{scenario.name}_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        frame_idx = 0

        def _capture(step_num: int, active_eff: str | None, b_pos: np.ndarray, rpy: tuple[float, float, float], cur_w: dict[str, np.ndarray], prog: float) -> None:
            nonlocal frame_idx
            # Update wheel spin from planar displacement along body forward direction
            fwd = np.asarray((math.cos(rpy[2]), math.sin(rpy[2])), dtype=float)
            for eff in M20_EFFECTORS:
                delta_xy = cur_w[eff][:2] - prev_wheels[eff][:2]
                ds = float(np.dot(delta_xy, fwd))
                wheel_spins[eff] -= ds / M20_WHEEL_RADIUS
                prev_wheels[eff] = cur_w[eff].copy()

            angles, _ = solve_body_ik(b_pos, rpy[0], rpy[1], rpy[2], cur_w)
            _write_m20_state(robot, joint_map, b_pos, rpy[0], rpy[1], rpy[2], angles, wheel_spins)
            _update_camera(b_pos)
            sim.step(render=False)
            _write_m20_state(robot, joint_map, b_pos, rpy[0], rpy[1], rpy[2], angles, wheel_spins)
            sim.render()
            camera.update(1.0 / fps, force_recompute=True)
            rgb_t = camera.data.output["rgb"].torch[0]
            rgb_np = rgb_t.detach().cpu().numpy()
            if rgb_np.shape[-1] == 4:
                rgb_np = rgb_np[..., :3]
            if rgb_np.dtype != np.uint8:
                rgb_np = np.clip(rgb_np * 255.0, 0, 255).astype(np.uint8)
            img = _draw_hud_and_minimap(rgb_np, scenario, plan, step_num, active_eff, b_pos, rpy[2], cur_w, prog)
            img.save(tmp_path / f"frame_{frame_idx:05d}.png")
            frame_idx += 1

        # Start hold
        start_rpy = tuple(float(v) for v in plan.body_rpy[0])
        for _ in range(hold):
            _capture(0, None, plan.body_positions[0], start_rpy, init_wheels, 0.0)

        # Animate each single-wheel step with smooth body motion & cycloid swing arc
        for k in range(plan.steps):
            eff = plan.swing_effectors[k]
            eff_i = M20_EFFECTORS.index(eff)
            b0, b1 = plan.body_positions[k], plan.body_positions[k + 1]
            r0, p0, y0 = (float(v) for v in plan.body_rpy[k])
            r1, p1, y1 = (float(v) for v in plan.body_rpy[k + 1])
            dyaw = _wrap_angle_diff(y1, y0)
            w_start = plan.wheel_contacts[k, eff_i]
            w_end = plan.wheel_contacts[k + 1, eff_i]
            lift_h = max(0.11, abs(float(w_end[2] - w_start[2])) + 0.07)

            for sub in range(1, f_step + 1):
                alpha = sub / f_step
                s = _smoothstep(alpha)
                b_pos = (1.0 - s) * b0 + s * b1
                rpy = ((1.0 - s) * r0 + s * r1, (1.0 - s) * p0 + s * p1, y0 + s * dyaw)

                cur_w = {e: plan.wheel_contacts[k, i].copy() for i, e in enumerate(M20_EFFECTORS)}
                # Smooth parabolic/sinusoidal swing trajectory clearing risers
                sw_xy = (1.0 - s) * w_start[:2] + s * w_end[:2]
                z_base = (1.0 - s) * float(w_start[2]) + s * float(w_end[2])
                z_peak_offset = max(float(w_start[2]), float(w_end[2])) - z_base
                sw_z = z_base + (lift_h + 0.5 * z_peak_offset) * math.sin(math.pi * alpha)
                cur_w[eff] = np.asarray((sw_xy[0], sw_xy[1], sw_z), dtype=float)

                prog = (k * f_step + sub) / max(total_anim, 1)
                _capture(k + 1, eff, b_pos, rpy, cur_w, prog)

        # Goal hold
        end_wheels = {eff: plan.wheel_contacts[-1, i].copy() for i, eff in enumerate(M20_EFFECTORS)}
        end_rpy = tuple(float(v) for v in plan.body_rpy[-1])
        for _ in range(hold):
            _capture(plan.steps, None, plan.body_positions[-1], end_rpy, end_wheels, 1.0)

        subprocess.run(
            (
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                str(fps),
                "-i",
                str(tmp_path / "frame_%05d.png"),
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out_mp4),
            ),
            check=True,
        )
        print(f"[VIDEO] Saved {out_mp4} ({frame_idx} frames @ {fps} fps = {frame_idx / fps:.1f}s)", flush=True)
    return plan


def main() -> None:
    if args_cli.scenario == "all":
        out_files: list[Path] = []
        for name in ("stairs", "stepping_stones", "local_minima"):
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--scenario",
                name,
                "--fps",
                str(args_cli.fps),
                "--frames-per-step",
                str(args_cli.frames_per_step),
                "--hold-frames",
                str(args_cli.hold_frames),
                "--width",
                str(args_cli.width),
                "--height",
                str(args_cli.height),
                "--out-dir",
                str(args_cli.out_dir),
                "--viz",
                "kit",
            ]
            subprocess.run(cmd, check=True)
            out_files.append(args_cli.out_dir / f"cassr_m20_{name}.mp4")

        showcase = args_cli.out_dir / "cassr_m20_showcase.mp4"
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as list_file:
            for p in out_files:
                list_file.write(f"file '{p.resolve()}'\n")
            list_path = Path(list_file.name)
        try:
            subprocess.run(
                (
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(list_path),
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(showcase),
                ),
                check=True,
            )
            print(f"[VIDEO] Saved combined showcase: {showcase}", flush=True)
        finally:
            list_path.unlink(missing_ok=True)
        return

    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device, dt=1.0 / args_cli.fps)
    with launch_simulation(sim_cfg, args_cli):
        from isaaclab.sim import SimulationContext

        sim = SimulationContext(sim_cfg)
        scenario = QUADRUPED_SCENARIOS[args_cli.scenario]()
        out_mp4 = args_cli.out_dir / f"cassr_m20_{scenario.name}.mp4"
        render_one_scenario(sim, scenario, out_mp4)
        sys.stdout.flush()
        sys.stderr.flush()
        # Exit immediately after encoding so Omniverse Kit teardown cannot stall batch runs.
        os._exit(0)


if __name__ == "__main__":
    main()
