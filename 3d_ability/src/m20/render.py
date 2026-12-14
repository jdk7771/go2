"""Render the measured MuJoCo rollout, with load traces and a tracking-error readout."""

from functools import lru_cache
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 1152, 648
TITLES = dict(stairs="Stair ascent", down="Stair descent", multi_steps="Multi-level stairs",
              turn="Pivot turn", flat="Straight roll", ridge="Single-wheel clearance")


@lru_cache(None)
def _font(size, bold=False):
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def _timeline(ref, result):
    panel = Image.new("RGB", (WIDTH, 106), "#0e2132")
    draw = ImageDraw.Draw(panel)
    draw.text((22, 20), "WHEEL LOAD", font=_font(16, True), fill="#f1f7f9")
    draw.text((22, 48), "Contact > 1 N", font=_font(15), fill="#6fd4ca")
    draw.text((22, 70), "Unloaded", font=_font(15), fill="#e69749")
    for w, label in enumerate(["FL", "FR", "RL", "RR"]):
        y = 10+22*w
        draw.text((186, y-1), label, font=_font(14, True), fill="white")
        values = result["normal_load"][:, w] > 1.
        steps = np.r_[0, 1+np.flatnonzero(values[1:] != values[:-1]), len(values)]
        for a, b in zip(steps, steps[1:]):
            x0, x1 = 222+np.rint((WIDTH-248)*np.array([a, b])/len(ref.time)).astype(int)
            if x1 > x0:
                draw.rectangle((x0, y+2, x1-1, y+14), fill="#49b8b2" if values[a] else "#ed9d53")
    return panel


def _style(robot):
    m = robot.model
    m.vis.global_.offwidth, m.vis.global_.offheight = WIDTH, HEIGHT
    m.vis.quality.offsamples = 2
    m.vis.global_.fovy = 38.
    m.vis.headlight.ambient[:] = .47
    m.vis.headlight.diffuse[:] = .32
    m.light_diffuse[:] = .48
    m.light_dir[:] = [.34, .26, -.90]
    m.light_pos[:] = [-1.2, -1., 3.3]
    m.stat.extent = 5.0
    m.vis.headlight.specular[:] = .12
    m.vis.map.znear = .015
    m.vis.map.zfar = 40.
    m.vis.map.fogstart = 1.1
    m.vis.map.fogend = 2.8
    m.vis.rgba.fog[:] = [.81, .86, .89, 1.]
    m.vis.quality.shadowsize = 1536
    m.vis.map.shadowscale = 1.
    m.vis.map.shadowclip = 1.
    for i, body in enumerate(m.geom_bodyid):
        if m.geom_group[i] != 2:
            continue
        m.geom_matid[i] = -1
        if body == robot.base:
            color = [.69, .76, .80]
        elif body in robot.wheels:
            color = [.095, .13, .165]
        elif body in robot.body_ids[:, 1]:
            color = [.95, .45, .12]
        else:
            color = [.19, .26, .34]
        m.geom_rgba[i] = [*color, 1.]
    m.geom_matid[m.geom("floor").id] = -1
    m.geom_rgba[m.geom("floor").id] = [.44, .53, .61, 1.]
    for i in range(m.ngeom):
        if m.geom(i).name.startswith("terrain_"):
            m.geom_rgba[i] = [.43+.06*(i % 2), .55+.06*(i % 2), .63+.06*(i % 2), 1.]


def frames(robot, name, ref, result, indices):
    """Replay recorded generalized positions for visualization only."""
    m, data = robot.model, mj.MjData(robot.model)
    _style(robot)
    option = mj.MjvOption()
    option.geomgroup[1] = 0
    option.sitegroup[:] = 0
    cam = mj.MjvCamera()
    cam.azimuth = 294 if name == "ridge" else 69
    cam.elevation = -21
    cam.distance = 1.95 if name == "ridge" else 2.36
    timeline = _timeline(ref, result)
    with mj.Renderer(m, height=HEIGHT, width=WIDTH) as renderer:
        for i in indices:
            data.qpos[:] = result["q"][i]
            mj.mj_forward(m, data)
            center = ref.pose[i, :3]
            cam.lookat[:] = [.75*center[0], 0., center[2]-.235]
            renderer.update_scene(data, camera=cam, scene_option=option)
            image = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, WIDTH, 63), fill="#0e2132")
            draw.text((22, 14), "M20", font=_font(26, True), fill="#71ddd1")
            draw.text((115, 17), TITLES[name], font=_font(21, True), fill="white")
            draw.text((440, 20), "MUJOCO   /   TORQUE TRACKING", font=_font(15, True), fill="#acc7d7")
            error = np.linalg.norm(data.qpos[:3]-center)*1000
            draw.text((817, 19), f"Base error  {error:4.1f} mm", font=_font(17), fill="white")
            draw.text((1041, 18), f"{ref.time[i]:5.2f} s", font=_font(18, True), fill="#71ddd1")
            image.paste(timeline, (0, HEIGHT-timeline.height))
            x = 222+round((WIDTH-248)*i/len(ref.time))
            draw.line((x, HEIGHT-103, x, HEIGHT-6), width=3, fill="white")
            yield image


def video(robot, name, ref, result, directory, fps=24):
    """Encode an H.264 video and a representative still from the simulated states."""
    indices = np.rint(np.arange(0., ref.time[len(result["q"])-1], 1/fps)/robot.model.opt.timestep)
    indices = indices.astype(int)
    peak = int(np.argmax(ref.feet[indices, 0, 2]-ref.pose[indices, 2]))
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(fps), "-i", "-",
           "-an", "-vcodec", "libx264", "-threads", "3", "-preset", "fast",
           "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(directory/"tracking.mp4")]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i, frame in enumerate(frames(robot, name, ref, result, indices)):
            if i == peak:
                frame.save(directory/"preview.png")
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("video encoding failed")
