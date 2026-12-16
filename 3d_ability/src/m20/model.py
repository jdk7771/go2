"""MJCF-derived M20 geometry, inverse kinematics and horizontal tread contact."""

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation

LEGS = ("fl", "fr", "hl", "hr")
JOINTS = ("hipx", "hipy", "knee", "wheel")


def _model_xml(path: Path, remove_floor: bool) -> ET.Element:
    root = ET.parse(path).getroot()
    compiler = root.find("compiler[@meshdir]")
    compiler.set("meshdir", str((path.parent/compiler.get("meshdir")).resolve()))
    if remove_floor:
        world = root.find("worldbody")
        for geom in world.findall("geom"):
            if geom.get("type") == "plane" or "floor" in geom.get("name", "").lower():
                world.remove(geom)
    return root


def load_model(path: Path, boxes=(), *, remove_floor: bool = False):
    """Keep the M20 dynamics. Remove the floor for scenes built from separate slabs."""
    root = _model_xml(path, remove_floor)
    world = root.find("worldbody")
    for i, (center, half_size) in enumerate(boxes):
        ET.SubElement(world, "geom", name=f"terrain_{i}", type="box",
                      pos=" ".join(map(str, center)), size=" ".join(map(str, half_size)),
                      friction="1 0.01 0.01", rgba=".35 .49 .56 1", group="0")
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    # Avoid spurious deep cylinder/box contacts at exact tangency in native CCD.
    model.opt.disableflags |= mj.mjtDisableBit.mjDSBL_NATIVECCD
    return model


def load_pcd_hfield_model(mjcf_path: Path, pts: np.ndarray, center, half_xy=1.6, res=0.025):
    """Interpolate a single-height test surface in metres from the observed cloud."""
    cx, cy, _ = center
    nx = ny = int(round(2 * half_xy / res)) + 1
    xs = np.linspace(cx - half_xy, cx + half_xy, nx)
    ys = np.linspace(cy - half_xy, cy + half_xy, ny)
    xx, yy = np.meshgrid(xs, ys)
    mask = ((pts[:, 0] >= cx - half_xy - 0.1) & (pts[:, 0] <= cx + half_xy + 0.1) &
            (pts[:, 1] >= cy - half_xy - 0.1) & (pts[:, 1] <= cy + half_xy + 0.1))
    sub = pts[mask]
    Z = LinearNDInterpolator(sub[:, :2], sub[:, 2])(np.column_stack((xx.ravel(), yy.ravel()))).reshape(ny, nx)
    valid = np.isfinite(Z)
    nearest = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    Z = Z[tuple(nearest)]
    z_min, z_max = float(Z.min()), float(Z.max())
    z_span = max(z_max - z_min, 1e-3)
    Z_norm = (Z - z_min) / z_span

    root = _model_xml(mjcf_path, remove_floor=True)
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "hfield", name="pcd_terrain", nrow=str(ny), ncol=str(nx),
                  size=f"{half_xy} {half_xy} {z_span} 0.05")
    ET.SubElement(root.find("worldbody"), "geom", name="pcd_hfield_geom", type="hfield",
                  hfield="pcd_terrain", pos=f"{cx} {cy} {z_min}", friction="1 0.01 0.01",
                  rgba=".45 .52 .42 1", group="0")
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    model.opt.disableflags |= mj.mjtDisableBit.mjDSBL_NATIVECCD
    model.hfield_data[:] = Z_norm.ravel()
    return model


class M20:
    """World body poses use XYZ, roll, pitch, yaw. Feet use wheel XY and bottom Z."""

    def __init__(self, model):
        self.model = m = model
        names = [f"{leg}_{j}_joint" for leg in LEGS for j in JOINTS]
        ids = np.array([m.joint(name).id for name in names])
        axes = np.tile([[-1, 0, 0], [0, -1, 0], [0, -1, 0], [0, -1, 0]], (4, 1))
        if (m.nq != 23 or m.nv != 22 or m.nu != 16 or not np.array_equal(ids, np.arange(1, 17))
                or not np.allclose(m.jnt_axis[ids], axes) or not np.array_equal(m.actuator_trnid[:, 0], ids)
                or not np.allclose(m.actuator_gear[:, 0], 1.)):
            raise ValueError("expected free-base M20 with four hipx/hipy/knee/wheel chains")
        self.base = m.body("base_link").id
        self.body_ids = m.jnt_bodyid[ids].reshape(4, 4)
        self.wheels = self.body_ids[:, -1]
        self.geom = np.array([next(i for i in np.flatnonzero(m.geom_bodyid == w)
                                   if m.geom_type[i] == mj.mjtGeom.mjGEOM_CYLINDER)
                              for w in self.wheels])
        self.radius, self.half_width = m.geom_size[self.geom, :2].T
        links = m.body_pos[self.body_ids]
        self.hips = links[:, 0]
        self.side = links[:, 2:, 1].sum(axis=1)
        self.thigh, self.shank = -links[:, 2:, 2].T
        self.limits = m.jnt_range[ids].reshape(4, 4, 2)[:, :3]
        if (not np.allclose(links[:, 1], 0) or not np.allclose(links[:, 2:, 0], 0)
                or not np.allclose(m.body_quat[self.body_ids], [1, 0, 0, 0])
                or not np.allclose(m.jnt_pos[ids], 0) or np.any(links[:, 2:, 2] >= 0)):
            raise ValueError("unsupported M20 link transform")

    def ik(self, pose, feet):
        """Batched analytic IK. Expose infeasible reaches rather than hiding clipping."""
        rot = Rotation.from_euler("xyz", pose[:, 3:])
        matrix = rot.as_matrix()
        center = feet.copy()
        height = self.radius
        # The lowest rim of a tilted finite cylinder is not one radius below its centre.
        for _ in range(6):
            center[:, :, 2] = feet[:, :, 2]+height
            local = (center-pose[:, None, :3]) @ matrix-self.hips
            x, y, z = np.moveaxis(local, -1, 0)
            yz = y*y+z*z-self.side**2
            sagittal = -np.sqrt(np.maximum(0., yz))
            hipx = np.arctan2(sagittal*y-self.side*z, self.side*y+sagittal*z)
            axis_z = matrix[:, None, 2, 1]*np.cos(hipx)-matrix[:, None, 2, 2]*np.sin(hipx)
            height = self.radius*np.sqrt(np.maximum(0., 1-axis_z**2))+self.half_width*abs(axis_z)
        reach = np.hypot(x, sagittal)
        a, b = self.thigh, self.shank
        cosine = (reach**2-a*a-b*b)/(2*a*b)
        # Same front/rear knee branches as the M20 locomotion configuration.
        knee = np.arccos(np.clip(cosine, -1., 1.))*[1., 1., -1., -1.]
        hipy = np.arctan2(x, -sagittal)-np.arctan2(b*np.sin(knee), a+b*np.cos(knee))
        legs = np.stack((hipx, hipy, knee), axis=-1)
        margin = np.minimum(legs-self.limits[..., 0], self.limits[..., 1]-legs)
        slack = np.minimum.reduce([a+b-reach, reach-abs(a-b), np.hypot(y, z)-abs(self.side)])
        return legs, center, margin, slack

    def positions(self, pose, feet):
        """Wheel spin compensates proximal joint rotation as well as forward travel."""
        legs, centers, margin, slack = self.ik(pose, feet)
        yaw = pose[:, 5]
        mid = (yaw[1:]+yaw[:-1])/2
        delta = np.diff(centers[:, :, :2], axis=0)
        forward = np.stack((np.cos(mid), np.sin(mid)), axis=1)
        travel = np.einsum("nwi,ni->nw", delta, forward)
        roll = np.vstack((np.zeros(4), np.cumsum(travel, axis=0)))/self.radius
        spin = pose[:, 4, None]-legs[:, :, 1:].sum(axis=2)-roll
        q = np.empty((len(pose), 23))
        q[:, :3] = pose[:, :3]
        q[:, 3:7] = Rotation.from_euler("xyz", pose[:, 3:]).as_quat()[:, [3, 0, 1, 2]]
        q[:, 7:] = np.dstack((legs, spin)).reshape(len(pose), 16)
        return q, centers, margin, slack

    def forward(self, q):
        """Independent FK and whole-robot centre of mass from the loaded MJCF."""
        m = self.model
        data = mj.MjData(m)
        wheels = np.empty((len(q), 4, 3))
        com = np.empty((len(q), 3))
        for i, row in enumerate(q):
            data.qpos[:] = row
            mj.mj_kinematics(m, data)
            mj.mj_comPos(m, data)
            wheels[i] = data.xpos[self.wheels]
            com[i] = data.subtree_com[self.base]
        return wheels, com

    def projected_com(self, pose, legs):
        """Vectorized link mass sum. Neglect submicrometre wheel eccentricity here."""
        m = self.model
        ids = self.body_ids
        offsets = m.body_ipos[ids]
        links = m.body_pos[ids]
        mass = m.body_mass[ids]
        hx, hy, knee = np.moveaxis(legs, -1, 0)

        def rot_y(v, angle):
            c, s = np.cos(angle), np.sin(angle)
            x, y, z = np.moveaxis(v, -1, 0)
            return np.stack((c*x-s*z, np.broadcast_to(y, c.shape), s*x+c*z), axis=-1)

        def rot_x(v):
            c, s = np.cos(hx), np.sin(hx)
            x, y, z = np.moveaxis(v, -1, 0)
            return np.stack((np.broadcast_to(x, c.shape), c*y+s*z, -s*y+c*z), axis=-1)

        p = offsets[:, 0]*mass[:, 0, None]
        p = p+rot_y(offsets[:, 1]*mass[:, 1, None]+links[:, 2]*mass[:, 2:].sum(axis=1)[:, None], hy)
        p += rot_y(offsets[:, 2]*mass[:, 2, None]+(links[:, 3]+offsets[:, 3])*mass[:, 3, None],
                   hy+knee)
        local = (self.hips*mass.sum(axis=1)[:, None]+rot_x(p)).sum(axis=1)
        local += m.body_ipos[self.base]*m.body_mass[self.base]
        return pose[:, :3]+Rotation.from_euler("xyz", pose[:, 3:]).apply(local/m.body_mass.sum())
