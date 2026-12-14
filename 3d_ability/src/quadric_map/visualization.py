"""Static scientific figures for inspecting the bounded 3D map."""

import numpy as np

from .types import Relation, SurfaceModel, SurfaceRole

_ROLE = {
    SurfaceRole.SUPPORT: "#168d86", SurfaceRole.CEILING: "#e49238",
    SurfaceRole.WALL: "#546590", SurfaceRole.UNCERTAIN: "#af72bc",
}
_EDGE = {Relation.CONTINUOUS: "#7a46bd", Relation.STEP: "#cd3542", Relation.GAP: "#2264c4"}


def _patch_faces(patch):
    # Combine contiguous occupied cells in each row. Curved faces keep short strips.
    occupied = patch.domain.occupied
    edges = np.diff(np.pad(occupied.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    rows, starts = np.nonzero(edges == 1)
    _, stops = np.nonzero(edges == -1)
    strip = 3 if patch.model == SurfaceModel.QUADRIC else occupied.shape[1]
    counts = (stops-starts+strip-1)//strip
    row = np.repeat(rows, counts)
    step = np.arange(len(row)) - np.repeat(np.cumsum(counts)-counts, counts)
    start = np.repeat(starts, counts)+step*strip
    stop = np.minimum(start+strip, np.repeat(stops, counts))
    corners = np.stack(
        (np.column_stack((row, start)), np.column_stack((row+1, start)),
         np.column_stack((row+1, stop)), np.column_stack((row, stop))), axis=1
    )
    uv = np.clip(patch.domain.origin_uv + (corners-.5)*patch.domain.resolution, *patch.domain.observed_bounds)
    return patch.surface_points(uv)


def draw_scene(mapping, scene, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    figure = Figure(figsize=(14.4, 10.3), constrained_layout=True)
    FigureCanvasAgg(figure)
    upper_left = figure.add_subplot(221, projection="3d")
    upper_right = figure.add_subplot(222, projection="3d")
    plan = figure.add_subplot(223)
    esdf = figure.add_subplot(224)
    lower, upper = mapping.window
    points = mapping.points
    stride = max(1, len(points)//4500)
    prepared = []
    for patch in mapping.patches:
        contours = [(patch.surface_points(ring), True) for ring in patch.domain.outer_contours_uv]
        contours += [(patch.surface_points(ring), False) for ring in patch.domain.hole_contours_uv]
        prepared.append((patch, _patch_faces(patch), contours))
    z_min = max(lower[2], points[:, 2].min(initial=upper[2])-.1)
    z_max = min(upper[2], points[:, 2].max(initial=lower[2])+.16)
    if z_max-z_min < .5:
        z_min = max(lower[2], z_max-.55)
    for ax, view in ((upper_left, (26, -63)), (upper_right, (16, 123))):
        ax.scatter(*points[::stride].T, s=.7, c="#1a2635", alpha=.23, depthshade=False)
        for patch, faces, rings in prepared:
            color = _ROLE[patch.role]
            ax.add_collection3d(Poly3DCollection(faces, facecolor=color, edgecolor="none", alpha=.47))
            for ring, outer in rings:
                ax.plot(*ring.T, color=color, linewidth=.7 if outer else 1., alpha=.91)
            center = patch.surface_points(np.array([0., 0.]))
            normal = patch.quadric.normal(center)
            if patch.domain.contains([0., 0.]):
                ax.quiver(*center, *normal, length=.16, color=color, linewidth=1.1)
        for edge in mapping.portals:
            if edge.relation == Relation.OVERHEAD:
                ax.plot(*np.vstack((edge.src_point, edge.dst_point)).T,
                        color="#be6a29", linestyle=":", linewidth=1.3)
        ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), zlim=(z_min, z_max),
               xlabel="x (m)", ylabel="y (m)", zlabel="z (m)")
        ax.set_box_aspect((upper[0]-lower[0], upper[1]-lower[1], max(.6, z_max-z_min)))
        ax.zaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.view_init(*view)

    for patch, _, rings in prepared:
        for ring, outer in rings:
            color = _ROLE[patch.role]
            plan.plot(*ring[:, :2].T, color=color, alpha=.85, lw=.95,
                      linestyle="-" if outer else "--")
    edges = [e for e in mapping.portals if e.relation in _EDGE]
    for edge in edges:
        endpoints = np.vstack((edge.src_point, edge.dst_point))
        color = _EDGE[edge.relation]
        plan.plot(*endpoints[:, :2].T, color=color, lw=.85, alpha=.8)
        if edge.relation == Relation.CONTINUOUS:
            plan.plot(*endpoints[0, :2], ".", color=color, ms=4)
    plan.axhline(scene.center[1], color="#a0a6ae", lw=.85, linestyle=":")
    plan.set(title="Observed boundaries and transition candidates", xlabel="x (m)", ylabel="y (m)",
             xlim=(lower[0]-.04, upper[0]+.04), ylim=(lower[1]-.04, upper[1]+.04), aspect="equal")
    handles = [Patch(color=color, label=role.value.title()) for role, color in _ROLE.items()
               if any(p.role == role for p in mapping.patches)]
    handles.extend(Line2D([0], [0], color=color, label=relation.value.title())
                   for relation, color in _EDGE.items() if any(e.relation == relation for e in edges))
    if handles:
        plan.legend(handles=handles, loc="upper right", fontsize=8, ncol=2)

    field = mapping.esdf
    cell = int(np.clip(round((scene.center[1]-field.origin[1])/field.resolution),
                       0, field.occupied.shape[1]-1))
    slice_y = field.origin[1]+cell*field.resolution
    start = field.origin-field.resolution/2
    end = start + np.asarray(field.occupied.shape)*field.resolution
    distances = np.clip(field.signed_distance[:, cell, :].T, -.04, .38)
    image = esdf.imshow(distances, origin="lower", extent=(start[0], end[0], start[2], end[2]),
                        cmap="viridis", vmin=-.04, vmax=.38, aspect="equal")
    measured = points[np.abs(points[:, 1]-slice_y) <= field.resolution/2]
    esdf.scatter(*measured[:, [0, 2]].T, s=2., c="#ffde85", linewidth=0, alpha=.8)
    esdf.set(title=f"Obstacle ESDF at y = {slice_y:.2f} m", xlabel="x (m)", ylabel="z (m)")
    figure.colorbar(image, ax=esdf, shrink=.78, label="signed distance (m, clipped)")
    figure.suptitle(scene.name.replace("_", " ").title(), size=18)
    figure.savefig(path, dpi=165)
