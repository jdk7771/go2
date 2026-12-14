"""Export observed terrain experiment records into the standalone dashboard."""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    "control": ["flat", "stairs", "down", "staggered_steps", "ridge"],
    "gap": [f"gap_{w}" for w in (4, 6, 7, 8, 9, 10, 11, 14, 18, 20, 22)],
    "bar": [f"{s}_{h}" for s in ("pair", "bar") for h in (4, 7, 10, 13)],
    "beam": [f"beam_{h}" for h in (40, 44, 48, 52, 56, 60)],
    "slope": [f"{a}_{d}" for a in ("rise", "cross") for d in (4, 8, 12, 16)],
    "noise": [f"noise_{mm}_{s}" for mm in (1, 3, 6) for s in (19, 41, 73)],
    "pcd": [f"pcd_{n}" for n in ("desert", "hill", "vocano", "forest", "mountain", "quick")],
    "reverse": [f"{a}_{d}" for a in ("rise", "cross") for d in (-6, -11, -15)],
    "offset": [f"pair_{h}_{x}" for h in (6, 9, 12) for x in (-7, 8)],
    "lanes": [f"pcd_{t}_{y}" for t in ("desert", "hill", "quick") for y in (-10, 10)],
    "unknown": [f"missing_{w}" for w in (4, 6, 8, 10, 14)],
    "sills": [f"bar_{h}_{x}" for h in (10, 11, 12, 13, 14) for x in (-7, 8)],
}


def export(source, destination):
    source = source.resolve()
    relative = source.relative_to(ROOT)
    records = {}
    for name in ("base", "improved", "combined", "fine", "holdout_base", "holdout_new", "sills", "posture", "occlusion", "plane", "force"):
        path = source / name / "results.json"
        if path.exists():
            records[name] = json.loads(path.read_text())
    if not records or "combined" not in records:
        raise ValueError("expected a terrain probe directory containing combined/results.json")
    replay = {}
    try:
        import numpy as np
    except ImportError:
        np = None
    for name in ("bar_10", "cross_16"):
        path = source / "replay" / name / "trajectory.npz"
        if np is not None and path.exists():
            with np.load(path, allow_pickle=False) as z:
                count = min(len(z["time"]), len(z["q"]))
                stride = max(1, count // 400)
                ids = np.unique(np.r_[np.arange(0, count, stride), count-1])
                replay[name] = {k: np.round(z[k][ids], 5).tolist()
                                for k in ("time", "pose", "feet", "normal_load")}
                replay[name]["contact"] = z["contact"][ids].tolist()
                replay[name]["actual_body"] = np.round(z["q"][ids, :3], 5).tolist()
    payload = dict(source=relative.as_posix(), groups=GROUPS, records=records, replay=replay)
    destination.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    (destination / "data.js").write_text("window.EXPERIMENTS=" + text.replace("<", "\\u003c") + ";\n", encoding="utf-8")
    print(f"Exported {sum(map(len, records.values()))} records to {destination / 'data.js'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="terrain probe run under 3d_ability")
    parser.add_argument("--output", type=Path, default=ROOT / "web/experiments")
    args = parser.parse_args()
    export(args.source, args.output)
