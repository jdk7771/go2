"""Cross-scene trajectory planning comparison for the M20 pipeline.

The experiment keeps the map, route planner, spline objective and MuJoCo
screening rules fixed.  It compares only the wheel-offset policy so that
trajectory robustness is measured across several terrain families instead of
being tuned on one stair case.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path


CASES = (
    ("flat", None),
    ("stairs", None),
    ("stairs", 0.55),
    ("down", 0.55),
    ("multi_steps", None),
    ("staggered_steps", None),
    ("ridge", None),
    ("turn", None),
)

POLICIES = (
    ("frozen_0mm", ("--wheel-adjust-mm", "0")),
    ("fixed_4mm", ("--wheel-adjust-mm", "4")),
    ("adaptive_4mm", ("--wheel-adjust-mm", "4", "--adaptive-wheel-bounds")),
)


def _run_case(python: str, script: Path, model: Path, output: Path,
              scene: str, tread: float | None, policy: str, flags: tuple[str, ...],
              timeout_s: float) -> dict:
    run_dir = output / "runs" / f"{scene}_{'default' if tread is None else str(tread).replace('.', 'p')}_{policy}"
    log_path = output / "logs" / f"{run_dir.name}.log"
    command = [python, str(script), "--model", str(model), "--scene", scene,
               "--output", str(run_dir), *flags]
    if tread is not None:
        command.extend(("--tread-m", str(tread)))
    env = os.environ.copy()
    env.update(PYTHONPATH=str(script.parents[1] / "src"),
               OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    with log_path.open("w", encoding="utf-8") as log:
        try:
            result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    timeout=timeout_s, check=False)
        except subprocess.TimeoutExpired:
            log.write("\nTIMEOUT\n")
            return dict(scene=scene, tread_m=tread, policy=policy, status="timeout",
                        returncode=None, run_dir=str(run_dir), log=str(log_path))

    report_path = run_dir / "report.json"
    if not report_path.exists():
        return dict(scene=scene, tread_m=tread, policy=policy, status="no_report",
                    returncode=result.returncode, run_dir=str(run_dir), log=str(log_path))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    simulation = report.get("simulation") or {}
    spline = report.get("spline") or {}
    if report.get("reference_flags"):
        status = "reference_rejected"
    elif not simulation:
        status = "simulation_error"
    elif not simulation["completed"]:
        status = "aborted"
    elif not report["passed"]:
        status = "tracking_rejected"
    else:
        status = "passed" if result.returncode == 0 else "process_error"
    return dict(
        scene=scene,
        tread_m=tread,
        policy=policy,
        status=status,
        returncode=result.returncode,
        run_dir=str(run_dir),
        log=str(log_path),
        reference_flags="|".join(report.get("reference_flags", [])),
        coarse_ms=report.get("coarse_ms"),
        clearance_violations=spline.get("wheel_clearance_violations"),
        optimize_ms=report.get("optimize_ms"),
        spline_rim_m=spline.get("min_rim_com_margin_m"),
        spline_max_penetration_m=spline.get("max_penetration_m"),
        simulation_completed=simulation.get("completed"),
        stop_reason=simulation.get("stop_reason", ""),
        max_wheel_error_m=simulation.get("max_wheel_error_m"),
        longest_under_three_s=simulation.get("longest_under_three_s"),
        max_penetration_m=simulation.get("max_penetration_m"),
        lateral_travel_max_m=(max(simulation.get("lateral_travel_m", []), default=None)),
        tracking_flags="|".join(simulation.get("tracking_flags", [])),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout-s", type=float, default=180.)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh output directory")
    if not args.model.exists():
        parser.error(f"model does not exist: {args.model}")
    args.output.mkdir(parents=True)
    (args.output / "runs").mkdir()
    (args.output / "logs").mkdir()
    script = Path(__file__).resolve().parents[1] / "plan_m20.py"
    rows = []
    for scene, tread in CASES:
        for policy, flags in POLICIES:
            print(f"running {scene} tread={tread} policy={policy}", flush=True)
            rows.append(_run_case(sys.executable, script, args.model, args.output,
                                  scene, tread, policy, flags, args.timeout_s))
    (args.output / "results.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")
    fields = sorted({key for row in rows for key in row})
    with (args.output / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    counts = {}
    for row in rows:
        counts[row["policy"]] = counts.get(row["policy"], 0) + (row["status"] == "passed")
    print(json.dumps({"runs": len(rows), "passed_by_policy": counts,
                      "output": str(args.output)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
