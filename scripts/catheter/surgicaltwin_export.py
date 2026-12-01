#!/usr/bin/env python3

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import surgicaltwin



def extract_exposed_centerline(centerline, deployed_length_mm):
    """Extract the deployed distal tail of a proximal-to-distal polyline."""
    points = np.asarray(centerline, dtype=float)

    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
        raise ValueError("Centerline must have shape (N, 3), with N >= 2")

    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    total_length = float(cumulative[-1])
    exposed_length = float(np.clip(deployed_length_mm, 0.0, total_length))

    if exposed_length <= 1e-9:
        return np.empty((0, 3), dtype=float)

    boundary_distance = total_length - exposed_length
    i = int(np.searchsorted(cumulative, boundary_distance, side="right") - 1)
    i = min(max(i, 0), len(points) - 2)

    if lengths[i] <= 1e-12:
        boundary = points[i].copy()
    else:
        alpha = (boundary_distance - cumulative[i]) / lengths[i]
        boundary = points[i] + alpha * (points[i + 1] - points[i])

    return np.vstack((boundary, points[i + 1:]))



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--vessels",
        default="third_party/surgicaltwin/build/python/surgicaltwin_gym/synthetic_vessels.json",
    )
    parser.add_argument("--output", default="runtime/surgicaltwin_state.json")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--dt", type=float, default=1.0 / 60.0)
    parser.add_argument("--advance", type=float, default=0.0)
    args = parser.parse_args()

    if args.steps < 0 or args.dt <= 0:
        raise ValueError("steps must be non-negative and dt must be positive")

    catheter = surgicaltwin.Catheter(args.vessels)

    for _ in range(args.steps):
        catheter.step(
            advance_mm_s=args.advance,
            dt_s=args.dt,
        )

    centerline = np.asarray(catheter.centerline_mm, dtype=float)
    route = np.asarray(catheter.route_mm, dtype=float)
    tip = np.asarray(catheter.tip_mm, dtype=float)
    deployed_length = float(catheter.deployed_length_mm)
    exposed = extract_exposed_centerline(centerline, deployed_length)

    if centerline.ndim != 2 or centerline.shape[1] != 3:
        raise ValueError(f"Unexpected centerline shape: {centerline.shape}")

    if not np.isfinite(centerline).all() or not np.isfinite(tip).all():
        raise ValueError("Catheter geometry contains non-finite values")

    state = {
        "schema_version": 1,
        "source": "SurgicalTwin",
        "coordinate_system": "LPS",
        "units": "mm",
        "time_s": float(catheter.time_s),
        "fed_mm": float(catheter.fed_mm),
        "deployed_length_mm": deployed_length,
        "exposed_centerline_mm": exposed.tolist(),
        "exposed_centerline_method": "polyline_tail_by_deployed_length",
        "tip_mm": tip.tolist(),
        "centerline_mm": centerline.tolist(),
        "route_mm": route.tolist(),
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    fd, temp_path = tempfile.mkstemp(
        prefix=output.name + ".",
        suffix=".tmp",
        dir=str(output.parent),
    )

    try:
        with os.fdopen(fd, "w") as f:
            json.dump(state, f)
        os.replace(temp_path, output)
    except Exception:
        if os.path.exists(temp_path):
            os.unlink(temp_path)
        raise

    print(f"Exported: {output}")
    print(f"Time: {state['time_s']:.4f} s")
    print(f"Fed: {state['fed_mm']:.4f} mm")
    print(f"Tip: {state['tip_mm']}")
    print(f"Centerline: {centerline.shape}")
    print(f"Exposed centerline: {exposed.shape}")
    exposed_length = np.linalg.norm(np.diff(exposed, axis=0), axis=1).sum() if len(exposed) > 1 else 0.0
    print(f"Exposed length: {exposed_length:.4f} mm")
    print(f"Route: {route.shape}")


if __name__ == "__main__":
    main()
