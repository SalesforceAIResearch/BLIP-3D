#!/usr/bin/env python3
"""Strict structural and numerical validator for the TRELLIS.2 E2E suite."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


METRICS = ("clip", "clip_n", "ulip2_i_color", "ulip2_i_gray", "uni3d_i_color", "uni3d_i_gray")
VIEWS = ("shaded", "normal", "base_color", "alpha")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--output", help="Optional machine-readable validation report")
    args = parser.parse_args()

    prepared = Path(args.prepared)
    records = [json.loads(line) for line in open(args.manifest)][:args.count]
    require(len(records) == args.count, f"manifest has {len(records)} records, expected {args.count}")
    case_ids = [record["case_id"] for record in records]
    require(len(case_ids) == len(set(case_ids)), "manifest case_id values are not unique")

    protocol = json.loads((prepared / "protocol.json").read_text())
    require(protocol["render"]["yaw_deg"] == [30.0, 120.0, 210.0, 300.0], "wrong yaw protocol")
    require(protocol["render"]["pitch_deg"] == 30.0, "wrong pitch protocol")
    require(protocol["render"]["radius"] == 10.0, "wrong camera radius")
    require(protocol["render"]["fov_deg"] == 6.0, "wrong camera FoV")
    require(protocol["point_cloud"]["fps_points"] == 10_000, "wrong final point count")
    require(protocol["point_cloud"]["color"] == "base-color RGB", "point colors are not base-color RGB")

    artifact_count = 0
    occupancy = {}
    color_std = {}
    for model in args.model:
        occupancy[model] = []
        color_std[model] = []
        for record in records:
            case_id = record["case_id"]
            case_dir = prepared / model / case_id
            require(case_dir.is_dir(), f"missing directory: {case_dir}")
            meta = json.loads((case_dir / "meta.json").read_text())
            require(meta["model"] == model and meta["case_id"] == case_id, f"bad metadata: {case_dir}")
            require(Path(meta["asset"]).is_file(), f"source asset no longer exists: {meta['asset']}")
            require(meta["vertices"] > 0 and meta["faces"] > 0, f"empty mesh: {case_dir}")
            expected_render_seed = int.from_bytes(
                hashlib.sha256(f"{protocol['render']['global_seed']}:{model}:{case_id}".encode()).digest()[:4],
                "little",
            )
            require(meta.get("render_seed") == expected_render_seed, f"wrong render seed: {case_dir}")
            require(meta.get("point_seed") == protocol["point_cloud"]["seed"], f"wrong point seed: {case_dir}")
            for prefix in VIEWS:
                for view in range(4):
                    path = case_dir / f"{prefix}_{view:02d}.png"
                    require(path.is_file(), f"missing image: {path}")
                    with Image.open(path) as image:
                        require(image.size == (protocol["render"]["resolution"],) * 2,
                                f"wrong image size: {path} -> {image.size}")
                        array = np.asarray(image)
                        require(np.isfinite(array).all(), f"non-finite image: {path}")
                        if prefix == "alpha":
                            occupancy[model].append(float((array > 0).mean()))
                    artifact_count += 1
            pc_path = case_dir / "colored_points_10k.npz"
            require(pc_path.is_file(), f"missing point cloud: {pc_path}")
            with np.load(pc_path) as archive:
                require(set(archive.files) == {"xyzrgb"}, f"unexpected NPZ schema: {pc_path}")
                pc = archive["xyzrgb"]
            require(pc.shape == (10_000, 6), f"wrong point shape: {pc_path} -> {pc.shape}")
            require(pc.dtype == np.float32, f"wrong point dtype: {pc_path} -> {pc.dtype}")
            require(np.isfinite(pc).all(), f"non-finite point values: {pc_path}")
            require(float(np.abs(pc[:, :3]).max()) <= 1.00001, f"XYZ outside unit sphere: {pc_path}")
            require(float(pc[:, 3:].min()) >= 0 and float(pc[:, 3:].max()) <= 1, f"RGB outside [0,1]: {pc_path}")
            color_std[model].append(float(pc[:, 3:].std()))
            require((case_dir / "colored_points_10k.ply").is_file(), f"missing PLY visualization: {case_dir}")
            artifact_count += 3  # NPZ, PLY, metadata.

    metric_data = json.loads(Path(args.metrics).read_text())
    require(set(metric_data["cases"]) == set(args.model), "metric model set differs from requested models")
    recomputed = {}
    metric_count = 0
    for model in args.model:
        cases = metric_data["cases"][model]
        require(set(cases) == set(case_ids), f"metric case set mismatch for {model}")
        recomputed[model] = {}
        for metric in METRICS:
            values = []
            for record in records:
                value = cases[record["case_id"]].get(metric)
                require(value is not None, f"missing {metric}: {model}/{record['case_id']}")
                require(math.isfinite(value) and -1 <= value <= 1,
                        f"invalid {metric}: {model}/{record['case_id']} -> {value}")
                require(cases[record["case_id"]]["asset_id"] == record["asset_id"],
                        f"asset_id mismatch: {model}/{record['case_id']}")
                values.append(value)
                metric_count += 1
            mean = float(np.mean(values))
            reported = metric_data["summary"][model].get(metric)
            require(reported is not None and abs(mean - reported) < 1e-12,
                    f"summary mismatch: {model}/{metric}: {reported} vs {mean}")
            recomputed[model][metric] = mean
        require(metric_data["summary"][model]["n"] == args.count, f"wrong summary N for {model}")

    report = {
        "status": "pass",
        "protocol": protocol["name"],
        "models": args.model,
        "cases_per_model": args.count,
        "artifact_files_validated": artifact_count,
        "metric_values_validated": metric_count,
        "summary": recomputed,
        "render_occupancy_range": {model: [min(values), max(values)] for model, values in occupancy.items()},
        "colored_point_rgb_std_range": {model: [min(values), max(values)] for model, values in color_std.items()},
    }
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
