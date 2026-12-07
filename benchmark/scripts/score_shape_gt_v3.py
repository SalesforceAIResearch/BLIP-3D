#!/usr/bin/env python3
"""Shape-GT v3 = v2 + one shared vertical-yaw search (2026-10-05).

Why: the decoder-native GT keeps the Sketchfab author's facing direction, which cannot be inferred from
the input image. v2 starts ICP from each model's fixed adapter and ICP cannot turn through 90-180 deg,
so about half of all cases (every model, Hunyuan most) were scored in the wrong facing direction.

v3 keeps every v2 step (fixed model adapter, centroid + isotropic scale, staged rigid ICP, metrics,
bootstrap) and adds, before the full ICP, a search over yaw about +Z (the GT up axis): each start gets
a short coarse ICP on a subsample and the start with the lowest subsample Chamfer is kept. Identical
for every method; only yaw is searched (no tilt, no reflection).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from score_shape_gt_v2 import (
    align_prediction,
    bootstrap_interval,
    compute_metrics,
    load_mesh,
    prediction_path,
    sample_surface,
    stable_seed,
    yaw_matrix,
)


def vertical_yaw_matrix(degrees: float) -> np.ndarray:
    """Rotation about +Z, the up axis of the decoder-native GT frame."""
    angle = np.deg2rad(degrees)
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.asarray([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def select_vertical_yaw(prediction_points, target_points, convention, search, seed):
    rng = np.random.default_rng(seed)
    n = int(search["subsample"])
    src = prediction_points[rng.choice(len(prediction_points), size=min(n, len(prediction_points)), replace=False)]
    tgt = target_points[rng.choice(len(target_points), size=min(n, len(target_points)), replace=False)]
    tgt_cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(tgt))
    tgt_tree = cKDTree(tgt)
    target_center = tgt.mean(axis=0)
    target_scale = float(np.abs(tgt - target_center).mean())
    yaws = [float(y) for y in np.arange(0.0, 360.0, float(search["step_deg"]))]
    scores = []
    for yaw in yaws:
        points = src @ (vertical_yaw_matrix(yaw) @ convention).T
        zero = points - points.mean(axis=0)
        initialized = zero * (target_scale / float(np.abs(zero).mean())) + target_center
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(initialized))
        transform = np.eye(4)
        for threshold, iterations in zip(search["thresholds"], search["max_iterations"]):
            transform = np.asarray(
                o3d.pipelines.registration.registration_icp(
                    cloud,
                    tgt_cloud,
                    float(threshold),
                    transform,
                    o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=int(iterations)),
                ).transformation
            )
        moved = initialized @ transform[:3, :3].T + transform[:3, 3]
        scores.append(float(cKDTree(moved).query(tgt)[0].mean() + tgt_tree.query(moved)[0].mean()))
    return yaws[int(np.argmin(scores))], scores


def score_case(packed):
    record, config, point_count, model_roots, prediction_filename = packed
    case_id = record["case_id"]
    out = {name: {} for name in model_roots}
    target_mesh = load_mesh(Path(record["gt_mesh"]))
    target_seed = stable_seed(config["base_seed"], case_id, "gt")
    target_points, target_normals = sample_surface(target_mesh, point_count, target_seed)
    for model_name, model_root in model_roots.items():
        try:
            path = prediction_path(Path(model_root), case_id, prediction_filename)
            prediction_mesh = load_mesh(path)
            prediction_seed = stable_seed(config["base_seed"], case_id, model_name)
            prediction_points, prediction_normals = sample_surface(prediction_mesh, point_count, prediction_seed)
            base = config.get("fixed_rotation_matrix", {}).get(model_name)
            base = np.eye(3) if base is None else np.asarray(base, dtype=np.float64)
            base = base @ yaw_matrix(float(config["fixed_yaw_deg"][model_name]))
            yaw, yaw_scores = select_vertical_yaw(
                prediction_points, target_points, base, config["yaw_search"],
                stable_seed(config["base_seed"], case_id, model_name, "yaw"),
            )
            aligned_points, aligned_normals, alignment = align_prediction(
                prediction_points,
                prediction_normals,
                target_points,
                0.0,
                config["icp"]["thresholds"],
                config["icp"]["max_iterations"],
                (vertical_yaw_matrix(yaw) @ base).tolist(),
            )
            alignment["model_adapter"] = base.tolist()
            alignment["searched_vertical_yaw_deg"] = yaw
            alignment["yaw_search_scores"] = yaw_scores
            metrics = compute_metrics(
                target_points, target_normals, aligned_points, aligned_normals, config["fscore_thresholds"]
            )
            if not all(np.isfinite(value) for value in metrics.values()):
                raise ValueError("non-finite metric")
            out[model_name][case_id] = {
                "metrics": metrics,
                "alignment": alignment,
                "prediction_path": str(path.resolve()),
                "prediction_vertices": int(len(prediction_mesh.vertices)),
                "prediction_faces": int(len(prediction_mesh.faces)),
                "target_vertices": int(len(target_mesh.vertices)),
                "target_faces": int(len(target_mesh.faces)),
                "target_seed": target_seed,
                "prediction_seed": prediction_seed,
            }
            print(f"[{case_id}] {model_name} yaw={yaw:.0f} CD={metrics['chamfer_l1']:.6f} "
                  f"F@0.01={metrics['fscore@0.01']:.4f} NC={metrics['normal_consistency']:.4f}", flush=True)
        except Exception as error:
            out[model_name][case_id] = {"error": str(error)}
            print(f"[{case_id}] {model_name} ERROR: {error}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", nargs=2, action="append", metavar=("NAME", "ROOT"), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", type=int)
    parser.add_argument("--points", type=int)
    parser.add_argument("--prediction-filename")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text())
    if "yaw_search" not in config:
        raise ValueError("v3 config needs a yaw_search block")
    point_count = args.points or int(config["sample_points"])
    records = [json.loads(line) for line in Path(args.manifest).read_text().splitlines()]
    if args.count is not None:
        records = records[: args.count]
    models = {name: str(Path(root)) for name, root in args.model}
    unknown = set(models) - set(config["fixed_yaw_deg"])
    if unknown:
        raise ValueError(f"missing fixed_yaw_deg config for {sorted(unknown)}")

    detail = {name: {} for name in models}
    jobs = [(record, config, point_count, models, args.prediction_filename) for record in records]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for part in pool.imap(score_case, jobs):
            for model_name, value in part.items():
                detail[model_name].update(value)

    metric_names = sorted(next(v["metrics"] for cases in detail.values() for v in cases.values() if "metrics" in v))
    summary = {}
    bootstrap = config["bootstrap"]
    for model_name, cases in detail.items():
        valid = [value["metrics"] for value in cases.values() if "metrics" in value]
        if len(valid) != len(records):
            raise RuntimeError(f"{model_name}: only {len(valid)}/{len(records)} valid cases")
        summary[model_name] = {"count": len(valid)}
        for metric_index, metric_name in enumerate(metric_names):
            values = [value[metric_name] for value in valid]
            summary[model_name][metric_name] = {
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "bootstrap95": bootstrap_interval(
                    values, int(bootstrap["samples"]), float(bootstrap["confidence"]),
                    int(bootstrap["seed"]) + metric_index,
                ),
            }
    result = {
        "protocol": {
            **config,
            "name": "shape-gt-v3-vertical-yaw-search",
            "sample_points": point_count,
            "manifest": str(Path(args.manifest).resolve()),
            "models": models,
            "prediction_filename": args.prediction_filename,
            "no_gt_aware_rotation_search": False,
            "rotation_search": "shared vertical-yaw search about +Z (see yaw_search); no tilt, no reflection",
        },
        "summary": summary,
        "detail": detail,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(output)


if __name__ == "__main__":
    main()
