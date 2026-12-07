#!/usr/bin/env python3
"""Fair GT-shape scorer with deterministic equal-area surface sampling.

The released X-Ray scorer remains frozen as the legacy reproduction.  This v2
protocol removes topology-density bias, initializes translation/scale before
local ICP, records every convention, and adds normal and tail-distance metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Iterable

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
import trimesh


def load_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(path, force="scene", process=False)
    if isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        meshes = []
        for node in loaded.graph.nodes_geometry:
            transform, geometry_name = loaded.graph[node]
            geometry = loaded.geometry[geometry_name].copy()
            geometry.apply_transform(transform)
            meshes.append(geometry)
        if not meshes:
            raise ValueError(f"no geometry in {path}")
        mesh = trimesh.util.concatenate(meshes)
    if len(mesh.faces) == 0 or len(mesh.vertices) == 0:
        raise ValueError(f"empty mesh: {path}")
    return mesh


def prediction_path(root: Path, case_id: str, filename: str | None = None) -> Path:
    folder = root / case_id
    if filename is not None:
        path = folder / filename
        if path.is_file():
            return path
        raise FileNotFoundError(f"missing requested prediction {filename} in {folder}")
    for name in ("shape.obj", "shape.ply", "shape.glb"):
        path = folder / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"missing shape prediction in {folder}")


def stable_seed(base_seed: int, *parts: str) -> int:
    payload = "\0".join((str(base_seed), *parts)).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def sample_surface(
    mesh: trimesh.Trimesh, count: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Sample area-uniform points and associated unoriented face normals."""
    triangles = np.asarray(mesh.triangles, dtype=np.float64)
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    valid = np.isfinite(areas) & (areas > 0)
    if not valid.any():
        raise ValueError("mesh has no positive-area triangles")
    valid_faces = np.flatnonzero(valid)
    probabilities = areas[valid] / areas[valid].sum()
    rng = np.random.default_rng(seed)
    sampled_faces = rng.choice(valid_faces, size=count, replace=True, p=probabilities)
    tri = triangles[sampled_faces]
    uv = rng.random((count, 2))
    sqrt_u = np.sqrt(uv[:, :1])
    weights = np.concatenate(
        [1.0 - sqrt_u, sqrt_u * (1.0 - uv[:, 1:2]), sqrt_u * uv[:, 1:2]], axis=1
    )
    points = (tri * weights[:, :, None]).sum(axis=1)
    normals = np.asarray(mesh.face_normals, dtype=np.float64)[sampled_faces]
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(norms, 1e-12)
    return points, normals


def yaw_matrix(degrees: float) -> np.ndarray:
    angle = np.deg2rad(degrees)
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.asarray(
        [[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]],
        dtype=np.float64,
    )


def align_prediction(
    prediction_points: np.ndarray,
    prediction_normals: np.ndarray,
    target_points: np.ndarray,
    fixed_yaw_deg: float,
    icp_thresholds: Iterable[float],
    icp_iterations: Iterable[int],
    fixed_rotation_matrix: Iterable[Iterable[float]] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Apply fixed convention, centroid/scale initialization, then rigid ICP."""
    convention = (
        np.eye(3, dtype=np.float64)
        if fixed_rotation_matrix is None
        else np.asarray(fixed_rotation_matrix, dtype=np.float64)
    )
    if convention.shape != (3, 3):
        raise ValueError("fixed rotation matrix must be 3x3")
    if not np.allclose(convention @ convention.T, np.eye(3), atol=1e-6):
        raise ValueError("fixed rotation matrix must be orthonormal")
    if not np.isclose(np.linalg.det(convention), 1.0, atol=1e-6):
        raise ValueError("fixed rotation matrix must be a proper rotation")
    adapter = convention @ yaw_matrix(fixed_yaw_deg)
    points = prediction_points @ adapter.T
    normals = prediction_normals @ adapter.T

    source_center = points.mean(axis=0)
    target_center = target_points.mean(axis=0)
    source_zero = points - source_center
    target_zero = target_points - target_center
    source_scale = float(np.abs(source_zero).mean())
    target_scale = float(np.abs(target_zero).mean())
    if source_scale <= 1e-12 or target_scale <= 1e-12:
        raise ValueError("degenerate point-cloud scale")
    scale = target_scale / source_scale
    initialized = source_zero * scale + target_center

    source_cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(initialized))
    target_cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(target_points))
    transform = np.eye(4)
    stages = []
    thresholds = list(icp_thresholds)
    iterations = list(icp_iterations)
    if len(thresholds) != len(iterations) or not thresholds:
        raise ValueError("ICP thresholds and max_iterations must be non-empty and equal length")
    for threshold, max_iteration in zip(thresholds, iterations):
        registration = o3d.pipelines.registration.registration_icp(
            source_cloud,
            target_cloud,
            float(threshold),
            transform,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=int(max_iteration)),
        )
        transform = np.asarray(registration.transformation)
        stages.append(
            {
                "threshold": float(threshold),
                "max_iterations": int(max_iteration),
                "fitness": float(registration.fitness),
                "inlier_rmse": float(registration.inlier_rmse),
            }
        )
    aligned_points = np.asarray(source_cloud.transform(transform).points)
    aligned_normals = normals @ transform[:3, :3].T
    aligned_normals /= np.maximum(np.linalg.norm(aligned_normals, axis=1, keepdims=True), 1e-12)
    return aligned_points, aligned_normals, {
        "fixed_yaw_deg": fixed_yaw_deg,
        "fixed_rotation_matrix": convention.tolist(),
        "source_centroid": source_center.tolist(),
        "target_centroid": target_center.tolist(),
        "isotropic_scale": scale,
        "icp_transform": transform.tolist(),
        "icp_stages": stages,
    }


def compute_metrics(
    target_points: np.ndarray,
    target_normals: np.ndarray,
    prediction_points: np.ndarray,
    prediction_normals: np.ndarray,
    thresholds: Iterable[float],
) -> dict[str, float]:
    target_tree = cKDTree(target_points)
    prediction_tree = cKDTree(prediction_points)
    workers = int(os.environ.get("SHAPE_GT_KDTREE_WORKERS", "1"))
    prediction_to_target, prediction_nn = target_tree.query(prediction_points, workers=workers)
    target_to_prediction, target_nn = prediction_tree.query(target_points, workers=workers)

    result = {
        "chamfer_l1": float(prediction_to_target.mean() + target_to_prediction.mean()),
        "hausdorff95": float(np.percentile(np.concatenate([prediction_to_target, target_to_prediction]), 95)),
    }
    for threshold in thresholds:
        precision = float((prediction_to_target < threshold).mean())
        recall = float((target_to_prediction < threshold).mean())
        fscore = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
        suffix = f"{threshold:g}"
        result[f"precision@{suffix}"] = precision
        result[f"recall@{suffix}"] = recall
        result[f"fscore@{suffix}"] = fscore

    prediction_cosine = np.abs((prediction_normals * target_normals[prediction_nn]).sum(axis=1))
    target_cosine = np.abs((target_normals * prediction_normals[target_nn]).sum(axis=1))
    result["normal_consistency"] = float(0.5 * (prediction_cosine.mean() + target_cosine.mean()))
    return result


def bootstrap_interval(values: list[float], samples: int, confidence: float, seed: int) -> list[float]:
    array = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = array[rng.integers(0, len(array), size=(samples, len(array)))].mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    return [float(np.quantile(means, tail)), float(np.quantile(means, 1.0 - tail))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", nargs=2, action="append", metavar=("NAME", "ROOT"), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", type=int)
    parser.add_argument("--points", type=int)
    parser.add_argument(
        "--prediction-filename",
        help="Score the same explicit artifact for every model (for example full.glb).",
    )
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text())
    point_count = args.points or int(config["sample_points"])
    if point_count < 1024:
        raise ValueError("point count must be at least 1024")
    records = [json.loads(line) for line in Path(args.manifest).read_text().splitlines()]
    if args.count is not None:
        records = records[: args.count]
    models = {name: Path(root) for name, root in args.model}
    unknown = set(models) - set(config["fixed_yaw_deg"])
    if unknown:
        raise ValueError(f"missing fixed_yaw_deg config for {sorted(unknown)}")

    detail = {name: {} for name in models}
    for case_index, record in enumerate(records):
        case_id = record["case_id"]
        target_mesh = load_mesh(Path(record["gt_mesh"]))
        target_seed = stable_seed(config["base_seed"], case_id, "gt")
        target_points, target_normals = sample_surface(target_mesh, point_count, target_seed)
        for model_name, model_root in models.items():
            try:
                path = prediction_path(model_root, case_id, args.prediction_filename)
                prediction_mesh = load_mesh(path)
                prediction_seed = stable_seed(config["base_seed"], case_id, model_name)
                prediction_points, prediction_normals = sample_surface(
                    prediction_mesh, point_count, prediction_seed
                )
                aligned_points, aligned_normals, alignment = align_prediction(
                    prediction_points,
                    prediction_normals,
                    target_points,
                    float(config["fixed_yaw_deg"][model_name]),
                    config["icp"]["thresholds"],
                    config["icp"]["max_iterations"],
                    config.get("fixed_rotation_matrix", {}).get(model_name),
                )
                metrics = compute_metrics(
                    target_points,
                    target_normals,
                    aligned_points,
                    aligned_normals,
                    config["fscore_thresholds"],
                )
                if not all(np.isfinite(value) for value in metrics.values()):
                    raise ValueError("non-finite metric")
                detail[model_name][case_id] = {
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
                print(
                    f"[{case_id}] {model_name} CD={metrics['chamfer_l1']:.6f} "
                    f"F@0.1={metrics['fscore@0.1']:.6f} NC={metrics['normal_consistency']:.6f}",
                    flush=True,
                )
            except Exception as error:
                detail[model_name][case_id] = {"error": str(error)}
                print(f"[{case_id}] {model_name} ERROR: {error}", flush=True)

    metric_names = sorted(
        next(
            value["metrics"]
            for cases in detail.values()
            for value in cases.values()
            if "metrics" in value
        )
    )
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
                    values,
                    int(bootstrap["samples"]),
                    float(bootstrap["confidence"]),
                    int(bootstrap["seed"]) + metric_index,
                ),
            }

    result = {
        "protocol": {
            **config,
            "sample_points": point_count,
            "manifest": str(Path(args.manifest).resolve()),
            "models": {name: str(root.resolve()) for name, root in models.items()},
            "prediction_filename": args.prediction_filename,
            "no_gt_aware_rotation_search": True,
            "legacy_protocol_preserved_separately": "X-Ray/evaluate_normalized_metric.py",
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
