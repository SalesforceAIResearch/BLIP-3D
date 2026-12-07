#!/usr/bin/env python3
"""Strictly validate a promotable Texture-GT-v2 result."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def finite(value) -> bool:
    return isinstance(value, (int, float)) and np.isfinite(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--scoring-layout", required=True)
    parser.add_argument("--testset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected-count", type=int, default=20)
    args = parser.parse_args()

    result = json.loads(Path(args.metrics).read_text())
    config = json.loads(Path(args.config).read_text())
    models = list(config["model_sources"])
    case_ids = result["protocol"]["case_ids"]
    errors = []
    if result["protocol"].get("name") != config["name"]:
        errors.append("protocol name mismatch")
    if len(case_ids) != args.expected_count or len(set(case_ids)) != len(case_ids):
        errors.append(f"expected {args.expected_count} unique cases, got {len(case_ids)}")
    if result["protocol"].get("models") != models:
        errors.append("model order/set mismatch")
    if not result["protocol"].get("dataset_level_distribution_metrics"):
        errors.append("dataset-level distribution metrics were not enabled")
    if not result["protocol"].get("lumitex_release_single_pair_distribution_metrics"):
        errors.append("released LumiTex aggregation is not explicitly labelled")

    root = Path(args.scoring_layout)
    testset = Path(args.testset)
    minimum_iou = float(config["bake"]["silhouette_iou_min"])
    decoded_gt = config.get("ground_truth_mode") == "lumitex_render_asset"
    for case_id in case_ids:
        source_protocol_path = testset / case_id / "protocol.json"
        if not source_protocol_path.is_file():
            errors.append(f"{case_id}: missing input protocol")
            continue
        source_protocol = json.loads(source_protocol_path.read_text())
        canonical_source = Path(source_protocol.get("canonical", {}).get("source", ""))
        if decoded_gt:
            if not canonical_source.is_file() or canonical_source.name != "gt_texture_geometry.obj":
                errors.append(f"{case_id}: canonical decoded/exported SWH geometry-only OBJ is missing")
            ground_truth_asset = Path(source_protocol.get("ground_truth_asset", ""))
            if not ground_truth_asset.is_file() or ground_truth_asset.suffix.lower() != ".glb":
                errors.append(f"{case_id}: decoded SWH PBR ground-truth asset is missing")
        elif canonical_source.name != "mesh.ply" or "toys4k_meshes" not in canonical_source.parts:
            errors.append(f"{case_id}: canonical geometry is not raw Toys4K mesh")
        if not source_protocol.get("no_gt_aware_rotation_search"):
            errors.append(f"{case_id}: GT-aware orientation search is not prohibited")
        for model in models:
            source = source_protocol.get("sources", {}).get(model, {})
            actual_rotation = np.asarray(source.get("fixed_rotation_matrix", []))
            expected_rotation = np.asarray(config["model_sources"][model]["fixed_rotation_matrix"])
            if actual_rotation.shape != (3, 3) or not np.allclose(actual_rotation, expected_rotation):
                errors.append(f"{case_id}/{model}: fixed coordinate adapter mismatch")
            if not Path(source.get("source", "")).is_file():
                errors.append(f"{case_id}/{model}: missing source asset")

        gt_metadata_path = testset / case_id / "ground_truth_views" / "metadata.json"
        if decoded_gt:
            if source_protocol.get("ground_truth_asset") is None:
                errors.append(f"{case_id}: missing decoded GT asset provenance")
        elif not gt_metadata_path.is_file():
            errors.append(f"{case_id}: missing original GT render metadata")
        else:
            gt_metadata = json.loads(gt_metadata_path.read_text())
            if not Path(gt_metadata.get("source_blend", "")).is_file():
                errors.append(f"{case_id}: original Toys4K .blend source is missing")
            if not gt_metadata.get("appearance", "").startswith("Principled base-color"):
                errors.append(f"{case_id}: GT appearance is not frozen base color")
            camera = gt_metadata.get("camera", {})
            for key in ("elevations_deg", "azimuths_deg", "weights"):
                actual = np.asarray(camera.get(key, []))
                expected = np.asarray(config["camera"][key])
                if actual.shape != expected.shape or not np.allclose(actual, expected):
                    errors.append(f"{case_id}: GT camera {key} mismatch")

        protocol_path = root / case_id / "protocol.json"
        if not protocol_path.is_file():
            errors.append(f"{case_id}: missing standardization protocol")
            continue
        protocol = json.loads(protocol_path.read_text())
        if protocol["silhouette_iou"]["minimum"] < minimum_iou:
            errors.append(f"{case_id}: silhouette IoU below gate")
        if len(protocol["silhouette_iou"].get("per_view", [])) != 12:
            errors.append(f"{case_id}: silhouette gate does not contain 12 views")
        if set(protocol.get("models", {})) != set(models):
            errors.append(f"{case_id}: standardized model set mismatch")
        for relative in ("mesh/material_0.png", "mesh/valid_mask.png"):
            if not (root / case_id / relative).is_file():
                errors.append(f"{case_id}: missing {relative}")
        for model in models:
            source_iou = protocol.get("models", {}).get(model, {}).get("source_silhouette_iou", {})
            if not finite(source_iou.get("minimum")) or source_iou["minimum"] < minimum_iou:
                errors.append(f"{case_id}/{model}: source/canonical silhouette IoU below gate")
            if len(source_iou.get("per_view", [])) != 12:
                errors.append(f"{case_id}/{model}: source silhouette gate does not contain 12 views")
            for relative in ("material_0.png", "valid_mask.png"):
                if not (root / case_id / model / relative).is_file():
                    errors.append(f"{case_id}/{model}: missing {relative}")
            detail = result.get("detail", {}).get(model, {}).get(case_id)
            if detail is None:
                errors.append(f"{case_id}/{model}: missing metrics")
                continue
            for metric in config["metrics"]["paper_aligned"]:
                if not finite(detail["lumitex_release"].get(metric)):
                    errors.append(f"{case_id}/{model}: invalid {metric}")
            for metric in config["metrics"]["masked_diagnostics"] + ["valid_fraction"]:
                if not finite(detail["masked_diagnostics"].get(metric)):
                    errors.append(f"{case_id}/{model}: invalid {metric}")

    for model in models:
        summary = result.get("summary", {}).get(model, {})
        if summary.get("count") != args.expected_count:
            errors.append(f"{model}: invalid summary count")
        dataset = result.get("dataset_level", {}).get(model, {})
        for metric in config["metrics"]["dataset_level"]:
            if not finite(dataset.get(metric)):
                errors.append(f"{model}: invalid dataset-level {metric}")

    validation = {
        "valid": not errors,
        "errors": errors,
        "expected_count": args.expected_count,
        "models": models,
        "required_gates": [
            ("decoded SWH PBR-latent GT" if decoded_gt else "original Toys4K Blender base-color GT"),
            ("geometry-only OBJ extracted from decoded/exported SWH PBR GLB" if decoded_gt else "raw Toys4K canonical geometry"),
            "frozen model-level coordinate adapters",
            f"per-view silhouette IoU >= {minimum_iou}",
            f"per-model source/canonical silhouette IoU >= {minimum_iou}",
            "complete paired metric matrix",
            "dataset-level distribution metrics",
        ],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(validation, indent=2) + "\n")
    if errors:
        raise SystemExit("\n".join(errors))
    print(output)


if __name__ == "__main__":
    main()
