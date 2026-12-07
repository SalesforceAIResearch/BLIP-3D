#!/usr/bin/env python3
"""Score Texture-GT-v2 with released LumiTex metrics and sound aggregation.

Two score families are reported intentionally:
1. ``lumitex_release`` reproduces the released/paper code, including its
   single-image FID/CLIP-FID/CMMD followed by a mean over cases.
2. ``dataset_level`` computes distribution metrics once over the full paired
   image sets.  CLIP-I/LPIPS and masked pixel diagnostics remain paired metrics.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


def atomic_write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def masked_diagnostics(prediction: Path, target: Path, prediction_mask: Path, target_mask: Path) -> dict:
    pred = np.asarray(Image.open(prediction).convert("RGB"), dtype=np.float64) / 255.0
    gt = np.asarray(Image.open(target).convert("RGB"), dtype=np.float64) / 255.0
    pred_valid = np.asarray(Image.open(prediction_mask).convert("L")) > 127
    gt_valid = np.asarray(Image.open(target_mask).convert("L")) > 127
    valid = pred_valid & gt_valid
    if not valid.any():
        raise ValueError("prediction/GT valid-mask intersection is empty")
    squared = np.square(pred - gt).mean(axis=2)
    mse = float(squared[valid].mean())
    psnr = float(-10.0 * math.log10(max(mse, 1e-12)))

    try:
        from skimage.metrics import structural_similarity

        _, similarity = structural_similarity(
            pred, gt, data_range=1.0, channel_axis=2, full=True
        )
        if similarity.ndim == 3:
            similarity = similarity.mean(axis=2)
        ssim = float(similarity[valid].mean())
    except ImportError:
        ssim = None
    return {
        "PSNR": psnr,
        "SSIM": ssim,
        "valid_fraction": float(valid.mean()),
        "valid_pixels": int(valid.sum()),
    }


def stage_dataset(root: Path, records: list[dict], model: str | None, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for record in records:
        case_id = record["case_id"]
        source = (
            root / case_id / "mesh" / "material_0.png"
            if model is None
            else root / case_id / model / "material_0.png"
        )
        if not source.is_file():
            raise FileNotFoundError(source)
        (destination / f"{case_id}.png").symlink_to(source.resolve())


def dataset_metrics(root: Path, records: list[dict], model: str) -> dict:
    from cleanfid import fid
    from cmmd.main import compute_cmmd

    with tempfile.TemporaryDirectory(prefix="texture_gt_v2_") as temporary:
        temporary = Path(temporary)
        prediction_dir = temporary / "prediction"
        target_dir = temporary / "target"
        stage_dataset(root, records, model, prediction_dir)
        stage_dataset(root, records, None, target_dir)
        return {
            "FID": float(fid.compute_fid(str(prediction_dir), str(target_dir))),
            "CLIP-FID": float(
                fid.compute_fid(
                    str(prediction_dir),
                    str(target_dir),
                    mode="clean",
                    model_name="clip_vit_b_32",
                )
            ),
            "CMMD": float(compute_cmmd(str(prediction_dir), str(target_dir), None, 32, -1)),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--lumitex-repo", required=True)
    parser.add_argument("--scoring-layout", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--model", action="append")
    parser.add_argument("--metric", action="append")
    parser.add_argument("--skip-dataset-level", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text())
    records = [json.loads(line) for line in Path(args.manifest).read_text().splitlines()]
    records = records[args.start_index : args.start_index + args.count]
    if not records:
        raise ValueError("empty scoring slice")
    models = args.model or list(config["model_sources"])
    unknown_models = set(models) - set(config["model_sources"])
    if unknown_models:
        raise ValueError(f"unknown models: {sorted(unknown_models)}")
    metrics = args.metric or list(config["metrics"]["paper_aligned"])
    unknown_metrics = set(metrics) - set(config["metrics"]["paper_aligned"])
    if unknown_metrics:
        raise ValueError(f"unknown LumiTex metrics: {sorted(unknown_metrics)}")

    repo = Path(args.lumitex_repo).resolve()
    sys.path[:0] = [str(repo), str(repo.parent), str(repo.parent / "cmmd")]
    from evaluation.run_benchmark import compute_metric

    root = Path(args.scoring_layout)
    output = Path(args.output)
    result = {
        "protocol": {
            "name": config["name"],
            "config": str(Path(args.config).resolve()),
            "manifest": str(Path(args.manifest).resolve()),
            "case_ids": [record["case_id"] for record in records],
            "models": models,
            "lumitex_release_commit": "bf297538610f77ecd2bf1c5d2f5da9f72f1d1ad1",
            "lumitex_release_single_pair_distribution_metrics": True,
            "dataset_level_distribution_metrics": not args.skip_dataset_level,
        },
        "detail": {model: {} for model in models},
        "summary": {},
    }
    if args.resume and output.is_file():
        previous = json.loads(output.read_text())
        for model in models:
            result["detail"][model].update(previous.get("detail", {}).get(model, {}))
        result["dataset_level"] = previous.get("dataset_level", {})

    for record in records:
        case_id = record["case_id"]
        gt = root / case_id / "mesh" / "material_0.png"
        gt_mask = root / case_id / "mesh" / "valid_mask.png"
        for model in models:
            existing = result["detail"][model].get(case_id, {})
            prediction = root / case_id / model / "material_0.png"
            prediction_mask = root / case_id / model / "valid_mask.png"
            values = dict(existing.get("lumitex_release", {}))
            for metric in metrics:
                if args.resume and metric in values:
                    continue
                value = float(compute_metric(metric, str(prediction), str(gt)))
                if not np.isfinite(value):
                    raise ValueError(f"non-finite {case_id}/{model}/{metric}")
                values[metric] = value
                print(f"[{case_id}] {model} {metric}={value:.6f}", flush=True)
            diagnostics = masked_diagnostics(prediction, gt, prediction_mask, gt_mask)
            result["detail"][model][case_id] = {
                "lumitex_release": values,
                "masked_diagnostics": diagnostics,
                "prediction": str(prediction.resolve()),
                "target": str(gt.resolve()),
            }
            atomic_write_json(output, result)

    for model in models:
        cases = result["detail"][model]
        if len(cases) != len(records):
            raise RuntimeError(f"{model}: {len(cases)}/{len(records)} cases")
        release_summary = {}
        for metric in metrics:
            values = [cases[record["case_id"]]["lumitex_release"][metric] for record in records]
            release_summary[metric] = {
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
            }
        diagnostic_summary = {}
        for metric in ("PSNR", "SSIM", "valid_fraction"):
            values = [
                cases[record["case_id"]]["masked_diagnostics"][metric]
                for record in records
                if cases[record["case_id"]]["masked_diagnostics"][metric] is not None
            ]
            diagnostic_summary[metric] = float(np.mean(values)) if values else None
        result["summary"][model] = {
            "count": len(cases),
            "lumitex_release": release_summary,
            "masked_diagnostics": diagnostic_summary,
        }

    if not args.skip_dataset_level:
        result.setdefault("dataset_level", {})
        for model in models:
            if args.resume and all(
                metric in result["dataset_level"].get(model, {})
                for metric in config["metrics"]["dataset_level"]
            ):
                continue
            result["dataset_level"][model] = dataset_metrics(root, records, model)
            print(f"[dataset] {model} {result['dataset_level'][model]}", flush=True)
            atomic_write_json(output, result)

    atomic_write_json(output, result)
    print(output)


if __name__ == "__main__":
    main()
