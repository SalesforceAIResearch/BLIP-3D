#!/usr/bin/env python3
"""Run HY3D-Bench's released ULIP-2-I and Uni3D-I scorer on suite outputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import fpsample
import numpy as np
import torch
import trimesh
from PIL import Image


_torch_load = torch.load


def _legacy_torch_load(*args, **kwargs):
    """Restore the pre-2.6 default expected by the released scorers."""
    kwargs.setdefault("weights_only", False)
    return _torch_load(*args, **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--hy3d-evaluate", required=True)
    parser.add_argument("--ulip-checkpoint", required=True)
    parser.add_argument("--uni3d-checkpoint", required=True)
    parser.add_argument("--open-clip-checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument(
        "--artifact",
        choices=("full", "shape"),
        default="full",
        help="Score delivered final assets by default; shape is an explicit geometry-stage audit.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--x-minus-90-model",
        action="append",
        default=[],
        help="Fixed model-level [x,z,-y] adapter for decoder-native Y-up shape artifacts.",
    )
    parser.add_argument(
        "--model",
        action="append",
        nargs=2,
        metavar=("NAME", "OUTPUT_DIR"),
        required=True,
    )
    args = parser.parse_args()

    evaluate = Path(args.hy3d_evaluate).resolve()
    sys.path.insert(0, str(evaluate))
    torch.load = _legacy_torch_load
    from run_metric import MetricMesh

    records = [json.loads(line) for line in open(args.manifest)][: args.count]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    metric = MetricMesh(
        normalize=True,
        device=torch.device("cuda"),
        pretrained_clip_model_path=args.open_clip_checkpoint,
        ulip_ckpt_path=args.ulip_checkpoint,
        uni3d_ckpt_path=args.uni3d_checkpoint,
    )
    protocol = {
        "name": "HY3D-Bench-released-scorers-deterministic-v2",
        "released_scorers": "ULIP-2-I and Uni3D-I",
        "artifact": args.artifact,
        "points": {"dense": 300000, "fps": 8192, "seed": args.seed},
        "normalization": "HY3D bbox center + max-extent scale to 1.96",
        "rgb": "ULIP XYZ-only; Uni3D scorer appends fixed 100/255 gray RGB",
        "x_minus_90_models": args.x_minus_90_model,
        "warning": "Do not compare a decoder-native shape.obj against an older transformed preview with the same filename.",
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")

    for name, model_output in args.model:
        root = Path(model_output)
        result = {}
        ulip_scores = []
        uni3d_scores = []
        for record in records:
            case = root / record["case_id"]
            if args.artifact == "full":
                candidates = [case / "full.glb", case / "full.obj"]
            else:
                candidates = [case / "shape.obj", case / "shape.ply", case / "shape.glb"]
            mesh_path = next(path for path in candidates if path.is_file())
            mesh = trimesh.load(mesh_path, force="mesh", process=False)
            bbox = mesh.bounds
            center = (bbox[1] + bbox[0]) / 2
            scale = 2 * 0.98 / max(float((bbox[1] - bbox[0]).max()), 1e-12)
            mesh.apply_translation(-center)
            mesh.apply_scale(scale)
            samples, _ = trimesh.sample.sample_surface(mesh, 300000, seed=args.seed)
            fps_idx = fpsample.bucket_fps_kdline_sampling(
                samples, 8192, h=5, start_idx=args.seed % len(samples)
            )
            samples = np.asarray(samples[fps_idx], dtype=np.float32)
            if name in args.x_minus_90_model:
                samples = np.ascontiguousarray(
                    samples[:, [0, 2, 1]] * np.asarray([1.0, 1.0, -1.0], dtype=np.float32)
                )
            pc = torch.from_numpy(samples).unsqueeze(0)
            image = Image.open(record["input_image"]).convert("RGB")
            ulip_score = float(metric.compute_ulip(pc, [image]))
            uni3d_score = float(metric.compute_uni3d(pc, [image]))
            # Release: key by the asset sha256 (asset_id = "skf-<sha256>"). Internally this was the parent
            # directory name of the input render, which is the same sha256; the released data layout differs.
            uid = record["asset_id"].split("-", 1)[-1]
            result[uid] = {"ulip_score": ulip_score, "uni3d_score": uni3d_score}
            ulip_scores.append(ulip_score)
            uni3d_scores.append(uni3d_score)
            print(f"scored {name}/{record['case_id']}", flush=True)
        result["average"] = {
            "ulip_score": float(np.mean(ulip_scores)),
            "uni3d_score": float(np.mean(uni3d_scores)),
        }
        (output / f"{name}_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        print(output / f"{name}_metrics.json", flush=True)


if __name__ == "__main__":
    main()
