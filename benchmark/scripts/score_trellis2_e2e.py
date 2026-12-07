#!/usr/bin/env python3
"""Score TRELLIS.2 paper-protocol E2E artifacts.

Metrics are computed in three sequential phases so the large frozen encoders do
not coexist on GPU: CLIP/CLIP-N, colored ULIP-2-I, and colored Uni3D-I.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path

import munch
import numpy as np
import open_clip
import torch
from PIL import Image


def rgb_on_black(path: str | Path) -> Image.Image:
    image = Image.open(path)
    if image.mode in ("RGBA", "LA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    return image.convert("RGB")


def normalize(x: torch.Tensor) -> torch.Tensor:
    return x.float() / x.float().norm(dim=-1, keepdim=True)


def cleanup(*models) -> None:
    for model in models:
        if model is not None:
            model.cpu()
    gc.collect()
    torch.cuda.empty_cache()


def build_items(manifest: Path, prepared: Path, models: list[str], count: int) -> list[dict]:
    records = [json.loads(line) for line in open(manifest)][:count]
    items = []
    for model in models:
        for record in records:
            case_dir = prepared / model / record["case_id"]
            items.append({"model": model, "case_id": record["case_id"], "asset_id": record["asset_id"],
                          "input_image": record["input_image"], "case_dir": case_dir})
    return items


@torch.inference_mode()
def score_clip(items: list[dict], checkpoint: Path, results: dict) -> None:
    print("loading OpenAI CLIP ViT-L/14", flush=True)
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-L-14", pretrained=str(checkpoint), weights_only=False
    )
    model = model.cuda().eval()
    for item in items:
        input_tensor = preprocess(rgb_on_black(item["input_image"])).unsqueeze(0).cuda()
        input_feature = normalize(model.encode_image(input_tensor))
        for metric, prefix in (("clip", "shaded"), ("clip_n", "normal")):
            views = torch.stack([preprocess(rgb_on_black(item["case_dir"] / f"{prefix}_{i:02d}.png")) for i in range(4)]).cuda()
            view_features = normalize(model.encode_image(views))
            results[item["model"]][item["case_id"]][metric] = float((view_features @ input_feature.T).mean().cpu())
        print(f"CLIP {item['model']}/{item['case_id']}", flush=True)
    cleanup(model)


def load_colored_ulip(ulip_root: Path, point_checkpoint: Path, bigg_checkpoint: Path):
    sys.path.insert(0, str(ulip_root))
    from models.ULIP_models import ULIP2_WITH_OPENCLIP
    from models.pointbert.point_encoder import PointTransformer_Colored
    from utils.config import cfg_from_yaml_file

    print("loading OpenCLIP ViT-bigG/14 and colored ULIP-2 PointBERT", flush=True)
    image_model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-bigG-14", pretrained=str(bigg_checkpoint)
    )
    config = cfg_from_yaml_file(str(ulip_root / "models/pointbert/ULIP_2_PointBERT_10k_colored_pointclouds.yaml"))
    point_encoder = PointTransformer_Colored(config.model, args=munch.munchify({"evaluate_3d": True}))
    model = ULIP2_WITH_OPENCLIP(open_clip_model=image_model, point_encoder=point_encoder, pc_feat_dims=768)
    checkpoint = torch.load(point_checkpoint, map_location="cpu", weights_only=False)
    state_dict = OrderedDict((key.replace("module.", ""), value) for key, value in checkpoint["state_dict"].items())
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    non_image_missing = [key for key in missing if not key.startswith("open_clip_model.")]
    if non_image_missing or unexpected:
        raise RuntimeError(f"ULIP checkpoint mismatch: missing={non_image_missing}, unexpected={unexpected}")
    return model.cuda().eval(), preprocess


@torch.inference_mode()
def score_ulip(items: list[dict], ulip_root: Path, point_checkpoint: Path, bigg_checkpoint: Path, results: dict) -> None:
    model, preprocess = load_colored_ulip(ulip_root, point_checkpoint, bigg_checkpoint)
    for item in items:
        image = preprocess(rgb_on_black(item["input_image"])).unsqueeze(0).cuda()
        pc_color = torch.from_numpy(np.load(item["case_dir"] / "colored_points_10k.npz")["xyzrgb"]).unsqueeze(0).cuda()
        pc_gray = pc_color.clone()
        # Salesforce ULIP's released colored dataset uses 0.4 for absent RGB.
        pc_gray[..., 3:] = 0.4
        image_feature = normalize(model.encode_image(image))
        pc_features = normalize(model.encode_pc(torch.cat([pc_color, pc_gray], dim=0)))
        similarities = (pc_features @ image_feature.T).squeeze(-1)
        results[item["model"]][item["case_id"]]["ulip2_i_color"] = float(similarities[0].item())
        results[item["model"]][item["case_id"]]["ulip2_i_gray"] = float(similarities[1].item())
        print(f"ULIP-2 {item['model']}/{item['case_id']}", flush=True)
    cleanup(model)


@torch.inference_mode()
def score_uni3d(items: list[dict], evaluate_root: Path, clip_checkpoint: Path, point_checkpoint: Path, results: dict) -> None:
    sys.path.insert(0, str(evaluate_root))
    from uni3d_score import Uni3DScore
    print("loading Uni3D-G and EVA02-E-14-plus", flush=True)
    scorer = Uni3DScore(pretrained_clip_model_path=str(clip_checkpoint), ckpt_path=str(point_checkpoint))
    scorer.model.eval()
    scorer.clip_model.eval()
    for item in items:
        image = scorer.transforms(rgb_on_black(item["input_image"])).unsqueeze(0).cuda()
        pc_color = torch.from_numpy(np.load(item["case_dir"] / "colored_points_10k.npz")["xyzrgb"]).unsqueeze(0).cuda()
        pc_gray = pc_color.clone()
        # Match the constant RGB used by the released HY3D/Uni3D wrapper.
        pc_gray[..., 3:] = 100.0 / 255.0
        image_feature = normalize(scorer.clip_model.encode_image(image))
        pc_features = normalize(scorer.model.encode_pc(torch.cat([pc_color, pc_gray], dim=0)))
        similarities = (pc_features @ image_feature.T).squeeze(-1)
        results[item["model"]][item["case_id"]]["uni3d_i_color"] = float(similarities[0].item())
        results[item["model"]][item["case_id"]]["uni3d_i_gray"] = float(similarities[1].item())
        print(f"Uni3D {item['model']}/{item['case_id']}", flush=True)
    cleanup(scorer.model, scorer.clip_model)


def write_results(path: Path, results: dict, protocol: dict) -> None:
    metric_keys = ["clip", "clip_n", "ulip2_i_color", "ulip2_i_gray", "uni3d_i_color", "uni3d_i_gray"]
    summary = {}
    for model, cases in results.items():
        summary[model] = {key: float(np.mean([case[key] for case in cases.values() if key in case]))
                          for key in metric_keys if any(key in case for case in cases.values())}
        summary[model]["n"] = len(cases)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"protocol": protocol, "summary": summary, "cases": results}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--metric", choices=["all", "clip", "ulip", "uni3d"], default="all")
    parser.add_argument("--clip-checkpoint", required=True)
    parser.add_argument("--bigg-checkpoint", required=True)
    parser.add_argument("--ulip-root", required=True)
    parser.add_argument("--ulip-checkpoint", required=True)
    parser.add_argument("--hy3d-evaluate", required=True)
    parser.add_argument("--uni3d-clip-checkpoint", required=True)
    parser.add_argument("--uni3d-checkpoint", required=True)
    args = parser.parse_args()

    prepared = Path(args.prepared)
    output = Path(args.output)
    protocol = json.loads((prepared / "protocol.json").read_text())
    protocol["scorers"] = {
        "CLIP/CLIP-N": "OpenAI CLIP ViT-L/14 (paper does not state checkpoint)",
        "ULIP-2-I": "Salesforce ULIP-2 PointBERT 10k XYZRGB + OpenCLIP ViT-bigG/14 LAION2B",
        "Uni3D-I": "BAAI Uni3D-G + EVA02-E-14-plus",
        "color_ablation": "paired 10k XYZ; real base-color RGB vs fixed gray RGB (ULIP=0.4, Uni3D=100/255)",
        "input_alpha_composite": "black",
    }
    items = build_items(Path(args.manifest), prepared, args.model, args.count)
    results = {model: {} for model in args.model}
    for item in items:
        results[item["model"]][item["case_id"]] = {"asset_id": item["asset_id"]}
    if output.is_file():
        old = json.loads(output.read_text()).get("cases", {})
        for model, cases in old.items():
            for case_id, values in cases.items():
                if model in results and case_id in results[model]:
                    results[model][case_id].update(values)

    if args.metric in ("all", "clip"):
        score_clip(items, Path(args.clip_checkpoint), results)
        write_results(output, results, protocol)
    if args.metric in ("all", "ulip"):
        score_ulip(items, Path(args.ulip_root), Path(args.ulip_checkpoint), Path(args.bigg_checkpoint), results)
        write_results(output, results, protocol)
    if args.metric in ("all", "uni3d"):
        score_uni3d(items, Path(args.hy3d_evaluate), Path(args.uni3d_clip_checkpoint), Path(args.uni3d_checkpoint), results)
        write_results(output, results, protocol)
    print(output, flush=True)


if __name__ == "__main__":
    main()
