#!/usr/bin/env python3
"""Standardize original GT and model textures onto one raw-GT UV atlas."""

from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps


def as_rgb(image: Image.Image) -> Image.Image:
    rgba = image.convert("RGBA")
    background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    return Image.alpha_composite(background, rgba).convert("RGB")


def to_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def binary_mask(value) -> np.ndarray:
    array = np.squeeze(to_numpy(value))
    if array.ndim == 3:
        array = array[..., 0]
    if array.ndim != 2:
        raise ValueError(f"expected a 2D mask after squeezing, got {array.shape}")
    return array > 0.5


def save_mask(mask, path: Path, size: int) -> None:
    array = binary_mask(mask).astype(np.uint8) * 255
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array, mode="L").resize((size, size), Image.Resampling.NEAREST).save(path)


def contact_sheet(images: list[Image.Image], labels: list[str], output: Path) -> None:
    tile = 256
    columns = 4
    rows = (len(images) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * tile, rows * (tile + 24)), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (image, label) in enumerate(zip(images, labels)):
        x = (index % columns) * tile
        y = (index // columns) * (tile + 24)
        canvas.paste(as_rgb(image).resize((tile, tile), Image.Resampling.LANCZOS), (x, y))
        draw.text((x + 5, y + tile + 4), label, fill="black")
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def assert_camera_config(evaluator, config: dict) -> None:
    camera = config["camera"]
    comparisons = {
        "elevations": (np.asarray(evaluator.cam_elevs), np.asarray(camera["elevations_deg"])),
        "azimuths": (np.asarray(evaluator.cam_azims), np.asarray(camera["azimuths_deg"])),
        "weights": (np.asarray(evaluator.cam_weights), np.asarray(camera["weights"])),
    }
    for name, (actual, expected) in comparisons.items():
        if actual.shape != expected.shape or not np.allclose(actual, expected, atol=1e-10):
            raise ValueError(f"LumiTex {name} differ from frozen config: {actual} vs {expected}")


def standardize_views(
    evaluator,
    standard_mesh,
    images: list[Image.Image],
    output_size: int,
    bake_exp: float,
):
    baked_texture, baked_mask = evaluator.bake_texture_from_multiview_images(
        [as_rgb(image) for image in images], standard_mesh, bake_exp=bake_exp
    )
    processed = evaluator._inpaint_texture(baked_texture, baked_mask)
    texture = Image.fromarray(processed).convert("RGB").resize(
        (output_size, output_size), Image.Resampling.LANCZOS
    )
    return texture, baked_mask


def render_gt_asset_views(evaluator, load_whole_mesh, asset: Path, resolution: int) -> list[Image.Image]:
    """Render decoded GT albedo with LumiTex cameras and retain exact alpha."""
    mesh = load_whole_mesh(str(asset))
    evaluator.renderer.load_mesh(mesh=mesh, auto_center=True)
    if hasattr(evaluator.renderer, "tex"):
        delattr(evaluator.renderer, "tex")
    evaluator._set_renderer_texture(mesh)
    evaluator.renderer.set_default_render_resolution(resolution)
    images = []
    for elevation, azimuth in zip(evaluator.cam_elevs, evaluator.cam_azims):
        rgb = to_numpy(evaluator.renderer.render_albedo(elevation, azimuth))
        alpha = to_numpy(evaluator.renderer.render_alpha(elevation, azimuth))
        rgb = np.squeeze(rgb)
        alpha = np.squeeze(alpha)
        if rgb.max() <= 1.0:
            rgb = rgb * 255.0
        if alpha.max() <= 1.0:
            alpha = alpha * 255.0
        rgba = np.concatenate(
            [np.clip(rgb, 0, 255).astype(np.uint8), np.clip(alpha, 0, 255).astype(np.uint8)[..., None]],
            axis=-1,
        )
        images.append(Image.fromarray(rgba, mode="RGBA"))
    evaluator.renderer.set_default_render_resolution(evaluator.render_size)
    return images


def render_asset_alpha_views(evaluator, load_whole_mesh, asset: Path, resolution: int) -> list[Image.Image]:
    """Render source geometry alpha for a model-to-canonical geometry gate."""
    mesh = load_whole_mesh(str(asset))
    evaluator.renderer.load_mesh(mesh=mesh, auto_center=True)
    evaluator.renderer.set_default_render_resolution(resolution)
    images = []
    for elevation, azimuth in zip(evaluator.cam_elevs, evaluator.cam_azims):
        alpha = np.squeeze(to_numpy(evaluator.renderer.render_alpha(elevation, azimuth)))
        if alpha.max() <= 1.0:
            alpha = alpha * 255.0
        alpha = np.clip(alpha, 0, 255).astype(np.uint8)
        rgba = np.zeros((*alpha.shape, 4), dtype=np.uint8)
        rgba[..., :3] = 255
        rgba[..., 3] = alpha
        images.append(Image.fromarray(rgba, mode="RGBA"))
    evaluator.renderer.set_default_render_resolution(evaluator.render_size)
    return images


class GateFailure(RuntimeError):
    """Silhouette-gate failure of one case (release: optionally recorded and skipped)."""


def mask_iou(source: np.ndarray, target: np.ndarray) -> float:
    intersection = np.logical_and(source, target).sum()
    union = np.logical_or(source, target).sum()
    return float(intersection / union) if union else 1.0


def silhouette_iou(
    evaluator,
    standard_mesh,
    gt_views: list[Image.Image],
    config: dict,
    diagnostics_dir: Path,
) -> dict:
    evaluator.renderer.load_mesh(mesh=standard_mesh, auto_center=True)
    sources = []
    targets = []
    for image, elevation, azimuth in zip(
        gt_views,
        config["camera"]["elevations_deg"],
        config["camera"]["azimuths_deg"],
    ):
        target = binary_mask(
            evaluator.renderer.render_alpha(
                elevation, azimuth, resolution=int(config["render_resolution"])
            )
        )
        source = np.asarray(image.convert("RGBA"))[..., 3] > 127
        if source.shape != target.shape:
            source = np.asarray(
                Image.fromarray(source.astype(np.uint8) * 255).resize(
                    (target.shape[1], target.shape[0]), Image.Resampling.NEAREST
                )
            ) > 127
        sources.append(source)
        targets.append(target)

    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    values = []
    variants = {
        "identity": lambda value: value,
        "flip_vertical": np.flipud,
        "flip_horizontal": np.fliplr,
        "rotate_180": lambda value: np.flipud(np.fliplr(value)),
    }
    per_view = []
    cross_view = np.zeros((len(sources), len(targets)), dtype=np.float64)
    for source_index, source in enumerate(sources):
        for target_index, target in enumerate(targets):
            cross_view[source_index, target_index] = mask_iou(source, target)
        variant_scores = {
            name: mask_iou(transform(source), targets[source_index])
            for name, transform in variants.items()
        }
        value = variant_scores["identity"]
        values.append(value)
        per_view.append(
            {
                "iou": value,
                "variant_iou": variant_scores,
                "best_target_view": int(np.argmax(cross_view[source_index])),
                "best_target_view_iou": float(np.max(cross_view[source_index])),
            }
        )
        overlay = np.zeros((*source.shape, 3), dtype=np.uint8)
        overlay[..., 0] = source.astype(np.uint8) * 255
        overlay[..., 1] = targets[source_index].astype(np.uint8) * 255
        Image.fromarray(overlay).save(diagnostics_dir / f"silhouette_overlay_{source_index:02d}.png")
    return {
        "per_view": per_view,
        "mean": float(np.mean(values)),
        "minimum": float(np.min(values)),
        "cross_view_iou": cross_view.tolist(),
        "overlay_legend": "red=source silhouette, green=canonical target, yellow=overlap",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--lumitex-repo", required=True)
    parser.add_argument("--testset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-low-silhouette-iou", action="store_true")
    parser.add_argument("--diagnose-only", action="store_true")
    parser.add_argument(
        "--continue-on-gate-failure",
        action="store_true",
        help="Release addition: record a silhouette-gate failure in <output>/<case>/gate_failure.json "
        "and continue with the next case instead of aborting (the case is then dropped for all models).",
    )
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text())
    repo = Path(args.lumitex_repo).resolve()
    sys.path[:0] = [
        str(repo / "Renderer" / "custom_rasterizer"),
        str(repo),
        str(repo / "Renderer"),
    ]
    try:
        import bpy  # noqa: F401
    except ImportError:
        sys.modules["bpy"] = types.ModuleType("bpy")
    from evaluation.eval_utils import load_whole_mesh
    from evaluation import stdTexture

    stdTexture.convert_obj_to_glb = lambda _obj, _glb: None
    evaluator = stdTexture.UVMapEvaluator(
        args.testset, device="cuda", seed=int(config["seed"])
    )
    assert_camera_config(evaluator, config)
    if int(evaluator.render_size) != int(config["atlas_resolution"]):
        raise ValueError("LumiTex atlas/render size differs from frozen config")
    if float(config["bake"]["invalid_fill"]) != 0.5:
        raise ValueError("LumiTex _inpaint_texture has a frozen invalid fill of 0.5")
    records = [json.loads(line) for line in Path(args.manifest).read_text().splitlines()]
    records = records[args.start_index : args.start_index + args.count]
    testset = Path(args.testset)
    output = Path(args.output)
    output_size = int(config["metric_resolution"])
    bake_exp = float(config["bake"]["exponent"])
    minimum_iou = float(config["bake"]["silhouette_iou_min"])

    for record in records:
        case_id = record["case_id"]
        case = testset / case_id
        try:
            protocol = json.loads((case / "protocol.json").read_text())
            standard_mesh = load_whole_mesh(str(case / "mesh" / "merged.glb"))
            raster_adapter = config["camera"].get("blender_to_lumitex_raster")
            if config.get("ground_truth_mode") == "lumitex_render_asset":
                if raster_adapter != "identity":
                    raise ValueError("LumiTex-rendered GT requires identity raster adapter")
                gt_views = render_gt_asset_views(
                    evaluator,
                    load_whole_mesh,
                    Path(protocol["ground_truth_asset"]),
                    int(config["render_resolution"]),
                )
            else:
                if raster_adapter != "vertical_flip":
                    raise ValueError("unsupported Blender-to-LumiTex raster adapter")
                gt_views = [
                    ImageOps.flip(Image.open(case / "ground_truth_views" / f"{index:02d}.png").copy())
                    for index in range(12)
                ]
            case_output = output / case_id
            iou = silhouette_iou(
                evaluator,
                standard_mesh,
                gt_views,
                config,
                case_output / "diagnostics",
            )
            (case_output / "diagnostics" / "silhouette.json").write_text(
                json.dumps(iou, indent=2) + "\n"
            )
            if iou["minimum"] < minimum_iou and not args.allow_low_silhouette_iou:
                raise GateFailure(
                    f"{case_id}: GT Blender/LumiTex silhouette IoU {iou['minimum']:.4f} < {minimum_iou}"
                )
            if args.diagnose_only:
                print(
                    f"[{case_id}] diagnose silhouette min={iou['minimum']:.4f} mean={iou['mean']:.4f}",
                    flush=True,
                )
                for model, source in protocol["sources"].items():
                    mesh_path = case / model / source["layout_filename"]
                    source_iou = silhouette_iou(
                        evaluator,
                        standard_mesh,
                        render_asset_alpha_views(
                            evaluator, load_whole_mesh, mesh_path, int(config["render_resolution"])
                        ),
                        config,
                        case_output / "diagnostics" / f"{model}_source",
                    )
                    print(
                        f"[{case_id}] {model} source silhouette "
                        f"min={source_iou['minimum']:.4f} mean={source_iou['mean']:.4f}",
                        flush=True,
                    )
                    if source_iou["minimum"] < minimum_iou and not args.allow_low_silhouette_iou:
                        raise GateFailure(
                            f"{case_id}/{model}: source/canonical silhouette IoU "
                            f"{source_iou['minimum']:.4f} < {minimum_iou}"
                        )
                continue

            gt_texture_path = case_output / "mesh" / "material_0.png"
            if not (args.resume and gt_texture_path.is_file()):
                gt_texture, gt_mask = standardize_views(
                    evaluator, standard_mesh, gt_views, output_size, bake_exp
                )
                gt_texture_path.parent.mkdir(parents=True, exist_ok=True)
                gt_texture.save(gt_texture_path)
                save_mask(gt_mask, case_output / "mesh" / "valid_mask.png", output_size)
                contact_sheet(
                    gt_views,
                    [f"GT view {index:02d}" for index in range(len(gt_views))],
                    case_output / "mesh" / "source_views.jpg",
                )

            case_meta = {"case_id": case_id, "silhouette_iou": iou, "models": {}}
            for model, source in protocol["sources"].items():
                texture_path = case_output / model / "material_0.png"
                mask_path = case_output / model / "valid_mask.png"
                if args.resume and texture_path.is_file() and mask_path.is_file():
                    case_meta["models"][model] = {"resumed": True}
                    print(f"[{case_id}] {model} skip", flush=True)
                    continue
                mesh_path = case / model / source["layout_filename"]
                source_iou = silhouette_iou(
                    evaluator,
                    standard_mesh,
                    render_asset_alpha_views(
                        evaluator, load_whole_mesh, mesh_path, int(config["render_resolution"])
                    ),
                    config,
                    case_output / "diagnostics" / f"{model}_source",
                )
                if source_iou["minimum"] < minimum_iou and not args.allow_low_silhouette_iou:
                    raise GateFailure(
                        f"{case_id}/{model}: source/canonical silhouette IoU "
                        f"{source_iou['minimum']:.4f} < {minimum_iou}"
                    )
                images = evaluator.render_multiview_images(str(mesh_path), resolution=int(config["render_resolution"]))
                texture, mask = standardize_views(
                    evaluator, standard_mesh, images, output_size, bake_exp
                )
                texture_path.parent.mkdir(parents=True, exist_ok=True)
                texture.save(texture_path)
                save_mask(mask, mask_path, output_size)
                contact_sheet(
                    images,
                    [f"{model} view {index:02d}" for index in range(len(images))],
                    case_output / model / "source_views.jpg",
                )
                case_meta["models"][model] = {
                    "source": str(mesh_path.resolve()),
                    "texture": str(texture_path.resolve()),
                    "mask": str(mask_path.resolve()),
                    "source_silhouette_iou": source_iou,
                }
                print(f"[{case_id}] {model}", flush=True)
            (case_output / "protocol.json").write_text(json.dumps(case_meta, indent=2) + "\n")
            print(f"[{case_id}] silhouette min={iou['minimum']:.4f} mean={iou['mean']:.4f}", flush=True)

        except GateFailure as error:
            if not args.continue_on_gate_failure:
                raise
            failure_dir = output / case_id
            failure_dir.mkdir(parents=True, exist_ok=True)
            (failure_dir / "gate_failure.json").write_text(
                json.dumps({"case_id": case_id, "error": str(error)}, indent=2) + "\n"
            )
            print(f"[{case_id}] GATE FAILURE (case dropped): {error}", flush=True)

if __name__ == "__main__":
    main()
