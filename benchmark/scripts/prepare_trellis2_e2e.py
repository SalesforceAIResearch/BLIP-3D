#!/usr/bin/env python3
"""Prepare paper-protocol renders and colored point clouds for TRELLIS.2 E2E.

This is a protocol reimplementation: TRELLIS.2 describes the cameras and point
cloud construction, but does not release its generation-evaluation script.
The renderer is the released TRELLIS.2 PBR renderer and all otherwise unstated
choices are recorded in ``protocol.json`` next to the outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import fpsample
import numpy as np
import torch
import trimesh
from PIL import Image


YAW_DEG = [30.0, 120.0, 210.0, 300.0]
PITCH_DEG = 30.0
RADIUS = 10.0
FOV_DEG = 6.0
DEFAULT_DENSE_POINTS = 300_000
DEFAULT_FINAL_POINTS = 10_000


def stable_render_seed(global_seed: int, model_name: str, case_id: str) -> int:
    """Derive an order-independent seed for TRELLIS.2 renderer SSAO samples."""
    payload = f"{global_seed}:{model_name}:{case_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def _image_tensor(image: Image.Image, channels: int | None = None) -> torch.Tensor:
    arr = np.asarray(image, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        arr = arr[..., None]
    if channels is not None:
        arr = arr[..., :channels]
    return torch.from_numpy(np.ascontiguousarray(arr))


def _factor(value, size: int, default: float) -> list[float]:
    if value is None:
        return [default] * size
    arr = np.asarray(value, dtype=np.float32).reshape(-1)
    if arr.max(initial=0) > 1.0:
        arr = arr / 255.0
    if len(arr) < size:
        arr = np.pad(arr, (0, size - len(arr)), constant_values=default)
    return arr[:size].tolist()


def _texture(image, Texture, channels: int | None = None):
    if image is None:
        return None
    return Texture(_image_tensor(image, channels=channels))


def _material_from_trimesh(material, mesh_path: Path, api):
    PbrMaterial, Texture, AlphaMode = api
    cls = type(material).__name__
    if cls == "PBRMaterial":
        base_image = getattr(material, "baseColorTexture", None)
        base_factor = _factor(getattr(material, "baseColorFactor", None), 4, 1.0)
        mr_image = getattr(material, "metallicRoughnessTexture", None)
        metallic_texture = None
        roughness_texture = None
        if mr_image is not None:
            mr = np.asarray(mr_image.convert("RGB"), dtype=np.float32) / 255.0
            # glTF metallic-roughness packing: G=roughness, B=metallic.
            metallic_texture = Texture(torch.from_numpy(np.ascontiguousarray(mr[..., 2:3])))
            roughness_texture = Texture(torch.from_numpy(np.ascontiguousarray(mr[..., 1:2])))
        alpha_mode = {
            "OPAQUE": AlphaMode.OPAQUE,
            "MASK": AlphaMode.MASK,
            "BLEND": AlphaMode.BLEND,
        }.get(str(getattr(material, "alphaMode", "OPAQUE")).upper(), AlphaMode.OPAQUE)
        alpha_texture = None
        if base_image is not None and "A" in base_image.getbands():
            alpha_texture = Texture(_image_tensor(base_image.convert("RGBA"))[..., 3:4])
        return PbrMaterial(
            base_color_texture=_texture(base_image.convert("RGB"), Texture, 3) if base_image is not None else None,
            base_color_factor=base_factor[:3],
            metallic_texture=metallic_texture,
            metallic_factor=float(getattr(material, "metallicFactor", 1.0) or 0.0),
            roughness_texture=roughness_texture,
            roughness_factor=float(getattr(material, "roughnessFactor", 1.0) or 0.0),
            alpha_texture=alpha_texture,
            alpha_factor=base_factor[3],
            alpha_mode=alpha_mode,
            alpha_cutoff=float(getattr(material, "alphaCutoff", 0.5) or 0.5),
        )

    # Hunyuan exports OBJ extensions map_Pm/map_Pr which trimesh does not load.
    base_image = getattr(material, "image", None)
    base_factor = _factor(getattr(material, "main_color", None), 4, 0.8)
    stem = mesh_path.with_suffix("")
    metallic_path = Path(f"{stem}_metallic.jpg")
    roughness_path = Path(f"{stem}_roughness.jpg")
    metallic_image = Image.open(metallic_path).convert("L") if metallic_path.is_file() else None
    roughness_image = Image.open(roughness_path).convert("L") if roughness_path.is_file() else None
    return PbrMaterial(
        base_color_texture=_texture(base_image.convert("RGB"), Texture, 3) if base_image is not None else None,
        base_color_factor=base_factor[:3],
        metallic_texture=_texture(metallic_image, Texture, 1),
        metallic_factor=1.0 if metallic_image is not None else 0.0,
        roughness_texture=_texture(roughness_image, Texture, 1),
        roughness_factor=1.0 if roughness_image is not None else 0.5,
        alpha_factor=base_factor[3],
        alpha_mode=AlphaMode.OPAQUE,
    )


def load_pbr_mesh(mesh_path: Path, api, source_up_axis: str = "Y", yaw_plus_90: bool = False):
    MeshWithPbrMaterial, PbrMaterial, Texture, AlphaMode = api
    loaded = trimesh.load(mesh_path, process=False)
    entries = []
    if isinstance(loaded, trimesh.Scene):
        for node_name in loaded.graph.nodes_geometry:
            transform, geometry_name = loaded.graph[node_name]
            geom = loaded.geometry[geometry_name].copy()
            geom.apply_transform(transform)
            entries.append(geom)
    elif isinstance(loaded, trimesh.Trimesh):
        entries = [loaded]
    else:
        raise TypeError(f"Unsupported mesh type: {type(loaded)}")

    vertices, faces, uv_coords, material_ids, materials = [], [], [], [], []
    offset = 0
    for geom in entries:
        if len(geom.faces) == 0:
            continue
        visual = geom.visual
        material = getattr(visual, "material", None)
        if material is None:
            material = trimesh.visual.material.PBRMaterial(baseColorFactor=[204, 204, 204, 255])
        materials.append(_material_from_trimesh(material, mesh_path, (PbrMaterial, Texture, AlphaMode)))
        vertices.append(np.asarray(geom.vertices, dtype=np.float32))
        faces.append(np.asarray(geom.faces, dtype=np.int64) + offset)
        uv = getattr(visual, "uv", None)
        if uv is None:
            uv_coords.append(np.zeros((len(geom.faces), 3, 2), dtype=np.float32))
        else:
            # UV convention fix (2026-09-02): trimesh's glTF loader flips V to a lower-left origin
            # (exchange/gltf: `uv[:, 1] = 1.0 - uv[:, 1]`), but the TRELLIS.2 renderer samples with
            # nvdiffrast dr.texture on the image tensor as decoded (row 0 = top), i.e. the glTF
            # upper-left convention. Feeding lower-left UVs scrambled every texture atlas into
            # "camouflage" patches (verified on TIGON/TRELLIS/S3/GT assets, text/uv_flip_probe.py).
            # Flip back so uv_coords carry the glTF convention the renderer expects.
            uv_glTF = np.asarray(uv, dtype=np.float32).copy()
            uv_glTF[:, 1] = 1.0 - uv_glTF[:, 1]
            uv_coords.append(uv_glTF[np.asarray(geom.faces)])
        material_ids.append(np.full(len(geom.faces), len(materials) - 1, dtype=np.int64))
        offset += len(geom.vertices)

    vertices_np = np.concatenate(vertices, axis=0)
    if source_up_axis.upper() == "Z":
        # TRELLIS internal Z-up -> canonical glTF-style Y-up.
        vertices_np = np.ascontiguousarray(
            vertices_np[:, [0, 2, 1]] * np.array([1.0, 1.0, -1.0], dtype=np.float32)
        )
    elif source_up_axis.upper() != "Y":
        raise ValueError(f"Unsupported source up axis: {source_up_axis}")
    if yaw_plus_90:
        # Right-handed +90 degrees about canonical Y: source +Z-front -> +X-front.
        vertices_np = np.ascontiguousarray(
            vertices_np[:, [2, 1, 0]] * np.array([1.0, 1.0, -1.0], dtype=np.float32)
        )
    vmin, vmax = vertices_np.min(axis=0), vertices_np.max(axis=0)
    center = (vmin + vmax) / 2.0
    scale = 0.99999 / max(float((vmax - vmin).max()), 1e-12)
    vertices_np = (vertices_np - center) * scale
    return MeshWithPbrMaterial(
        vertices=torch.from_numpy(vertices_np),
        faces=torch.from_numpy(np.concatenate(faces, axis=0)),
        material_ids=torch.from_numpy(np.concatenate(material_ids, axis=0)),
        uv_coords=torch.from_numpy(np.concatenate(uv_coords, axis=0)),
        materials=materials,
    )


def y_up_to_z_up(mesh, MeshWithPbrMaterial):
    """Create the renderer-only Z-up copy without changing the canonical mesh."""
    vertices = mesh.vertices[:, [0, 2, 1]] * torch.tensor(
        [1.0, -1.0, 1.0], dtype=mesh.vertices.dtype, device=mesh.vertices.device
    )
    return MeshWithPbrMaterial(
        vertices=vertices.contiguous(),
        faces=mesh.faces,
        material_ids=mesh.material_ids,
        uv_coords=mesh.uv_coords,
        materials=mesh.materials,
    )


def _bilinear(texture: np.ndarray, uv: np.ndarray) -> np.ndarray:
    h, w = texture.shape[:2]
    uv = uv - np.floor(uv)
    x = uv[:, 0] * (w - 1)
    y = uv[:, 1] * (h - 1)          # uv_coords now carry the glTF (upper-left) convention, row 0 = top
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    wx, wy = (x - x0)[:, None], (y - y0)[:, None]
    return ((1 - wx) * (1 - wy) * texture[y0, x0] +
            wx * (1 - wy) * texture[y0, x1] +
            (1 - wx) * wy * texture[y1, x0] +
            wx * wy * texture[y1, x1])


def sample_colored_points(mesh, dense_count: int, final_count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vertices = mesh.vertices.detach().cpu().numpy()
    faces = mesh.faces.detach().cpu().numpy().astype(np.int64)
    triangles = vertices[faces]
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    face_ids = rng.choice(len(faces), dense_count, p=areas / areas.sum())
    r1, r2 = rng.random(dense_count), rng.random(dense_count)
    sr1 = np.sqrt(r1)
    bary = np.stack([1 - sr1, sr1 * (1 - r2), sr1 * r2], axis=1).astype(np.float32)
    points = (triangles[face_ids] * bary[..., None]).sum(axis=1).astype(np.float32)
    uvs = (mesh.uv_coords.detach().cpu().numpy()[face_ids] * bary[..., None]).sum(axis=1)
    mids = mesh.material_ids.detach().cpu().numpy()[face_ids]
    colors = np.zeros((dense_count, 3), dtype=np.float32)
    for mid, mat in enumerate(mesh.materials):
        mask = mids == mid
        if not np.any(mask):
            continue
        factor = mat.base_color_factor.detach().cpu().numpy().astype(np.float32)
        if mat.base_color_texture is None:
            colors[mask] = factor
        else:
            tex = mat.base_color_texture.image.detach().cpu().numpy()[..., :3]
            colors[mask] = _bilinear(tex, uvs[mask]) * factor
    # Salesforce ULIP colored pretraining normalizes XYZ to a unit sphere; RGB stays [0, 1].
    points -= points.mean(axis=0, keepdims=True)
    points /= max(float(np.linalg.norm(points, axis=1).max()), 1e-12)
    fps_idx = fpsample.bucket_fps_kdline_sampling(points, final_count, h=7, start_idx=seed % dense_count)
    return np.concatenate([points[fps_idx], np.clip(colors[fps_idx], 0, 1)], axis=1).astype(np.float32)


def save_result_images(result: dict, output: Path) -> None:
    for key in ("shaded", "normal", "base_color", "alpha"):
        if key not in result:
            continue
        for view, array in enumerate(result[key]):
            Image.fromarray(array).save(output / f"{key}_{view:02d}.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--trellis2-repo", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--dense-points", type=int, default=DEFAULT_DENSE_POINTS)
    parser.add_argument("--final-points", type=int, default=DEFAULT_FINAL_POINTS)
    parser.add_argument("--seed", type=int, default=20260813)
    parser.add_argument("--model", action="append", nargs=2, metavar=("NAME", "OUTPUT_DIR"), required=True)
    parser.add_argument("--z-up-model", action="append", default=[],
                        help="Model name whose source asset uses Z-up; unlisted final assets are Y-up")
    parser.add_argument("--yaw-plus-90-model", action="append", default=[],
                        help="Model name receiving the fixed canonical Y-axis +90-degree front adapter")
    args = parser.parse_args()

    repo = Path(args.trellis2_repo).resolve()
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / "o-voxel"))
    from trellis2.representations import MeshWithPbrMaterial
    from trellis2.representations.mesh import PbrMaterial, Texture, AlphaMode
    from trellis2.renderers.pbr_mesh_renderer import EnvMap
    from trellis2.utils.render_utils import render_frames, yaw_pitch_r_fov_to_extrinsics_intrinsics

    env_path = repo / "assets/hdri/forest.exr"
    env_bgr = cv2.imread(str(env_path), cv2.IMREAD_UNCHANGED)
    if env_bgr is None:
        # Some OpenCV wheels omit OpenEXR even when TRELLIS.2's dependency is present.
        import OpenEXR
        env_image = np.asarray(OpenEXR.File(str(env_path)).channels()["RGB"].pixels, dtype=np.float32)
    else:
        env_image = cv2.cvtColor(env_bgr, cv2.COLOR_BGR2RGB)
    envmap = EnvMap(torch.tensor(env_image, dtype=torch.float32, device="cuda"))
    yaws = [math.radians(x) for x in YAW_DEG]
    pitch = [math.radians(PITCH_DEG)] * len(yaws)
    extrinsics, intrinsics = yaw_pitch_r_fov_to_extrinsics_intrinsics(yaws, pitch, RADIUS, FOV_DEG)
    records = [json.loads(line) for line in open(args.manifest)]
    records = records[args.start_index:args.start_index + args.count]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    protocol = {
        "name": "E2E-TRELLIS2-paper-protocol-reimplementation-v2-yup",
        "paper": "TRELLIS.2, CVPR 2026, supplemental D.1.2",
        "input_set": f"manifest-specified: {Path(args.manifest).resolve()}; not paper NanoBanana-100",
        "renderer": "microsoft/TRELLIS.2 PbrMeshRenderer",
        "render": {"resolution": args.resolution, "yaw_deg": YAW_DEG, "pitch_deg": PITCH_DEG,
                   "radius": RADIUS, "fov_deg": FOV_DEG, "envmap": "assets/hdri/forest.exr",
                   "background": "black", "ssaa": 2, "peel_layers": 8,
                   "ssao_seed": "sha256(global_seed:model_name:case_id)[0:4] little-endian",
                   "global_seed": args.seed},
        "point_cloud": {"dense_uniform_samples": args.dense_points, "fps_points": args.final_points,
                        "color": "base-color RGB", "xyz_normalization": "centroid + unit sphere", "seed": args.seed},
        "canonicalization": {
            "point_metric_up_axis": "Y",
            "default_source_up_axis": "Y",
            "Z_up_models": args.z_up_model,
            "fixed_yaw_plus_90_models": args.yaw_plus_90_model,
            "fixed_yaw_adapter": "right-handed +90deg about canonical Y; +Z-front to +X-front",
            "renderer_up_axis": "Z",
            "renderer_Y_to_Z": "fixed right-handed +90deg rotation about X on a renderer-only copy",
            "alignment": "fixed model-level convention adapters only; no per-case, GT-aware, or score-maximizing alignment",
        },
        "known_non_public_details": ["paper CLIP checkpoint", "paper render environment/lighting", "paper FPS seed"],
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2))

    api = (MeshWithPbrMaterial, PbrMaterial, Texture, AlphaMode)
    for model_name, model_root_str in args.model:
        model_root = Path(model_root_str)
        for record in records:
            case_id = record["case_id"]
            case = model_root / case_id
            candidates = [case / "full.glb", case / "full.obj"]
            mesh_path = next((p for p in candidates if p.is_file()), None)
            if mesh_path is None:
                raise FileNotFoundError(f"No full asset for {model_name}/{case_id}")
            case_out = output / model_name / case_id
            case_out.mkdir(parents=True, exist_ok=True)
            source_up_axis = "Z" if model_name in args.z_up_model else "Y"
            yaw_plus_90 = model_name in args.yaw_plus_90_model
            canonical_mesh = load_pbr_mesh(
                mesh_path, api, source_up_axis=source_up_axis, yaw_plus_90=yaw_plus_90
            ).cuda()
            render_mesh = y_up_to_z_up(canonical_mesh, MeshWithPbrMaterial)
            render_seed = stable_render_seed(args.seed, model_name, case_id)
            torch.manual_seed(render_seed)
            torch.cuda.manual_seed_all(render_seed)
            result = render_frames(
                render_mesh, extrinsics, intrinsics,
                {"resolution": args.resolution, "near": 1, "far": 100, "ssaa": 2, "peel_layers": 8},
                verbose=False, envmap=envmap, use_envmap_bg=False,
            )
            save_result_images(result, case_out)
            pc = sample_colored_points(canonical_mesh, args.dense_points, args.final_points, args.seed)
            np.savez_compressed(case_out / "colored_points_10k.npz", xyzrgb=pc)
            trimesh.points.PointCloud(pc[:, :3], colors=(pc[:, 3:] * 255).astype(np.uint8)).export(case_out / "colored_points_10k.ply")
            (case_out / "meta.json").write_text(json.dumps({
                "model": model_name, "case_id": case_id, "input_image": record["input_image"],
                "asset": str(mesh_path.resolve()), "source_up_axis": source_up_axis,
                "canonical_up_axis": "Y", "yaw_plus_90": yaw_plus_90,
                "renderer_up_axis": "Z",
                "render_seed": render_seed, "point_seed": args.seed,
                "vertices": int(len(canonical_mesh.vertices)), "faces": int(len(canonical_mesh.faces)),
            }, indent=2))
            print(f"prepared {model_name}/{case_id}", flush=True)


if __name__ == "__main__":
    main()
