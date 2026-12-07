#!/usr/bin/env python3
"""Build a fair LumiTex layout on the decoded GT geometry.

The canonical atlas is generated deterministically (xatlas, fixed seed) from the
geometry-only GT OBJ (manifest field ``texture_gt_mesh``).  Model artifacts receive only frozen model-level coordinate
adapters; no per-case or GT-optimized orientation search is performed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import trimesh
from trimesh.visual import TextureVisuals
from trimesh.visual.material import SimpleMaterial


def replace_link(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink() or destination.exists():
        if destination.is_dir() and not destination.is_symlink():
            shutil.rmtree(destination)
        else:
            destination.unlink()
    destination.symlink_to(source.resolve())


def load_applied_scene(path: Path) -> trimesh.Scene:
    loaded = trimesh.load(path, force="scene", process=False)
    if isinstance(loaded, trimesh.Trimesh):
        return trimesh.Scene(loaded)
    if not isinstance(loaded, trimesh.Scene) or not loaded.geometry:
        raise ValueError(f"no mesh geometry in {path}")
    output = trimesh.Scene()
    for index, node in enumerate(loaded.graph.nodes_geometry):
        transform, geometry_name = loaded.graph[node]
        geometry = loaded.geometry[geometry_name].copy()
        geometry.apply_transform(transform)
        output.add_geometry(geometry, geom_name=f"geometry_{index:03d}", node_name=f"node_{index:03d}")
    return output


def load_merged(path: Path) -> trimesh.Trimesh:
    scene = load_applied_scene(path)
    meshes = [geometry.copy() for geometry in scene.geometry.values()]
    if not meshes:
        raise ValueError(f"no mesh geometry in {path}")
    return meshes[0] if len(meshes) == 1 else trimesh.util.concatenate(meshes)


def write_rotated_asset(source: Path, destination: Path, rotation: np.ndarray) -> None:
    scene = load_applied_scene(source)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    for geometry in scene.geometry.values():
        geometry.apply_transform(transform)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(scene.export(file_type="glb"))


def canonical_uv_mesh(gt_mesh: Path, output: Path, lumitex_repo: Path, seed: int) -> dict:
    sys.path.insert(0, str(lumitex_repo))
    from evaluation.eval_utils import parameterize_uv_with_xatlas

    mesh = load_merged(gt_mesh)
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    mapping, atlas_faces, uvs = parameterize_uv_with_xatlas(vertices, faces, seed=seed)
    atlas_vertices = vertices[np.asarray(mapping, dtype=np.int64)]
    gray = Image.new("RGB", (4, 4), (128, 128, 128))
    atlas = trimesh.Trimesh(
        vertices=atlas_vertices,
        faces=np.asarray(atlas_faces, dtype=np.int64),
        process=False,
        visual=TextureVisuals(
            uv=np.asarray(uvs, dtype=np.float64),
            material=SimpleMaterial(image=gray),
        ),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    atlas.export(output)
    digest = hashlib.sha256()
    digest.update(np.round(atlas_vertices, 8).tobytes())
    digest.update(np.asarray(atlas_faces, dtype=np.int64).tobytes())
    digest.update(np.round(np.asarray(uvs), 8).tobytes())
    return {
        "source": str(gt_mesh.resolve()),
        "vertices": int(len(atlas.vertices)),
        "faces": int(len(atlas.faces)),
        "bounds": np.asarray(atlas.bounds).tolist(),
        "atlas_sha256": digest.hexdigest(),
        "xatlas_seed": seed,
    }


def link_obj_companions(source: Path, destination_dir: Path) -> str:
    replace_link(source, destination_dir / source.name)
    for sibling in source.parent.glob(f"{source.stem}*"):
        if sibling == source or not sibling.is_file():
            continue
        replace_link(sibling, destination_dir / sibling.name)
    return source.name


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--lumitex-repo", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument(
        "--gt-views",
        default="unused",
        help="Only read when ground_truth_mode != lumitex_render_asset (not the case for BLIP-3D test200/val200).",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text())
    records = [json.loads(line) for line in Path(args.manifest).read_text().splitlines()]
    records = records[args.start_index : args.start_index + args.count]
    results = Path(args.results)
    output = Path(args.output)
    gt_views = Path(args.gt_views)
    model_sources = config["model_sources"]
    identity = np.eye(3)

    for record in records:
        case_id = record["case_id"]
        case = output / case_id
        canonical = case / "mesh" / "merged.glb"
        if not args.resume or not canonical.is_file():
            gt_geometry = Path(record.get("texture_gt_mesh", record["gt_mesh"]))
            canonical_meta = canonical_uv_mesh(
                gt_geometry, canonical, Path(args.lumitex_repo), int(config["seed"])
            )
        else:
            gt_geometry = Path(record.get("texture_gt_mesh", record["gt_mesh"]))
            canonical_meta = {"source": str(gt_geometry.resolve()), "resumed": True}

        ground_truth_asset = None
        if config.get("ground_truth_mode") == "lumitex_render_asset":
            field = config.get("ground_truth_asset_field", "gt_pbr_asset")
            ground_truth_asset = Path(record[field])
            if not ground_truth_asset.is_file():
                raise FileNotFoundError(ground_truth_asset)
        else:
            metadata_path = gt_views / case_id / "metadata.json"
            if not metadata_path.is_file():
                raise FileNotFoundError(metadata_path)
            replace_link(gt_views / case_id, case / "ground_truth_views")

        sources = {}
        for model, source_config in model_sources.items():
            source = results / model / case_id / source_config["filename"]
            if not source.is_file():
                raise FileNotFoundError(source)
            method_dir = case / model
            rotation = np.asarray(source_config["fixed_rotation_matrix"], dtype=np.float64)
            if rotation.shape != (3, 3) or not np.allclose(rotation @ rotation.T, identity, atol=1e-6):
                raise ValueError(f"invalid rotation for {model}")
            if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6):
                raise ValueError(f"rotation for {model} is not proper")
            if np.allclose(rotation, identity):
                filename = link_obj_companions(source, method_dir) if source.suffix.lower() == ".obj" else source.name
                if source.suffix.lower() != ".obj":
                    replace_link(source, method_dir / filename)
            else:
                filename = "textured_canonical.glb"
                corrected = method_dir / filename
                if not args.resume or not corrected.is_file():
                    write_rotated_asset(source, corrected, rotation)
            sources[model] = {
                "source": str(source.resolve()),
                "layout_filename": filename,
                "fixed_rotation_matrix": rotation.tolist(),
            }

        protocol = {
            "case_id": case_id,
            "asset_id": record["asset_id"],
            "canonical": canonical_meta,
            "ground_truth_views": str((gt_views / case_id).resolve()),
            "ground_truth_asset": str(ground_truth_asset.resolve()) if ground_truth_asset else None,
            "sources": sources,
            "no_gt_aware_rotation_search": True,
            "config": str(Path(args.config).resolve()),
        }
        (case / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
        print(f"[{case_id}]", flush=True)


if __name__ == "__main__":
    main()
