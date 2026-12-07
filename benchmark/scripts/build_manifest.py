#!/usr/bin/env python3
"""Build the runtime manifest for one benchmark split from the released data layout.

Released layout (HF dataset ``weikaih/BLIP-3D-data``, folder ``benchmark/<split>/``)::

    <data-root>/<case_id>/input.webp            input image (input.png / input.jpg also accepted)
    <data-root>/<case_id>/gt_shape.obj          Shape-GT geometry (decoder-native, Z-up)
    <data-root>/<case_id>/gt_reconstruction.glb Texture-GT asset (glTF, Y-up)

For every case the geometry-only ``gt_texture_geometry.obj`` (the canonical
texture-GT geometry) is extracted from ``gt_reconstruction.glb`` into
``--derived-dir``.  Cases whose input image or GT files are missing are skipped
and listed in the report.  With ``--model NAME DIR`` the model outputs are
checked as well; a case with a missing model artifact is dropped for ALL
models so every metric stays a paired comparison (or the run aborts when
``--strict`` is given).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

INPUT_NAMES = ("input.webp", "input.png", "input.jpg", "input.jpeg")


def export_geometry_only(source: Path, destination: Path) -> None:
    """Export applied GLB scene geometry without WebP/material dependencies."""
    loaded = trimesh.load(source, force="scene", process=False)
    if isinstance(loaded, trimesh.Trimesh):
        meshes = [loaded]
    else:
        meshes = []
        for node in loaded.graph.nodes_geometry:
            transform, geometry_name = loaded.graph[node]
            geometry = loaded.geometry[geometry_name].copy()
            geometry.apply_transform(np.asarray(transform))
            meshes.append(geometry)
    if not meshes:
        raise ValueError(f"no geometry in {source}")
    merged = meshes[0] if len(meshes) == 1 else trimesh.util.concatenate(meshes)
    geometry_only = trimesh.Trimesh(
        vertices=np.asarray(merged.vertices),
        faces=np.asarray(merged.faces),
        process=False,
    )
    geometry_only.export(destination)


STAGE_FILES = {  # which model outputs each scoring stage reads
    "shape": ("shape.obj",), "hy3d": ("shape.obj", "full.glb"), "trellis2": ("full.glb",), "texture": ("texture_gt_shape.glb",),
}
ALTERNATIVES = {"shape.obj": ("shape.obj", "shape.ply", "shape.glb"), "full.glb": ("full.glb", "full.obj"),
                "texture_gt_shape.glb": ("texture_gt_shape.glb", "texture_gt_shape.obj")}


def model_missing(case: Path, stages: set[str]) -> list[str]:
    needed = []
    for stage in ("shape", "hy3d", "trellis2", "texture"):
        if stage in stages:
            needed += [f for f in STAGE_FILES[stage] if f not in needed]
    return [f for f in needed if not any((case / n).is_file() for n in ALTERNATIVES[f])]


def main() -> None:
    here = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("test200", "val200"), default="test200")
    parser.add_argument("--cases", type=Path, help="defaults to configs/<split>_cases.jsonl")
    parser.add_argument("--data-root", required=True, type=Path, help="folder holding <case_id>/ subfolders")
    parser.add_argument("--derived-dir", required=True, type=Path, help="where gt_texture_geometry.obj files are written")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", type=Path, help="defaults to <output>.report.json")
    parser.add_argument("--model", action="append", nargs=2, default=[], metavar=("NAME", "DIR"))
    parser.add_argument("--strict", action="store_true", help="abort instead of skipping incomplete cases")
    parser.add_argument("--stages", default="shape,texture,hy3d,trellis2",
                        help="scoring stages that will run; only their model outputs are required")
    args = parser.parse_args()

    cases_path = args.cases or here / "configs" / f"{args.split}_cases.jsonl"
    cases = [json.loads(line) for line in cases_path.read_text().splitlines() if line.strip()]
    skipped_gt, skipped_model, rows = {}, {}, []
    for case in cases:
        case_id = case["case_id"]
        folder = args.data_root / case_id
        image = next((folder / n for n in INPUT_NAMES if (folder / n).is_file()), None)
        gt_shape, gt_pbr = folder / "gt_shape.obj", folder / "gt_reconstruction.glb"
        missing = [] if image else ["input image"]
        missing += [p.name for p in (gt_shape, gt_pbr) if not p.is_file()]
        if missing:
            skipped_gt[case_id] = missing
            continue
        per_model = {name: model_missing(Path(root) / case_id, set(args.stages.split(","))) for name, root in args.model}
        per_model = {name: m for name, m in per_model.items() if m}
        if per_model:
            skipped_model[case_id] = per_model
            continue
        derived = args.derived_dir / case_id
        derived.mkdir(parents=True, exist_ok=True)
        texture_geometry = derived / "gt_texture_geometry.obj"
        if not texture_geometry.is_file():
            partial = derived / "gt_texture_geometry.part.obj"
            export_geometry_only(gt_pbr, partial)
            partial.replace(texture_geometry)
        rows.append(
            {
                **case,
                "input_image": str(image.resolve()),
                "gt_mesh": str(gt_shape.resolve()),
                # Geometry-only export of the exact PBR-GLB geometry (PyMeshLab cannot ingest the
                # GLB's WebP material; all texture methods consume this OBJ unchanged).
                "texture_gt_mesh": str(texture_geometry.resolve()),
                "gt_pbr_asset": str(gt_pbr.resolve()),
                "gt_protocol": {
                    "geometry": "TRELLIS.2 shape_latent_512 decoded without GLB remesh",
                    "appearance": "TRELLIS.2 pbr_latent_512 decoded and exported on the same latent geometry",
                    "texture_canonical_geometry": "geometry-only OBJ extracted from the decoded/exported GT PBR GLB",
                },
            }
        )
        print(f"[{case_id}] ok", flush=True)

    report = {
        "split": args.split,
        "listed_cases": len(cases),
        "kept_cases": len(rows),
        "skipped_missing_gt_or_input": skipped_gt,
        "skipped_missing_model_output": skipped_model,
        "models_checked": [name for name, _ in args.model],
    }
    report_path = args.report or args.output.with_suffix(args.output.suffix + ".report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    if (skipped_gt or skipped_model) and args.strict:
        raise SystemExit(f"incomplete cases (see {report_path})")
    if not rows:
        raise SystemExit(f"no complete cases (see {report_path})")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)}/{len(cases)} cases to {args.output}; "
          f"skipped {len(skipped_gt)} (GT/input) + {len(skipped_model)} (model output); report {report_path}")


if __name__ == "__main__":
    main()
