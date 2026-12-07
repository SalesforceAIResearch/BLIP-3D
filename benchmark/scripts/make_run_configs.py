#!/usr/bin/env python3
"""Write per-run Shape-GT / Texture-GT configs for an arbitrary model list.

Numeric protocol fields are copied unchanged from configs/<split>/.  Only the
per-model adapter tables are filled in:

* models already present in the template (sepA, unifyB, sepC, trellis2,
  hunyuan3d21) keep their paper entries exactly;
* a new model gets the entry of its declared shape-artifact convention:

  ``zup``  shape.obj in the TRELLIS.2 decoder-native frame (Z-up, same frame
           as gt_shape.obj): identity Shape-GT adapter, and the fixed
           [x,y,z] -> [x,z,-y] adapter in the HY3D shape track.
  ``yup``  shape.obj in a glTF-style Y-up frame (like Hunyuan3D-2.1): the
           Hunyuan Shape-GT adapter Rz(+90) @ Rx(+90), no HY3D shape adapter.

The texture-on-reference-geometry asset must be in the frame of
gt_texture_geometry.obj, so its adapter is always the identity.  Final
``full.glb`` assets are glTF Y-up for every model and receive no adapter.

Also writes ``x_minus_90_models.txt`` (models that get the HY3D shape adapter).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

IDENTITY = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
YUP_TO_ZUP = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]  # = Rz(+90) @ Rx(+90), the paper Hunyuan3D-2.1 adapter
PAPER_CONVENTION = {"sepA": "zup", "unifyB": "zup", "sepC": "zup", "trellis2": "zup", "hunyuan3d21": "yup"}


def texture_filename(models_root: Path | None, name: str) -> str:
    if models_root is not None:
        root = models_root / name
        for case in sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []:
            for candidate in ("texture_gt_shape.glb", "texture_gt_shape.obj"):
                if (case / candidate).is_file():
                    return candidate
    return "texture_gt_shape.glb"


def main() -> None:
    here = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("test200", "val200"), default="test200")
    parser.add_argument("--model", action="append", required=True, metavar="NAME[:zup|yup]")
    parser.add_argument("--models-root", type=Path, help="<root>/<name>/<case_id>/ (used to detect .glb vs .obj)")
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()

    shape = json.loads((here / "configs" / args.split / "shape_gt_v3.json").read_text())
    texture = json.loads((here / "configs" / args.split / "texture_gt.json").read_text())
    template_shape_yaw = shape["fixed_yaw_deg"]
    template_shape_rot = shape["fixed_rotation_matrix"]
    template_texture = texture["model_sources"]
    shape["fixed_yaw_deg"], shape["fixed_rotation_matrix"], texture["model_sources"] = {}, {}, {}
    x_minus_90, conventions = [], {}
    for spec in args.model:
        name, _, convention = spec.partition(":")
        convention = convention or PAPER_CONVENTION.get(name, "zup")
        if convention not in ("zup", "yup"):
            raise SystemExit(f"{spec}: convention must be zup or yup")
        if name in template_shape_yaw and convention == PAPER_CONVENTION.get(name):
            shape["fixed_yaw_deg"][name] = template_shape_yaw[name]
            shape["fixed_rotation_matrix"][name] = template_shape_rot.get(name, IDENTITY)
        else:
            shape["fixed_yaw_deg"][name] = 0.0
            shape["fixed_rotation_matrix"][name] = IDENTITY if convention == "zup" else YUP_TO_ZUP
        if name in template_texture:
            texture["model_sources"][name] = template_texture[name]
        else:
            texture["model_sources"][name] = {
                "filename": texture_filename(args.models_root, name),
                "fixed_rotation_matrix": IDENTITY,
            }
        if convention == "zup":
            x_minus_90.append(name)
        conventions[name] = convention
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "shape_gt_v3.json").write_text(json.dumps(shape, indent=1) + "\n")
    (args.out_dir / "texture_gt.json").write_text(json.dumps(texture, indent=1) + "\n")
    (args.out_dir / "x_minus_90_models.txt").write_text("".join(f"{m}\n" for m in x_minus_90))
    (args.out_dir / "conventions.json").write_text(json.dumps(conventions, indent=1) + "\n")
    print(json.dumps({"conventions": conventions, "x_minus_90_models": x_minus_90,
                      "texture_files": {k: v["filename"] for k, v in texture["model_sources"].items()}}))


if __name__ == "__main__":
    main()
