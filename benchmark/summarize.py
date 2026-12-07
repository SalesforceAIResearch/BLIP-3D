#!/usr/bin/env python3
"""Build the BLIP-3D benchmark tables from the metric JSONs written by score_test200.sh.

Tables (means over cases):
  (a) Geometry vs reference (Shape-GT v3):   CD, F@0.01, F@0.05, NC, HD95
  (b) Material on reference geometry (Texture-GT): LPIPS, CLIP-I, PSNR, SSIM (paired, mean over
      cases) and FID, CLIP-FID, CMMD (computed once over the whole set)
  (c) Reference-free image-shape alignment (HY3D-Bench scorers): ULIP-2 / Uni3D on shape and full
  (d) TRELLIS.2-protocol E2E: CLIP, CLIP-N, ULIP-2-I / Uni3D-I (color and gray)

With --reference MODEL, two-sided paired Wilcoxon signed-rank p-values of every other model
against MODEL are added for the per-case metrics of (a) and (b).

Usage: python summarize.py --results RESULTS_DIR [--models a,b,c] [--reference sepC] [--output table.md]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SHAPE = [("chamfer_l1", "CD↓", 4), ("fscore@0.01", "F@0.01↑", 3), ("fscore@0.05", "F@0.05↑", 3),
         ("normal_consistency", "NC↑", 3), ("hausdorff95", "HD95↓", 4)]
TEX_PAIRED = [("LPIPS", "LPIPS↓", 3), ("CLIP-I", "CLIP-I↑", 3), ("PSNR", "PSNR↑", 2), ("SSIM", "SSIM↑", 3)]
TEX_SET = [("FID", "FID↓", 1), ("CLIP-FID", "CLIP-FID↓", 2), ("CMMD", "CMMD↓", 3)]
T2 = ["clip", "clip_n", "ulip2_i_color", "ulip2_i_gray", "uni3d_i_color", "uni3d_i_gray"]


def first(root: Path, *names: str) -> Path | None:
    return next((root / n for n in names if (root / n).exists()), None)


def fmt(value, digits: int) -> str:
    if value is None:
        return "—"
    text = f"{value:.{digits}f}"
    return text[1:] if text.startswith("0.") else text


def table(title: str, header: list[str], rows: list[list[str]]) -> str:
    out = [f"### {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(out) + "\n"


def wilcoxon(a: list[float], b: list[float]) -> float | None:
    try:
        from scipy.stats import wilcoxon as test
    except ImportError:
        return None
    if len(a) < 2 or all(x == y for x, y in zip(a, b)):
        return None
    return float(test(a, b).pvalue)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--models", help="comma-separated display order (default: as found)")
    parser.add_argument("--reference", help="model for paired Wilcoxon tests")
    parser.add_argument("--output", type=Path, help="write Markdown here (also writes <output>.json)")
    args = parser.parse_args()
    root = args.results
    md, data = [], {}

    shape_path = first(root, "shape_gt/metrics.json")
    texture_path = first(root, "texture_gt/metrics.json")
    shape = json.loads(shape_path.read_text()) if shape_path else None
    texture = json.loads(texture_path.read_text()) if texture_path else None
    found = list((shape or {}).get("summary", {})) or list((texture or {}).get("summary", {}))
    models = args.models.split(",") if args.models else found

    if shape:
        rows, data["shape_gt"] = [], {}
        for m in models:
            s = shape["summary"].get(m)
            if s is None:
                continue
            data["shape_gt"][m] = {k: s[k]["mean"] for k, _, _ in SHAPE} | {"n": s["count"]}
            rows.append([m, str(s["count"])] + [fmt(s[k]["mean"], d) for k, _, d in SHAPE])
        md.append(table(f"(a) Geometry vs reference — {shape['protocol']['name']}",
                        ["Model", "n"] + [h for _, h, _ in SHAPE], rows))

    if texture:
        rows, data["texture_gt"] = [], {}
        for m in models:
            s = texture["summary"].get(m)
            if s is None:
                continue
            ds = texture.get("dataset_level", {}).get(m, {})
            vals = {"LPIPS": s["lumitex_release"]["LPIPS"]["mean"], "CLIP-I": s["lumitex_release"]["CLIP-I"]["mean"],
                    "PSNR": s["masked_diagnostics"]["PSNR"], "SSIM": s["masked_diagnostics"]["SSIM"],
                    **{k: ds.get(k) for k, _, _ in TEX_SET}}
            data["texture_gt"][m] = vals | {"n": s["count"]}
            rows.append([m, str(s["count"])] + [fmt(vals[k], d) for k, _, d in TEX_PAIRED + TEX_SET])
        md.append(table(f"(b) Material on reference geometry — {texture['protocol']['name']}",
                        ["Model", "n"] + [h for _, h, _ in TEX_PAIRED + TEX_SET], rows))

    hy = {}
    for track, names in (("shape", ("e2e_hy3d_shape", "e2e_hy3d_shape_v2")), ("full", ("e2e_hy3d_full", "e2e_hy3d_v2"))):
        folder = first(root, *names)
        if folder:
            for m in models:
                p = folder / f"{m}_metrics.json"
                if p.is_file():
                    avg = json.loads(p.read_text())["average"]
                    hy.setdefault(m, {})[track] = (avg["ulip_score"], avg["uni3d_score"])
    if hy:
        data["e2e_hy3d"] = {m: {t: {"ulip": v[0], "uni3d": v[1]} for t, v in d.items()} for m, d in hy.items()}
        rows = [[m] + [fmt(hy[m].get(t, (None, None))[i], 3) for t in ("shape", "full") for i in (0, 1)]
                for m in models if m in hy]
        md.append(table("(c) Reference-free image-shape alignment (HY3D-Bench scorers, 8,192 XYZ points)",
                        ["Model", "Shape ULIP-2↑", "Shape Uni3D↑", "Full ULIP-2↑", "Full Uni3D↑"], rows))

    t2_path = first(root, "e2e_trellis2/metrics.json")
    if t2_path:
        t2 = json.loads(t2_path.read_text())["summary"]
        data["e2e_trellis2"] = {m: t2[m] for m in models if m in t2}
        rows = [[m, str(t2[m].get("n"))] + [fmt(t2[m].get(k), 4) for k in T2] for m in models if m in t2]
        md.append(table("(d) TRELLIS.2-protocol E2E (4 PBR views + 10k colored points)", ["Model", "n"] + T2, rows))

    if args.reference and (shape or texture):
        ref, rows, data["paired_wilcoxon_vs_" + args.reference] = args.reference, [], {}
        for m in models:
            if m == ref:
                continue
            row, pv = [m], {}
            if shape and m in shape["detail"] and ref in shape["detail"]:
                cases = [c for c in shape["detail"][ref] if "metrics" in shape["detail"][ref][c]
                         and "metrics" in shape["detail"][m].get(c, {})]
                for k, h, _ in SHAPE:
                    p = wilcoxon([shape["detail"][ref][c]["metrics"][k] for c in cases],
                                 [shape["detail"][m][c]["metrics"][k] for c in cases])
                    pv[h] = p
                    row.append("—" if p is None else f"{p:.2g}")
            if texture and m in texture["detail"] and ref in texture["detail"]:
                cases = [c for c in texture["detail"][ref] if c in texture["detail"][m]]
                for k, h, _ in TEX_PAIRED:
                    section = "lumitex_release" if k in ("LPIPS", "CLIP-I") else "masked_diagnostics"
                    p = wilcoxon([texture["detail"][ref][c][section][k] for c in cases],
                                 [texture["detail"][m][c][section][k] for c in cases])
                    pv[h] = p
                    row.append("—" if p is None else f"{p:.2g}")
            data["paired_wilcoxon_vs_" + ref][m] = pv
            rows.append(row)
        header = ["Model"] + ([h for _, h, _ in SHAPE] if shape else []) + ([h for _, h, _ in TEX_PAIRED] if texture else [])
        md.append(table(f"Paired Wilcoxon p-values vs {ref}", header, rows))

    text = "\n".join(md)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
        args.output.with_suffix(args.output.suffix + ".json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
