#!/usr/bin/env python3
"""Drop cases that failed the Texture-GT silhouette gate for ANY model (paper rule).

Texture-GT standardization requires, per case, a GT/canonical silhouette IoU >= 0.9
and a source/canonical silhouette IoU >= 0.9 for every model.  In the paper run one
test200 case (skf-3a5fa3985059, TRELLIS.2 IoU 0.8953) failed and was removed for all
models, giving n = 199.  This script applies the same rule to a run of
run_texture_gt_v2_standardize.py --continue-on-gate-failure and writes the manifest
that score_texture_gt_v2.py / validate_texture_gt_v2.py consume.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path, help="run texture config (model_sources = scored models)")
    parser.add_argument("--scoring-layout", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    models = list(json.loads(args.config.read_text())["model_sources"])
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    kept, dropped = [], {}
    for row in rows:
        case = args.scoring_layout / row["case_id"]
        failure = case / "gate_failure.json"
        protocol = case / "protocol.json"
        if failure.is_file():
            dropped[row["case_id"]] = json.loads(failure.read_text())["error"]
        elif not protocol.is_file():
            dropped[row["case_id"]] = "not standardized (missing protocol.json; see standardize logs)"
        else:
            missing = sorted(set(models) - set(json.loads(protocol.read_text()).get("models", {})))
            if missing:
                dropped[row["case_id"]] = f"models not standardized: {missing}"
            else:
                kept.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept))
    report = {
        "rule": "case removed for ALL models if any model's source/canonical (or the GT) silhouette IoU < gate",
        "models": models,
        "input_cases": len(rows),
        "kept": len(kept),
        "dropped": dropped,
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"texture gate: kept {len(kept)}/{len(rows)}; dropped {sorted(dropped)}")


if __name__ == "__main__":
    main()
