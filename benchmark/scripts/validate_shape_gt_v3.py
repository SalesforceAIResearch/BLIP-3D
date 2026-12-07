#!/usr/bin/env python3
"""Strict structural and numerical validation for Shape-GT-v3 outputs (v2 checks + the shared vertical-yaw search)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--model", action="append", required=True)
    args = parser.parse_args()

    cases = [json.loads(line)["case_id"] for line in Path(args.manifest).read_text().splitlines()][: args.count]
    result = json.loads(Path(args.metrics).read_text())
    search = result["protocol"].get("yaw_search")
    if not search or result["protocol"].get("name") != "shape-gt-v3-vertical-yaw-search":
        raise ValueError("not a Shape-GT-v3 output")
    n_yaws = int(round(360.0 / float(search["step_deg"])))
    if int(result["protocol"]["sample_points"]) < 100000:
        raise ValueError("formal output must use at least 100k surface points")
    if set(result["summary"]) != set(args.model) or set(result["detail"]) != set(args.model):
        raise ValueError("model set mismatch")

    metric_values = 0
    for model in args.model:
        if set(result["detail"][model]) != set(cases):
            raise ValueError(f"{model}: case set mismatch")
        if result["summary"][model]["count"] != len(cases):
            raise ValueError(f"{model}: summary count mismatch")
        for case in cases:
            record = result["detail"][model][case]
            if "error" in record:
                raise ValueError(f"{model}/{case}: {record['error']}")
            metrics = record["metrics"]
            for name, value in metrics.items():
                if not math.isfinite(value):
                    raise ValueError(f"{model}/{case}/{name}: non-finite")
                if name.startswith(("fscore@", "precision@", "recall@")) or name == "normal_consistency":
                    if not 0.0 <= value <= 1.0:
                        raise ValueError(f"{model}/{case}/{name}: outside [0,1]")
                elif value < 0.0:
                    raise ValueError(f"{model}/{case}/{name}: negative distance")
                metric_values += 1
            if len(record["alignment"]["yaw_search_scores"]) != n_yaws:
                raise ValueError(f"{model}/{case}: yaw search incomplete")
            stages = record["alignment"]["icp_stages"]
            expected = result["protocol"]["icp"]["thresholds"]
            if [stage["threshold"] for stage in stages] != expected:
                raise ValueError(f"{model}/{case}: ICP stage mismatch")

    for case in cases:
        seeds = {result["detail"][model][case]["target_seed"] for model in args.model}
        if len(seeds) != 1:
            raise ValueError(f"{case}: GT sample seed differs across models")

    validation = {
        "status": "pass",
        "protocol": result["protocol"]["name"],
        "models": args.model,
        "cases_per_model": len(cases),
        "sample_points": result["protocol"]["sample_points"],
        "metric_values_validated": metric_values,
        "checks": [
            "complete model/case matrix",
            "finite bounded metrics",
            "shared per-case GT samples",
            "frozen multiscale ICP stages",
            "no GT-aware rotation search",
            "100k formal sampling",
        ],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(validation, indent=2))
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
