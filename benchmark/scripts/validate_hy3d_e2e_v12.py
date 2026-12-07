#!/usr/bin/env python3
"""Validate the released HY3D-Bench 8k XYZ-only E2E score matrix."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--metrics-dir", required=True, type=Path)
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--expected-artifact", choices=("shape", "full"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    asset_ids = [
        json.loads(line)["asset_id"].split("-", 1)[-1]
        for line in args.manifest.read_text().splitlines()[: args.count]
    ]
    errors = []
    protocol_path = args.metrics_dir / "protocol.json"
    protocol = None
    if protocol_path.is_file():
        protocol = json.loads(protocol_path.read_text())
        if protocol.get("name") != "HY3D-Bench-released-scorers-deterministic-v2":
            errors.append("unexpected deterministic protocol name")
        points = protocol.get("points", {})
        if points != {"dense": 300000, "fps": 8192, "seed": 0}:
            errors.append(f"unexpected point protocol: {points}")
        if args.expected_artifact and protocol.get("artifact") != args.expected_artifact:
            errors.append(
                f"artifact mismatch: {protocol.get('artifact')} != {args.expected_artifact}"
            )
    elif args.expected_artifact:
        errors.append("missing protocol.json")
    for model in args.model:
        path = args.metrics_dir / f"{model}_metrics.json"
        if not path.is_file():
            errors.append(f"{model}: missing metrics")
            continue
        result = json.loads(path.read_text())
        actual_cases = [key for key in result if key != "average"]
        if set(actual_cases) != set(asset_ids) or len(actual_cases) != len(asset_ids):
            errors.append(f"{model}: case matrix mismatch")
        for case_id in asset_ids:
            for metric in ("ulip_score", "uni3d_score"):
                value = result.get(case_id, {}).get(metric)
                if not isinstance(value, (int, float)) or not math.isfinite(value):
                    errors.append(f"{model}/{case_id}: invalid {metric}")
        for metric in ("ulip_score", "uni3d_score"):
            value = result.get("average", {}).get(metric)
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                errors.append(f"{model}: invalid average {metric}")

    validation = {
        "valid": not errors,
        "protocol": protocol or "legacy HY3D-Bench released ULIP-2-I/Uni3D-I, unseeded 8192 gray XYZ points",
        "models": args.model,
        "cases_per_model": args.count,
        "metric_values_validated": len(args.model) * args.count * 2,
        "errors": errors,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(validation, indent=2) + "\n")
    if errors:
        raise SystemExit("\n".join(errors))
    print(args.output)


if __name__ == "__main__":
    main()
