#!/usr/bin/env python3
"""Merge disjoint per-model Texture-GT-v2 scorer outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--input", action="append", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    model_order = list(config["model_sources"])
    inputs = [json.loads(path.read_text()) for path in args.input]
    reference = inputs[0]["protocol"]
    merged = {
        "protocol": dict(reference),
        "detail": {},
        "summary": {},
        "dataset_level": {},
    }
    merged["protocol"]["models"] = model_order
    for result in inputs:
        protocol = result["protocol"]
        for key in (
            "name", "config", "manifest", "case_ids", "lumitex_release_commit",
            "lumitex_release_single_pair_distribution_metrics",
            "dataset_level_distribution_metrics",
        ):
            if protocol.get(key) != reference.get(key):
                raise ValueError(f"protocol mismatch for {key}")
        if len(protocol["models"]) != 1:
            raise ValueError(f"expected one model per input, got {protocol['models']}")
        model = protocol["models"][0]
        if model in merged["detail"]:
            raise ValueError(f"duplicate model: {model}")
        merged["detail"][model] = result["detail"][model]
        merged["summary"][model] = result["summary"][model]
        merged["dataset_level"][model] = result["dataset_level"][model]

    if set(merged["detail"]) != set(model_order):
        raise ValueError(f"model set mismatch: {sorted(merged['detail'])} != {sorted(model_order)}")
    merged["detail"] = {model: merged["detail"][model] for model in model_order}
    merged["summary"] = {model: merged["summary"][model] for model in model_order}
    merged["dataset_level"] = {
        model: merged["dataset_level"][model] for model in model_order
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(merged, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
