"""Merge sharded eval JSON files and print aggregate metrics."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


CATEGORIES = [
    "single_tool",
    "multi_tool",
    "error_recovery",
    "no_tool",
    "ambiguous_args",
    "unseen_tool",
]

METRICS = [
    "passed",
    "tool_name_ok",
    "tool_args_ok",
    "answer_contains_ok",
    "answer_not_contains_ok",
    "no_obs_hall",
    "no_tool_when_unnecessary",
]


def pct(num: int, den: int) -> str:
    return "n/a" if den == 0 else f"{num / den * 100:.1f}%"


def summarize(rows: list[dict[str, Any]]) -> None:
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_model[row["model"]].append(row)

    for model in sorted(by_model):
        model_rows = by_model[model]
        print(f"\nMODEL {model} n={len(model_rows)}")
        for metric in METRICS:
            passed = sum(bool(row.get(metric)) for row in model_rows)
            print(f"  {metric}: {passed}/{len(model_rows)} = {pct(passed, len(model_rows))}")

        by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in model_rows:
            by_cat[row["category"]].append(row)
        for category in CATEGORIES:
            cat_rows = by_cat.get(category, [])
            if cat_rows:
                passed = sum(bool(row.get("passed")) for row in cat_rows)
                print(f"  [{category}] {passed}/{len(cat_rows)} = {pct(passed, len(cat_rows))}")


def validate(rows: list[dict[str, Any]], expected_cases: int | None, expected_models: int | None) -> None:
    keys = {(row["model"], row["case_id"]) for row in rows}
    if len(keys) != len(rows):
        raise ValueError("duplicate (model, case_id) rows found")

    models = sorted({row["model"] for row in rows})
    case_ids = sorted({row["case_id"] for row in rows})
    print(f"Merged models: {models}")
    print(f"Merged unique cases: {len(case_ids)}")
    print(f"Merged rows: {len(rows)}")

    if expected_cases is not None and len(case_ids) != expected_cases:
        raise ValueError(f"expected {expected_cases} unique cases, got {len(case_ids)}")
    if expected_models is not None and len(models) != expected_models:
        raise ValueError(f"expected {expected_models} models, got {len(models)}")
    if expected_cases is not None and expected_models is not None:
        expected_rows = expected_cases * expected_models
        if len(rows) != expected_rows:
            raise ValueError(f"expected {expected_rows} rows, got {len(rows)}")

    for model in models:
        counts = Counter(row["category"] for row in rows if row["model"] == model)
        print(f"{model} category counts: {dict(counts)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge held-out eval shards")
    parser.add_argument("--shard_dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected_cases", type=int, default=None)
    parser.add_argument("--expected_models", type=int, default=None)
    args = parser.parse_args()

    shard_dir = Path(args.shard_dir)
    shard_files = sorted(shard_dir.glob("shard_*.json"))
    if not shard_files:
        raise FileNotFoundError(f"No shard_*.json files found in {shard_dir}")

    rows: list[dict[str, Any]] = []
    for shard_file in shard_files:
        part = json.loads(shard_file.read_text(encoding="utf-8"))
        print(f"Loaded {shard_file}: {len(part)} rows")
        rows.extend(part)

    validate(rows, args.expected_cases, args.expected_models)
    summarize(rows)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved merged results -> {output}")


if __name__ == "__main__":
    main()
