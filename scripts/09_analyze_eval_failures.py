"""Analyze strict held-out eval results by category and failure mode.

This is intentionally lightweight: it consumes the JSON written by
scripts/eval_heldout.py and the held-out case file, then prints slices that are
useful after each experiment.
"""

import argparse
import json
from collections import Counter
from pathlib import Path


METRIC_KEYS = [
    "tool_name_ok",
    "tool_args_ok",
    "answer_contains_ok",
    "answer_not_contains_ok",
    "no_obs_hall",
    "no_tool_when_unnecessary",
]

CATEGORIES = [
    "single_tool",
    "multi_tool",
    "error_recovery",
    "no_tool",
    "ambiguous_args",
    "unseen_tool",
]


def pct(num: int, den: int) -> str:
    return "n/a" if den == 0 else f"{num / den:.0%}"


def load_json(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def summarize_model(rows: list[dict]) -> None:
    print(f"n={len(rows)} pass={sum(r['passed'] for r in rows)} ({pct(sum(r['passed'] for r in rows), len(rows))})")
    for cat in CATEGORIES:
        cat_rows = [r for r in rows if r["category"] == cat]
        if not cat_rows:
            continue
        parts = [
            f"{cat}: pass={sum(r['passed'] for r in cat_rows)}/{len(cat_rows)} ({pct(sum(r['passed'] for r in cat_rows), len(cat_rows))})"
        ]
        for key in METRIC_KEYS:
            parts.append(f"{key}={pct(sum(r[key] for r in cat_rows), len(cat_rows))}")
        print("  " + " | ".join(parts))


def summarize_failures(rows: list[dict], cases_by_id: dict[str, dict], categories: list[str], limit: int) -> None:
    for cat in categories:
        cat_rows = [r for r in rows if r["category"] == cat]
        failed = [r for r in cat_rows if not r["passed"]]
        print(f"\n[{cat}] failures={len(failed)}/{len(cat_rows)}")

        combos: Counter[tuple[str, ...]] = Counter()
        for row in failed:
            combos[tuple(k for k in METRIC_KEYS if not row[k])] += 1
        for combo, count in combos.most_common():
            print(f"  {count:>3} x {', '.join(combo)}")

        for row in failed[:limit]:
            case = cases_by_id[row["case_id"]]
            expected = [(tc["name"], tc.get("args", {})) for tc in case["expected_tool_calls"]]
            got = row.get("tool_calls", [])
            answer = (row.get("final_answer") or "").replace("\n", " ")
            fail_keys = [k for k in METRIC_KEYS if not row[k]]
            print(f"\n  {row['case_id']} fail={fail_keys}")
            print(f"    Q: {case['question']}")
            print(f"    expected: {expected}")
            print(f"    got:      {got}")
            print(f"    answer:   {answer[:240]}")
            print(f"    must:     {case['final_answer_must_contain']}")
            print(f"    not:      {case['final_answer_must_not_contain']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze held-out eval failures")
    parser.add_argument("--results", default="outputs/eval_v6_results.json")
    parser.add_argument("--cases", default="data/eval/heldout_cases.json")
    parser.add_argument("--model", default=None, help="Model key to inspect; default is last model in results")
    parser.add_argument(
        "--categories",
        default="error_recovery,no_tool,ambiguous_args,multi_tool",
        help="Comma-separated categories for detailed failure examples",
    )
    parser.add_argument("--limit", type=int, default=8, help="Examples to print per detailed category")
    args = parser.parse_args()

    results = load_json(args.results)
    cases = load_json(args.cases)
    cases_by_id = {c["id"]: c for c in cases}

    models = sorted({r["model"] for r in results})
    print(f"Models: {', '.join(models)}")
    for model in models:
        print(f"\n## {model}")
        summarize_model([r for r in results if r["model"] == model])

    target_model = args.model or models[-1]
    if target_model not in models:
        raise SystemExit(f"Unknown model '{target_model}'. Available: {models}")

    categories = [c.strip() for c in args.categories.split(",") if c.strip()]
    print(f"\n## Detailed failures for {target_model}")
    summarize_failures([r for r in results if r["model"] == target_model], cases_by_id, categories, args.limit)


if __name__ == "__main__":
    main()
