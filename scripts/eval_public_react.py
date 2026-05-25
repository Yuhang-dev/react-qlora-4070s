"""Evaluate ReAct models on public-derived tool-calling cases."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import unsloth
from peft import PeftModel
from unsloth import FastLanguageModel


ACTION_CALL_RE = re.compile(r"Action:\s*([A-Za-z_][\w.]*)\(([^)]*)\)", re.DOTALL)
ACTION_INPUT_RE = re.compile(r"Action:\s*([A-Za-z_][\w.]*)\s*\nAction Input:\s*(\{.*?\})(?:\n|$)", re.DOTALL)


def parse_value(raw: str) -> str:
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] == '"':
        return raw[1:-1]
    return raw


def extract_first_action(text: str) -> tuple[str, dict[str, Any]] | None:
    json_match = ACTION_INPUT_RE.search(text)
    if json_match:
        try:
            parsed = json.loads(json_match.group(2))
        except json.JSONDecodeError:
            parsed = {}
        return json_match.group(1), parsed if isinstance(parsed, dict) else {}

    call_match = ACTION_CALL_RE.search(text)
    if not call_match:
        return None
    params: dict[str, Any] = {}
    for part in call_match.group(2).split(","):
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        params[key.strip()] = parse_value(value)
    return call_match.group(1), params


def normalize_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if value is None:
        return ""
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value).strip().lower()


def run_one_step(model, tokenizer, case: dict[str, Any], max_new_tokens: int) -> dict[str, Any]:
    prompt = tokenizer.apply_chat_template(case["messages"], tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.1,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
        )
    raw = tokenizer.decode(out[0][inputs.input_ids.shape[1] :], skip_special_tokens=True).strip()
    action = extract_first_action(raw)
    return {
        "raw": raw,
        "tool_calls": [] if action is None else [action],
        "obs_hall": "Observation:" in raw,
    }


def score_case(case: dict[str, Any], result: dict[str, Any]) -> dict[str, bool]:
    expected = case["expected_tool_calls"]
    got = result["tool_calls"]
    expected_names = [call["name"] for call in expected]
    got_names = [call[0] for call in got]
    tool_name_ok = expected_names == got_names

    tool_args_ok = tool_name_ok
    if tool_args_ok:
        for idx, expected_call in enumerate(expected):
            if not expected_call.get("check_args", True):
                continue
            got_args = got[idx][1]
            for key, expected_value in (expected_call.get("args") or {}).items():
                if key not in got_args:
                    tool_args_ok = False
                    break
                if normalize_scalar(got_args[key]) != normalize_scalar(expected_value):
                    tool_args_ok = False
                    break
            if not tool_args_ok:
                break

    no_tool_when_unnecessary = True
    if not expected:
        no_tool_when_unnecessary = len(got) == 0

    no_obs_hall = not result["obs_hall"]
    return {
        "tool_name_ok": tool_name_ok,
        "tool_args_ok": tool_args_ok,
        "answer_contains_ok": True,
        "answer_not_contains_ok": True,
        "no_obs_hall": no_obs_hall,
        "no_tool_when_unnecessary": no_tool_when_unnecessary,
        "passed": tool_name_ok and tool_args_ok and no_obs_hall and no_tool_when_unnecessary,
    }


def summarize(rows: list[dict[str, Any]]) -> None:
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_model[row["model"]].append(row)

    metrics = [
        "passed",
        "tool_name_ok",
        "tool_args_ok",
        "answer_contains_ok",
        "answer_not_contains_ok",
        "no_obs_hall",
        "no_tool_when_unnecessary",
    ]
    for model in sorted(by_model):
        model_rows = by_model[model]
        print(f"\nMODEL {model} n={len(model_rows)}")
        for metric in metrics:
            passed = sum(bool(row.get(metric)) for row in model_rows)
            print(f"  {metric}: {passed}/{len(model_rows)} = {passed / len(model_rows):.1%}")
        by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in model_rows:
            by_category[row["category"]].append(row)
        for category in sorted(by_category):
            cat_rows = by_category[category]
            passed = sum(bool(row.get("passed")) for row in cat_rows)
            print(f"  [{category}] {passed}/{len(cat_rows)} = {passed / len(cat_rows):.1%}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Public-derived ReAct evaluation")
    parser.add_argument("--cases", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--models", type=str, default="base_zero")
    parser.add_argument("--checkpoints", type=str, default="")
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None, help="Optional per-worker case limit for dry runs")
    parser.add_argument("--max_new_tokens", type=int, default=192)
    args = parser.parse_args()

    if args.num_shards < 1:
        raise ValueError("--num_shards must be >= 1")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError("--shard_index must satisfy 0 <= shard_index < num_shards")

    ckpt_map: dict[str, str] = {}
    if args.checkpoints:
        for pair in args.checkpoints.split(","):
            if ":" in pair:
                name, path = pair.split(":", 1)
                ckpt_map[name.strip()] = path.strip()

    all_cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    cases = all_cases[args.shard_index :: args.num_shards]
    if args.limit is not None:
        cases = cases[: args.limit]
    print(f"Cases: {len(cases)} / {len(all_cases)}")

    model_names = [name.strip() for name in args.models.split(",") if name.strip()]
    print("Loading base model...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        "unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
        max_seq_length=8192,
        dtype=None,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)

    adapter_names = {name for name in model_names if name in ckpt_map and Path(ckpt_map[name]).exists()}
    if adapter_names:
        first = sorted(adapter_names)[0]
        model = PeftModel.from_pretrained(model, ckpt_map[first], adapter_name=first)
        FastLanguageModel.for_inference(model)
        print(f"Loaded {first}: {ckpt_map[first]}")
        for name in sorted(adapter_names):
            if name == first:
                continue
            model.load_adapter(ckpt_map[name], adapter_name=name)
            print(f"Loaded {name}: {ckpt_map[name]}")

    rows: list[dict[str, Any]] = []
    has_adapters = bool(adapter_names)
    for model_name in model_names:
        if model_name != "base_zero" and model_name not in adapter_names:
            print(f"Skipping unknown model {model_name}")
            continue
        ctx = model.disable_adapter() if has_adapters and model_name == "base_zero" else nullcontext()
        with ctx:
            if has_adapters and model_name != "base_zero":
                model.set_adapter(model_name)
            print(f"\nMODEL {model_name}")
            metrics: dict[str, list[bool]] = defaultdict(list)
            for idx, case in enumerate(cases, start=1):
                started = time.time()
                result = run_one_step(model, tokenizer, case, args.max_new_tokens)
                scores = score_case(case, result)
                for key, value in scores.items():
                    metrics[key].append(value)
                rows.append(
                    {
                        "model": model_name,
                        "case_id": case["id"],
                        "source": case.get("source"),
                        "category": case["category"],
                        "label_type": case.get("label_type"),
                        **scores,
                        "tool_calls": result["tool_calls"],
                        "expected_tool_calls": case["expected_tool_calls"],
                        "raw": result["raw"][:500],
                        "elapsed_sec": round(time.time() - started, 3),
                    }
                )
                if idx % 50 == 0:
                    passed = sum(metrics["passed"])
                    print(f"  {idx}/{len(cases)} pass={passed}/{idx} ({passed / idx:.1%})")
                torch.cuda.empty_cache()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summarize(rows)
    print(f"\nSaved -> {args.output}")


if __name__ == "__main__":
    main()
