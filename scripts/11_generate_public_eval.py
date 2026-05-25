"""Build public-derived ReAct evaluation cases from BFCL and ToolBench-Static.

The generated files are adapters for this project's ReAct evaluator. They are
not official BFCL/ToolBench leaderboard submissions.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import urllib.request
import zipfile
from pathlib import Path
from typing import Any


BFCL_COMMIT = "cd28696e3384597597f3f054a12595b8e7431d2f"
BFCL_BASE_URL = (
    "https://huggingface.co/datasets/gorilla-llm/"
    f"Berkeley-Function-Calling-Leaderboard/resolve/{BFCL_COMMIT}"
)
TOOLBENCH_ZIP_URL = "https://modelscope.oss-cn-beijing.aliyuncs.com/open_data/toolbench-static/data.zip"

BFCL_FILES = {
    "bfcl_simple": "gorilla_openfunctions_v1_test_simple.json",
    "bfcl_relevance": "gorilla_openfunctions_v1_test_relevance.json",
    "bfcl_multiple": "gorilla_openfunctions_v1_test_multiple_function.json",
    "bfcl_parallel": "gorilla_openfunctions_v1_test_parallel_function.json",
    "bfcl_parallel_multiple": "gorilla_openfunctions_v1_test_parallel_multiple_function.json",
}

BFCL_TARGET_COUNTS = {
    "bfcl_simple": 160,
    "bfcl_relevance": 120,
    "bfcl_multiple": 100,
    "bfcl_parallel": 110,
    "bfcl_parallel_multiple": 110,
}

TOOLBENCH_TARGET_COUNTS = {
    "toolbench_in_domain": 400,
    "toolbench_out_of_domain": 200,
}


def read_jsonl_url(url: str) -> list[dict[str, Any]]:
    with urllib.request.urlopen(url, timeout=120) as response:
        text = response.read().decode("utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def download_file(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        return
    urllib.request.urlretrieve(url, path)


def safe_sample(rows: list[dict[str, Any]], count: int, rng: random.Random) -> list[dict[str, Any]]:
    if len(rows) <= count:
        return list(rows)
    indexes = sorted(rng.sample(range(len(rows)), count))
    return [rows[i] for i in indexes]


def ensure_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def function_doc_to_text(fn: dict[str, Any]) -> str:
    params = fn.get("parameters") or {}
    properties = params.get("properties") or {}
    required = set(params.get("required") or [])
    pieces = []
    for name, spec in properties.items():
        marker = "required" if name in required else "optional"
        typ = spec.get("type", "any")
        desc = str(spec.get("description", "")).replace("\n", " ").strip()
        pieces.append(f'{name}: {typ}, {marker}. {desc}')
    arg_text = "; ".join(pieces) if pieces else "no parameters"
    desc = str(fn.get("description", "")).replace("\n", " ").strip()
    return f'- {fn["name"]}({arg_text}): {desc}'


def build_system_prompt(functions: list[dict[str, Any]]) -> str:
    docs = "\n".join(function_doc_to_text(fn) for fn in functions)
    return (
        "You are a ReAct-style assistant. Choose the correct tool call from the "
        "available tools when needed.\n\n"
        "Available tools:\n"
        f"{docs}\n\n"
        "Output format:\n"
        "Thought: <brief reasoning>\n"
        "Action: <tool_name>(param=\"value\")\n\n"
        "If no available tool is relevant, answer directly with:\n"
        "Thought: <brief reasoning>\n"
        "Final Answer: <answer>\n\n"
        "Use exact tool names. Quote argument values. Do not invent tools."
    )


def parse_action_input(text: str) -> tuple[str | None, dict[str, Any]]:
    action_match = re.search(r"Action:\s*([A-Za-z_][\w.]*)", text)
    if not action_match:
        return None, {}
    name = action_match.group(1)
    input_match = re.search(r"Action Input:\s*(\{.*\})", text, re.DOTALL)
    if not input_match:
        return name, {}
    raw = input_match.group(1).strip()
    try:
        parsed = json.loads(raw)
        return name, parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return name, {}


def toolbench_assistant_to_react(text: str) -> str:
    name, args = parse_action_input(text)
    thought_match = re.search(r"Thought:\s*(.*?)(?=\nAction:|\Z)", text, re.DOTALL)
    thought = thought_match.group(1).strip() if thought_match else ""
    if not name:
        return text
    args_text = ", ".join(f'{k}="{v}"' for k, v in args.items())
    return f"Thought: {thought}\nAction: {name}({args_text})"


def normalize_toolbench_messages(messages: list[dict[str, Any]], system_prompt: str) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for msg in messages:
        role = msg.get("role")
        if role == "system":
            continue
        if role == "assistant":
            normalized.append({"role": "assistant", "content": toolbench_assistant_to_react(msg.get("content", ""))})
        elif role == "function":
            normalized.append({"role": "tool", "content": msg.get("content", "")})
        elif role == "user":
            normalized.append({"role": "user", "content": msg.get("content", "")})
    return normalized


def bfcl_expected_calls(category: str, row: dict[str, Any]) -> list[dict[str, Any]]:
    if category == "bfcl_relevance":
        return []
    functions = ensure_list(row.get("function"))
    if not functions:
        return []
    # BFCL's public HF v1 files provide the question and function docs. The
    # official possible_answer labels are not present in these raw files, so this
    # adapter evaluates function selection only: the expected function is the
    # relevant provided function in simple/parallel or the first listed relevant
    # candidate in multiple-function files.
    return [{"name": functions[0]["name"], "args": {}, "check_args": False}]


def build_bfcl_cases(raw_dir: Path, output: Path, rng: random.Random) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for category, filename in BFCL_FILES.items():
        source_path = raw_dir / "bfcl" / filename
        if source_path.exists():
            rows = [json.loads(line) for line in source_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            rows = read_jsonl_url(f"{BFCL_BASE_URL}/{filename}")
            source_path.parent.mkdir(parents=True, exist_ok=True)
            source_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

        for idx, row in enumerate(safe_sample(rows, BFCL_TARGET_COUNTS[category], rng), start=1):
            functions = ensure_list(row.get("function"))
            system_prompt = build_system_prompt(functions)
            expected = bfcl_expected_calls(category, row)
            cases.append(
                {
                    "id": f"BFCL-{category}-{idx:03d}",
                    "source": "bfcl_v1_hf",
                    "category": category,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": row["question"]},
                    ],
                    "tool_definitions": functions,
                    "expected_tool_calls": expected,
                    "label_type": "selection_only" if category != "bfcl_relevance" else "no_tool_relevance",
                    "notes": "BFCL HF v1 raw file adapted to ReAct; not official BFCL scoring.",
                }
            )

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return cases


def load_toolbench(raw_dir: Path) -> dict[str, list[dict[str, Any]]]:
    zip_path = raw_dir / "toolbench_static" / "data.zip"
    download_file(TOOLBENCH_ZIP_URL, zip_path)
    result: dict[str, list[dict[str, Any]]] = {}
    with zipfile.ZipFile(zip_path) as archive:
        result["toolbench_in_domain"] = json.loads(
            archive.read("data/toolbench_static/in_domain.json").decode("utf-8")
        )
        result["toolbench_out_of_domain"] = json.loads(
            archive.read("data/toolbench_static/out_of_domain.json").decode("utf-8")
        )
    return result


def build_toolbench_cases(raw_dir: Path, output: Path, rng: random.Random) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    split_rows = load_toolbench(raw_dir)
    for category, rows in split_rows.items():
        valid_rows = []
        for row in rows:
            target_name, target_args = parse_action_input(row.get("target", ""))
            if not target_name:
                continue
            tools = row.get("tools") or []
            if target_name not in {tool.get("name") for tool in tools}:
                continue
            valid_rows.append(row)

        for idx, row in enumerate(safe_sample(valid_rows, TOOLBENCH_TARGET_COUNTS[category], rng), start=1):
            target_name, target_args = parse_action_input(row.get("target", ""))
            tools = row.get("tools") or []
            system_prompt = build_system_prompt(tools)
            cases.append(
                {
                    "id": f"TB-{category}-{idx:03d}",
                    "source": "toolbench_static",
                    "category": category,
                    "messages": normalize_toolbench_messages(row.get("messages", []), system_prompt),
                    "tool_definitions": tools,
                    "expected_tool_calls": [
                        {"name": target_name, "args": target_args, "check_args": True}
                    ],
                    "label_type": "next_action_exact",
                    "notes": "ToolBench-Static next-action row adapted to ReAct action syntax.",
                }
            )

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return cases


def validate_cases(cases: list[dict[str, Any]], expected_count: int, name: str) -> None:
    ids = [case["id"] for case in cases]
    if len(cases) != expected_count:
        raise ValueError(f"{name}: expected {expected_count} cases, got {len(cases)}")
    if len(ids) != len(set(ids)):
        raise ValueError(f"{name}: duplicate case ids")
    for case in cases:
        if not case.get("messages"):
            raise ValueError(f"{case['id']}: missing messages")
        if "expected_tool_calls" not in case:
            raise ValueError(f"{case['id']}: missing expected_tool_calls")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate public-derived ReAct eval cases")
    parser.add_argument("--raw_dir", default="data/raw_public")
    parser.add_argument("--bfcl_output", default="data/eval/public_bfcl_react_600.json")
    parser.add_argument("--toolbench_output", default="data/eval/public_toolbench_static_react_600.json")
    parser.add_argument("--seed", type=int, default=20260526)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    raw_dir = Path(args.raw_dir)

    bfcl_cases = build_bfcl_cases(raw_dir, Path(args.bfcl_output), rng)
    validate_cases(bfcl_cases, 600, "bfcl")
    print(f"Wrote {len(bfcl_cases)} BFCL-derived cases -> {args.bfcl_output}")

    toolbench_cases = build_toolbench_cases(raw_dir, Path(args.toolbench_output), rng)
    validate_cases(toolbench_cases, 600, "toolbench")
    print(f"Wrote {len(toolbench_cases)} ToolBench-Static-derived cases -> {args.toolbench_output}")


if __name__ == "__main__":
    main()
