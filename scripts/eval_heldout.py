"""Held-out evaluation with strict tool call and answer checking.

Supports four baselines:
  Base_zero:      Instruct + ReAct prompt (zero-shot)
  Base_fewshot:   Instruct + ReAct prompt + 2 few-shot examples
  FT_v1_full:     Fine-tuned with full-text SFT (checkpoint-1000)
  FT_v2_masked:   Fine-tuned with assistant-only loss (--v2_checkpoint)
"""

import argparse, json, re, time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import torch, unsloth
from unsloth import FastLanguageModel
from peft import PeftModel

# Mock tools — returns observations from test case, not real computation
def make_mock_executor(mock_observations: list[dict]):
    idx = [0]
    def execute(action_text: str) -> str:
        if idx[0] < len(mock_observations):
            obs = mock_observations[idx[0]]
            idx[0] += 1
            return json.dumps(obs, ensure_ascii=False)
        return json.dumps({"error": "no more mock observations"}, ensure_ascii=False)
    return execute

def extract_action(text: str) -> tuple[str, dict] | None:
    m = re.search(r"Action:\s*(\w+)\(([^)]*)\)", text)
    if not m:
        return None
    name = m.group(1)
    params = {}
    for pm in re.finditer(r'(\w+)\s*=\s*"([^"]*)"', m.group(2)):
        params[pm.group(1)] = pm.group(2)
    return name, params

def extract_final_answer(text: str) -> str | None:
    m = re.search(r"Final Answer:\s*(.+)$", text, re.DOTALL)
    return m.group(1).strip() if m else None

def check_must_contain(answer: str, keywords: list[str]) -> bool:
    if not keywords:
        return True
    return all(kw.lower() in answer.lower() for kw in keywords)

def check_must_not_contain(answer: str, keywords: list[str]) -> bool:
    if not keywords:
        return True
    for kw in keywords:
        if re.search(kw, answer, re.IGNORECASE):
            return False
    return True

SYS_V1 = """You are a helpful assistant with tools: get_weather(city), get_stock_price(symbol), search_web(query), calculate(expression), get_time(city).
Format:
Thought: <reasoning>
Action: <tool(param="value")>
After tool response: Thought: <reasoning> Final Answer: <answer>"""

SYS_V2 = """You are a helpful assistant with access to tools:
- get_weather(city="name"): query weather
- get_stock_price(symbol="TICKER"): query stock price
- search_web(query="keywords"): search web
- calculate(expression="math"): evaluate expression
- get_time(city="name"): query current time
- query_order(order_id="id"): query order status
- book_hotel(city="name", date="date"): book hotel
- translate_text(text="text", target_lang="lang"): translate text

Format: Thought: <reasoning> Action: <tool(param="value")>
After tool response: Thought: <reasoning> Final Answer: <answer>"""

SYS_FEWSHOT = SYS_V1 + """

Examples:
User: 北京天气？
Assistant: Thought: 查天气 Action: get_weather(city="北京")
Assistant: Thought: 已获取 Final Answer: 北京晴，22°C

User: 苹果股价？
Assistant: Thought: 代码AAPL Action: get_stock_price(symbol="AAPL")
Assistant: Thought: 已获取 Final Answer: AAPL $185.5，涨2.3%"""

def run_agent(model, tokenizer, case: dict, system_prompt: str, max_turns: int = 6) -> dict:
    conversation = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": case["question"]},
    ]
    execute = make_mock_executor(case["mock_observations"])
    tool_calls = []
    final_answer = None
    obs_hall = False

    for turn in range(max_turns):
        prompt = tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=256, temperature=0.1, top_p=0.9, do_sample=True, pad_token_id=tokenizer.pad_token_id)
        raw = tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

        if "Observation:" in raw:
            obs_hall = True

        action = extract_action(raw)
        final = extract_final_answer(raw)
        conversation.append({"role": "assistant", "content": raw})

        if final:
            final_answer = final
            break

        if action:
            tool_calls.append(action)  # store full (name, params) tuple
            obs = execute(raw)
            conversation.append({"role": "tool", "content": obs})
        else:
            final_answer = raw[:300]
            break

    return {
        "tool_calls": tool_calls,
        "final_answer": final_answer,
        "obs_hall": obs_hall,
    }

def score_case(case: dict, result: dict) -> dict:
    expected_names = [tc["name"] for tc in case["expected_tool_calls"]]
    got_names = [tc[0] for tc in result["tool_calls"]]  # extract name from (name, params) tuples

    tool_name_ok = expected_names == got_names if expected_names else True
    # tool_args_ok requires tool_name_ok first; if names don't match, args can't be right
    tool_args_ok = tool_name_ok
    if tool_args_ok and expected_names:
        for i, tc in enumerate(case["expected_tool_calls"]):
            _, params = result["tool_calls"][i]  # use stored params directly
            expected_args = tc.get("args", {})
            for k, v in expected_args.items():
                if k not in params or str(params[k]) != str(v):
                    tool_args_ok = False
                    break

    ans = result.get("final_answer") or ""
    contains_ok = check_must_contain(ans, case["final_answer_must_contain"])
    not_contains_ok = check_must_not_contain(ans, case["final_answer_must_not_contain"])
    no_tool_when_unnecessary = True
    if case["category"] in ("no_tool", "ambiguous_args") and not case["expected_tool_calls"]:
        no_tool_when_unnecessary = len(result["tool_calls"]) == 0

    return {
        "tool_name_ok": tool_name_ok,
        "tool_args_ok": tool_args_ok,
        "answer_contains_ok": contains_ok,
        "answer_not_contains_ok": not_contains_ok,
        "no_obs_hall": not result["obs_hall"],
        "no_tool_when_unnecessary": no_tool_when_unnecessary,
        "passed": tool_name_ok and tool_args_ok and contains_ok and not_contains_ok and not result["obs_hall"] and no_tool_when_unnecessary,
    }

def main():
    parser = argparse.ArgumentParser(description="Held-out ReAct evaluation")
    parser.add_argument("--models", type=str, default="all",
                        help="Comma-separated: base_zero,base_fewshot,ft_v1,ft_v2 or 'all'")
    parser.add_argument("--checkpoints", type=str, default="",
                        help="Extra adapters as name:path pairs, comma-separated. "
                             "Example: ft_v1:outputs/xxx/ckpt-1000,ft_v2:outputs/yyy/ckpt-1000")
    parser.add_argument("--cases", type=str, default="data/eval/heldout_cases.json")
    parser.add_argument("--output", type=str, default="outputs/eval_heldout_results.json")
    parser.add_argument("--num_shards", type=int, default=1,
                        help="Total number of case shards for data-parallel evaluation")
    parser.add_argument("--shard_index", type=int, default=0,
                        help="This worker's shard index in [0, num_shards)")
    args = parser.parse_args()

    if args.num_shards < 1:
        raise ValueError("--num_shards must be >= 1")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError("--shard_index must satisfy 0 <= shard_index < num_shards")

    # Parse checkpoint map from --checkpoints
    ckpt_map = {}
    if args.checkpoints:
        for pair in args.checkpoints.split(","):
            pair = pair.strip()
            if ":" in pair:
                name, path = pair.split(":", 1)
                ckpt_map[name.strip()] = path.strip()

    with open(args.cases, encoding="utf-8") as f:
        all_cases = json.load(f)
    cases = all_cases[args.shard_index::args.num_shards]
    if args.num_shards > 1:
        print(
            f"Shard {args.shard_index}/{args.num_shards}: "
            f"{len(cases)} of {len(all_cases)} cases"
        )
    print(f"Test cases: {len(cases)}")
    for cat in ["single_tool","multi_tool","error_recovery","no_tool","ambiguous_args","unseen_tool"]:
        n = sum(1 for c in cases if c["category"] == cat)
        print(f"  {cat}: {n}")

    # Default model list includes all checkpoint names + base models
    all_known = ["base_zero", "base_fewshot"] + sorted(ckpt_map.keys())
    model_names = args.models.split(",") if args.models != "all" else all_known

    print("\nLoading base model...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        "unsloth/Qwen2.5-7B-Instruct-bnb-4bit", max_seq_length=2048, dtype=None, load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)

    # Wrap base model into PeftModel with named adapters (avoids in-place nesting)
    adapter_names = set()
    for name in model_names:
        if name in ckpt_map and Path(ckpt_map[name]).exists():
            adapter_names.add(name)

    if adapter_names:
        first = sorted(adapter_names)[0]
        model = PeftModel.from_pretrained(model, ckpt_map[first], adapter_name=first)
        FastLanguageModel.for_inference(model)
        print(f"Loaded {first} adapter from {ckpt_map[first]}")

        for name in sorted(adapter_names):
            if name == first:
                continue
            model.load_adapter(ckpt_map[name], adapter_name=name)
            print(f"Loaded {name} adapter from {ckpt_map[name]}")

    has_adapters = bool(adapter_names)

    # Build model registry dynamically from checkpoints
    all_models = {
        "base_zero":    (SYS_V1, "Base zero-shot"),
        "base_fewshot": (SYS_FEWSHOT, "Base few-shot"),
    }
    for name in adapter_names:
        all_models[name] = (SYS_V1, f"FT {name}")

    all_results = []
    for mname in model_names:
        if mname not in all_models:
            continue
        sys_prompt, label = all_models[mname]

        # Base evals: temporarily disable all adapters (PEFT context manager)
        ctx = model.disable_adapter() if has_adapters and mname in ("base_zero", "base_fewshot") else nullcontext()
        with ctx:
            if has_adapters and mname not in ("base_zero", "base_fewshot"):
                model.set_adapter(mname)

            print(f"\n{'='*50}")
            print(f"Model: {label} ({mname})")
            print(f"{'='*50}")

            metrics = defaultdict(list)
            for i, case in enumerate(cases):
                sp = SYS_V2 if case["category"] == "unseen_tool" else sys_prompt
                t0 = time.time()
                result = run_agent(model, tokenizer, case, sp)
                elapsed = time.time() - t0
                scores = score_case(case, result)

                for k, v in scores.items():
                    if isinstance(v, bool):
                        metrics[k].append(v)
                metrics["time"].append(elapsed)

                all_results.append({
                    "model": mname, "case_id": case["id"], "category": case["category"],
                    **scores, "tool_calls": result["tool_calls"],
                    "final_answer": (result.get("final_answer") or "")[:200],
                })

                if (i + 1) % 50 == 0:
                    passed = sum(metrics["passed"])
                    print(f"  {i+1}/{len(cases)} | pass: {passed}/{i+1} ({passed/(i+1):.0%})")
                torch.cuda.empty_cache()

            n = len(cases)
            print(f"\n{label} Results (n={n}):")
            for k in ["passed", "tool_name_ok", "tool_args_ok", "answer_contains_ok",
                       "answer_not_contains_ok", "no_obs_hall", "no_tool_when_unnecessary"]:
                if k in metrics:
                    print(f"  {k}: {sum(metrics[k])/n:.0%}")

        for cat in ["single_tool","multi_tool","error_recovery","no_tool","ambiguous_args","unseen_tool"]:
            cat_results = [r for r in all_results if r["model"] == mname and r["category"] == cat]
            if cat_results:
                print(f"  [{cat}] SR={sum(r['passed'] for r in cat_results)/len(cat_results):.0%}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved to {args.output}")

if __name__ == "__main__":
    main()
