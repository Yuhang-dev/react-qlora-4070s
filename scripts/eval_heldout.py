"""Held-out evaluation with strict tool call and answer checking."""

import json, re, time
from collections import defaultdict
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
            tool_calls.append(action[0])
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
    got_names = result["tool_calls"]

    tool_name_ok = expected_names == got_names if expected_names else True
    tool_args_ok = True
    if expected_names:
        for i, tc in enumerate(case["expected_tool_calls"]):
            if i < len(result["tool_calls"]):
                act = extract_action(f'Action: {result["tool_calls"][i]}("")')
                if act:
                    name, params = act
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
    with open("data/eval/heldout_cases.json", encoding="utf-8") as f:
        cases = json.load(f)
    print(f"Test cases: {len(cases)}")
    for cat in ["single_tool","multi_tool","error_recovery","no_tool","ambiguous_args","unseen_tool"]:
        n = sum(1 for c in cases if c["category"] == cat)
        print(f"  {cat}: {n}")

    print("\nLoading model...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        "unsloth/Qwen2.5-7B-Instruct-bnb-4bit", max_seq_length=2048, dtype=None, load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)
    ft_model = PeftModel.from_pretrained(
        model, "outputs/react-qwen2.5-7b-qlora_20260508_1810/checkpoint-1000",
    )
    FastLanguageModel.for_inference(ft_model)

    models = {
        "Base_zero": (model, SYS_V1),
        "FT_v1_full": (ft_model, SYS_V1),
    }

    all_results = []
    for mname, (mdl, sys_prompt) in models.items():
        print(f"\n{'='*50}")
        print(f"Model: {mname}")
        print(f"{'='*50}")

        metrics = defaultdict(list)
        for i, case in enumerate(cases):
            # Use V2 system prompt for unseen_tool cases
            sp = SYS_V2 if case["category"] == "unseen_tool" else sys_prompt
            t0 = time.time()
            result = run_agent(mdl, tokenizer, case, sp)
            elapsed = time.time() - t0
            scores = score_case(case, result)

            for k, v in scores.items():
                if isinstance(v, bool):
                    metrics[k].append(v)
            metrics["time"].append(elapsed)

            all_results.append({"model": mname, "case_id": case["id"], "category": case["category"], **scores, "tool_calls": result["tool_calls"], "final_answer": (result.get("final_answer") or "")[:200]})

            if (i + 1) % 50 == 0:
                passed = sum(metrics["passed"])
                print(f"  {i+1}/{len(cases)} | pass: {passed}/{i+1} ({passed/(i+1):.0%})")
            torch.cuda.empty_cache()

        n = len(cases)
        print(f"\n{mname} Results (n={n}):")
        for k in ["passed", "tool_name_ok", "tool_args_ok", "answer_contains_ok", "answer_not_contains_ok", "no_obs_hall", "no_tool_when_unnecessary"]:
            if k in metrics:
                v = sum(metrics[k]) / n
                print(f"  {k}: {v:.0%}")

        for cat in ["single_tool","multi_tool","error_recovery","no_tool","ambiguous_args","unseen_tool"]:
            cat_results = [r for r in all_results if r["model"] == mname and r["category"] == cat]
            if cat_results:
                sr = sum(r["passed"] for r in cat_results) / len(cat_results)
                print(f"  [{cat}] SR={sr:.0%}")

    out_path = "outputs/eval_heldout_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved to {out_path}")

if __name__ == "__main__":
    main()
