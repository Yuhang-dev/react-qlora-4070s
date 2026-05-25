"""Remote 4070S Gradio demo for v2/v7 ReAct QLoRA comparison.

The production path loads one 4-bit Qwen2.5-7B-Instruct base model and attaches
two LoRA adapters. v2/v7 are run sequentially with set_adapter(), which keeps
VRAM usage suitable for a single 12GB 4070S. A scripted mock fallback is kept so
the UI still works if CUDA or 4-bit dependencies are unavailable.
"""

from __future__ import annotations

import ast
import html
import json
import operator
import os
import re
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import gradio as gr


ROOT = Path(__file__).resolve().parents[2]
BASE_MODEL_NAME = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
V2_LORA_PATH = ROOT / "outputs" / "demo_weights" / "v2_baseline_checkpoint1000_lora"
V7_LORA_PATH = ROOT / "outputs" / "demo_weights" / "v7_targeted_final_lora"

ADAPTER_V2 = "v2"
ADAPTER_V7 = "v7"
TRACK_V2_V7 = "v2 vs v7"
TRACK_BASE_V7 = "base vs v7"

EVAL_SUMMARY = {
    "v2": {"pass": "34.0%", "single": "35/50", "multi": "27/50", "err": "0/40", "no_tool": "1/20"},
    "v6": {"pass": "35.0%", "single": "35/50", "multi": "27/50", "err": "0/40", "no_tool": "1/20"},
    "v7": {"pass": "43.0%", "single": "35/50", "multi": "32/50", "err": "10/40", "no_tool": "0/20"},
}

SYSTEM_PROMPT = """You are a helpful ReAct assistant with access to tools.

Tools:
- get_weather(city="city", date="today")
- get_stock_price(symbol="symbol")
- search_web(query="query", num_results="3")
- calculate(expression="expression")
- get_time(city="city")

Reply with exactly one of these formats:
Thought: <reasoning>
Action: <tool_name(param="value")>

Thought: <reasoning>
Final Answer: <answer>

Important rules:
- Use a tool only when external or computed information is needed.
- If a tool returns an error, explain the limitation or recover with one appropriate next step.
- Do not invent Observation text. Tool observations are provided separately."""

DEMO_TOOLS = {
    "get_weather": "Mock weather lookup.",
    "get_stock_price": "Mock stock quote lookup.",
    "search_web": "Mock web search snippets.",
    "calculate": "Safe arithmetic evaluator.",
    "get_time": "Mock local time lookup.",
}

_MODEL: Any = None
_TOKENIZER: Any = None


def _json(data: dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False)


def _stable_number(text: str, low: int, high: int) -> int:
    span = high - low + 1
    return low + sum(text.encode("utf-8")) % span


def _safe_calculate(expression: str) -> dict[str, Any]:
    allowed_binops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.Mod: operator.mod,
    }
    allowed_unary = {ast.UAdd: operator.pos, ast.USub: operator.neg}

    def eval_node(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in allowed_binops:
            return allowed_binops[type(node.op)](eval_node(node.left), eval_node(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in allowed_unary:
            return allowed_unary[type(node.op)](eval_node(node.operand))
        raise ValueError("unsupported expression")

    try:
        return {"result": eval_node(ast.parse(expression, mode="eval"))}
    except Exception as exc:
        return {"error": str(exc)}


def mock_tool_call(tool_name: str, params: dict[str, str]) -> str:
    """Execute local deterministic mock tools. No live external API is called."""
    if tool_name == "get_weather":
        city = params.get("city", "北京")
        conditions = ["晴", "多云", "小雨", "阴"]
        return _json(
            {
                "mock": True,
                "city": city,
                "temperature": _stable_number(city, 12, 33),
                "condition": conditions[_stable_number(city, 0, len(conditions) - 1)],
                "humidity": _stable_number(city + "humidity", 35, 85),
            }
        )

    if tool_name == "get_stock_price":
        symbol = params.get("symbol", "AAPL").upper()
        return _json(
            {
                "mock": True,
                "symbol": symbol,
                "price": round(80 + _stable_number(symbol, 0, 420) + 0.37, 2),
                "change_pct": round(_stable_number(symbol + "change", -45, 45) / 10, 1),
            }
        )

    if tool_name == "search_web":
        query = params.get("query", "")
        return _json(
            {
                "mock": True,
                "results": [
                    {"title": f"{query} overview", "snippet": f"Mock summary for {query}."},
                    {"title": f"{query} recent context", "snippet": f"Mock recent context for {query}."},
                    {"title": f"{query} reference", "snippet": f"Mock reference material for {query}."},
                ],
            }
        )

    if tool_name == "calculate":
        result = _safe_calculate(params.get("expression", "0"))
        result["mock"] = True
        return _json(result)

    if tool_name == "get_time":
        city = params.get("city", "北京")
        return _json(
            {
                "mock": True,
                "city": city,
                "time": f"{_stable_number(city, 0, 23):02d}:{_stable_number(city + 'm', 0, 59):02d}",
                "timezone": "demo-local",
            }
        )

    return _json({"mock": True, "error": f"unknown tool: {tool_name}"})


def parse_action(text: str) -> tuple[str, dict[str, str]] | None:
    match = re.search(r"Action:\s*(\w+)\(([^)]*)\)", text, flags=re.DOTALL)
    if not match:
        return None
    params: dict[str, str] = {}
    for param_match in re.finditer(r'(\w+)\s*=\s*"([^"]*)"', match.group(2)):
        params[param_match.group(1)] = param_match.group(2)
    return match.group(1), params


def extract_final(text: str) -> str | None:
    match = re.search(r"Final Answer:\s*(.+)$", text, flags=re.DOTALL)
    return match.group(1).strip() if match else None


def load_dual_model() -> tuple[Any, Any]:
    """Load one base model and attach v2/v7 adapters."""
    global _MODEL, _TOKENIZER
    if _MODEL is not None and _TOKENIZER is not None:
        return _MODEL, _TOKENIZER
    if not V2_LORA_PATH.exists():
        raise FileNotFoundError(f"Missing v2 LoRA path: {V2_LORA_PATH}")
    if not V7_LORA_PATH.exists():
        raise FileNotFoundError(f"Missing v7 LoRA path: {V7_LORA_PATH}")

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    from peft import PeftModel
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        BASE_MODEL_NAME,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
    )
    model = PeftModel.from_pretrained(model, str(V2_LORA_PATH), adapter_name=ADAPTER_V2)
    model.load_adapter(str(V7_LORA_PATH), adapter_name=ADAPTER_V7)
    FastLanguageModel.for_inference(model)

    _MODEL, _TOKENIZER = model, tokenizer
    return model, tokenizer


def generate_turn(
    conversation: list[dict[str, str]],
    adapter_name: str | None,
    temperature: float,
    max_new_tokens: int,
) -> str:
    import torch

    model, tokenizer = load_dual_model()
    prompt = tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    ctx = model.disable_adapter() if adapter_name is None else nullcontext()
    with ctx:
        if adapter_name is not None:
            model.set_adapter(adapter_name)
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
            )
    return tokenizer.decode(output[0][inputs.input_ids.shape[1] :], skip_special_tokens=True).strip()


def run_real_agent(
    user_query: str,
    adapter_name: str | None,
    temperature: float,
    max_turns: int,
    max_new_tokens: int,
) -> tuple[list[dict[str, str]], bool]:
    conversation = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_query}]
    display_messages = [{"role": "user", "content": user_query}]

    for _ in range(max_turns):
        raw = generate_turn(conversation, adapter_name, temperature, max_new_tokens)
        conversation.append({"role": "assistant", "content": raw})
        display_messages.append({"role": "assistant", "content": raw})

        if extract_final(raw):
            return display_messages, True

        action = parse_action(raw)
        if action is None:
            display_messages.append({"role": "status", "content": "Stopped: no parseable Action or Final Answer."})
            return display_messages, False

        tool_name, params = action
        observation = mock_tool_call(tool_name, params)
        conversation.append({"role": "tool", "content": observation})
        display_messages.append({"role": "tool", "content": observation})

    display_messages.append({"role": "status", "content": f"Stopped after {max_turns} turns."})
    return display_messages, False


def _city_from_query(query: str) -> str:
    match = re.search(r"(北京|上海|深圳|杭州|广州|成都|东京|纽约|伦敦|Paris|London|Tokyo)", query, re.I)
    return match.group(1) if match else "北京"


def _symbol_from_query(query: str) -> str:
    match = re.search(r"\b[A-Z]{2,5}\b", query)
    return match.group(0) if match else "AAPL"


def scripted_agent(user_query: str, profile: str) -> tuple[list[dict[str, str]], bool]:
    """Fallback trajectories that are clearly marked as scripted."""
    q = user_query.strip()
    messages = [{"role": "user", "content": q}]

    if profile == "base":
        messages.append(
            {
                "role": "assistant",
                "content": (
                    "Thought: Scripted fallback for the base track. The unfine-tuned model is expected to be less reliable at ReAct formatting.\n"
                    "Final Answer: This fallback does not claim base-model capability; load the real model for a live comparison."
                ),
            }
        )
        return messages, True

    if re.search(r"不存在|未知城市|火星|invalid|错误", q, re.I):
        city = "不存在的城市"
        messages.append({"role": "assistant", "content": f"Thought: 用户给出的地点可能无效，我先尝试查询天气。\nAction: get_weather(city=\"{city}\")"})
        messages.append({"role": "tool", "content": _json({"mock": True, "error": "city not found"})})
        if profile == ADAPTER_V7:
            messages.append(
                {
                    "role": "assistant",
                    "content": (
                        "Thought: 工具返回 city not found，继续调用其他工具不能可靠补全天气。\n"
                        "Final Answer: 我无法查询这个地点的天气，因为工具返回城市不存在或无法识别。请提供明确城市后再试。"
                    ),
                }
            )
            return messages, True
        messages.append({"role": "assistant", "content": f"Thought: 我尝试搜索这个地点。\nAction: search_web(query=\"{city} 天气\")"})
        messages.append({"role": "tool", "content": mock_tool_call("search_web", {"query": f"{city} 天气"})})
        messages.append(
            {
                "role": "assistant",
                "content": (
                    "Thought: 这是 v2 风格的 scripted fallback：错误后倾向额外 fallback call。\n"
                    "Final Answer: 没有找到可靠天气信息。"
                ),
            }
        )
        return messages, True

    if re.search(r"天气|weather", q, re.I) and re.search(r"时间|几点|time", q, re.I):
        city = _city_from_query(q)
        messages.append({"role": "assistant", "content": f"Thought: 需要天气和时间两个信息，先查天气。\nAction: get_weather(city=\"{city}\")"})
        messages.append({"role": "tool", "content": mock_tool_call("get_weather", {"city": city})})
        if profile == ADAPTER_V7:
            messages.append({"role": "assistant", "content": f"Thought: 天气已得到，还需要当地时间。\nAction: get_time(city=\"{city}\")"})
            time_obs = mock_tool_call("get_time", {"city": city})
            messages.append({"role": "tool", "content": time_obs})
            weather = json.loads(messages[2]["content"])
            time_data = json.loads(time_obs)
            messages.append(
                {
                    "role": "assistant",
                    "content": (
                        "Thought: 两个工具结果都可用，可以合并回答。\n"
                        f"Final Answer: {city} 当前为{weather['condition']}，约 {weather['temperature']}°C，"
                        f"湿度 {weather['humidity']}%。演示时间为 {time_data['time']}。这些是本地 mock 结果。"
                    ),
                }
            )
            return messages, True
        weather = json.loads(messages[2]["content"])
        messages.append(
            {
                "role": "assistant",
                "content": (
                    "Thought: 这是 v2 风格的 scripted fallback：它完成了第一步，但漏掉了时间工具。\n"
                    f"Final Answer: {city} 当前为{weather['condition']}，约 {weather['temperature']}°C。"
                ),
            }
        )
        return messages, True

    if re.search(r"股价|股票|stock|AAPL|TSLA|MSFT|NVDA", q, re.I):
        symbol = _symbol_from_query(q)
        messages.append({"role": "assistant", "content": f"Thought: 用户需要股票价格，应调用股价工具。\nAction: get_stock_price(symbol=\"{symbol}\")"})
        obs = mock_tool_call("get_stock_price", {"symbol": symbol})
        stock = json.loads(obs)
        messages.append({"role": "tool", "content": obs})
        messages.append(
            {
                "role": "assistant",
                "content": (
                    "Thought: 股价工具返回了价格和涨跌幅，可以回答并注明数据来源。\n"
                    f"Final Answer: {symbol} 的演示价格为 ${stock['price']}，涨跌幅 {stock['change_pct']}%。这是本地 mock 结果。"
                ),
            }
        )
        return messages, True

    if re.search(r"\d", q) and re.search(r"计算|多少|等于|calculate|\+|\-|\*|/", q, re.I):
        expr_match = re.search(r"[-+*/().\d\s]+", q)
        expr = expr_match.group(0).strip() if expr_match else "1+1"
        messages.append({"role": "assistant", "content": f"Thought: 这是算术问题，调用 calculate 得到精确结果。\nAction: calculate(expression=\"{expr}\")"})
        obs = mock_tool_call("calculate", {"expression": expr})
        calc = json.loads(obs)
        messages.append({"role": "tool", "content": obs})
        messages.append({"role": "assistant", "content": f"Thought: 计算工具已返回结果。\nFinal Answer: {expr} = {calc.get('result', calc.get('error'))}。"})
        return messages, True

    messages.append({"role": "assistant", "content": f"Thought: 这个问题可能需要外部信息，调用搜索工具。\nAction: search_web(query=\"{q}\")"})
    messages.append({"role": "tool", "content": mock_tool_call("search_web", {"query": q})})
    messages.append(
        {
            "role": "assistant",
            "content": (
                "Thought: 搜索工具返回了 mock 片段，可以做简短综合。\n"
                f"Final Answer: 关于「{q}」，本地 mock 搜索返回了概览、近期背景和参考资料。"
            ),
        }
    )
    return messages, True


def render_messages(messages: list[dict[str, str]]) -> str:
    blocks: list[str] = ['<div class="trajectory">']
    for message in messages:
        role = message["role"]
        content = message["content"]
        escaped = html.escape(content)
        if role == "user":
            blocks.append(f'<section class="msg user"><div class="label">User</div><div>{escaped}</div></section>')
        elif role == "assistant":
            escaped = escaped.replace("Thought:", '<span class="tag thought">Thought</span>')
            escaped = escaped.replace("Action:", '<span class="tag action">Action</span>')
            escaped = escaped.replace("Final Answer:", '<span class="tag final">Final Answer</span>')
            blocks.append(f'<section class="msg assistant"><div class="label">Assistant</div><pre>{escaped}</pre></section>')
        elif role == "tool":
            try:
                pretty = html.escape(json.dumps(json.loads(content), indent=2, ensure_ascii=False))
            except json.JSONDecodeError:
                pretty = escaped
            blocks.append(f'<section class="msg tool"><div class="label">Mock Tool Observation</div><pre>{pretty}</pre></section>')
        else:
            blocks.append(f'<section class="msg status"><div class="label">Status</div><div>{escaped}</div></section>')
    blocks.append("</div>")
    return "\n".join(blocks)


def render_column(title: str, subtitle: str, messages: list[dict[str, str]], success: bool, accent: str) -> str:
    status = "completed" if success else "stopped"
    return f"""
    <section class="track-card" style="--accent:{accent}">
      <div class="track-head">
        <div>
          <h3>{html.escape(title)}</h3>
          <p>{html.escape(subtitle)}</p>
        </div>
        <span class="status-pill">{status}</span>
      </div>
      {render_messages(messages)}
    </section>
    """


def adapter_label(adapter_name: str | None) -> tuple[str, str, str]:
    if adapter_name == ADAPTER_V2:
        return "v2 baseline LoRA", "34.0% strict pass | early masked SFT baseline", "#64748b"
    if adapter_name == ADAPTER_V7:
        return "v7 targeted LoRA", "43.0% strict pass | current best demo model", "#16a34a"
    return "Base model", "no LoRA adapter | ReAct formatting may be unstable", "#dc2626"


def run_track(
    user_query: str,
    adapter_name: str | None,
    use_real_model: bool,
    temperature: float,
    max_turns: int,
    max_new_tokens: int,
) -> tuple[list[dict[str, str]], bool, str]:
    if use_real_model:
        messages, success = run_real_agent(user_query, adapter_name, temperature, max_turns, max_new_tokens)
        return messages, success, "real"
    profile = "base" if adapter_name is None else adapter_name
    messages, success = scripted_agent(user_query, profile)
    return messages, success, "scripted"


def run_dual_demo(
    user_query: str,
    compare_mode: str,
    use_real_model: bool,
    temperature: float,
    max_turns: int,
    max_new_tokens: int,
) -> tuple[str, str]:
    query = user_query.strip()
    if not query:
        return render_messages([{"role": "status", "content": "请输入一个问题。"}]), "idle"

    left_adapter = ADAPTER_V2 if compare_mode == TRACK_V2_V7 else None
    right_adapter = ADAPTER_V7
    started = time.time()

    try:
        left_messages, left_success, left_mode = run_track(
            query, left_adapter, use_real_model, temperature, max_turns, max_new_tokens
        )
        right_messages, right_success, right_mode = run_track(
            query, right_adapter, use_real_model, temperature, max_turns, max_new_tokens
        )
        fallback_note = ""
    except Exception as exc:
        left_profile = "base" if left_adapter is None else left_adapter
        left_messages, left_success = scripted_agent(query, left_profile)
        right_messages, right_success = scripted_agent(query, ADAPTER_V7)
        left_mode = right_mode = "scripted fallback"
        fallback_note = f"Real model unavailable, switched to scripted fallback: {type(exc).__name__}: {exc}"

    left_title, left_subtitle, left_accent = adapter_label(left_adapter)
    right_title, right_subtitle, right_accent = adapter_label(right_adapter)
    html_out = f"""
    <div class="dual-grid">
      {render_column(left_title, f"{left_subtitle} | {left_mode}", left_messages, left_success, left_accent)}
      {render_column(right_title, f"{right_subtitle} | {right_mode}", right_messages, right_success, right_accent)}
    </div>
    """
    elapsed = f"{compare_mode} | {'real requested' if use_real_model else 'scripted'} | {time.time() - started:.1f}s"
    if fallback_note:
        elapsed = f"{elapsed} | {fallback_note}"
    return html_out, elapsed


def run_v7_demo(
    user_query: str,
    use_real_model: bool,
    temperature: float,
    max_turns: int,
    max_new_tokens: int,
) -> tuple[str, str]:
    query = user_query.strip()
    if not query:
        return render_messages([{"role": "status", "content": "请输入一个问题。"}]), "idle"
    started = time.time()
    try:
        messages, success, mode = run_track(query, ADAPTER_V7, use_real_model, temperature, max_turns, max_new_tokens)
    except Exception as exc:
        messages, success = scripted_agent(query, ADAPTER_V7)
        mode = f"scripted fallback after {type(exc).__name__}: {exc}"
    title, subtitle, accent = adapter_label(ADAPTER_V7)
    return render_column(title, f"{subtitle} | {mode}", messages, success, accent), f"v7 single track | {time.time() - started:.1f}s"


def metrics_markdown() -> str:
    return f"""
### 200-case held-out evaluation

| Model | Strict pass | Single-tool | Multi-tool | Error recovery | No-tool |
|---|---:|---:|---:|---:|---:|
| v2 masked baseline | {EVAL_SUMMARY["v2"]["pass"]} | {EVAL_SUMMARY["v2"]["single"]} | {EVAL_SUMMARY["v2"]["multi"]} | {EVAL_SUMMARY["v2"]["err"]} | {EVAL_SUMMARY["v2"]["no_tool"]} |
| v6 generic err/no-tool mix | {EVAL_SUMMARY["v6"]["pass"]} | {EVAL_SUMMARY["v6"]["single"]} | {EVAL_SUMMARY["v6"]["multi"]} | {EVAL_SUMMARY["v6"]["err"]} | {EVAL_SUMMARY["v6"]["no_tool"]} |
| v7 targeted failure data | **{EVAL_SUMMARY["v7"]["pass"]}** | {EVAL_SUMMARY["v7"]["single"]} | **{EVAL_SUMMARY["v7"]["multi"]}** | **{EVAL_SUMMARY["v7"]["err"]}** | {EVAL_SUMMARY["v7"]["no_tool"]} |

Use this demo conservatively: v7 improves structured tool use in a controlled
held-out evaluator, especially multi-tool and error-recovery behavior. It is not
a production agent, and no-tool behavior remains a known weakness.

Local adapters:

- v2: `{V2_LORA_PATH}`
- v7: `{V7_LORA_PATH}`
"""


def deployment_markdown() -> str:
    return """
### Remote 4070S launch

Run this on the remote 4070S machine, then open the browser on that same machine:

```bash
cd ReAct-Qlora
python -m src.demo.app
```

Default URL: `http://127.0.0.1:7860`

The app does not require a public network address. If CUDA/4-bit loading fails,
the UI automatically falls back to scripted mock trajectories so the page still
works for presentation flow checks.
"""


CSS = """
.gradio-container { max-width: 1280px !important; }
.dual-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; align-items: start; }
.track-card { border: 1px solid #cbd5e1; border-top: 4px solid var(--accent); border-radius: 8px; padding: 12px; background: #fff; }
.track-head { display: flex; justify-content: space-between; gap: 12px; align-items: flex-start; margin-bottom: 10px; }
.track-head h3 { margin: 0; font-size: 18px; color: #0f172a; }
.track-head p { margin: 4px 0 0 0; font-size: 12px; color: #475569; }
.status-pill { color: var(--accent); background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 999px; padding: 3px 8px; font-size: 12px; white-space: nowrap; }
.trajectory { display: flex; flex-direction: column; gap: 9px; }
.msg { border-left: 4px solid #8a94a6; background: #f7f8fa; padding: 10px; border-radius: 6px; }
.msg.user { border-color: #2563eb; background: #eff6ff; }
.msg.assistant { border-color: #16a34a; background: #f0fdf4; }
.msg.tool { border-color: #7c3aed; background: #f5f3ff; }
.msg.status { border-color: #dc2626; background: #fef2f2; }
.label { font-size: 11px; font-weight: 700; color: #334155; text-transform: uppercase; margin-bottom: 5px; }
.msg pre { margin: 0; white-space: pre-wrap; overflow-wrap: anywhere; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 12px; line-height: 1.5; }
.tag { display: inline-block; font-weight: 700; margin: 2px 6px 2px 0; padding: 1px 6px; border-radius: 4px; }
.tag.thought { color: #92400e; background: #fef3c7; }
.tag.action { color: #166534; background: #dcfce7; }
.tag.final { color: #5b21b6; background: #ede9fe; }
@media (max-width: 900px) { .dual-grid { grid-template-columns: 1fr; } }
"""


def create_demo() -> gr.Blocks:
    with gr.Blocks(title="ReAct QLoRA Dual-Track Demo", theme=gr.themes.Soft(), css=CSS) as demo:
        gr.Markdown(
            """
# ReAct QLoRA Dual-Track Demo

Default comparison: `v2_baseline_checkpoint1000_lora` vs
`v7_targeted_final_lora`. Real mode loads one 4-bit base model and switches
LoRA adapters sequentially. Tool observations are local mock outputs.
"""
        )

        with gr.Tabs():
            with gr.TabItem("Dual-track"):
                with gr.Row():
                    with gr.Column(scale=3):
                        dual_query = gr.Textbox(
                            label="Question",
                            value="北京今天天气怎么样？现在几点？",
                            lines=2,
                        )
                    with gr.Column(scale=1):
                        compare_mode = gr.Radio(
                            [TRACK_V2_V7, TRACK_BASE_V7],
                            value=TRACK_V2_V7,
                            label="Comparison",
                        )
                        use_real = gr.Checkbox(label="Use real model", value=True)
                        temperature = gr.Slider(0.0, 1.0, value=0.1, step=0.05, label="Temperature")
                        max_turns = gr.Slider(1, 6, value=4, step=1, label="Max turns")
                        max_new_tokens = gr.Slider(64, 512, value=256, step=32, label="Max new tokens")
                dual_btn = gr.Button("Run dual-track comparison", variant="primary")
                dual_status = gr.Textbox(label="Status", interactive=False)
                dual_output = gr.HTML(label="Dual-track output")
                dual_btn.click(
                    run_dual_demo,
                    [dual_query, compare_mode, use_real, temperature, max_turns, max_new_tokens],
                    [dual_output, dual_status],
                )
                gr.Examples(
                    examples=[
                        ["北京今天天气怎么样？现在几点？", TRACK_V2_V7, True, 0.1, 4, 256],
                        ["火星首都今天天气如何？", TRACK_V2_V7, True, 0.1, 4, 256],
                        ["查询一下 AAPL 的当前股价", TRACK_V2_V7, True, 0.1, 4, 256],
                        ["计算 15.8 * 23.4 等于多少？", TRACK_V2_V7, True, 0.1, 4, 256],
                        ["北京今天天气怎么样？现在几点？", TRACK_BASE_V7, True, 0.1, 4, 256],
                    ],
                    inputs=[dual_query, compare_mode, use_real, temperature, max_turns, max_new_tokens],
                )

            with gr.TabItem("v7 single-track"):
                with gr.Row():
                    with gr.Column(scale=3):
                        v7_query = gr.Textbox(label="Question", value="火星首都今天天气如何？", lines=2)
                    with gr.Column(scale=1):
                        v7_real = gr.Checkbox(label="Use real v7", value=True)
                        v7_temperature = gr.Slider(0.0, 1.0, value=0.1, step=0.05, label="Temperature")
                        v7_turns = gr.Slider(1, 6, value=4, step=1, label="Max turns")
                        v7_tokens = gr.Slider(64, 512, value=256, step=32, label="Max new tokens")
                v7_btn = gr.Button("Run v7", variant="primary")
                v7_status = gr.Textbox(label="Status", interactive=False)
                v7_output = gr.HTML(label="v7 output")
                v7_btn.click(
                    run_v7_demo,
                    [v7_query, v7_real, v7_temperature, v7_turns, v7_tokens],
                    [v7_output, v7_status],
                )

            with gr.TabItem("Metrics"):
                gr.Markdown(metrics_markdown())

            with gr.TabItem("Deploy"):
                gr.Markdown(deployment_markdown())

        demo.queue(default_concurrency_limit=1)

    return demo


def main() -> None:
    port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    server_name = os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1")
    create_demo().launch(server_name=server_name, server_port=port, share=False)


if __name__ == "__main__":
    main()
