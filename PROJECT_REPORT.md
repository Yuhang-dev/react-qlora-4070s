# ReAct-Qlora: Qwen2.5-7B ReAct Agent Fine-tuning

## Project Goal

Fine-tune Qwen2.5-7B-Instruct to act as a ReAct (Reasoning + Acting) agent — the model learns to structure outputs as Thought → Action → Observation → Final Answer loops, calling appropriate tools with correct parameters.

## Architecture

```
Base Model: unsloth/Qwen2.5-7B-Instruct-bnb-4bit (4-bit quantized)
Fine-tuning: QLoRA (r=32, alpha=64, target all Q/K/V/O/gate/up/down)
Training:    Unsloth + SFTTrainer, effective batch 16, 2 epochs, lr=8e-5 cosine
Hardware:    2x NVIDIA RTX 4090 D (24GB each), DDP (torchrun)
```

## Project Structure

```
ReAct-Qlora/
│
├── scripts/
│   ├── 04_train.py           # Training script (Unsloth QLoRA, DDP/DeepSpeed)
│   ├── eval_heldout.py       # Held-out evaluation with strict scoring
│   └── ...                   # Data preprocessing scripts
│
├── configs/
│   ├── train_config.yaml     # Training hyperparameters
│   └── deepspeed_zero2.json  # DeepSpeed config (unused, using DDP)
│
├── data/
│   ├── processed/
│   │   ├── train.jsonl       # 8,640 training samples
│   │   ├── val.jsonl         # 1,080 validation samples
│   │   ├── test.jsonl        # Test set
│   │   ├── train_pretok/     # Pre-tokenized training data
│   │   └── val_pretok/       # Pre-tokenized validation data
│   └── eval/
│       └── heldout_cases.json # 200 test cases across 6 categories
│
├── outputs/
│   ├── react-qwen2.5-7b-qlora_20260508_1810/checkpoint-1000/  # FT v1 (full-text SFT)
│   ├── test_2x4090_20260524_1015/checkpoint-1000/             # FT v2 (masked loss)
│   └── eval_heldout_results.json                               # Latest eval results
│
└── src/demo/app.py            # Gradio interactive demo
```

## Training Data

**8,640 training samples** in ChatML format, covering 5+ tools:
- `get_weather(city)` — weather queries
- `get_stock_price(symbol)` — stock price queries
- `search_web(query)` — web search
- `calculate(expression)` — math calculations
- `get_time(city)` — time queries
- Plus 3 generative tools: `query_order`, `book_hotel`, `translate_text`

Each sample contains multi-turn ReAct trajectories with Thought → Action → Observation → Final Answer.

**Training configurations compared:**
- **FT v1 (full-text SFT)**: Standard SFT, ALL tokens participate in loss (system, user, tool, assistant)
- **FT v2 (masked SFT)**: Assistant-only loss — system/user/tool tokens labeled -100, only assistant tokens compute loss

## Evaluation

### Setup
- **200 held-out test cases** across 6 categories
- **4 baselines**: base_zero, base_fewshot, ft_v1 (full-text SFT), ft_v2 (masked SFT)
- **Strict scoring**: tool name match, tool argument match, answer keyword check, hallucination detection, unnecessary tool detection
- Mock tool executor returns pre-defined observations from test cases
- `temperature=0.1, do_sample=True, max_new_tokens=256, max_turns=6`

### Eval Categories
| Category | Count | Description |
|----------|-------|-------------|
| single_tool | 50 | Single tool call with correct params |
| multi_tool | 50 | Multiple tools in sequence |
| error_recovery | 40 | Tool returns error, must retry or fallback |
| no_tool | 20 | Common knowledge, should NOT use tools |
| ambiguous_args | 20 | Ambiguous input requiring disambiguation |
| unseen_tool | 20 | Tools not in training set (generalization) |

## Results (200 cases)

### Overall
| Model | Pass | Tool Name | Tool Args | Answer | Hallucination | No Tool Unnecessary |
|-------|------|-----------|-----------|--------|---------------|---------------------|
| base_zero | 12% | 24% | 98% | 36% | 100% | 100% |
| base_fewshot | 8% | 24% | 98% | 36% | 41% | 100% |
| ft_v1 | **34%** | **85%** | 74% | **62%** | 100% | 82% |
| ft_v2 | **34%** | **85%** | 76% | **62%** | 100% | 82% |

### By Category
| Category | base_zero | base_fewshot | ft_v1 | ft_v2 |
|----------|-----------|-------------|-------|-------|
| single_tool | 0% | 0% | **70%** | 68% |
| multi_tool | 2% | 0% | **52%** | 54% |
| error_recovery | 0% | 0% | 5% | 0% |
| no_tool | **85%** | 55% | 0% | 5% |
| ambiguous_args | 20% | 5% | 10% | 10% |
| unseen_tool | 10% | 15% | 15% | **20%** |

### Key Findings

1. **FT v1 ≈ FT v2**: Assistant-only loss provides no significant benefit over full-text SFT. Both achieve 34% overall pass rate with near-identical per-category scores.

2. **FT massively improves tool usage**: Tool name accuracy jumps from 24% → 85%. Single-tool tasks go from 0% → 70%. Multi-tool tasks from 0% → 52%.

3. **FT over-tools on common knowledge**: FT models call tools for questions like "1+1=?" or "What is the capital of China?" (no_tool drops from 85% → 0%). Training data only contains tool-using samples, teaching the model that every query needs a tool.

4. **few-shot actively harmful**: Examples containing "Observation:" format cause 59% hallucination rate — the model learns to fabricate observations rather than wait for real tool results.

5. **Error recovery is the hardest category**: Both FT models under 5%. Training data lacks sufficient error-recovery trajectories.

6. **Base model has surprisingly good tool argument formatting** (98%) — it inherits structured output ability from pretraining, but doesn't know WHICH tool to call (24%).

## Bugs Found and Fixed

1. **LoRA nesting/pollution** (critical): `PeftModel.from_pretrained()` modifies the base model in-place. Calling it twice on the same model caused adapter stacking — ft_v2 evaluated with both v1+v2 weights. Fixed by using `PeftModel.from_pretrained(adapter_name=)` + `load_adapter()` + `set_adapter()` pattern.

2. **Dictionary key mismatch** (critical): Dict keys `ft_v1_full`/`ft_v2_masked` didn't match command-line values `ft_v1`/`ft_v2`. fine-tuned models were silently skipped in every prior eval run.

3. **Tool args not stored** (critical): `tool_calls.append(action[0])` only stored tool name, discarding parameters. `score_case` rebuilt params from empty string, causing tool_args_ok to always fail. Fixed by storing full `(name, params)` tuple.

4. **SwanLab crash in DDP** (minor): `swanlab.log()` called after `init()` failure in DDP mode. Fixed with try/except guard.

5. **PEFT `disable_adapter` API** (compatibility): PEFT 0.19.1 uses `disable_adapter()` as a context manager, not a regular method. Fixed with `with model.disable_adapter():` for base model evaluations.

## Next Steps

1. **Fix no_tool degradation**: Mix ~20% non-tool-using samples into training data so FT models learn when NOT to call tools
2. **Improve error recovery**: Add error-recovery trajectories to training data (tool error → fallback strategy)
3. **Scale training data**: Current 8,640 samples may be insufficient for robust tool parameter learning
4. **Chat template alignment**: Training uses custom format vs eval's `apply_chat_template()` — unify for consistency
5. **Gradio demo integration**: Wire the best checkpoint into `src/demo/app.py` for interactive testing
6. **Better few-shot design**: Remove Observation from examples to prevent hallucination
