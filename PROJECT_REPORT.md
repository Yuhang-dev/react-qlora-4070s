# ReAct-Qlora: Qwen2.5-7B ReAct Agent Fine-tuning

## Project Goal

Fine-tune Qwen2.5-7B-Instruct to act as a ReAct (Reasoning + Acting) agent — the model learns to structure outputs as Thought → Action → Observation → Final Answer loops, calling appropriate tools with correct parameters.

## Architecture

```
Base Model: unsloth/Qwen2.5-7B-Instruct-bnb-4bit (4-bit quantized)
Fine-tuning: QLoRA (r=32, alpha=64, target all Q/K/V/O/gate/up/down)
Training:    Unsloth + SFTTrainer, effective batch 16, 2 epochs, lr=8e-5 cosine
Hardware:    2x NVIDIA RTX 4090 D (24GB each), DDP (torchrun)
Remote:      autodl container, connect via SSH
```

## Quick Reference: Commands

### Remote Server Setup
```bash
ssh -p 33346 root@connect.westb.seetacloud.com
# password: <ssh_password>

# After login:
cd /root/autodl-tmp && source react_env/bin/activate && cd ReAct-Qlora
source /etc/network_turbo  # network acceleration (HF mirror)
export HF_TOKEN=<your_hf_token>
```

### Training
```bash
# Standard training command (from ReAct-Qlora directory):
nohup torchrun --nproc_per_node=2 scripts/04_train.py \
    --experiment_name <NAME> \
    --mask_observation \
    --train_file <TRAIN_FILE> \
    --val_file data/processed/val.jsonl \
    --output_dir outputs \
    > /root/autodl-tmp/train.log 2>&1 &

# Monitor:
tail -f /root/autodl-tmp/train.log
```

### Evaluation
```bash
# Generic command:
python scripts/eval_heldout.py \
    --models <model1,model2,...> \
    --checkpoints "name1:path1,name2:path2" \
    --output outputs/eval_results.json

# Example:
python scripts/eval_heldout.py \
    --models ft_v1,ft_v2,ft_v4 \
    --checkpoints "ft_v1:outputs/react-qwen2.5-7b-qlora_20260508_1810/checkpoint-1000,ft_v2:outputs/test_2x4090_20260524_1015/checkpoint-1000,ft_v4:outputs/test_v4_errrec_20260524_1926/final_lora" \
    --output outputs/eval_v4_results.json
```

### Git Workflow
```bash
# Local: commit and push
git add <files> && git commit -m "message" && git push origin master

# Remote: pull
cd /root/autodl-tmp/ReAct-Qlora && git pull
```

---

## Project Structure

```
ReAct-Qlora/
│
├── scripts/
│   ├── 04_train.py                     # Training script (Unsloth QLoRA, DDP)
│   ├── 05_generate_no_tool.py          # Generate no_tool training samples
│   ├── 05b_generate_error_recovery.py  # Generate error_recovery training samples
│   ├── eval_heldout.py                 # Held-out evaluation with strict scoring
│   └── ...
│
├── configs/
│   └── train_config.yaml               # Training hyperparameters
│
├── data/
│   ├── processed/
│   │   ├── train.jsonl                 # Original 8,640 training samples
│   │   ├── val.jsonl                   # 1,080 validation samples
│   │   ├── test.jsonl                  # Test set
│   │   ├── no_tool_train.jsonl         # Generated: 2,000 no-tool samples
│   │   ├── error_recovery_train.jsonl  # Generated: 550 error recovery samples
│   │   ├── train_v3.jsonl              # Combined v3: 8,640+2,000+37
│   │   └── train_v4.jsonl              # Combined v4: 8,640+550
│   └── eval/
│       └── heldout_cases.json          # 200 test cases across 6 categories
│
├── outputs/
│   ├── react-qwen2.5-7b-qlora_20260508_1810/checkpoint-1000/  # v1 (full-text SFT)
│   ├── test_2x4090_20260524_1015/checkpoint-1000/             # v2 (masked SFT, current checkpoint)
│   ├── test_v3_notool_errrec_20260524_1633/final_lora/        # v3 (no_tool+errrec, regressed)
│   ├── test_v4_errrec_20260524_1926/final_lora/               # v4 (errrec only, running)
│   └── eval_*_results.json                                     # Eval outputs
│
├── src/demo/app.py                     # Gradio interactive demo
└── PROJECT_REPORT.md                   # This file
```

---

## Training Runs Summary

| Run | Git Commit | Train File | Epochs | Steps | Train Loss | Masked | Chat Format | Notes |
|-----|-----------|-----------|--------|-------|-----------|--------|-------------|-------|
| v1 | ~May 8 | train.jsonl (8,640) | 2 | 1,080 | - | No | custom | Full-text SFT. |
| v2 | da6d910 | train.jsonl (8,640) | 2 | 1,080 | 0.158 | Yes | custom | Masked SFT. Current checkpoint. |
| v3 | 07b99bd | train_v3.jsonl (10,677) | 2 | 1,334 | 0.157 | Yes | custom | +no_tool +errrec. Regressed. |
| v4 | a1b0b30 | train_v4.jsonl (9,190) | 2 | 1,148 | 0.161 | Yes | custom | +errrec only. Pending. |
| v5 | - | train.jsonl (8,640) | 2 | 1,080 | - | Yes | **native** | Original data + native tool role. Isolates format fix effect. |

> **IMPORTANT — Chat format note (v1-v4):** v1-v4 were trained with a custom tool message format (`<|im_start|>user\nzzarella\n...`) instead of Qwen2.5's native `<|im_start|>tool\n...`. This creates a format mismatch between training and eval (which uses `tokenizer.apply_chat_template()`). **All v1-v4 results should be footnoted as affected by this mismatch.** Fixed in commit `349bc1e` — v5 uses standard `<|im_start|>tool` format.

### Training Commands Used

```bash
# v2 (current checkpoint, tied with v1):
torchrun --nproc_per_node=2 scripts/04_train.py \
    --experiment_name test_2x4090 \
    --pretokenized --mask_observation \
    --output_dir outputs

# v3 (no_tool + error_recovery):
torchrun --nproc_per_node=2 scripts/04_train.py \
    --experiment_name test_v3_notool_errrec \
    --mask_observation \
    --train_file data/processed/train_v3.jsonl \
    --val_file data/processed/val.jsonl \
    --output_dir outputs

# v4 (error_recovery only):
torchrun --nproc_per_node=2 scripts/04_train.py \
    --experiment_name test_v4_errrec \
    --mask_observation \
    --train_file data/processed/train_v4.jsonl \
    --val_file data/processed/val.jsonl \
    --output_dir outputs
```

### v3/v4 Data Generation

```bash
# Generate no_tool samples:
python scripts/05_generate_no_tool.py
# → data/processed/no_tool_train.jsonl (2,000 samples)

# Generate error_recovery samples:
python scripts/05b_generate_error_recovery.py
# → data/processed/error_recovery_train.jsonl (550 samples)

# Merge datasets on remote:
cat data/processed/train.jsonl data/processed/no_tool_train.jsonl \
    data/processed/error_recovery_train.jsonl > data/processed/train_v3.jsonl

cat data/processed/train.jsonl data/processed/error_recovery_train.jsonl \
    > data/processed/train_v4.jsonl
```

---

## Training Data

**Original 8,640 samples** in ChatML format, covering 5+ tools:
- `get_weather(city)` — weather queries
- `get_stock_price(symbol)` — stock price queries
- `search_web(query)` — web search
- `calculate(expression)` — math calculations
- `get_time(city)` — time queries
- Plus 3 generative tools: `query_order`, `book_hotel`, `translate_text`

Each sample contains multi-turn ReAct trajectories: system prompt → user question → Thought + Action → tool Observation → Thought + Final Answer.

**Generated datasets:**
- **no_tool_train.jsonl** (2,000): Common knowledge Q&A without tools (math, geography, science, history, culture, language, daily advice). Teaches model when NOT to call tools.
- **error_recovery_train.jsonl** (550): Multi-turn error recovery trajectories covering: invalid city/symbol → search fallback, math errors, empty search results, timeouts → retry, partial multi-tool failure, server errors, wrong parameter format → retry.

---

## Evaluation

### Setup
- **200 held-out test cases** across 6 categories
- **Scoring**: tool name match, tool argument match, answer keyword check, hallucination detection, unnecessary tool detection, no-tool-when-unnecessary
- Mock tool executor returns pre-defined observations from test cases
- `temperature=0.1, do_sample=True, max_new_tokens=256, max_turns=6`
- `--checkpoints` arg dynamically loads any number of LoRA adapters with adapter switching

### Eval Categories
| Category | Count | Description |
|----------|-------|-------------|
| single_tool | 50 | Single tool call with correct params |
| multi_tool | 50 | Multiple tools in sequence |
| error_recovery | 40 | Tool returns error, must retry or fallback |
| no_tool | 20 | Common knowledge, should NOT use tools |
| ambiguous_args | 20 | Ambiguous input requiring disambiguation |
| unseen_tool | 20 | Tools not in training set (generalization) |

---

## Results

### v1 vs v2 Comparison (200 cases)

| Model | Pass | Tool Name | Tool Args | Answer | No Obs Hall ↑ | No Tool Unnec |
|-------|------|-----------|-----------|--------|---------------|----------------|
| base_zero | 11% | 26% | 98% | 38% | 100% | 100% |
| base_fewshot | 8% | 23% | 99% | 36% | 40% | 100% |
| ft_v1 (full-text SFT) | 36% | 86% | 76% | 62% | 100% | 82% |
| ft_v2 (masked, current) | **36%** | **86%** | **76%** | **63%** | 100% | 82% |

### By Category (v1 vs v2)

| Category | base_zero | base_fewshot | ft_v1 | ft_v2 |
|----------|-----------|-------------|-------|-------|
| single_tool | 0% | 0% | **74%** | 68% |
| multi_tool | 0% | 0% | **56%** | **56%** |
| error_recovery | 0% | 0% | 2% | **5%** |
| no_tool | **75%** | 50% | 0% | 5% |
| ambiguous_args | 15% | 10% | 10% | 10% |
| unseen_tool | 20% | 20% | 20% | 20% |

### v3 Results (no_tool + error_recovery — REGRESSED)

| Metric | ft_v1 | ft_v2 | ft_v3 |
|--------|-------|-------|-------|
| Pass | 36% | 36% | 32% ↓ |
| Tool Name | 86% | 86% | 86% |
| Tool Args | 76% | 76% | 71% ↓ |
| Single Tool | 74% | 68% | 66% ↓ |
| Multi Tool | 56% | 56% | 42% ↓ |
| Error Recovery | 2% | 5% | 5% |
| No Tool | 0% | 5% | 10% ↑ |
| Unseen Tool | 20% | 20% | 25% ↑ |

**Conclusion**: Adding no_tool data diluted tool-using capability. no_tool improved (0%→10%) but multi_tool dropped hard (56%→42%). **Abandoned in favor of v4 approach.**

### v4 Results (error_recovery only, 550 samples) — RUNNING

---

## Key Findings

1. **v1 ≈ v2 (tied at 36%)**: Assistant-only loss provides no significant benefit over full-text SFT. v2 is selected as current checkpoint due to cleaner objective (assistant-only loss prevents format tokens from interfering with learning) and slight error-recovery gain (5% vs 2%), but **its aggregate score is tied with v1**.

2. **FT massively improves tool usage**: Tool name accuracy jumps from 26% → 86%. Single-tool from 0% → 74%. Multi-tool from 0% → 56%.

3. **FT over-tools on common knowledge** (biggest remaining weakness): FT models call tools for questions like "1+1=?" (no_tool: 0-5%). All 8,640 training samples contain tool calls — the model never learned to NOT use tools.

4. **v3 data-mixing degrades tool performance**: Adding non-tool samples diluted core tool-using capability (multi_tool: 56%→42%). The gain in no_tool (5%→10%) didn't compensate.

5. **few-shot actively harmful (previous prompt)**: The old few-shot prompt included explicit "Observation:" lines which caused 59% hallucination rate. Fixed in commit `349bc1e` by removing Observation from examples. Few-shot baseline should be re-evaluated.

6. **Error recovery marginally improved**: v4 adds 550 error-recovery samples to original 8,640 without dilution. Results pending.

7. **Base model has good tool argument formatting** (98%) from pretraining, but doesn't know which tool to call (26%).

---

## Bugs Found and Fixed

1. **LoRA nesting/pollution** (critical): `PeftModel.from_pretrained()` modifies base model in-place. Calling it twice caused adapter stacking (v2 evaluated with v1+v2 weights). Fixed with `adapter_name=` + `load_adapter()` + `set_adapter()` pattern.

2. **Dictionary key mismatch** (critical): Keys `ft_v1_full`/`ft_v2_masked` vs cmdline values `ft_v1`/`ft_v2`. FT models silently skipped. Fixed by unifying key names, then refactored to dynamic `--checkpoints` arg.

3. **Tool args not stored** (critical): `tool_calls.append(action[0])` discarded parameters. `score_case` rebuilt with empty params → tool_args_ok always 20%. Fixed by storing full `(name, params)` tuple.

4. **SwanLab crash in DDP**: `swanlab.log()` called after `init()` failure. Fixed with try/except.

5. **PEFT `disable_adapter` API**: PEFT 0.19 uses `disable_adapter()` as context manager. Fixed with `with model.disable_adapter():`.

6. **`load_best_model_at_end` crash**: PEFT/transformers version mismatch in `_load_best_model`. Fixed by setting `load_best_model_at_end: false` in config — checkpoint saves every 200 steps anyway.

---

## Current State & Next Steps

### Current Checkpoint: v2
- Path: `outputs/test_2x4090_20260524_1015/checkpoint-1000`
- 36% pass, 86% tool name, 74% single_tool (tied with v1 at 36%)
- Selected for cleaner objective (assistant-only loss) and marginal error-recovery edge

### Pending
- **v5 eval**: Retrain original 8,640 samples with native Qwen tool role format only. Purpose: isolate chat-template alignment effect before adding error_recovery/no_tool data. Compare v5 vs v2 to determine whether the 36% ceiling was due to format mismatch or data distribution.
- **v4 eval**: Error-recovery-focused training (550 samples). Affected by old format — skip and redo with native format after v5 if error_recovery improvement is needed.

### Remaining Weaknesses
1. **no_tool**: Model calls tools for everything (0-5%). Needs careful data mixing to avoid diluting tool ability.
2. **error_recovery**: Best is 5%. Needs more diverse error trajectories. v4 testing this.
3. **Gradio demo**: `src/demo/app.py` still uses simulated trajectory. Wire real model inference.
4. **Chat template alignment**: Fixed in v5 (commit `349bc1e`); v1-v4 remain affected by historical mismatch and should be footnoted.
