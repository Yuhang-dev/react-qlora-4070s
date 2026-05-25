# Public-Derived Benchmark Evaluation

This note tracks the public benchmark adaptation used alongside the internal
600-case ReAct suite.

## Scope

- **BFCL-derived**: sampled from the public HuggingFace BFCL v1 files for
  simple, relevance, multiple, parallel, and parallel-multiple function calling.
- **ToolBench-Static-derived**: sampled from ToolBench-Static in-domain and
  out-of-domain rows.
- The protocol is a **ReAct-format adaptation**. It is not an official BFCL or
  ToolBench leaderboard submission.
- README is intentionally not updated until results are stable.

## Files

```text
data/eval/public_bfcl_react_600.json
data/eval/public_toolbench_static_react_600.json
scripts/11_generate_public_eval.py
scripts/eval_public_react.py
scripts/run_public_eval_sharded.sh
```

Raw downloaded public data is cached under `data/raw_public/`, which is
gitignored.

## Method

- Each public case is converted into a chat-style ReAct prompt with dynamic tool
  definitions.
- The model must emit the first next action as:

```text
Thought: ...
Action: tool_name(param="value")
```

- Scoring checks tool name exact match, argument exact match when labels are
  available, no Observation hallucination, and no unnecessary tool call for
  relevance/no-tool cases.
- ToolBench-Static target rows provide exact next-action labels.
- BFCL HF v1 raw files do not include official `possible_answer` labels in the
  sampled files, so this adapter evaluates function-selection behavior and marks
  those rows as `selection_only`.

## Commands

Generate converted cases:

```bash
python scripts/11_generate_public_eval.py
```

Run a small local/remote dry run:

```bash
python scripts/eval_public_react.py \
  --cases data/eval/public_toolbench_static_react_600.json \
  --models ft_v7 \
  --checkpoints ft_v7:outputs/test_v7_targeted_20260525_0050/final_lora \
  --limit 10 \
  --output outputs/eval_public_toolbench_v7_dryrun.json
```

Run 2-GPU sharded public eval on the remote:

```bash
source /etc/network_turbo  # optional on AutoDL, speeds up GitHub/HuggingFace access

CASES=data/eval/public_toolbench_static_react_600.json \
SHARD_DIR=outputs/eval_public_toolbench_shards \
MERGED_OUTPUT=outputs/eval_public_toolbench_results.json \
EXPECTED_CASES=600 \
EXPECTED_MODELS=4 \
bash scripts/run_public_eval_sharded.sh
```

## Results

Pending.
