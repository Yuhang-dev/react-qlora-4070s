#!/usr/bin/env bash
set -euo pipefail

REPO_DIR=${REPO_DIR:-/root/autodl-tmp/ReAct-Qlora}
cd "$REPO_DIR"
source /root/autodl-tmp/react_env/bin/activate

export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}

CASES=${CASES:?Set CASES to a public eval JSON file}
MODELS=${MODELS:-base_zero,ft_v2,ft_v6,ft_v7}
CHECKPOINTS=${CHECKPOINTS:-ft_v2:outputs/test_2x4090_20260524_1015/checkpoint-1000,ft_v6:outputs/test_v6_errrec_notool_20260524_2223/final_lora,ft_v7:outputs/test_v7_targeted_20260525_0050/final_lora}
SHARD_DIR=${SHARD_DIR:?Set SHARD_DIR}
MERGED_OUTPUT=${MERGED_OUTPUT:?Set MERGED_OUTPUT}
EXPECTED_CASES=${EXPECTED_CASES:-600}
EXPECTED_MODELS=${EXPECTED_MODELS:-4}
LIMIT_ARG=()
if [[ -n "${LIMIT:-}" ]]; then
  LIMIT_ARG=(--limit "$LIMIT")
fi

mkdir -p "$SHARD_DIR"

CUDA_VISIBLE_DEVICES=0 python -u scripts/eval_public_react.py \
  --models "$MODELS" \
  --checkpoints "$CHECKPOINTS" \
  --cases "$CASES" \
  --num_shards 2 \
  --shard_index 0 \
  "${LIMIT_ARG[@]}" \
  --output "$SHARD_DIR/shard_0.json" \
  > "$SHARD_DIR/shard_0.log" 2>&1 &
PID0=$!

CUDA_VISIBLE_DEVICES=1 python -u scripts/eval_public_react.py \
  --models "$MODELS" \
  --checkpoints "$CHECKPOINTS" \
  --cases "$CASES" \
  --num_shards 2 \
  --shard_index 1 \
  "${LIMIT_ARG[@]}" \
  --output "$SHARD_DIR/shard_1.json" \
  > "$SHARD_DIR/shard_1.log" 2>&1 &
PID1=$!

echo "Started public eval shard workers: GPU0 pid=$PID0, GPU1 pid=$PID1"

wait "$PID0"
wait "$PID1"

python scripts/merge_eval_shards.py \
  --shard_dir "$SHARD_DIR" \
  --output "$MERGED_OUTPUT" \
  --expected_cases "$EXPECTED_CASES" \
  --expected_models "$EXPECTED_MODELS" \
  | tee "$SHARD_DIR/merge.log"
