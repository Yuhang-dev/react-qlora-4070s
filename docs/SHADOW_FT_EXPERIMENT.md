# Shadow-FT-Inspired Experiment

## Paper Idea

`Shadow-FT: Tuning Instruct Model via Training on Paired Base Model` proposes tuning the paired Base model, then grafting the learned weight update onto the Instruct model. The motivation is that paired Base/Instruct checkpoints share very similar weights, while Base can be a better learner and Instruct is the better post-trained backbone.

For this project, the low-cost PEFT analogue is:

1. Train a LoRA adapter on `unsloth/Qwen2.5-7B-bnb-4bit` using the same v7 ReAct data.
2. Load that Base-trained LoRA adapter onto `unsloth/Qwen2.5-7B-Instruct-bnb-4bit`.
3. Evaluate with the same strict 200-case held-out benchmark.

This is not a full-parameter Shadow-FT reproduction. It is a Shadow-FT-inspired LoRA grafting experiment.

## Hypothesis

If task-specific ReAct deltas learned on Base transfer cleanly to Instruct, the grafted adapter may improve held-out strict pass over direct Instruct-LoRA v7, or at least improve robustness in categories where direct tuning overfits policy cues.

## Training Command

```bash
cd /root/autodl-tmp/ReAct-Qlora
source /root/autodl-tmp/react_env/bin/activate

python scripts/07_generate_v7_targeted.py

torchrun --nproc_per_node=2 scripts/04_train.py \
  --experiment_name test_v8_shadow_base_v7data \
  --model_name unsloth/Qwen2.5-7B-bnb-4bit \
  --train_embeddings \
  --mask_observation \
  --train_file data/processed/train_v7.jsonl \
  --val_file data/processed/val.jsonl \
  --output_dir outputs
```

## Evaluation Command

The evaluator always loads the Instruct backbone. Passing the Base-trained adapter as a checkpoint performs the LoRA graft.

```bash
python scripts/eval_heldout.py \
  --models ft_v7,shadow_v8 \
  --checkpoints "ft_v7:outputs/test_v7_targeted_20260525_0050/final_lora,shadow_v8:outputs/test_v8_shadow_base_v7data_YYYYMMDD_HHMM/final_lora" \
  --output outputs/eval_shadow_v8_results.json
```

## How To Report

Use conservative wording:

> Inspired by Shadow-FT, I trained a LoRA adapter on the paired Qwen2.5-7B Base model and grafted it onto Qwen2.5-7B-Instruct for evaluation. This tests whether task deltas learned on Base transfer to the instruction-tuned backbone.

Do not claim full Shadow-FT unless full-parameter delta grafting is implemented.
