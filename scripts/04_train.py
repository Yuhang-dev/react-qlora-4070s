"""ReAct QLoRA fine-tuning with Unsloth. Supports single-GPU and DeepSpeed multi-GPU."""

import argparse, json, os, random
from datetime import datetime
from pathlib import Path

# Prevent CPU oversubscription during tokenization
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import unsloth  # noqa: F401 - must be first
from unsloth import FastLanguageModel, is_bfloat16_supported

import swanlab, torch, yaml
from datasets import Dataset
from transformers import TrainerCallback, TrainingArguments
from trl import SFTTrainer


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_jsonl_dataset(path: str) -> Dataset:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            sample = json.loads(line)
            data.append({"messages": sample["messages"]})
    return Dataset.from_list(data)


def messages_to_text(messages: list[dict]) -> str:
    parts = []
    for m in messages:
        role, content = m["role"], m["content"]
        if role == "system":
            parts.append(f"<|im_start|>system\n{content}<|im_end|>")
        elif role == "user":
            parts.append(f"<|im_start|>user\n{content}<|im_end|>")
        elif role == "assistant":
            parts.append(f"<|im_start|>assistant\n{content}<|im_end|>")
        elif role == "tool":
            parts.append(f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>")
    return "\n".join(parts)


def format_chatml(examples: dict) -> dict:
    texts = [messages_to_text(m) for m in examples["messages"]]
    return {"text": texts}


class SwanLabCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            metrics = {k: v for k, v in logs.items() if isinstance(v, (int, float))}
            if metrics:
                swanlab.log(metrics, step=state.global_step)


tokenizer = None


def main():
    global tokenizer

    parser = argparse.ArgumentParser(description="Train ReAct model with Unsloth QLoRA")
    parser.add_argument("--config", type=str, default="configs/train_config.yaml")
    parser.add_argument("--train_file", type=str, default=None)
    parser.add_argument("--val_file", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--deepspeed", type=str, default=None, help="DeepSpeed config path (e.g. configs/deepspeed_zero2.json)")
    parser.add_argument("--mask_observation", action="store_true", help="Mask system/user/tool tokens, only compute loss on assistant")
    parser.add_argument("--pretokenized", action="store_true", help="Load pre-tokenized datasets (data/processed/{train,val}_pretok)")
    parser.add_argument("--experiment_name", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.train_file:
        cfg["data"]["train_file"] = args.train_file
    if args.val_file:
        cfg["data"]["val_file"] = args.val_file
    if args.output_dir:
        cfg["output"]["dir"] = args.output_dir

    seed = cfg["output"]["seed"]
    random.seed(seed)
    torch.manual_seed(seed)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    exp_name = args.experiment_name or cfg["output"]["run_name"]
    full_run_name = f"{exp_name}_{timestamp}"

    output_root = Path(cfg["output"]["dir"])
    run_dir = output_root / full_run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    swanlab.init(
        project="react-finetune",
        experiment_name=exp_name,
        config={
            "model": cfg["model"]["name"],
            "lora_r": cfg["lora"]["r"],
            "lora_alpha": cfg["lora"]["alpha"],
            "learning_rate": cfg["training"]["learning_rate"],
            "batch_size": cfg["training"]["per_device_train_batch_size"] * cfg["training"]["gradient_accumulation_steps"],
            "epochs": cfg["training"]["num_train_epochs"],
            "max_seq_length": cfg["model"]["max_seq_length"],
            "deepspeed": args.deepspeed is not None,
            "mask_observation": args.mask_observation,
            "seed": seed,
        },
        logdir=str(output_root / "swanlogs"),
    )

    print(f"Loading model: {cfg['model']['name']}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["model"]["name"],
        max_seq_length=cfg["model"]["max_seq_length"],
        dtype=None,
        load_in_4bit=cfg["model"]["load_in_4bit"],
    )

    lora_cfg = cfg["lora"]
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_cfg["r"],
        target_modules=lora_cfg["target_modules"],
        lora_alpha=lora_cfg["alpha"],
        lora_dropout=lora_cfg["dropout"],
        bias="none",
        use_gradient_checkpointing=cfg["training"]["gradient_checkpointing"],
        random_state=seed,
        use_rslora=False,
    )

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    print(f"Loading training data: {cfg['data']['train_file']}")

    if args.pretokenized:
        from datasets import load_from_disk
        train_path = cfg["data"]["train_file"].replace(".jsonl", "_pretok")
        train_ds = load_from_disk(train_path)
        if cfg["data"]["val_file"] and Path(cfg["data"]["val_file"]).exists():
            val_path = cfg["data"]["val_file"].replace(".jsonl", "_pretok")
            val_ds = load_from_disk(val_path)
        else:
            val_ds = None
        print(f"Loaded pre-tokenized: {len(train_ds)} train, {len(val_ds) if val_ds else 0} val")
    else:
        train_ds = load_jsonl_dataset(cfg["data"]["train_file"])
        val_ds = None
        if cfg["data"]["val_file"] and Path(cfg["data"]["val_file"]).exists():
            val_ds = load_jsonl_dataset(cfg["data"]["val_file"])

    if args.mask_observation:
        print("Mask mode: assistant-only loss (system/user/tool labels=-100)")

        if not args.pretokenized:
            train_ds = train_ds.map(format_chatml, batched=True)
            if val_ds:
                val_ds = val_ds.map(format_chatml, batched=True)

        def tokenize_messages_with_mask(messages, max_len):
            input_ids, labels = [], []

            def add(text, train):
                ids = tokenizer.encode(text, add_special_tokens=False)
                input_ids.extend(ids)
                if train:
                    labels.extend(ids)
                else:
                    labels.extend([-100] * len(ids))

            for m in messages:
                role, content = m["role"], m["content"]
                if role == "system":
                    add(f"<|im_start|>system\n{content}<|im_end|>", train=False)
                elif role == "user":
                    add(f"<|im_start|>user\n{content}<|im_end|>", train=False)
                elif role == "tool":
                    add(f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>", train=False)
                elif role == "assistant":
                    add("<|im_start|>assistant\n", train=False)
                    add(content, train=True)
                    add("<|im_end|>", train=True)

            return {"input_ids": input_ids[:max_len], "labels": labels[:max_len]}

        max_len = cfg["model"]["max_seq_length"]

        def tokenize_example(examples):
            results = {"input_ids": [], "labels": []}
            for msgs in examples["messages"]:
                r = tokenize_messages_with_mask(msgs, max_len)
                results["input_ids"].append(r["input_ids"])
                results["labels"].append(r["labels"])
            return results

        train_ds = train_ds.map(tokenize_example, batched=True, batch_size=50, remove_columns=["messages"])
        if val_ds:
            val_ds = val_ds.map(tokenize_example, batched=True, batch_size=50, remove_columns=["messages"])

        sl = train_ds[0]["labels"]
        n_loss = sum(1 for l in sl if l != -100)
        print(f"  Sample: {n_loss} loss / {len(sl)} total ({n_loss/len(sl):.0%} loss)")

        class MaskedCollator:
            def __init__(self, tok, pad_to_multiple=8):
                self.tok = tok
                self.pad_to = pad_to_multiple
                if tok.pad_token_id is None:
                    tok.pad_token = tok.eos_token

            def __call__(self, features):
                m = max(len(f["input_ids"]) for f in features)
                if self.pad_to:
                    m = ((m + self.pad_to - 1) // self.pad_to) * self.pad_to
                pad = self.tok.pad_token_id
                return {
                    "input_ids": torch.tensor([f["input_ids"] + [pad] * (m - len(f["input_ids"])) for f in features], dtype=torch.long),
                    "attention_mask": torch.tensor([[1] * len(f["input_ids"]) + [0] * (m - len(f["input_ids"])) for f in features], dtype=torch.long),
                    "labels": torch.tensor([f["labels"] + [-100] * (m - len(f["labels"])) for f in features], dtype=torch.long),
                }

        dataset_kwargs = {"data_collator": MaskedCollator(tokenizer)}
    else:
        print("Full-text SFT mode (all tokens participate in loss)")
        if not args.pretokenized:
            train_ds = train_ds.map(format_chatml, batched=True)
            if val_ds:
                val_ds = val_ds.map(format_chatml, batched=True)
        dataset_kwargs = {"dataset_text_field": "text"}

    print(f"Train: {len(train_ds)}, Val: {len(val_ds) if val_ds else 0}")

    train_cfg = cfg["training"]

    deepspeed_config = args.deepspeed
    if deepspeed_config:
        print(f"DeepSpeed enabled: {deepspeed_config}")
    else:
        print("Single-GPU mode (no DeepSpeed)")

    training_args = TrainingArguments(
        output_dir=str(run_dir),
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=train_cfg["learning_rate"],
        lr_scheduler_type=train_cfg["lr_scheduler_type"],
        warmup_ratio=train_cfg["warmup_ratio"],
        num_train_epochs=train_cfg["num_train_epochs"],
        optim=train_cfg["optim"],
        weight_decay=train_cfg["weight_decay"],
        max_grad_norm=train_cfg["max_grad_norm"],
        fp16=train_cfg["fp16"],
        bf16=train_cfg["bf16"] and is_bfloat16_supported(),
        logging_steps=train_cfg["logging_steps"],
        save_steps=train_cfg["save_steps"],
        eval_steps=train_cfg["eval_steps"] if val_ds else None,
        save_total_limit=train_cfg["save_total_limit"],
        load_best_model_at_end=train_cfg["load_best_model_at_end"] and val_ds is not None,
        metric_for_best_model=train_cfg["metric_for_best_model"],
        greater_is_better=train_cfg["greater_is_better"],
        dataloader_num_workers=train_cfg["dataloader_num_workers"],
        remove_unused_columns=train_cfg["remove_unused_columns"],
        report_to="none",
        run_name=full_run_name,
        seed=seed,
        eval_strategy="steps" if val_ds else "no",
        save_strategy="steps",
        deepspeed=deepspeed_config,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        max_seq_length=cfg["model"]["max_seq_length"],
        packing=False,
        dataset_num_proc=4,
        callbacks=[SwanLabCallback()],
        **dataset_kwargs,
    )

    print(f"\n{'='*50}")
    print(f"Training: {full_run_name}")
    print(f"  Model:      {cfg['model']['name']}")
    print(f"  Train:      {len(train_ds)} samples")
    if val_ds:
        print(f"  Val:        {len(val_ds)} samples")
    print(f"  Max seq:    {cfg['model']['max_seq_length']}")
    print(f"  LoRA:       r={lora_cfg['r']} alpha={lora_cfg['alpha']}")
    print(f"  Batch:      {train_cfg['per_device_train_batch_size']} x {train_cfg['gradient_accumulation_steps']} = {train_cfg['per_device_train_batch_size'] * train_cfg['gradient_accumulation_steps']}")
    print(f"  LR:         {train_cfg['learning_rate']}")
    print(f"  Mask obs:   {args.mask_observation}")
    if deepspeed_config:
        print(f"  DeepSpeed:  {deepspeed_config}")
    print(f"  SwanLab:    {output_root / 'swanlogs'}")
    print(f"  Output:     {run_dir}")
    print(f"{'='*50}\n")

    torch.cuda.empty_cache()
    trainer.train()

    final_path = run_dir / "final_lora"
    model.save_pretrained(final_path)
    tokenizer.save_pretrained(final_path)
    print(f"\nModel saved to {final_path}")

    with open(run_dir / "train_config.yaml", "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, allow_unicode=True)

    swanlab.finish()
    print(f"Experiment logs: {output_root / 'swanlogs'}")


if __name__ == "__main__":
    main()
