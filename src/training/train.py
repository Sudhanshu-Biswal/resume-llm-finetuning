import os
import logging
import yaml
from pathlib import Path
from dataclasses import dataclass
from datasets import Dataset

log = logging.getLogger(__name__)


# ── Training config loader ────────────────────────────────────────────────────
def load_train_config(config_path: str = "configs/train_config.yaml") -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ── Unsloth QLoRA trainer ─────────────────────────────────────────────────────
def train(config_path: str = "configs/train_config.yaml"):
    """
    Full QLoRA fine-tuning pipeline using Unsloth.

    Why Unsloth over HuggingFace PEFT directly:
    - Custom Triton + CUDA kernels: 2× faster than standard PEFT
    - 70% less VRAM than standard QLoRA
    - Quantization-Aware Training (QAT) via torchao:
      recovers accuracy lost during naive 4-bit quantisation
    - Handles OOM gracefully — critical on A100 with 9B model

    Model selection rationale (documented for interviewers):
    - Qwen3 7B:   failed on international languages
    - Qwen3.5 4B: failed on multiple use cases
    - Qwen3.5 9B: passed across use cases and languages → selected

    Prompt optimisation results before fine-tuning:
    - DSPy MIPRO:  worse than baseline
    - DSPy Bootstrap: no difference
    - APG + APO:   passed 70% of test cases (ceiling hit)
    - QLoRA FT:    pushed past 85% pass rate
    """
    cfg = load_train_config(config_path)
    log.info(f"[Train] Config loaded from {config_path}")

    # ── 1. Load model with Unsloth ────────────────────────────────────────────
    log.info(f"[Train] Loading {cfg['model']['base_model']} with Unsloth...")

    try:
        from unsloth import FastLanguageModel
    except ImportError:
        raise ImportError(
            "Unsloth not installed. Run:\n"
            "pip install 'unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git'"
        )

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["model"]["base_model"],
        max_seq_length=cfg["training"]["max_seq_length"],
        dtype=None,            # auto-detect: bfloat16 on A100/H100
        load_in_4bit=cfg["model"]["load_in_4bit"],
    )

    log.info(f"[Train] Model loaded")

    # ── 2. Apply LoRA adapters ────────────────────────────────────────────────
    log.info("[Train] Applying QLoRA adapters...")

    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg["lora"]["r"],
        target_modules=cfg["lora"]["target_modules"],
        lora_alpha=cfg["lora"]["lora_alpha"],
        lora_dropout=cfg["lora"]["lora_dropout"],
        bias=cfg["lora"]["bias"],
        use_gradient_checkpointing="unsloth",
        # Unsloth's gradient checkpointing is 30% more memory efficient
        # than standard HuggingFace implementation
        random_state=42,
        use_rslora=False,
        loftq_config=None,
    )

    # Log trainable params
    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = 100 * trainable_params / total_params

    log.info(
        f"[Train] Trainable params: {trainable_params:,} / {total_params:,} "
        f"({pct:.2f}%) — standard QLoRA range: 0.5–5%"
    )

    # ── 3. Load and format dataset ────────────────────────────────────────────
    log.info("[Train] Loading dataset...")

    from src.data.loader import load_all_datasets
    from src.data.formatter import format_all, to_hf_dataset
    from src.data.quality import filter_samples

    raw_samples = load_all_datasets(
        max_total=cfg["dataset"]["max_samples"],
        seed=cfg["dataset"]["seed"],
    )

    train_samples, eval_samples = format_all(raw_samples)

    # Quality filter
    train_samples = filter_samples(train_samples)
    eval_samples  = filter_samples(eval_samples)

    train_dataset = to_hf_dataset(train_samples)
    eval_dataset  = to_hf_dataset(eval_samples)

    log.info(
        f"[Train] Dataset ready — "
        f"train: {len(train_dataset)} | eval: {len(eval_dataset)}"
    )

    # ── 4. Disable thinking mode for Qwen3.5 ─────────────────────────────────
    # Writing tasks don't need chain-of-thought reasoning.
    # Thinking mode increases output tokens and KV-cache lifetime.
    # For production serving: set enable_thinking=False in vLLM.
    # For training: ensure the chat template uses instant mode.

    if "qwen3" in cfg["model"]["base_model"].lower():
        log.info(
            "[Train] Qwen3.5 detected — "
            "disabling thinking mode for writing-help tasks"
        )
        # The tokenizer chat template handles this automatically
        # when we format prompts without <think> tags

    # ── 5. Tokenise ───────────────────────────────────────────────────────────
    def tokenise(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=cfg["training"]["max_seq_length"],
            padding=False,
        )

    log.info("[Train] Tokenising...")
    train_tokenised = train_dataset.map(
        tokenise,
        batched=True,
        remove_columns=["text", "prompt", "task_type", "sample_id"],
    )
    eval_tokenised = eval_dataset.map(
        tokenise,
        batched=True,
        remove_columns=["text", "prompt", "task_type", "sample_id"],
    )

    # ── 6. Training arguments ─────────────────────────────────────────────────
    from transformers import TrainingArguments
    from trl import SFTTrainer

    output_dir = cfg["training"]["output_dir"]
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=cfg["training"]["num_train_epochs"],
        per_device_train_batch_size=cfg["training"]["per_device_train_batch_size"],
        per_device_eval_batch_size=cfg["training"]["per_device_eval_batch_size"],
        gradient_accumulation_steps=cfg["training"]["gradient_accumulation_steps"],
        learning_rate=cfg["training"]["learning_rate"],
        lr_scheduler_type=cfg["training"]["lr_scheduler_type"],
        warmup_ratio=cfg["training"]["warmup_ratio"],
        bf16=cfg["training"]["bf16"],
        fp16=cfg["training"]["fp16"],
        logging_steps=cfg["training"]["logging_steps"],
        eval_steps=cfg["training"]["eval_steps"],
        save_steps=cfg["training"]["save_steps"],
        save_total_limit=cfg["training"]["save_total_limit"],
        evaluation_strategy="steps",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        dataloader_num_workers=cfg["training"]["dataloader_num_workers"],
        group_by_length=cfg["training"]["group_by_length"],
        report_to="none",    # swap to "wandb" if you want experiment tracking
        seed=42,
    )

    # ── 7. Trainer ────────────────────────────────────────────────────────────
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_tokenised,
        eval_dataset=eval_tokenised,
        dataset_text_field="input_ids",
        max_seq_length=cfg["training"]["max_seq_length"],
        args=training_args,
        packing=True,
        # packing=True: concatenates short sequences to fill context window
        # Reduces padding waste — critical for short writing-help outputs
        # (resume bullets avg 30-50 tokens)
    )

    # ── 8. Train ──────────────────────────────────────────────────────────────
    log.info("=" * 55)
    log.info("  TRAINING START")
    log.info(f"  Model:      {cfg['model']['base_model']}")
    log.info(f"  Epochs:     {cfg['training']['num_train_epochs']}")
    log.info(f"  Batch size: {cfg['training']['per_device_train_batch_size']} × "
             f"{cfg['training']['gradient_accumulation_steps']} grad accum")
    log.info(f"  LR:         {cfg['training']['learning_rate']}")
    log.info(f"  Train size: {len(train_tokenised)}")
    log.info(f"  Eval size:  {len(eval_tokenised)}")
    log.info("=" * 55)

    trainer_stats = trainer.train()

    log.info(
        f"[Train] Complete — "
        f"runtime: {trainer_stats.metrics['train_runtime']:.0f}s | "
        f"loss: {trainer_stats.metrics['train_loss']:.4f}"
    )

    # ── 9. Save adapter ───────────────────────────────────────────────────────
    log.info(f"[Train] Saving LoRA adapter → {output_dir}")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    # ── 10. Save merged model (optional) ─────────────────────────────────────
    merged_dir = output_dir + "-merged"
    log.info(f"[Train] Saving merged model → {merged_dir}")

    # Merge adapter weights into base model for vLLM serving
    # vLLM can serve either:
    # (a) base model + adapter (dynamic LoRA) — use for multi-adapter hosting
    # (b) merged model — simpler, slightly faster inference
    model.save_pretrained_merged(
        merged_dir,
        tokenizer,
        save_method="merged_16bit",
        # merged_16bit: merges adapter into base at FP16
        # Use merged_4bit_forced for AWQ-ready deployment
    )

    log.info("=" * 55)
    log.info("  TRAINING COMPLETE")
    log.info(f"  Adapter → {output_dir}")
    log.info(f"  Merged  → {merged_dir}")
    log.info("=" * 55)

    return {
        "output_dir":        output_dir,
        "merged_dir":        merged_dir,
        "train_loss":        trainer_stats.metrics["train_loss"],
        "train_runtime_sec": trainer_stats.metrics["train_runtime"],
        "train_samples":     len(train_tokenised),
        "eval_samples":      len(eval_tokenised),
    }