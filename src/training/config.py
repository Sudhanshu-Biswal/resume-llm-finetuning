from dataclasses import dataclass, field


@dataclass
class LoRAConfig:
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    bias: str = "none"
    target_modules: list[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ])


@dataclass
class TrainingConfig:
    base_model:                  str   = "Qwen/Qwen3.5-9B"
    output_dir:                  str   = "./outputs/qwen3.5-9b-resume"
    max_seq_length:              int   = 2048
    num_train_epochs:            int   = 3
    per_device_train_batch_size: int   = 4
    gradient_accumulation_steps: int   = 4
    learning_rate:               float = 2e-4
    lr_scheduler_type:           str   = "cosine"
    warmup_ratio:                float = 0.05
    bf16:                        bool  = True
    fp16:                        bool  = False
    logging_steps:               int   = 10
    eval_steps:                  int   = 100
    save_steps:                  int   = 100
    save_total_limit:            int   = 3
    load_in_4bit:                bool  = True
    seed:                        int   = 42