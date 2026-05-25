import os
import yaml
import logging
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()
log = logging.getLogger(__name__)


@dataclass
class VLLMConfig:
    """
    vLLM serving configuration for Qwen3.5-9B.

    Optimised for writing-help workloads:
    - Short outputs (resume bullets: 256 tokens, cover letters: 1024 tokens)
    - High concurrency (many parallel users)
    - Thinking mode disabled (no CoT needed for writing tasks)

    Two context pools based on task type:
    Pool A — short context (1024): bullets, grammar, skills
    Pool B — long context (4096): cover letters, summaries
    Route by prompt length at API ingestion.

    Based on production throughput analysis of writing-help workloads.
    """

    # Model
    model_path:              str   = "./outputs/qwen3.5-9b-resume-merged"
    host:                    str   = "0.0.0.0"
    port:                    int   = 8000

    # Memory — critical for throughput
    gpu_memory_utilization:  float = 0.92
    # Start at 0.92, increase to 0.94 if stable for 24h
    # Never exceed 0.95 — leaves no room for KV cache spikes

    # Context
    max_model_len:           int   = 4096
    # Pool A (majority traffic): override to 1024 for short tasks
    # Pool B (minority traffic): use full 4096 for cover letters

    # Batching — keeps GPU saturated
    max_num_seqs:            int   = 256   # H100
    # A10: reduce to 64-128
    max_num_batched_tokens:  int   = 16384

    # Quantisation
    quantization:            str   = None
    # None = FP16 (quality)
    # "awq" = +50-80% throughput, slight quality trade-off
    # AWQ model: Qwen/Qwen3.5-9B-AWQ

    # Generation defaults
    temperature:             float = 0.7
    top_p:                   float = 0.8
    max_tokens:              int   = 256

    # Thinking mode — MUST be disabled for writing tasks
    # Qwen3.5 thinking mode generates <think>...</think> tokens
    # that increase output length and KV-cache lifetime dramatically
    enable_thinking:         bool  = False


def load_vllm_config(
    config_path: str = "configs/vllm_config.yaml",
) -> VLLMConfig:
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model_path = os.getenv(
        "FINETUNED_MODEL_PATH",
        cfg["model"]["path"],
    )

    return VLLMConfig(
        model_path=model_path,
        host=cfg["server"]["host"],
        port=cfg["server"]["port"],
        gpu_memory_utilization=cfg["engine"]["gpu_memory_utilization"],
        max_model_len=cfg["engine"]["max_model_len"],
        max_num_seqs=cfg["engine"]["max_num_seqs"],
        max_num_batched_tokens=cfg["engine"]["max_num_batched_tokens"],
        quantization=cfg["engine"].get("quantization"),
        enable_thinking=cfg["engine"].get("enable_thinking", False),
        temperature=cfg["generation"]["temperature"],
        top_p=cfg["generation"]["top_p"],
        max_tokens=cfg["generation"]["max_tokens"],
    )


def build_vllm_command(cfg: VLLMConfig) -> str:
    """
    Build the vLLM server launch command.
    Useful for documentation and deployment scripts.
    """
    cmd = [
        "python -m vllm.entrypoints.openai.api_server",
        f"--model {cfg.model_path}",
        f"--host {cfg.host}",
        f"--port {cfg.port}",
        f"--gpu-memory-utilization {cfg.gpu_memory_utilization}",
        f"--max-model-len {cfg.max_model_len}",
        f"--max-num-seqs {cfg.max_num_seqs}",
        f"--max-num-batched-tokens {cfg.max_num_batched_tokens}",
        "--enable-lora",
        "--trust-remote-code",
    ]
    if cfg.quantization:
        cmd.append(f"--quantization {cfg.quantization}")

    return " \\\n  ".join(cmd)