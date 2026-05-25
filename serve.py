"""
Entry point — start vLLM server then FastAPI wrapper.

Two-step process:
  Step 1: Start vLLM engine (serves the fine-tuned model)
  Step 2: Start FastAPI wrapper (adds task routing + context pooling)

Usage:
    # Start vLLM engine first (in one terminal)
    python serve.py --vllm-only

    # Start FastAPI wrapper (in another terminal)
    python serve.py --api-only

    # Print vLLM launch command only
    python serve.py --print-command
"""
import logging
import argparse
import os
import subprocess
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
)
log = logging.getLogger(__name__)

from src.serving.vllm_config import load_vllm_config, build_vllm_command


def start_vllm(cfg):
    """Launch vLLM OpenAI-compatible server."""
    cmd = [
        sys.executable, "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",                  cfg.model_path,
        "--host",                   cfg.host,
        "--port",                   str(cfg.port),
        "--gpu-memory-utilization", str(cfg.gpu_memory_utilization),
        "--max-model-len",          str(cfg.max_model_len),
        "--max-num-seqs",           str(cfg.max_num_seqs),
        "--max-num-batched-tokens", str(cfg.max_num_batched_tokens),
        "--trust-remote-code",
        "--enable-lora",
    ]

    if cfg.quantization:
        cmd += ["--quantization", cfg.quantization]

    log.info(f"[vLLM] Launching server on {cfg.host}:{cfg.port}")
    log.info(f"[vLLM] Model: {cfg.model_path}")
    log.info(f"[vLLM] GPU utilization: {cfg.gpu_memory_utilization}")
    log.info(f"[vLLM] Thinking mode: DISABLED")

    subprocess.run(cmd)


def start_api():
    """Launch FastAPI wrapper."""
    import uvicorn
    log.info("[API] Starting FastAPI wrapper on port 8080")
    uvicorn.run(
        "src.serving.server:app",
        host="0.0.0.0",
        port=8080,
        reload=False,
    )


def main():
    parser = argparse.ArgumentParser(description="Serve fine-tuned Qwen3.5-9B")
    parser.add_argument("--config",        default="configs/vllm_config.yaml")
    parser.add_argument("--vllm-only",     action="store_true")
    parser.add_argument("--api-only",      action="store_true")
    parser.add_argument("--print-command", action="store_true")
    args = parser.parse_args()

    cfg = load_vllm_config(args.config)

    if args.print_command:
        print("\nvLLM launch command:\n")
        print(build_vllm_command(cfg))
        print()
        return

    if args.vllm_only:
        start_vllm(cfg)
        return

    if args.api_only:
        start_api()
        return

    # Default: print instructions
    print("\n" + "=" * 60)
    print("  HOW TO RUN")
    print("=" * 60)
    print("\nStep 1 — Start vLLM engine (terminal 1):")
    print("  python serve.py --vllm-only")
    print("\nStep 2 — Start FastAPI wrapper (terminal 2):")
    print("  python serve.py --api-only")
    print("\nOr print the raw vLLM command:")
    print("  python serve.py --print-command")
    print("\nAPI docs: http://localhost:8080/docs")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()