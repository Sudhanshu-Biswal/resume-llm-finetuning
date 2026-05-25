"""
Entry point — run benchmark evaluation.

Compares:
  - Base Qwen3.5-9B (no fine-tuning)
  - Fine-tuned Qwen3.5-9B (QLoRA)
  - GPT-4o-mini (baseline)

Using the 3-judge evaluation framework:
  J1 (structural) + J2 (qualitative) + Boss (synthesiser)
  Pass threshold: Boss score >= 4.0/5

Usage:
    python evaluate.py
    python evaluate.py --config configs/eval_config.json
    python evaluate.py --output results/my_eval.json
"""
import logging
import argparse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)

from src.evaluation.benchmark import run_benchmark


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark — base vs fine-tuned vs GPT-4o-mini"
    )
    parser.add_argument(
        "--config",
        default="configs/eval_config.json",
    )
    parser.add_argument(
        "--output",
        default="results/benchmark.json",
    )
    args = parser.parse_args()

    summary = run_benchmark(
        config_path=args.config,
        output_path=args.output,
    )

    print(f"\n✅ Evaluation complete → {args.output}\n")


if __name__ == "__main__":
    main()