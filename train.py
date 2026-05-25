"""
Entry point — run QLoRA fine-tuning.

Usage:
    python train.py
    python train.py --config configs/train_config.yaml

Hardware: A100 40GB recommended
Estimated time: 4-6 hours for 50K samples, 3 epochs
Estimated cost: ~$8-12 on A100 cloud instance
"""
import logging
import argparse
import json
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)

from src.training.train import train


def main():
    parser = argparse.ArgumentParser(
        description="QLoRA fine-tuning — Qwen3.5-9B for writing-help tasks"
    )
    parser.add_argument(
        "--config",
        default="configs/train_config.yaml",
        help="Training config path",
    )
    args = parser.parse_args()

    result = train(args.config)

    # Save training summary
    summary_path = Path(result["output_dir"]) / "training_summary.json"
    with open(summary_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n✅ Training complete")
    print(f"   Adapter  → {result['output_dir']}")
    print(f"   Merged   → {result['merged_dir']}")
    print(f"   Loss     → {result['train_loss']:.4f}")
    print(f"   Runtime  → {result['train_runtime_sec']:.0f}s")
    print(f"   Summary  → {summary_path}\n")


if __name__ == "__main__":
    main()