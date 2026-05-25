import logging
import json
import time
from pathlib import Path
from src.evaluation.judge import ThreeJudgeEvaluator
from src.evaluation.metrics import compute_all_metrics
from src.utils.llm import call_mini, print_token_summary, get_total_cost
from src.data.formatter import TASK_TEMPLATES

log = logging.getLogger(__name__)


# ── Test inputs per task ──────────────────────────────────────────────────────
TEST_INPUTS = {
    "improve_work_history": [
        "Managed a team of engineers to build software products",
        "Responsible for sales and customer service activities",
        "Worked on machine learning projects with Python",
        "Led cross-functional teams to deliver projects on time",
        "Developed and maintained web applications using React",
        "Coordinated with stakeholders to gather requirements",
        "Implemented CI/CD pipelines for deployment automation",
        "Analyzed data to generate business insights and reports",
        "Collaborated with design team to create user interfaces",
        "Optimized database queries to improve system performance",
    ],
    "grammar_correction": [
        "Managed a team of 5 engineer's and deliver projects on-time",
        "Responsible of developing machine learning model's",
        "I were the lead developer whom designed the architecture",
        "Worked close with stakeholders to insure requirements met",
        "Developed web app using react and node and mongoDB",
    ],
    "improve_summary": [
        "I am a software engineer with 5 years of experience working "
        "in various companies doing different things.",
        "Data scientist who does machine learning and data analysis "
        "for business problems.",
    ],
    "cover_letter": [
        "We are looking for a Senior Software Engineer with 5+ years "
        "of experience in Python and cloud technologies.",
        "Join our team as a Data Scientist to build ML models that "
        "drive business decisions at scale.",
    ],
    "improve_skills": [
        "Python, SQL, Excel, Communication, Teamwork",
        "Machine learning, data analysis, programming",
    ],
}


def _generate_model_output(
    model_type: str,
    model_path: str,
    prompt: str,
    max_tokens: int = 512,
) -> str:
    """
    Generate output from a model.

    model_type: "openai" | "local_vllm" | "local_transformers"
    """
    if model_type == "openai":
        return call_mini(
            prompt=prompt,
            temperature=0.0,
            max_tokens=max_tokens,
            call_type="benchmark_gen",
        )

    if model_type == "local_vllm":
        import requests
        response = requests.post(
            f"http://localhost:8000/v1/completions",
            json={
                "model":       model_path,
                "prompt":      prompt,
                "max_tokens":  max_tokens,
                "temperature": 0.0,
            },
            timeout=60,
        )
        return response.json()["choices"][0]["text"]

    if model_type == "local_transformers":
        # Direct inference via transformers — slower but no server needed
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model     = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto"
        )
        inputs  = tokenizer(prompt, return_tensors="pt").to(model.device)
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=0.0,
            do_sample=False,
        )
        return tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )

    raise ValueError(f"Unknown model_type: {model_type}")


def run_benchmark(
    config_path: str = "configs/eval_config.json",
    output_path: str = "results/benchmark.json",
) -> dict:
    """
    Full benchmark — compare base vs fine-tuned vs GPT-4o-mini.

    For each task × each test input:
    1. Generate outputs from all 3 models
    2. Run 3-judge evaluation (J1 + J2 + Boss)
    3. Compute quantitative metrics (ROUGE-L, BERTScore, JSON validity)
    4. Aggregate pass rates per model per task

    This is the evaluation framework used to validate that
    QLoRA fine-tuning pushed pass rate from 70% → 85%+.
    """
    with open(config_path) as f:
        cfg = json.load(f)["evaluation"]

    models   = cfg["models_to_compare"]
    tasks    = cfg["tasks"]
    num_runs = cfg["num_judge_runs"]

    evaluator = ThreeJudgeEvaluator()
    results   = []

    log.info("=" * 60)
    log.info("  BENCHMARK START")
    log.info(f"  Models: {[m['label'] for m in models]}")
    log.info(f"  Tasks:  {tasks}")
    log.info("=" * 60)

    # Use GPT-4o-mini as the reference model (output_a = baseline)
    baseline = next(m for m in models if m["name"] == "gpt4o_mini")
    others   = [m for m in models if m["name"] != "gpt4o_mini"]

    for task in tasks:
        template   = TASK_TEMPLATES.get(task, {})
        instruction = template.get("instruction", task)
        inputs      = TEST_INPUTS.get(task, [])[:cfg["num_test_cases"] // len(tasks)]

        log.info(f"\n[Benchmark] Task: {task} ({len(inputs)} inputs)")

        for input_text in inputs:
            prompt = f"{instruction}\n\nInput:\n{input_text}"

            # Generate baseline output
            try:
                baseline_output = _generate_model_output(
                    model_type=baseline["type"],
                    model_path=baseline.get("model_id", "gpt-4o-mini"),
                    prompt=prompt,
                )
            except Exception as e:
                log.error(f"[Benchmark] Baseline generation failed: {e}")
                continue

            # Compare each other model against baseline
            for model in others:
                try:
                    model_output = _generate_model_output(
                        model_type=model["type"],
                        model_path=model["model_path"],
                        prompt=prompt,
                    )
                except Exception as e:
                    log.error(f"[Benchmark] {model['label']} generation failed: {e}")
                    continue

                # Judge evaluation
                judge_result = evaluator.evaluate_pair(
                    task_type=task,
                    instruction=instruction,
                    output_a=baseline_output,
                    model_a_label=baseline["label"],
                    output_b=model_output,
                    model_b_label=model["label"],
                    num_runs=num_runs,
                )

                # Quantitative metrics
                quant = compute_all_metrics(
                    predictions=[model_output],
                    references=[baseline_output],
                    task_type=task,
                )

                results.append({
                    "task":          task,
                    "input":         input_text[:100],
                    "model":         model["label"],
                    **judge_result,
                    **quant,
                })

                log.info(
                    f"  [{model['label']}] "
                    f"boss_b={judge_result['boss_score_b']:.2f} "
                    f"passed={judge_result['passed_b']} "
                    f"rouge_l={quant['rouge_l']:.3f}"
                )

    # ── Aggregate results ─────────────────────────────────────────────────────
    summary = _aggregate(results, models, tasks)

    # Save
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    output = {
        "summary":    summary,
        "results":    results,
        "total_cost": get_total_cost(),
    }
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    _print_summary(summary)
    print_token_summary()

    log.info(f"[Benchmark] Results saved → {output_path}")
    return summary


def _aggregate(results: list, models: list, tasks: list) -> dict:
    """Aggregate pass rates and scores per model per task."""
    summary = {}

    for model in models:
        if model["name"] == "gpt4o_mini":
            continue

        label = model["label"]
        model_results = [r for r in results if r["model"] == label]

        if not model_results:
            continue

        summary[label] = {
            "overall": {
                "pass_rate":       round(
                    sum(1 for r in model_results if r["passed_b"])
                    / max(1, len(model_results)), 3
                ),
                "avg_boss_score":  round(
                    sum(r["boss_score_b"] for r in model_results)
                    / max(1, len(model_results)), 3
                ),
                "avg_rouge_l":     round(
                    sum(r["rouge_l"] for r in model_results)
                    / max(1, len(model_results)), 3
                ),
                "avg_bert_score":  round(
                    sum(r["bert_score"] for r in model_results)
                    / max(1, len(model_results)), 3
                ),
                "json_validity":   round(
                    sum(r["json_validity"] for r in model_results)
                    / max(1, len(model_results)), 3
                ),
                "n_samples":       len(model_results),
            },
            "by_task": {},
        }

        for task in tasks:
            task_results = [r for r in model_results if r["task"] == task]
            if not task_results:
                continue
            summary[label]["by_task"][task] = {
                "pass_rate": round(
                    sum(1 for r in task_results if r["passed_b"])
                    / max(1, len(task_results)), 3
                ),
                "avg_boss_score": round(
                    sum(r["boss_score_b"] for r in task_results)
                    / max(1, len(task_results)), 3
                ),
                "n_samples": len(task_results),
            }

    return summary


def _print_summary(summary: dict):
    print("\n" + "=" * 65)
    print("  BENCHMARK RESULTS")
    print("=" * 65)
    print(f"  {'Model':<35} {'Pass Rate':>10} {'Boss Score':>12}")
    print(f"  {'-'*57}")
    for model, data in summary.items():
        overall = data["overall"]
        print(
            f"  {model:<35} "
            f"{overall['pass_rate']:>9.1%} "
            f"{overall['avg_boss_score']:>11.3f}/5"
        )
    print("=" * 65)
    print("\n  Per-task breakdown:")
    for model, data in summary.items():
        print(f"\n  {model}:")
        for task, stats in data["by_task"].items():
            bar = "█" * int(stats["pass_rate"] * 20)
            print(
                f"    {task:<30} "
                f"{stats['pass_rate']:>5.1%}  {bar}"
            )
    print("=" * 65 + "\n")