import logging
import json
import re
import numpy as np
from rouge_score import rouge_scorer

log = logging.getLogger(__name__)


def compute_rouge_l(predictions: list[str], references: list[str]) -> float:
    """ROUGE-L F1 score across all pairs."""
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = []
    for pred, ref in zip(predictions, references):
        score = scorer.score(ref, pred)
        scores.append(score["rougeL"].fmeasure)
    return round(float(np.mean(scores)), 4) if scores else 0.0


def compute_bert_score(
    predictions: list[str],
    references: list[str],
) -> float:
    """BERTScore F1 — semantic similarity beyond surface form."""
    try:
        from bert_score import score as bert_score_fn
        P, R, F = bert_score_fn(
            predictions, references,
            lang="en",
            verbose=False,
        )
        return round(float(F.mean()), 4)
    except Exception as e:
        log.warning(f"[Metrics] BERTScore failed: {e} — returning 0.0")
        return 0.0


def compute_json_validity(outputs: list[str]) -> float:
    """Percentage of outputs that are valid JSON."""
    valid = 0
    for output in outputs:
        try:
            json.loads(output)
            valid += 1
        except Exception:
            pass
    return round(valid / max(1, len(outputs)), 4)


def compute_length_compliance(
    outputs: list[str],
    task_type: str,
) -> float:
    """
    Check if outputs comply with length constraints.
    For improve_work_history: each sentence must be 8-13 words.
    """
    if task_type != "improve_work_history":
        return 1.0

    compliant = 0
    for output in outputs:
        try:
            data = json.loads(output)
            sentences = data.get("ImprovedTTC", [])
            if not sentences:
                continue
            all_ok = all(
                8 <= len(s.split()) <= 13
                for s in sentences
            )
            if all_ok:
                compliant += 1
        except Exception:
            pass

    return round(compliant / max(1, len(outputs)), 4)


def compute_all_metrics(
    predictions: list[str],
    references: list[str],
    task_type: str = "improve_work_history",
) -> dict:
    """Compute all quantitative metrics for a set of predictions."""
    return {
        "rouge_l":          compute_rouge_l(predictions, references),
        "bert_score":       compute_bert_score(predictions, references),
        "json_validity":    compute_json_validity(predictions),
        "length_compliance": compute_length_compliance(predictions, task_type),
    }