import logging
import json
from src.utils.llm import call_mini, call_full, parse_json

log = logging.getLogger(__name__)


# ── J1 — Structural judge ─────────────────────────────────────────────────────
J1_RUBRIC_PROMPT = """You are an expert AI evaluator specialising in
structural output validation for resume writing tasks.

Generate structural rubric questions to grade model outputs for this task:

Task: {task_type}
Task Instruction: {instruction}

Rules:
- Generate 3-5 rubric questions covering explicit structural requirements
- Each question answerable with score 1-5 by inspecting output directly
- Cover: format compliance, length constraints, required fields,
  forbidden elements, JSON validity

Return ONLY a JSON array of strings."""

J1_GRADING_PROMPT = """You are a strict structural evaluator for
resume writing task outputs.

Task: {task_type}
Instruction: {instruction}

Output A ({model_a_label}):
{output_a}

Output B ({model_b_label}):
{output_b}

Structural Rubrics:
{rubrics}

Score each output on each rubric (integers 1-5 only):
- 5: Fully meets requirement
- 3: Partially meets it
- 1: Completely fails

Return ONLY valid JSON:
{{
  "output_a": {{
    "scores": {{"<rubric>": <int>, ...}},
    "overall_score": <int>,
    "reasoning": "<explanation>"
  }},
  "output_b": {{
    "scores": {{"<rubric>": <int>, ...}},
    "overall_score": <int>,
    "reasoning": "<explanation>"
  }}
}}"""


# ── J2 — Qualitative judge ────────────────────────────────────────────────────
J2_RUBRIC_PROMPT = """You are a Lead AI Quality Architect for
resume writing tasks.

Generate qualitative rubric questions for outputs from this task:

Task: {task_type}
Instruction: {instruction}

Focus on aspects Python tests CANNOT detect:
- Linguistic excellence and professional tone
- Contextual fidelity — does output stay on task?
- Natural, human-sounding language
- Resume-appropriate style and vocabulary

Max 5 questions. Return ONLY a JSON array of strings."""

J2_GRADING_PROMPT = """You are an Elite AI Quality Auditor for
resume writing tasks.

Task: {task_type}
Instruction: {instruction}

Qualitative Rubrics: {rubrics}

Output A ({model_a_label}):
{output_a}

Output B ({model_b_label}):
{output_b}

Score each output on each rubric (integers 1-5):
- 5: Exceptional — flawless quality
- 4: Strong — meets all criteria
- 3: Mediocre — functional but flawed
- 2: Poor — significant failures
- 1: Fail — misses the mark entirely

Return ONLY valid JSON:
{{
  "output_a": {{
    "scores": {{"<rubric>": <int>, ...}},
    "overall_score": <int>,
    "reasoning": "<explanation>"
  }},
  "output_b": {{
    "scores": {{"<rubric>": <int>, ...}},
    "overall_score": <int>,
    "reasoning": "<explanation>"
  }}
}}"""


# ── Boss ──────────────────────────────────────────────────────────────────────
BOSS_PROMPT = """You are the final evaluation authority for
a resume writing LLM comparison.

Task: {task_type}
Instruction: {instruction}

Output A ({model_a_label}):
{output_a}

Output B ({model_b_label}):
{output_b}

Judge 1 (Structural):
  A: {j1_score_a:.2f}/5 — {j1_reasoning_a}
  B: {j1_score_b:.2f}/5 — {j1_reasoning_b}

Judge 2 (Qualitative):
  A: {j2_score_a:.2f}/5 — {j2_reasoning_a}
  B: {j2_score_b:.2f}/5 — {j2_reasoning_b}

Synthesise J1+J2 with expert weighting for this task type.
Score each output independently on its own merit (float 1.0-5.0).
Do NOT declare a winner.

Return ONLY valid JSON:
{{
  "final_score_a": <float>,
  "reasoning_a":   "<explanation>",
  "final_score_b": <float>,
  "reasoning_b":   "<explanation>",
  "confidence":    "<high|medium|low>"
}}"""


class ThreeJudgeEvaluator:
    """
    3-judge evaluation framework.
    Same framework used across all three portfolio projects.
    J1 (structural) + J2 (qualitative) + Boss (synthesiser).
    Boss score ≥ 4.0 = PASS.
    """

    def __init__(self):
        self._j1_rubric_cache: dict[str, list[str]] = {}
        self._j2_rubric_cache: dict[str, list[str]] = {}

    def _get_j1_rubrics(self, task_type: str, instruction: str) -> list[str]:
        if task_type in self._j1_rubric_cache:
            return self._j1_rubric_cache[task_type]
        raw = call_mini(
            J1_RUBRIC_PROMPT.format(
                task_type=task_type,
                instruction=instruction[:300],
            ),
            temperature=0.0,
            max_tokens=600,
            call_type="j1_rubric",
        )
        rubrics = parse_json(raw)
        self._j1_rubric_cache[task_type] = rubrics
        return rubrics

    def _get_j2_rubrics(self, task_type: str, instruction: str) -> list[str]:
        if task_type in self._j2_rubric_cache:
            return self._j2_rubric_cache[task_type]
        raw = call_mini(
            J2_RUBRIC_PROMPT.format(
                task_type=task_type,
                instruction=instruction[:300],
            ),
            temperature=0.0,
            max_tokens=600,
            call_type="j2_rubric",
        )
        rubrics = parse_json(raw)
        self._j2_rubric_cache[task_type] = rubrics
        return rubrics

    def evaluate_pair(
        self,
        task_type: str,
        instruction: str,
        output_a: str,
        model_a_label: str,
        output_b: str,
        model_b_label: str,
        num_runs: int = 3,
    ) -> dict:
        """
        Run 3-judge evaluation for one output pair.
        Averages across num_runs for stability.
        Returns per-judge scores and boss final score.
        """
        j1_rubrics = self._get_j1_rubrics(task_type, instruction)
        j2_rubrics = self._get_j2_rubrics(task_type, instruction)

        j1_scores_a, j1_scores_b = [], []
        j2_scores_a, j2_scores_b = [], []
        boss_scores_a, boss_scores_b = [], []

        for run in range(num_runs):
            # J1
            try:
                r = parse_json(call_mini(
                    J1_GRADING_PROMPT.format(
                        task_type=task_type,
                        instruction=instruction[:300],
                        output_a=output_a, model_a_label=model_a_label,
                        output_b=output_b, model_b_label=model_b_label,
                        rubrics=json.dumps(j1_rubrics),
                    ),
                    temperature=0.0, max_tokens=1000,
                    call_type=f"j1_grade_run{run}",
                ))
                j1_scores_a.append(float(r["output_a"]["overall_score"]))
                j1_scores_b.append(float(r["output_b"]["overall_score"]))
                j1_r_a = r["output_a"].get("reasoning", "")
                j1_r_b = r["output_b"].get("reasoning", "")
            except Exception as e:
                log.warning(f"[Judge] J1 run {run} failed: {e}")
                j1_scores_a.append(1.0)
                j1_scores_b.append(1.0)
                j1_r_a = j1_r_b = ""

            # J2
            try:
                r = parse_json(call_mini(
                    J2_GRADING_PROMPT.format(
                        task_type=task_type,
                        instruction=instruction[:300],
                        output_a=output_a, model_a_label=model_a_label,
                        output_b=output_b, model_b_label=model_b_label,
                        rubrics=json.dumps(j2_rubrics),
                    ),
                    temperature=0.2, max_tokens=1500,
                    call_type=f"j2_grade_run{run}",
                ))
                j2_scores_a.append(float(r["output_a"]["overall_score"]))
                j2_scores_b.append(float(r["output_b"]["overall_score"]))
                j2_r_a = r["output_a"].get("reasoning", "")
                j2_r_b = r["output_b"].get("reasoning", "")
            except Exception as e:
                log.warning(f"[Judge] J2 run {run} failed: {e}")
                j2_scores_a.append(1.0)
                j2_scores_b.append(1.0)
                j2_r_a = j2_r_b = ""

            # Boss
            try:
                r = parse_json(call_full(
                    BOSS_PROMPT.format(
                        task_type=task_type,
                        instruction=instruction[:300],
                        output_a=output_a, model_a_label=model_a_label,
                        output_b=output_b, model_b_label=model_b_label,
                        j1_score_a=j1_scores_a[-1],
                        j1_reasoning_a=j1_r_a,
                        j1_score_b=j1_scores_b[-1],
                        j1_reasoning_b=j1_r_b,
                        j2_score_a=j2_scores_a[-1],
                        j2_reasoning_a=j2_r_a,
                        j2_score_b=j2_scores_b[-1],
                        j2_reasoning_b=j2_r_b,
                    ),
                    temperature=0.3, max_tokens=800,
                    call_type=f"boss_run{run}",
                ))
                boss_scores_a.append(float(r["final_score_a"]))
                boss_scores_b.append(float(r["final_score_b"]))
            except Exception as e:
                log.warning(f"[Judge] Boss run {run} failed: {e}")
                boss_scores_a.append(1.0)
                boss_scores_b.append(1.0)

        def avg(lst): return round(sum(lst) / max(1, len(lst)), 3)

        return {
            "model_a":        model_a_label,
            "model_b":        model_b_label,
            "j1_score_a":     avg(j1_scores_a),
            "j1_score_b":     avg(j1_scores_b),
            "j2_score_a":     avg(j2_scores_a),
            "j2_score_b":     avg(j2_scores_b),
            "boss_score_a":   avg(boss_scores_a),
            "boss_score_b":   avg(boss_scores_b),
            "passed_a":       avg(boss_scores_a) >= 4.0,
            "passed_b":       avg(boss_scores_b) >= 4.0,
        }