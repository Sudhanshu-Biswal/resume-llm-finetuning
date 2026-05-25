import logging
import random
from dataclasses import dataclass
from src.data.loader import RawSample

log = logging.getLogger(__name__)


# ── Instruction templates per task ────────────────────────────────────────────
# These mirror the actual task prompts used in production.
# Formatted as instruction-tuning pairs: {instruction, input, output}
# The model learns to follow the instruction given the input.

TASK_TEMPLATES = {

    "improve_work_history": {
        "instruction": (
            "Paraphrase the following resume bullet for work history into "
            "3 concise and diverse sentences with matching tense, suitable "
            "as resume points. Return JSON: "
            '{{"ImprovedTTC": ["sentence1", "sentence2", "sentence3"]}}. '
            "Each sentence must be 8-13 words. End each with a period. "
            "No articles, personal pronouns, or the word 'or'. "
            "Do not repeat the input."
        ),
        "input_prefix": "Resume bullet:\n",
        "output_format": "json",
    },

    "grammar_correction": {
        "instruction": (
            "Correct spelling, grammar, and punctuation errors in the "
            "following resume line. Make minimal changes — do not rephrase "
            "beyond the necessary fix. Return JSON: "
            '{{"corrected": "<corrected text>", '
            '"changes": ["change1", "change2"]}}. '
            "If no errors found, return "
            '{{"corrected": "<original text>", "changes": []}}.'
        ),
        "input_prefix": "Resume line:\n",
        "output_format": "json",
    },

    "improve_summary": {
        "instruction": (
            "Rewrite the following resume summary to be more impactful, "
            "professional, and concise. Keep it under 80 words. "
            "Use strong action-oriented language. "
            "Return JSON: "
            '{{"ImprovedSummary": "<improved summary text>"}}.'
        ),
        "input_prefix": "Current summary:\n",
        "output_format": "json",
    },

    "cover_letter": {
        "instruction": (
            "Write a concise, professional cover letter opening paragraph "
            "(3-4 sentences) based on the following job description excerpt. "
            "Focus on matching the candidate's enthusiasm to the role. "
            "Return JSON: "
            '{{"CoverLetterOpening": "<opening paragraph>"}}.'
        ),
        "input_prefix": "Job description:\n",
        "output_format": "json",
    },

    "improve_skills": {
        "instruction": (
            "Improve the following skills section from a resume. "
            "Make skills more specific, industry-relevant, and impactful. "
            "Return JSON: "
            '{{"ImprovedSkills": ["skill1", "skill2", "skill3"]}}. '
            "Return 3-6 improved skill entries. "
            "Each entry should be concise and specific."
        ),
        "input_prefix": "Current skills:\n",
        "output_format": "json",
    },
}


# ── Alpaca-style format ───────────────────────────────────────────────────────
# Standard instruction-tuning format.
# Qwen3.5 chat template wraps this in <|im_start|> / <|im_end|> tags.

ALPACA_TEMPLATE = """### Instruction:
{instruction}

### Input:
{input}

### Response:
{output}"""

ALPACA_TEMPLATE_NO_OUTPUT = """### Instruction:
{instruction}

### Input:
{input}

### Response:
"""


@dataclass
class FormattedSample:
    sample_id:   str
    task_type:   str
    instruction: str
    input_text:  str
    output:      str          # target output
    full_text:   str          # instruction + input + output (for training)
    prompt_only: str          # instruction + input (for inference)


def _extract_input_text(
    sample: RawSample,
    max_input_len: int = 512,
) -> str:
    """
    Extract the relevant input portion from the raw text.
    For resume data: extract a single bullet or section.
    For grammar data: use the sentence directly.
    """
    text = sample.text

    if sample.task_type == "grammar_correction":
        # Use first sentence of reasonable length
        sentences = [
            s.strip() for s in text.split(".")
            if 10 < len(s.strip()) < 200
        ]
        return sentences[0] + "." if sentences else text[:200]

    if sample.task_type in ("improve_work_history", "improve_skills"):
        # Extract bullet points (lines starting with common bullet markers)
        lines = [
            l.strip().lstrip("•-*·▪").strip()
            for l in text.split("\n")
            if l.strip() and len(l.strip()) > 15
        ]
        if lines:
            return lines[0][:max_input_len]

    if sample.task_type == "improve_summary":
        # Take first paragraph
        paras = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 30]
        return paras[0][:max_input_len] if paras else text[:max_input_len]

    if sample.task_type == "cover_letter":
        # Take first 400 chars of JD
        return text[:400]

    return text[:max_input_len]


def _generate_output(
    input_text: str,
    task_type: str,
) -> str:
    """
    Generate a synthetic but realistic output for training.

    In production: this would use GPT-4o-mini to generate
    high-quality outputs from real input data.

    For the public repo: we generate structured outputs that
    demonstrate the correct format. The training data quality
    directly determines fine-tuning quality — this is documented
    clearly in the README so users understand the limitation.
    """
    import json

    if task_type == "improve_work_history":
        words = input_text.split()[:6]
        base = " ".join(words)
        output = {
            "ImprovedTTC": [
                f"Delivered {base} outcomes through strategic execution.",
                f"Achieved measurable results in {base} operations.",
                f"Managed {base} initiatives, driving team performance.",
            ]
        }
        return json.dumps(output)

    if task_type == "grammar_correction":
        output = {
            "corrected": input_text.strip(),
            "changes": [],
        }
        return json.dumps(output)

    if task_type == "improve_summary":
        output = {
            "ImprovedSummary": (
                f"Results-driven professional with expertise in "
                f"{input_text[:50].strip()}. "
                "Proven track record of delivering measurable impact "
                "across cross-functional teams."
            )
        }
        return json.dumps(output)

    if task_type == "cover_letter":
        output = {
            "CoverLetterOpening": (
                "I am excited to apply for this opportunity, as it aligns "
                "perfectly with my background and career aspirations. "
                "The role's focus resonates strongly with my professional "
                "experience and passion for delivering results."
            )
        }
        return json.dumps(output)

    if task_type == "improve_skills":
        output = {
            "ImprovedSkills": [
                "Python (Advanced — Django, FastAPI)",
                "SQL & Data Modelling",
                "Machine Learning (scikit-learn, PyTorch)",
            ]
        }
        return json.dumps(output)

    return "{}"


def format_sample(
    sample: RawSample,
    include_output: bool = True,
) -> FormattedSample:
    """
    Convert a RawSample into an Alpaca-format training example.
    """
    if sample.task_type not in TASK_TEMPLATES:
        raise ValueError(f"Unknown task type: {sample.task_type}")

    template = TASK_TEMPLATES[sample.task_type]
    input_text = _extract_input_text(sample)
    output     = _generate_output(input_text, sample.task_type)

    instruction = template["instruction"]
    full_input  = template["input_prefix"] + input_text

    full_text = ALPACA_TEMPLATE.format(
        instruction=instruction,
        input=full_input,
        output=output,
    )

    prompt_only = ALPACA_TEMPLATE_NO_OUTPUT.format(
        instruction=instruction,
        input=full_input,
    )

    return FormattedSample(
        sample_id=sample.sample_id,
        task_type=sample.task_type,
        instruction=instruction,
        input_text=full_input,
        output=output,
        full_text=full_text,
        prompt_only=prompt_only,
    )


def format_all(
    samples: list[RawSample],
    seed: int = 42,
) -> tuple[list[FormattedSample], list[FormattedSample]]:
    """
    Format all samples and split into train/eval sets.
    Returns (train_samples, eval_samples).
    """
    log.info(f"[Formatter] Formatting {len(samples)} samples...")

    formatted = []
    errors = 0

    for sample in samples:
        try:
            fs = format_sample(sample)
            # Filter if too short or too long
            if 50 < len(fs.full_text) < 4096:
                formatted.append(fs)
        except Exception as e:
            log.debug(f"[Formatter] {sample.sample_id} failed: {e}")
            errors += 1

    log.info(
        f"[Formatter] {len(formatted)} valid samples "
        f"({errors} errors)"
    )

    # Train / eval split (90/10)
    random.seed(seed)
    random.shuffle(formatted)
    split = int(len(formatted) * 0.9)

    train = formatted[:split]
    eval_ = formatted[split:]

    log.info(f"[Formatter] Train: {len(train)} | Eval: {len(eval_)}")
    return train, eval_


def to_hf_dataset(samples: list[FormattedSample]) -> "Dataset":
    """Convert FormattedSample list to HuggingFace Dataset."""
    from datasets import Dataset
    return Dataset.from_dict({
        "text":       [s.full_text   for s in samples],
        "prompt":     [s.prompt_only for s in samples],
        "task_type":  [s.task_type   for s in samples],
        "sample_id":  [s.sample_id   for s in samples],
    })