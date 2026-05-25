import logging
import re
import json
from src.data.formatter import FormattedSample

log = logging.getLogger(__name__)


def _is_valid_json_output(output: str) -> bool:
    try:
        json.loads(output)
        return True
    except Exception:
        return False


def _has_min_length(text: str, min_len: int = 50) -> bool:
    return len(text.strip()) >= min_len


def _no_pii(text: str) -> bool:
    """
    Basic PII check — flag samples with phone numbers or emails.
    In production: use a proper PII detector.
    """
    phone = re.search(r"\b\d{10}\b|\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b", text)
    email = re.search(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", text)
    return not (phone or email)


def _no_boilerplate(text: str) -> bool:
    """Filter out samples that are mostly boilerplate."""
    boilerplate_phrases = [
        "page 1 of", "confidential", "template",
        "lorem ipsum", "sample resume", "your name here",
    ]
    text_lower = text.lower()
    matches = sum(1 for p in boilerplate_phrases if p in text_lower)
    return matches == 0


def filter_samples(
    samples: list[FormattedSample],
    min_text_len: int = 50,
) -> list[FormattedSample]:
    """
    Filter low-quality samples before training.

    Checks:
    1. Minimum text length
    2. Valid JSON output format
    3. No PII (emails, phone numbers)
    4. No boilerplate content

    Quality of training data directly determines
    fine-tuning quality — this step is critical.
    """
    log.info(f"[Quality] Filtering {len(samples)} samples...")

    passed = []
    stats = {
        "too_short":       0,
        "invalid_json":    0,
        "pii_detected":    0,
        "boilerplate":     0,
        "passed":          0,
    }

    for sample in samples:
        # Length check
        if not _has_min_length(sample.full_text, min_text_len):
            stats["too_short"] += 1
            continue

        # JSON output validity
        if not _is_valid_json_output(sample.output):
            stats["invalid_json"] += 1
            continue

        # PII check
        if not _no_pii(sample.input_text):
            stats["pii_detected"] += 1
            continue

        # Boilerplate check
        if not _no_boilerplate(sample.input_text):
            stats["boilerplate"] += 1
            continue

        passed.append(sample)
        stats["passed"] += 1

    log.info(f"[Quality] Filter results:")
    for check, count in stats.items():
        log.info(f"  {check:<20} {count:>6}")

    return passed