import logging
import hashlib
from dataclasses import dataclass, field
from datasets import load_dataset, concatenate_datasets, Dataset
from src.utils.llm import get_settings

log = logging.getLogger(__name__)


# ── Raw sample schema ─────────────────────────────────────────────────────────
@dataclass
class RawSample:
    sample_id:   str
    text:        str          # raw resume/JD text
    task_type:   str          # improve_work_history | grammar | summary | cover_letter | skills
    source:      str          # dataset name
    metadata:    dict = field(default_factory=dict)


def _make_id(text: str, source: str) -> str:
    return hashlib.sha256(f"{source}:{text}".encode()).hexdigest()[:16]


def _clean(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\x00", "").replace("\r\n", "\n")
    lines = [" ".join(l.split()) for l in text.split("\n")]
    return "\n".join(lines).strip()


# ── Dataset loaders ───────────────────────────────────────────────────────────

def _load_resume_corpus(max_samples: int = 20000) -> list[RawSample]:
    """
    ahmedheakl/resume-corpus
    Contains real resumes with work history, skills, summary sections.
    Maps to: improve_work_history, improve_summary, improve_skills tasks.
    """
    log.info("[Loader] Loading resume corpus...")
    try:
        ds = load_dataset(
            "ahmedheakl/resume-corpus",
            split="train",
        )
    except Exception as e:
        log.error(f"[Loader] resume-corpus failed: {e}")
        return []

    samples = []
    task_cycle = [
        "improve_work_history",
        "improve_summary",
        "improve_skills",
    ]

    for i, row in enumerate(ds):
        if len(samples) >= max_samples:
            break

        text = _clean(str(row.get("resume", "") or row.get("text", "")))
        if len(text) < 100:
            continue

        # Assign tasks in proportion — work history 40%, summary 30%, skills 30%
        task = task_cycle[i % 3]
        if i % 10 < 4:
            task = "improve_work_history"
        elif i % 10 < 7:
            task = "improve_summary"
        else:
            task = "improve_skills"

        samples.append(RawSample(
            sample_id=_make_id(text, "resume-corpus"),
            text=text,
            task_type=task,
            source="resume-corpus",
            metadata={"row_index": i},
        ))

    log.info(f"[Loader] resume-corpus: {len(samples)} samples")
    return samples


def _load_resume_jd_pairs(max_samples: int = 15000) -> list[RawSample]:
    """
    Loads job description data for cover letter and work history tasks.
    Uses fallback datasets if primary not available.
    """
    log.info("[Loader] Loading JD dataset for cover letter task...")

    datasets_to_try = [
        ("jacob-hugging-face/job-descriptions", "train", "job_description"),
        ("jobquad/resume-job-pairs", "train", "resume"),
    ]

    for dataset_name, split, text_col in datasets_to_try:
        try:
            ds = load_dataset(dataset_name, split=split)
            samples = []

            for i, row in enumerate(ds):
                if len(samples) >= max_samples:
                    break

                text = _clean(str(row.get(text_col, "")))
                if len(text) < 100:
                    continue

                # JD data → cover letter (60%) + work history (40%)
                task = "cover_letter" if i % 5 < 3 else "improve_work_history"

                samples.append(RawSample(
                    sample_id=_make_id(text, dataset_name),
                    text=text,
                    task_type=task,
                    source=dataset_name,
                    metadata={"row_index": i},
                ))

            log.info(f"[Loader] {dataset_name}: {len(samples)} samples")
            return samples

        except Exception as e:
            log.warning(f"[Loader] {dataset_name} failed: {e} — trying next")

    log.warning("[Loader] All JD datasets failed — skipping")
    return []


def _load_grammar_data(max_samples: int = 10000) -> list[RawSample]:
    """
    Loads writing correction data for grammar task.
    Uses jfleg or wi_locness for grammatical error correction.
    """
    log.info("[Loader] Loading grammar dataset...")

    try:
        ds = load_dataset("jfleg", split="validation")
        samples = []

        for i, row in enumerate(ds):
            if len(samples) >= max_samples:
                break

            text = _clean(str(row.get("sentence", "")))
            if len(text) < 20:
                continue

            samples.append(RawSample(
                sample_id=_make_id(text, "jfleg"),
                text=text,
                task_type="grammar_correction",
                source="jfleg",
                metadata={
                    "corrections": row.get("corrections", []),
                    "row_index": i,
                },
            ))

        log.info(f"[Loader] jfleg: {len(samples)} samples")
        return samples

    except Exception as e:
        log.warning(f"[Loader] jfleg failed: {e} — skipping grammar data")
        return []


def load_all_datasets(
    max_total: int = 50000,
    seed: int = 42,
) -> list[RawSample]:
    """
    Load and combine all datasets.

    Task distribution targets (mirrors production volume):
      improve_work_history : 40%
      grammar_correction   : 20%
      improve_summary      : 15%
      cover_letter         : 15%
      improve_skills       : 10%

    Returns deduplicated list of RawSample objects.
    """
    log.info("=" * 50)
    log.info("  LOADING ALL DATASETS")
    log.info("=" * 50)

    # Load each source
    resume_samples  = _load_resume_corpus(max_samples=25000)
    jd_samples      = _load_resume_jd_pairs(max_samples=15000)
    grammar_samples = _load_grammar_data(max_samples=10000)

    all_samples = resume_samples + jd_samples + grammar_samples

    # Deduplicate by sample_id
    seen = set()
    deduped = []
    for s in all_samples:
        if s.sample_id not in seen:
            seen.add(s.sample_id)
            deduped.append(s)

    dupes = len(all_samples) - len(deduped)
    if dupes:
        log.info(f"[Loader] Removed {dupes} duplicates")

    # Cap to max_total
    import random
    random.seed(seed)
    random.shuffle(deduped)
    deduped = deduped[:max_total]

    # Log distribution
    from collections import Counter
    dist = Counter(s.task_type for s in deduped)
    log.info(f"[Loader] Final distribution:")
    for task, count in dist.most_common():
        pct = count / len(deduped) * 100
        log.info(f"  {task:<25} {count:>6} ({pct:.1f}%)")

    log.info(f"[Loader] Total: {len(deduped)} samples")
    return deduped