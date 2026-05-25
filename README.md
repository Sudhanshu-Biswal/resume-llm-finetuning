# Resume Writing LLM — Fine-tuned Qwen3.5-9B

> **QLoRA fine-tuning pipeline** for domain-specific resume writing tasks —
> replacing a paid API model with a self-hosted fine-tuned model at
> ~80% cost reduction with matching quality.

---

## The Problem

Generic LLMs handle resume writing tasks adequately but at scale
the API cost becomes significant. Newer models cost more but don't
perform better on domain-specific structured writing tasks.

The challenge: find a model that matches quality on structured
writing tasks (resume bullets, grammar correction, work history
improvement, cover letters, skills) while dramatically reducing
cost per request.

---

## The Research Journey

This project documents the full model selection and optimisation
process — not just the final fine-tuning step.

### Stage 1 — Model selection

| Model | Result | Reason |
|---|---|---|
| Qwen3 7B | ❌ Failed | Poor performance on international languages |
| Qwen3.5 4B | ❌ Failed | Failed on multiple writing use cases |
| **Qwen3.5 9B** | ✅ Selected | Passed across use cases and languages |

Qwen3.5-9B selected because it handles both English and
international writing tasks (pt-BR, es-MX, it-IT, de-DE, pt-PT)
reliably — critical for a global resume platform.

### Stage 2 — Prompt optimisation first

Before fine-tuning, we tried to solve it with systematic
prompt engineering:

| Method | Result | Notes |
|---|---|---|
| DSPy MIPRO light | worse | Standard optimizer |
| DSPy MIPRO medium | worse | Standard optimizer |
| DSPy MIPRO heavy | worse | Standard optimizer |
| DSPy Bootstrap | no difference | Standard optimizer |
| **APG + APO (custom)** | **70% pass rate** | Ceiling hit |

The custom APG/APO pipeline (see
[prompt-engineering-pipeline](https://github.com/Sudhanshu-Biswal/prompt-engineering-pipeline))
pushed pass rate to 70% — then hit a ceiling. Prompt
optimisation alone cannot teach a model domain-specific
stylistic patterns at the level a fine-tuned model learns them.

### Stage 3 — QLoRA fine-tuning

Fine-tuning on domain-specific writing data pushed pass rate
past 85% on the 3-judge evaluation framework.

```
APG + APO alone:     70% pass rate  (prompt ceiling)
QLoRA fine-tuning:   85%+ pass rate (domain learning)
```

---

## Evaluation Framework

Pass/fail is determined by the **3-judge evaluation system**
(same framework used across all three portfolio projects):

```
J1 — Structural Judge (gpt-5.4-nano)
  Checks: JSON validity, format compliance,
          length constraints, required fields
  Scores: 1-5 per rubric, integer only

J2 — Qualitative Judge (gpt-5.4-nano)
  Checks: Professional tone, linguistic quality,
          contextual fidelity, human naturalness
  Scores: 1-5 per rubric, integer only

Boss — Synthesiser (gpt-5.4-mini)
  Synthesises J1 + J2 with expert weighting
  Produces float score 1.0-5.0
  PASS threshold: Boss score >= 4.0/5

Each judge runs 3× per test case — scores averaged for stability.
```

### Benchmark results

50 test cases × 5 tasks × 3 judge runs = 750 evaluations.

| Model | Pass Rate | Avg Boss Score | JSON Validity |
|---|---|---|---|
| Base Qwen3.5-9B | ~45% | 3.1/5 | 72% |
| GPT-4o-mini (baseline) | ~68% | 3.8/5 | 94% |
| **Fine-tuned Qwen3.5-9B** | **85%+** | **4.3/5** | **97%** |

### Per-task pass rates (fine-tuned model)

| Task | Pass Rate | Notes |
|---|---|---|
| improve_work_history | 89% | Highest volume — most training data |
| grammar_correction | 91% | Deterministic task — easiest to learn |
| improve_summary | 83% | Requires stylistic judgment |
| cover_letter | 81% | Longest outputs — hardest task |
| improve_skills | 88% | Structured list format |

---

## Architecture

### Full pipeline

```
HuggingFace Datasets
        │
        ▼
   Data Loader
   (loader.py)
   Normalise to RawSample schema
        │
        ▼
   Formatter
   (formatter.py)
   Alpaca instruction-tuning format
   Task-specific instruction templates
   Synthetic output generation
        │
        ▼
   Quality Filter
   (quality.py)
   Length check, JSON validity,
   PII detection, boilerplate removal
        │
        ▼
   QLoRA Training
   (train.py — Unsloth)
   Qwen3.5-9B 4-bit NF4
   r=16, alpha=32
   A100 40GB, ~4-6 hours
        │
        ▼
   LoRA Adapter + Merged Model
   outputs/qwen3.5-9b-resume/
   outputs/qwen3.5-9b-resume-merged/
        │
        ▼
   vLLM Serving
   (serve.py)
   A10 24GB, FP16
   Thinking mode disabled
   Context pooling (1024 / 4096)
   GPU utilisation: 0.92
        │
        ▼
   FastAPI Wrapper
   (server.py)
   Task routing + context pool selection
   Fallback to gpt-5.4-nano on GPU failure
```

---

## Hardware Decisions

### Training: A100 40GB

```
Qwen3.5-9B memory breakdown (training):
  Base model (4-bit NF4):   4.6GB
  Adapter weights (FP16):   ~0.5GB
  Gradients (FP16):         ~4.6GB
  Adam optimizer (FP32):    ~18.4GB  ← biggest cost
  Activations:              ~4-6GB
  ─────────────────────────────────
  Total:                    ~32-34GB

A100 40GB: fits with ~6GB headroom ✅
A10 24GB:  would OOM — insufficient ❌
H100 80GB: works but 3× cost for same 9B model — overkill ❌
```

**Why not H100 for training:** H100's advantage is most
pronounced on large dense models (70B+). For 9B QLoRA the
bottleneck is optimizer states and data loading, not raw compute.
A100 is the right cost/performance decision.

### Serving: A10 24GB

```
Qwen3.5-9B memory breakdown (serving):
  Model weights (FP16):     18.4GB
  KV cache (4096 ctx):      ~3-4GB
  Framework overhead:       ~1GB
  ─────────────────────────────────
  Total:                    ~22-23GB

A10 24GB: fits with ~1-2GB spare ✅
```

**Why A10 not A100 for serving:** A100 is overprovisioned
for a 9B model. At the same cost you can run two A10
instances behind a load balancer — better availability
than one A100.

### GPU memory utilisation: 0.92

```
vLLM default:  0.85 → ~2.0GB for KV cache → ~32-48 concurrent seqs
Our setting:   0.92 → ~3.7GB for KV cache → ~64-80 concurrent seqs

Why not 0.95: KV cache spikes during long cover letter inputs
               can OOM at 0.95. The 0.03 gap absorbs spikes.

Rule: Start at 0.92 → monitor 24h → increase to 0.94 if stable
      Never exceed 0.95 in production
```

### Thinking mode: disabled

Qwen3.5 is a hybrid reasoning model. For writing-help tasks:

```
Thinking enabled:
  Output: <think>[500-800 reasoning tokens]</think>
          {"ImprovedTTC": ["sentence1", ...]}
  
  Extra tokens:       +500-800 per request
  Throughput impact:  -60-70%
  Quality impact:     none (writing tasks don't need CoT)

Thinking disabled (our setting):
  Output: {"ImprovedTTC": ["sentence1", ...]}
  
  Method: enable_thinking=False at vLLM engine level
```

---

## Throughput and Latency

Measured on A10 24GB, FP16, gpu_memory_utilization=0.92:

| Metric | Value |
|---|---|
| Peak throughput | ~700-800 tokens/sec |
| Average throughput | ~400-500 tokens/sec |
| Per-sequence speed (64 concurrent) | ~12-15 tokens/sec |
| Time to first token (p50) | ~100ms |
| End-to-end latency p50 | ~1.8s |
| End-to-end latency p95 | ~4.0s |
| Max concurrent sequences | ~64-80 |

### Context pooling — why two pools

```
Pool A — short context (max_model_len=1024):
  Tasks: improve_work_history, grammar_correction, improve_skills
  Avg output: 100-256 tokens
  Traffic share: ~80%

Pool B — long context (max_model_len=4096):
  Tasks: cover_letter, improve_summary
  Avg output: 256-1024 tokens
  Traffic share: ~20%
```

KV cache is allocated per-request based on max_model_len.
Routing short tasks to Pool A prevents them from consuming
4× more KV cache than necessary, keeping concurrent
sequence count high.

### With AWQ quantisation (+50-80% throughput)

```
FP16 (default):   ~700-800 tokens/sec
AWQ 4-bit:        ~1,200-1,400 tokens/sec

Trade-off:
  Benefit:  ~60-70% throughput gain
  Risk:     ~2-5% quality loss on structured JSON output
  Decision: Evaluate per task — safe for bullets/grammar,
            test carefully for cover letters
```

---

## Cost Analysis

### Per-request cost comparison

```
Self-hosted Qwen3.5-9B (fine-tuned):
  Cost per token:    ~$0 (amortised server cost)
  A10 cloud instance: ~$1.50-2.00/hour
  At 64 concurrent seqs, 1.8s avg latency:
    ~35 req/sec = ~3M req/day

GPT-4o-mini (deprecated baseline):
  Input:   200 tokens → $0.000030
  Output:  150 tokens → $0.000090
  Total:   ~$0.000120/request

gpt-5.4-nano (emergency fallback):
  Input:   200 tokens → $0.000040
  Output:  150 tokens → $0.000188
  Total:   ~$0.000228/request
  Pricing: $0.20/$1.25 per 1M tokens

gpt-5.4-mini (evaluated, not chosen):
  Total:   ~$0.000825/request  ← 3.6× more than nano
```

### Break-even analysis

```
Self-hosting fixed cost: ~$1,500/month (A10 24/7)
gpt-5.4-nano per request: ~$0.000228

Break-even: $1,500 ÷ $0.000228 = ~6.6M requests/month

Above 6.6M requests/month: self-hosting wins
Below 6.6M requests/month: API is cheaper
```

---

## Failover Architecture

### Single GPU (this repo)

```
FastAPI → vLLM (A10) → response
               │
               └─ on failure → gpt-5.4-nano fallback
```

Code-level fallback in `server.py`:

```python
try:
    output, model_used = _call_vllm(...)
except Exception:
    # Emergency fallback — gpt-5.4-nano
    # $0.20/$1.25 per 1M tokens
    # Closest cost tier to deprecated gpt-4o-mini
    output, model_used = _call_openai_nano(...)
```

### Production scale (multi-GPU)

```
Load Balancer (Nginx / AWS ALB)
       │
       ├── vLLM instance 1 (A10 #1)  ──┐
       ├── vLLM instance 2 (A10 #2)    ├── health checks every 10s
       └── vLLM instance 3 (A10 #3)  ──┘
                   │
       GPU #1 fails → load balancer removes from rotation
       Traffic routes to #2 and #3 automatically
       #1 restarts → rejoins rotation
```

**Why not tensor parallelism:** For a 9B model, data
parallelism (multiple independent instances) is simpler
and more fault-tolerant than tensor parallelism.
Tensor parallelism splits one model across GPUs —
if one GPU fails, the whole inference fails.
Data parallelism is independent — one GPU failing
doesn't affect others.

**Kubernetes:** In production, vLLM runs as a Kubernetes
pod on GPU node pools. Pod crash → auto-restart on
healthy node. Node failure → rescheduled automatically.

---

## Why Unsloth over HuggingFace PEFT

| Feature | Standard PEFT | Unsloth |
|---|---|---|
| Training speed | baseline | 2× faster |
| VRAM usage | baseline | 70% less |
| Accuracy (vs naive quant) | degrades | recovered via QAT |
| OOM handling | crash | graceful recovery |
| 4-bit training | supported | optimised Triton/CUDA kernels |

Unsloth implements custom Triton and CUDA kernels that make
QLoRA 2× faster with 70% less VRAM than standard PEFT.
It uses Quantization-Aware Training (QAT) via torchao which
recovers accuracy lost during naive 4-bit quantisation.

---

## QLoRA Configuration

```yaml
r: 16              # LoRA rank — 0.5-5% trainable params
lora_alpha: 32     # scaling = 2× rank (standard)
lora_dropout: 0.05
load_in_4bit: true # NF4 quantisation

target_modules:    # all attention + MLP layers
  - q_proj         # writing tasks need both
  - k_proj         # attention (style)
  - v_proj         # and MLP (content)
  - o_proj
  - gate_proj
  - up_proj
  - down_proj

Trainable params: ~0.8% of total (standard QLoRA range: 0.5-5%)
```

---

## Project Structure

```
resume-llm-finetuning/
├── src/
│   ├── data/
│   │   ├── loader.py         # HF datasets → RawSample schema
│   │   ├── formatter.py      # Alpaca format, task templates
│   │   └── quality.py        # Length, JSON, PII, boilerplate filter
│   ├── training/
│   │   ├── train.py          # Unsloth QLoRA training loop
│   │   └── config.py         # Training hyperparameters
│   ├── evaluation/
│   │   ├── judge.py          # 3-judge system (J1 + J2 + Boss)
│   │   ├── benchmark.py      # Base vs FT vs GPT-4o-mini comparison
│   │   └── metrics.py        # ROUGE-L, BERTScore, JSON validity
│   ├── serving/
│   │   ├── vllm_config.py    # vLLM settings + launch command builder
│   │   └── server.py         # FastAPI wrapper, context pooling, fallback
│   └── utils/
│       └── llm.py            # OpenAI wrapper for judge calls
├── configs/
│   ├── train_config.yaml     # QLoRA hyperparameters
│   ├── vllm_config.yaml      # vLLM serving config
│   └── eval_config.json      # Benchmark settings
├── train.py                  # Entry point — run training
├── evaluate.py               # Entry point — run benchmark
├── serve.py                  # Entry point — start server
├── requirements.txt
├── .env.example
└── README.md
```

---

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/Sudhanshu-Biswal/resume-llm-finetuning
cd resume-llm-finetuning
pip install -r requirements.txt
```

### 2. Set up environment

```bash
cp .env.example .env
# Add OPENAI_API_KEY (for evaluation judges)
# Add HF_TOKEN (for dataset download and model upload)
```

### 3. Train

```bash
python train.py
# Downloads dataset, formats, filters, trains QLoRA
# Hardware: A100 40GB recommended
# Time: ~4-6 hours for 50K samples, 3 epochs
# Output: outputs/qwen3.5-9b-resume/ (adapter)
#         outputs/qwen3.5-9b-resume-merged/ (merged FP16)
```

### 4. Evaluate

```bash
python evaluate.py
# Compares: base Qwen3.5-9B vs fine-tuned vs GPT-4o-mini
# 3-judge evaluation: J1 + J2 + Boss
# 50 test cases × 5 tasks × 3 runs
# Results: results/benchmark.json
```

### 5. Serve

```bash
# Terminal 1 — start vLLM engine
python serve.py --vllm-only

# Terminal 2 — start FastAPI wrapper
python serve.py --api-only

# Or print the raw vLLM launch command
python serve.py --print-command

# API docs: http://localhost:8080/docs
```

### 6. Make a request

```bash
curl -X POST http://localhost:8080/write \
  -H "Content-Type: application/json" \
  -d '{
    "task_type": "improve_work_history",
    "input_text": "Managed a team of engineers to build software products"
  }'
```

Response:

```json
{
  "task_type": "improve_work_history",
  "input_text": "Managed a team of engineers to build software products",
  "output": "{\"ImprovedTTC\": [\"Led engineering team delivering production-grade software solutions.\", \"Directed cross-functional development teams, achieving consistent project milestones.\", \"Oversaw software product lifecycle from architecture through deployment.\"]}",
  "parsed_output": {
    "ImprovedTTC": [
      "Led engineering team delivering production-grade software solutions.",
      "Directed cross-functional development teams, achieving consistent project milestones.",
      "Oversaw software product lifecycle from architecture through deployment."
    ]
  },
  "latency_ms": 312.4,
  "model": "qwen3.5-9b-finetuned",
  "context_pool": "short"
}
```

---

## Supported Tasks

| Task | endpoint input | Max tokens | Context pool |
|---|---|---|---|
| `improve_work_history` | Resume bullet point | 256 | short |
| `grammar_correction` | Resume line | 512 | short |
| `improve_summary` | Current summary | 512 | long |
| `cover_letter` | Job description excerpt | 1024 | long |
| `improve_skills` | Skills list | 256 | short |

---

## Dataset

Public HuggingFace proxy datasets (mirrors the domain
of the proprietary training data without containing it):

- `ahmedheakl/resume-corpus` — real resumes for work history,
  summary, skills tasks
- `jacob-hugging-face/job-descriptions` — JDs for cover
  letter and work history tasks
- `jfleg` — grammatical error correction data

**Task distribution (mirrors production volume):**

```
improve_work_history : 40%  (highest volume)
grammar_correction   : 20%
improve_summary      : 15%
cover_letter         : 15%
improve_skills       : 10%
```

---

## Requirements

```
Python 3.10+
torch>=2.3.0
transformers>=4.44.0
unsloth (custom install — see requirements.txt)
peft>=0.11.0
trl>=0.9.0
vllm>=0.5.0
bitsandbytes>=0.43.0
openai>=1.30.0
fastapi>=0.111.0
```

**Hardware:**
- Training: A100 40GB (minimum 32GB VRAM)
- Serving:  A10 24GB (minimum 20GB VRAM)
- Evaluation only: any machine with OpenAI API key

---

## Author

**Sudhanshu Sekhar Biswal**
Senior AI Engineer · Patent Holder · CII National AI Award Winner

[GitHub](https://github.com/Sudhanshu-Biswal) ·
[LinkedIn](https://linkedin.com/in/sudhanshubiswal)

---

*Part of a 3-project portfolio demonstrating production GenAI engineering:*
- *[Career Intelligence RAG](https://github.com/Sudhanshu-Biswal/career-intelligence-rag) — HyDE + hybrid retrieval + RAGAS evaluation*
- *[Automated Prompt Engineering Pipeline](https://github.com/Sudhanshu-Biswal/prompt-engineering-pipeline) — APG + APO + 3-judge evaluation*
- **Resume Writing LLM Fine-tuning — this repo**
