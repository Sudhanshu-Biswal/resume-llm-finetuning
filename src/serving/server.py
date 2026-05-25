import logging
import time
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import json
import requests
from dotenv import load_dotenv

load_dotenv()
log = logging.getLogger(__name__)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
)

VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://localhost:8000")
MODEL_PATH    = os.getenv("FINETUNED_MODEL_PATH", "./outputs/qwen3.5-9b-resume-merged")

# Task → max_tokens routing
# Short tasks: bullets, grammar, skills → 256
# Long tasks: cover letters, summaries → 1024
TASK_MAX_TOKENS = {
    "improve_work_history": 256,
    "grammar_correction":   512,
    "improve_summary":      512,
    "cover_letter":         1024,
    "improve_skills":       256,
}

# Task → context pool routing
# Pool A (short, 1024 context): majority traffic
# Pool B (long, 4096 context): minority traffic
SHORT_TASKS = {"improve_work_history", "grammar_correction", "improve_skills"}
LONG_TASKS  = {"cover_letter", "improve_summary"}


# ── Request / Response models ─────────────────────────────────────────────────

class WriteRequest(BaseModel):
    task_type: str = Field(
        ...,
        description=(
            "Task type: improve_work_history | grammar_correction | "
            "improve_summary | cover_letter | improve_skills"
        ),
    )
    input_text: str = Field(
        ..., min_length=5, max_length=2000,
        description="The text to process",
    )
    temperature: Optional[float] = Field(None, ge=0.0, le=1.0)
    max_tokens:  Optional[int]   = Field(None, ge=50, le=2048)


class WriteResponse(BaseModel):
    task_type:    str
    input_text:   str
    output:       str
    parsed_output: Optional[dict] = None
    latency_ms:   float
    model:        str
    context_pool: str    # "short" or "long"


class HealthResponse(BaseModel):
    status:      str
    model:       str
    vllm_url:    str
    thinking:    str


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Starting Resume Writing LLM Server")
    log.info(f"vLLM backend: {VLLM_BASE_URL}")
    log.info(f"Model: {MODEL_PATH}")
    log.info("Thinking mode: DISABLED (writing-help workloads)")
    yield
    log.info("Shutting down")


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Resume Writing LLM — Fine-tuned Qwen3.5-9B",
    description=(
        "Production serving layer for fine-tuned Qwen3.5-9B. "
        "Replaces GPT-4o-mini for writing-help tasks at ~80% cost reduction. "
        "Powered by vLLM with context pooling and thinking mode disabled."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _build_prompt(task_type: str, input_text: str) -> str:
    """Build instruction prompt for the fine-tuned model."""
    from src.data.formatter import TASK_TEMPLATES
    template    = TASK_TEMPLATES.get(task_type, {})
    instruction = template.get("instruction", "Process the following text.")
    prefix      = template.get("input_prefix", "Input:\n")

    # /nothink disables thinking per-request for Qwen3.5
    # Hard disable is set at vLLM engine level (enable_thinking=False)
    return (
        f"### Instruction:\n{instruction}\n\n"
        f"### Input:\n{prefix}{input_text}\n\n"
        f"### Response:\n"
    )


def _call_vllm(
    prompt: str,
    max_tokens: int = 256,
    temperature: float = 0.7,
) -> str:
    """Call vLLM completions endpoint."""
    response = requests.post(
        f"{VLLM_BASE_URL}/v1/completions",
        json={
            "model":       MODEL_PATH,
            "prompt":      prompt,
            "max_tokens":  max_tokens,
            "temperature": temperature,
            "top_p":       0.8,
            "stop":        ["### Instruction:", "### Input:"],
        },
        timeout=30,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["text"].strip()


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        model=MODEL_PATH,
        vllm_url=VLLM_BASE_URL,
        thinking="disabled",
    )


@app.post("/write", response_model=WriteResponse)
def write(request: WriteRequest):
    """
    Generate writing-help output using the fine-tuned model.

    Routes to correct context pool based on task type:
    - Short tasks (bullets, grammar, skills) → Pool A (1024 context)
    - Long tasks (cover letter, summary) → Pool B (4096 context)

    Thinking mode is disabled at engine level — writing tasks
    don't need chain-of-thought and it increases latency significantly.
    """
    start = time.time()
    log.info(f"[/write] task={request.task_type} input_len={len(request.input_text)}")

    if request.task_type not in TASK_MAX_TOKENS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown task_type: {request.task_type}. "
                   f"Valid: {list(TASK_MAX_TOKENS.keys())}",
        )

    max_tokens   = request.max_tokens   or TASK_MAX_TOKENS[request.task_type]
    temperature  = request.temperature  or 0.7
    context_pool = "short" if request.task_type in SHORT_TASKS else "long"
    prompt       = _build_prompt(request.task_type, request.input_text)

    try:
        output = _call_vllm(prompt, max_tokens, temperature)
    except Exception as e:
        log.error(f"[/write] vLLM call failed: {e}")
        raise HTTPException(status_code=503, detail=f"Model unavailable: {e}")

    # Try to parse JSON output
    parsed = None
    try:
        parsed = json.loads(output)
    except Exception:
        pass

    latency_ms = round((time.time() - start) * 1000, 1)
    log.info(f"[/write] done in {latency_ms}ms")

    return WriteResponse(
        task_type=request.task_type,
        input_text=request.input_text,
        output=output,
        parsed_output=parsed,
        latency_ms=latency_ms,
        model=MODEL_PATH,
        context_pool=context_pool,
    )


@app.post("/write/stream")
async def write_stream(request: WriteRequest):
    """
    Streaming version — returns tokens as generated.
    Time-to-first-token: ~100ms (local vLLM, no network hop).
    """
    if request.task_type not in TASK_MAX_TOKENS:
        raise HTTPException(status_code=400, detail="Unknown task_type")

    max_tokens  = request.max_tokens  or TASK_MAX_TOKENS[request.task_type]
    temperature = request.temperature or 0.7
    prompt      = _build_prompt(request.task_type, request.input_text)

    async def generate():
        try:
            import httpx
            async with httpx.AsyncClient(timeout=60) as client:
                async with client.stream(
                    "POST",
                    f"{VLLM_BASE_URL}/v1/completions",
                    json={
                        "model":       MODEL_PATH,
                        "prompt":      prompt,
                        "max_tokens":  max_tokens,
                        "temperature": temperature,
                        "top_p":       0.8,
                        "stream":      True,
                        "stop":        ["### Instruction:"],
                    },
                ) as response:
                    async for line in response.aiter_lines():
                        if line.startswith("data: "):
                            data = line[6:]
                            if data == "[DONE]":
                                yield "data: [DONE]\n\n"
                                break
                            try:
                                chunk = json.loads(data)
                                token = chunk["choices"][0].get("text", "")
                                if token:
                                    yield f"data: {json.dumps({'token': token})}\n\n"
                            except Exception:
                                pass
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control":     "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/")
def root():
    return {
        "model":    "Qwen3.5-9B (fine-tuned)",
        "version":  "1.0.0",
        "docs":     "/docs",
        "tasks":    list(TASK_MAX_TOKENS.keys()),
        "thinking": "disabled",
    }