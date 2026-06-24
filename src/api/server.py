"""
FastAPI server for the Paraphrase Generation System.

Endpoints:
    GET  /health     — service status and model info
    POST /paraphrase — paraphrase text with the custom ONNX model
    POST /compare    — side-by-side comparison with the LLM API

Run:
    python scripts/serve.py
  or directly:
    uvicorn src.api.server:app --host 0.0.0.0 --port 8000 --reload
"""
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

# Ensure project root is importable when running from any directory
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from configs import inference as config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_custom_model = None
_llm_client = None


def _load_custom_model():
    global _custom_model
    try:
        from src.models.optimized import OptimizedParaphraseModel, _has_onnx_files
        if (
            (os.path.exists(config.PRETRAINED_ONNX_DIR) and _has_onnx_files(config.PRETRAINED_ONNX_DIR))
            or (os.path.exists(config.PRETRAINED_ONNX_FP32_DIR) and _has_onnx_files(config.PRETRAINED_ONNX_FP32_DIR))
        ):
            _custom_model = OptimizedParaphraseModel()
            return
    except Exception as e:
        logger.warning("Could not load optimized model: %s", e)

    from src.models.pretrained import ParaphraseModel
    _custom_model = ParaphraseModel()


def _load_llm_client():
    global _llm_client
    try:
        from src.api.llm_client import LLMClient
        _llm_client = LLMClient()
    except Exception as e:
        logger.warning("LLM client not available: %s", e)
        _llm_client = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading custom model on startup...")
    _load_custom_model()
    logger.info("Attempting to load LLM client...")
    _load_llm_client()
    logger.info("Server ready.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Paraphrase Generation System",
    description=(
        "CPU-optimized paraphrase generation with optional LLM API comparison. "
        "Built with T5 + ONNX + INT8 quantization."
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


@app.middleware("http")
async def add_timing_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Response-Time-Ms"] = f"{elapsed_ms:.2f}"
    return response


# ─────────────────────────────────────────────────────────────
#  Request / Response models
# ─────────────────────────────────────────────────────────────

class ParaphraseRequest(BaseModel):
    text: str = Field(..., description="Text to paraphrase (ideally 200–400 words)")
    num_return_sequences: int = Field(1, ge=1, le=5)

    @field_validator("text")
    @classmethod
    def validate_text(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("text must not be empty")
        word_count = len(v.split())
        if word_count < 10:
            raise ValueError(f"text is too short ({word_count} words). Minimum 10 words.")
        if word_count > 600:
            raise ValueError(f"text is too long ({word_count} words). Maximum 600 words.")
        return v


class ParaphraseResponse(BaseModel):
    model_config = {"protected_namespaces": ()}

    input_text: str
    output_text: str
    input_word_count: int
    output_word_count: int
    length_ratio: float
    latency_ms: float
    meets_length_requirement: bool
    model_variant: Optional[str] = None


class CompareResponse(BaseModel):
    custom_model: ParaphraseResponse
    llm_api: Optional[dict] = None
    quality_metrics: Optional[dict] = None
    llm_available: bool


class HealthResponse(BaseModel):
    status: str
    custom_model_loaded: bool
    llm_client_loaded: bool
    custom_model_info: Optional[dict] = None


# ─────────────────────────────────────────────────────────────
#  Endpoints
# ─────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Check if the service is running and models are loaded."""
    return HealthResponse(
        status="ok" if _custom_model is not None else "degraded",
        custom_model_loaded=_custom_model is not None,
        llm_client_loaded=_llm_client is not None,
        custom_model_info=_custom_model.get_model_info() if _custom_model else None,
    )


@app.post("/paraphrase", response_model=ParaphraseResponse, tags=["Paraphrase"])
async def paraphrase(request: ParaphraseRequest):
    """
    Generate a paraphrase using the custom ONNX model.
    Targets < 800ms CPU latency for inputs up to 400 words.
    """
    if _custom_model is None:
        raise HTTPException(status_code=503, detail="Custom model is not loaded.")

    try:
        result = _custom_model.paraphrase(request.text, num_return_sequences=request.num_return_sequences)
    except Exception as e:
        logger.error("/paraphrase error: %s", e)
        raise HTTPException(status_code=500, detail=f"Model inference failed: {str(e)}")

    output_text = result["output_text"]
    if isinstance(output_text, list):
        output_text = output_text[0]

    return ParaphraseResponse(
        input_text=result["input_text"],
        output_text=output_text,
        input_word_count=result["input_word_count"],
        output_word_count=result["output_word_count"],
        length_ratio=result["length_ratio"],
        latency_ms=result["latency_ms"],
        meets_length_requirement=result["meets_length_requirement"],
        model_variant=result.get("model_variant"),
    )


@app.post("/compare", response_model=CompareResponse, tags=["Paraphrase"])
async def compare(request: ParaphraseRequest):
    """
    Generate paraphrases from both the custom model and the LLM API.
    Requires GEMINI_API_KEY or OPENAI_API_KEY to enable the LLM comparison.
    """
    if _custom_model is None:
        raise HTTPException(status_code=503, detail="Custom model is not loaded.")

    try:
        custom_result = _custom_model.paraphrase(request.text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Custom model error: {str(e)}")

    custom_output = custom_result["output_text"]
    if isinstance(custom_output, list):
        custom_output = custom_output[0]

    custom_response = ParaphraseResponse(
        input_text=custom_result["input_text"],
        output_text=custom_output,
        input_word_count=custom_result["input_word_count"],
        output_word_count=custom_result["output_word_count"],
        length_ratio=custom_result["length_ratio"],
        latency_ms=custom_result["latency_ms"],
        meets_length_requirement=custom_result["meets_length_requirement"],
        model_variant=custom_result.get("model_variant"),
    )

    llm_response = None
    quality_metrics = None

    if _llm_client is not None:
        try:
            llm_result = _llm_client.paraphrase(request.text)
            llm_response = {
                "output_text": llm_result["output_text"],
                "input_word_count": llm_result["input_word_count"],
                "output_word_count": llm_result["output_word_count"],
                "length_ratio": llm_result["length_ratio"],
                "latency_ms": llm_result["latency_ms"],
                "meets_length_requirement": llm_result["meets_length_requirement"],
                "provider": llm_result["provider"],
                "model": llm_result["model"],
            }

            from src.evaluation.metrics import compute_cosine_similarity, compute_word_overlap
            quality_metrics = {
                "custom_cosine_similarity": compute_cosine_similarity(request.text, custom_output),
                "llm_cosine_similarity": compute_cosine_similarity(request.text, llm_result["output_text"]),
                "custom_novel_word_ratio": compute_word_overlap(request.text, custom_output)["novel_word_ratio"],
                "llm_novel_word_ratio": compute_word_overlap(request.text, llm_result["output_text"])["novel_word_ratio"],
            }
        except Exception as e:
            logger.warning("LLM API error in /compare: %s", e)
            llm_response = {"error": str(e)}

    return CompareResponse(
        custom_model=custom_response,
        llm_api=llm_response,
        quality_metrics=quality_metrics,
        llm_available=_llm_client is not None,
    )
