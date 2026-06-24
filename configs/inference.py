"""Configuration for ONNX inference and API serving."""
import os

# === Project Paths ===
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
CHECKPOINTS_DIR = os.path.join(PROJECT_ROOT, "checkpoints")

# ONNX model directories (produced by scripts/optimize.py)
PRETRAINED_ONNX_FP32_DIR = os.path.join(CHECKPOINTS_DIR, "onnx-fp32")
PRETRAINED_ONNX_DIR = os.path.join(CHECKPOINTS_DIR, "onnx-quantized")

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

for _dir in [DATA_DIR, CHECKPOINTS_DIR, PRETRAINED_ONNX_FP32_DIR, PRETRAINED_ONNX_DIR, RESULTS_DIR]:
    os.makedirs(_dir, exist_ok=True)

# === Model ===
# Pre-trained T5-Base fine-tuned on PAWS (used for ONNX export without fine-tuning)
MODEL_NAME = "Vamsi/T5_Paraphrase_Paws"
FALLBACK_MODEL_NAME = "google-t5/t5-base"

# === Generation Parameters ===
MAX_INPUT_LENGTH = 512        # tokens (~380 words)
MAX_OUTPUT_LENGTH = 512
NUM_BEAMS = 2                 # kept low for CPU latency target
NO_REPEAT_NGRAM_SIZE = 2
EARLY_STOPPING = True
LENGTH_PENALTY = 2.0          # pushes toward longer outputs
MIN_LENGTH = 30               # minimum output tokens per chunk
MIN_OUTPUT_LENGTH_RATIO = 0.80

# Chunking: inputs longer than CHUNK_THRESHOLD words are split into CHUNK_SIZE-word
# chunks, paraphrased independently, then joined.  This keeps per-chunk latency
# within the 800ms target and ensures the 80% length ratio is met.
CHUNK_THRESHOLD = 80
CHUNK_SIZE = 60

# === Optimisation ===
ONNX_OPSET_VERSION = 14
QUANTIZATION_TYPE = "dynamic"

# === Benchmarking ===
WARMUP_RUNS = 3
BENCHMARK_RUNS = 10
LATENCY_TARGET_MS = 800

# === LLM API ===
# Set one of these environment variables before running comparison scripts:
#   export GEMINI_API_KEY="your-key-here"
#   export OPENAI_API_KEY="your-key-here"
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "gemini")   # "gemini" or "openai"
GEMINI_MODEL = "gemini-2.0-flash"
OPENAI_MODEL = "gpt-4o-mini"

LLM_PARAPHRASE_PROMPT = """You are a paraphrasing assistant. Rewrite the following paragraph in different words while preserving the exact same meaning. The output must be at least 80% of the original length. Do not add new information or remove existing information. Output ONLY the paraphrased text, nothing else.

Paragraph:
{text}"""

# === Evaluation ===
BERTSCORE_MODEL = "roberta-large"
SENTENCE_TRANSFORMER_MODEL = "all-MiniLM-L6-v2"
