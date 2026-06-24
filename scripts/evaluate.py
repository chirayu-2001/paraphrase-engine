"""
Run the full evaluation suite on the three test passages.

Evaluates the custom ONNX model (and optionally an LLM API) on:
  - Cover letter (general domain)
  - NDA legal clause (legal domain)
  - Type 2 diabetes (medical domain)

Metrics computed:
  - BERTScore F1 (semantic fidelity)
  - Cosine similarity, METEOR, BLEU-4, novel word ratio, length ratio
  - Latency (p50 / p95 over N benchmark runs)
  - Model disk size

Usage:
    # Evaluate ONNX model only:
    python scripts/evaluate.py

    # Compare with LLM API:
    python scripts/evaluate.py --llm-api gemini   # requires GEMINI_API_KEY
    python scripts/evaluate.py --llm-api openai   # requires OPENAI_API_KEY

    # Evaluate a fine-tuned HF checkpoint instead:
    python scripts/evaluate.py --model-path ./checkpoints/flan-t5-paws --model-type hf

    # More benchmark runs for stable latency numbers:
    python scripts/evaluate.py --benchmark-runs 20
"""
import argparse
import json
import logging
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs import inference as config
from src.evaluation.metrics import compute_all_quality_metrics
from src.evaluation.benchmark import benchmark_latency, measure_model_disk_size

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
#  Test passages (same three used throughout the project)
# ─────────────────────────────────────────────────────────────

def load_test_samples() -> list:
    """Load test samples from data/samples/test_samples.json."""
    path = os.path.join(config.DATA_DIR, "samples", "test_samples.json")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["test_samples"]


# ─────────────────────────────────────────────────────────────
#  Model loaders
# ─────────────────────────────────────────────────────────────

def load_custom_model(model_path: str = None, model_type: str = "onnx"):
    """
    Load the inference model.

    model_type:
      "onnx"  — quantized ONNX model (default, fastest)
      "hf"    — HuggingFace checkpoint (use --model-path)
      "torch" — pre-trained PyTorch model (no checkpoint needed)
    """
    if model_type == "onnx":
        from src.models.optimized import OptimizedParaphraseModel, _has_onnx_files
        if (os.path.exists(config.PRETRAINED_ONNX_DIR) and _has_onnx_files(config.PRETRAINED_ONNX_DIR)) or \
           (os.path.exists(config.PRETRAINED_ONNX_FP32_DIR) and _has_onnx_files(config.PRETRAINED_ONNX_FP32_DIR)):
            logger.info("Loading ONNX model...")
            return OptimizedParaphraseModel(model_path)
        logger.warning("No ONNX model found. Falling back to PyTorch.")

    if model_type == "hf" and model_path:
        from configs.training import GenerationConfig
        from src.inference.pipeline import get_pipeline
        logger.info("Loading HF checkpoint: %s", model_path)
        return get_pipeline(model_path, GenerationConfig(), use_onnx=False, force_cpu=True)

    from src.models.pretrained import ParaphraseModel
    logger.info("Loading pre-trained PyTorch model...")
    return ParaphraseModel(model_path)


def load_llm_client(provider: str):
    try:
        from src.api.llm_client import LLMClient
        return LLMClient(provider=provider)
    except Exception as e:
        logger.warning("LLM API not available: %s", e)
        return None


# ─────────────────────────────────────────────────────────────
#  Evaluation loop
# ─────────────────────────────────────────────────────────────

def evaluate_sample(sample: dict, custom_model, llm_client, benchmark_runs: int = 5) -> dict:
    text = sample["text"]
    logger.info("\n%s", "=" * 60)
    logger.info("Sample: %s (%s) — %d words", sample["id"], sample["domain"], len(text.split()))

    result = {"sample_id": sample["id"], "domain": sample["domain"], "label": sample["label"]}

    logger.info("Running custom model...")
    custom_output = custom_model.paraphrase(text)

    custom_text = custom_output.get("output_text") or custom_output.get("output", "")
    if isinstance(custom_text, list):
        custom_text = custom_text[0]

    logger.info("Custom model: %d words, %.0fms, length_ratio=%.2f",
                len(custom_text.split()), custom_output["latency_ms"],
                custom_output.get("length_ratio", len(custom_text.split()) / len(text.split())))

    logger.info("Computing quality metrics...")
    custom_metrics = compute_all_quality_metrics(text, custom_text)

    logger.info("Benchmarking latency...")
    custom_bench = benchmark_latency(custom_model, text, n_warmup=2, n_runs=benchmark_runs)

    result["custom_model"] = {
        "output_text": custom_text,
        "input_word_count": len(text.split()),
        "output_word_count": len(custom_text.split()),
        "length_ratio": custom_output.get("length_ratio", round(len(custom_text.split()) / len(text.split()), 4)),
        "meets_length_requirement": custom_output.get("meets_length_requirement"),
        "latency_single_ms": custom_output["latency_ms"],
        "latency_benchmark": custom_bench,
        "quality_metrics": custom_metrics,
        "model_variant": custom_output.get("model_variant", "pytorch"),
    }

    if llm_client is not None:
        logger.info("Running LLM API...")
        try:
            llm_output = llm_client.paraphrase(text)
            logger.info("LLM: %d words, %.0fms", llm_output["output_word_count"], llm_output["latency_ms"])

            llm_metrics = compute_all_quality_metrics(text, llm_output["output_text"])
            result["llm_api"] = {
                "output_text": llm_output["output_text"],
                "input_word_count": llm_output["input_word_count"],
                "output_word_count": llm_output["output_word_count"],
                "length_ratio": llm_output["length_ratio"],
                "meets_length_requirement": llm_output["meets_length_requirement"],
                "latency_ms": llm_output["latency_ms"],
                "provider": llm_output["provider"],
                "model": llm_output["model"],
                "quality_metrics": llm_metrics,
            }
        except Exception as e:
            logger.error("LLM API failed for %s: %s", sample["id"], e)
            result["llm_api"] = {"error": str(e)}
    else:
        result["llm_api"] = None

    return result


# ─────────────────────────────────────────────────────────────
#  Reporting
# ─────────────────────────────────────────────────────────────

def print_comparison_table(results: list, custom_model):
    llm_available = any(r.get("llm_api") and "error" not in r["llm_api"] for r in results)
    llm_label = "N/A"
    if llm_available:
        for r in results:
            if r.get("llm_api") and "model" in r.get("llm_api", {}):
                llm_label = r["llm_api"]["model"]
                break

    def avg(values):
        clean = [v for v in values if v is not None]
        return round(sum(clean) / len(clean), 4) if clean else None

    cm = [r["custom_model"] for r in results]
    custom_bert = avg([r["quality_metrics"]["summary"]["bertscore_f1"] for r in cm])
    custom_cos  = avg([r["quality_metrics"]["summary"]["cosine_similarity"] for r in cm])
    custom_met  = avg([r["quality_metrics"]["summary"]["meteor"] for r in cm])
    custom_bleu = avg([r["quality_metrics"]["summary"]["bleu_4"] for r in cm])
    custom_nov  = avg([r["quality_metrics"]["summary"]["novel_word_ratio"] for r in cm])
    custom_len  = avg([r["quality_metrics"]["summary"]["length_ratio"] for r in cm])
    custom_p50  = avg([r["latency_benchmark"]["latency_median_ms"] for r in cm])
    custom_p95  = avg([r["latency_benchmark"]["latency_p95_ms"] for r in cm])

    if llm_available:
        lm = [r["llm_api"] for r in results if r.get("llm_api") and "error" not in r["llm_api"]]
        llm_bert = avg([r["quality_metrics"]["summary"]["bertscore_f1"] for r in lm])
        llm_cos  = avg([r["quality_metrics"]["summary"]["cosine_similarity"] for r in lm])
        llm_met  = avg([r["quality_metrics"]["summary"]["meteor"] for r in lm])
        llm_bleu = avg([r["quality_metrics"]["summary"]["bleu_4"] for r in lm])
        llm_nov  = avg([r["quality_metrics"]["summary"]["novel_word_ratio"] for r in lm])
        llm_len  = avg([r["quality_metrics"]["summary"]["length_ratio"] for r in lm])
        llm_lat  = avg([r["latency_ms"] for r in lm])
    else:
        llm_bert = llm_cos = llm_met = llm_bleu = llm_nov = llm_len = llm_lat = None

    model_dir = config.PRETRAINED_ONNX_DIR if os.path.exists(config.PRETRAINED_ONNX_DIR) else config.PRETRAINED_ONNX_FP32_DIR
    model_size_mb = measure_model_disk_size(model_dir)["total_size_mb"]

    def fmt(v, decimals=3):
        return f"{v:.{decimals}f}" if v is not None else "N/A"

    width, col1, col2, col3 = 78, 23, 28, 22

    print(f"\n╔{'═'*width}╗")
    print(f"║{'EVALUATION RESULTS (avg across 3 samples)':^{width}}║")
    print(f"╠{'═'*col1}╦{'═'*col2}╦{'═'*col3}╣")
    print(f"║{'Metric':<{col1}}║{'Custom Model (ONNX INT8)':<{col2}}║{'LLM API (' + llm_label + ')':<{col3}}║")
    print(f"╠{'═'*col1}╬{'═'*col2}╬{'═'*col3}╣")

    rows = [
        ("BERTScore F1",        fmt(custom_bert),   fmt(llm_bert)),
        ("Cosine Similarity",   fmt(custom_cos),    fmt(llm_cos)),
        ("METEOR",              fmt(custom_met),    fmt(llm_met)),
        ("BLEU-4 (lower=more diverse)", fmt(custom_bleu), fmt(llm_bleu)),
        ("Novel Word Ratio",    fmt(custom_nov),    fmt(llm_nov)),
        ("Length Ratio",        fmt(custom_len),    fmt(llm_len)),
        ("Latency p50 (ms)",    fmt(custom_p50, 0), f"{llm_lat:.0f}" if llm_lat else "N/A"),
        ("Latency p95 (ms)",    fmt(custom_p95, 0), "N/A (cloud)"),
        ("Model Size (MB)",     f"{model_size_mb:.1f}", "N/A (cloud)"),
        ("Cost/1K requests",    "$0 (local)",        "~$0.01-0.10"),
    ]

    for metric, c_val, l_val in rows:
        print(f"║{metric:<{col1}}║{c_val:<{col2}}║{l_val:<{col3}}║")

    print(f"╚{'═'*col1}╩{'═'*col2}╩{'═'*col3}╝\n")


def generate_charts(results: list, output_dir: str):
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        logger.warning("matplotlib not available — skipping charts")
        return

    os.makedirs(output_dir, exist_ok=True)
    llm_available = any(r.get("llm_api") and "error" not in r["llm_api"] for r in results)
    labels = [r["domain"].capitalize() for r in results]

    # Chart 1: Latency
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(results))
    custom_lats = [r["custom_model"]["latency_benchmark"]["latency_median_ms"] for r in results]
    ax.bar(x - 0.175, custom_lats, 0.35, label="Custom Model (p50)", color="#2196F3")
    if llm_available:
        llm_lats = [r["llm_api"]["latency_ms"] for r in results if r.get("llm_api") and "error" not in r["llm_api"]]
        if len(llm_lats) == len(results):
            ax.bar(x + 0.175, llm_lats, 0.35, label="LLM API", color="#FF9800")
    ax.axhline(y=800, color="red", linestyle="--", label="Target (800ms)")
    ax.set_xlabel("Test Sample")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Latency: Custom Model vs LLM API")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "latency_comparison.png"), dpi=150)
    plt.close()

    # Chart 2: Quality metrics
    metric_names = ["BERTScore F1", "Cosine Sim", "METEOR", "Novel Word\nRatio"]
    custom_vals = [
        np.mean([r["custom_model"]["quality_metrics"]["summary"]["bertscore_f1"] for r in results]),
        np.mean([r["custom_model"]["quality_metrics"]["summary"]["cosine_similarity"] for r in results]),
        np.mean([r["custom_model"]["quality_metrics"]["summary"]["meteor"] for r in results]),
        np.mean([r["custom_model"]["quality_metrics"]["summary"]["novel_word_ratio"] for r in results]),
    ]
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(metric_names))
    ax.bar(x - 0.175, custom_vals, 0.35, label="Custom Model", color="#2196F3")
    if llm_available:
        lm = [r["llm_api"] for r in results if r.get("llm_api") and "error" not in r["llm_api"]]
        if lm:
            llm_vals = [
                np.mean([r["quality_metrics"]["summary"]["bertscore_f1"] for r in lm]),
                np.mean([r["quality_metrics"]["summary"]["cosine_similarity"] for r in lm]),
                np.mean([r["quality_metrics"]["summary"]["meteor"] for r in lm]),
                np.mean([r["quality_metrics"]["summary"]["novel_word_ratio"] for r in lm]),
            ]
            ax.bar(x + 0.175, llm_vals, 0.35, label="LLM API", color="#FF9800")
    ax.set_xlabel("Metric")
    ax.set_ylabel("Score (0–1)")
    ax.set_title("Quality Metrics: Custom Model vs LLM API (avg)")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names)
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "quality_comparison.png"), dpi=150)
    plt.close()

    logger.info("Charts saved to: %s", output_dir)


# ─────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Run paraphrase system evaluation")
    parser.add_argument("--no-llm", action="store_true", help="Skip LLM API comparison")
    parser.add_argument("--llm-api", type=str, default=None, choices=["gemini", "openai"],
                        help="LLM provider for comparison")
    parser.add_argument("--model-path", type=str, default=None,
                        help="Path to a local model checkpoint (for --model-type hf)")
    parser.add_argument("--model-type", type=str, default="onnx", choices=["onnx", "hf", "torch"],
                        help="Model type to evaluate (default: onnx)")
    parser.add_argument("--benchmark-runs", type=int, default=5,
                        help="Number of benchmark runs per sample")
    parser.add_argument("--output-dir", default=config.RESULTS_DIR,
                        help="Directory to save results JSON and charts")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    logger.info("Loading test samples...")
    samples = load_test_samples()
    logger.info("Loaded %d test samples", len(samples))

    logger.info("Loading custom model...")
    custom_model = load_custom_model(model_path=args.model_path, model_type=args.model_type)

    llm_client = None
    if not args.no_llm and args.llm_api:
        logger.info("Loading LLM client (%s)...", args.llm_api)
        llm_client = load_llm_client(args.llm_api)

    all_results = []
    for sample in samples:
        result = evaluate_sample(sample, custom_model, llm_client, benchmark_runs=args.benchmark_runs)
        all_results.append(result)

    print_comparison_table(all_results, custom_model)

    output_path = os.path.join(args.output_dir, "evaluation_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp": datetime.now().isoformat(),
                "model_type": args.model_type,
                "custom_model_info": custom_model.get_model_info(),
                "results": all_results,
            },
            f,
            indent=2,
            default=str,
        )
    logger.info("Full results saved to: %s", output_path)

    generate_charts(all_results, args.output_dir)
    logger.info("Evaluation complete.")


if __name__ == "__main__":
    main()
