"""
Quality evaluation metrics for paraphrase assessment.

Two families of metrics are provided:

  Reference-free (primary):
    compute_semantic_fidelity  — BERTScore output-vs-input
    compute_lexical_diversity  — self-BLEU and unigram overlap vs input
    compute_word_overlap       — Jaccard, novel word ratio, length ratio

  Reference-based (requires a human reference paraphrase):
    compute_bertscore   — contextual embedding similarity
    compute_bleu        — n-gram overlap
    compute_meteor      — synonym-aware n-gram matching
    compute_rouge       — longest common subsequence

  Aggregated helpers:
    compute_all_quality_metrics  — runs all metrics, returns flat summary dict
    run_full_evaluation          — batch evaluation over a list of passages
"""
import logging
import os
import tracemalloc
from typing import List, Optional

import psutil

from configs import inference as config

# Download required NLTK data on first import
def _ensure_nltk_data():
    import nltk
    for resource in ["punkt", "punkt_tab", "wordnet", "omw-1.4"]:
        try:
            nltk.data.find(f"tokenizers/{resource}" if "punkt" in resource else f"corpora/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)

_ensure_nltk_data()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Lazy-loaded evaluate metrics (avoid slow import at module level)
_bleu_metric = None
_rouge_metric = None


def _get_bleu():
    global _bleu_metric
    if _bleu_metric is None:
        import evaluate
        _bleu_metric = evaluate.load("bleu")
    return _bleu_metric


def _get_rouge():
    global _rouge_metric
    if _rouge_metric is None:
        import evaluate
        _rouge_metric = evaluate.load("rouge")
    return _rouge_metric


# ─────────────────────────────────────────────────────────────
#  Reference-free metrics
# ─────────────────────────────────────────────────────────────

def compute_semantic_fidelity(prediction: str, source: str) -> float:
    """
    BERTScore F1 between the paraphrase and its source.
    High = meaning preserved.  No human reference needed.
    """
    result = compute_bertscore([prediction], [source])
    return result["bertscore_f1"]


def compute_lexical_diversity(prediction: str, source: str) -> dict:
    """
    Reference-free diversity.  A good paraphrase preserves meaning while
    changing surface form, so we want LOW n-gram overlap with the source.

    Returns:
        self_bleu_vs_input:      BLEU of output against source (lower = more rewriting)
        unigram_overlap_vs_input: fraction of output unigrams also in source
    """
    self_bleu = compute_bleu([prediction], [source])["bleu_4"]

    pred_tokens = prediction.lower().split()
    src_tokens = set(source.lower().split())
    overlap = (
        sum(1 for t in pred_tokens if t in src_tokens) / len(pred_tokens)
        if pred_tokens else 0.0
    )

    return {
        "self_bleu_vs_input": round(self_bleu, 4),
        "unigram_overlap_vs_input": round(overlap, 4),
    }


def compute_word_overlap(original: str, paraphrase: str) -> dict:
    """
    Word-level statistics comparing original and paraphrase.

    Returns:
        jaccard_similarity, novel_word_ratio, input_word_count,
        output_word_count, length_ratio
    """
    orig_words = set(original.lower().split())
    para_words_list = paraphrase.lower().split()
    para_words = set(para_words_list)

    intersection = orig_words & para_words
    union = orig_words | para_words
    jaccard = len(intersection) / len(union) if union else 0.0

    novel_words = [w for w in para_words_list if w not in orig_words]
    novel_ratio = len(novel_words) / len(para_words_list) if para_words_list else 0.0

    input_count = len(original.split())
    output_count = len(paraphrase.split())

    return {
        "jaccard_similarity": round(jaccard, 4),
        "novel_word_ratio": round(novel_ratio, 4),
        "input_word_count": input_count,
        "output_word_count": output_count,
        "length_ratio": round(output_count / input_count, 4) if input_count > 0 else 0.0,
    }


# ─────────────────────────────────────────────────────────────
#  Reference-based metrics
# ─────────────────────────────────────────────────────────────

def compute_bertscore(predictions: List[str], references: List[str], lang: str = "en") -> dict:
    """
    Compute BERTScore between predictions and references.

    Returns:
        {"bertscore_precision": float, "bertscore_recall": float, "bertscore_f1": float}
        (also usable as {"precision": ..., "recall": ..., "f1": ...} via single-item shorthand)
    """
    try:
        from bert_score import score as bert_score_fn
    except ImportError as e:
        raise ImportError("Install bert-score: pip install bert-score") from e

    P, R, F1 = bert_score_fn(
        predictions,
        references,
        lang=lang,
        model_type=config.BERTSCORE_MODEL,
        verbose=False,
    )
    return {
        "bertscore_precision": round(P.mean().item(), 4),
        "bertscore_recall": round(R.mean().item(), 4),
        "bertscore_f1": round(F1.mean().item(), 4),
        # Aliases for single-pair usage
        "precision": round(P.mean().item(), 4),
        "recall": round(R.mean().item(), 4),
        "f1": round(F1.mean().item(), 4),
    }


def compute_bleu(predictions: List[str], references: List[str]) -> dict:
    """
    Compute BLEU score (1-gram through 4-gram).

    NOTE: For paraphrasing, LOWER BLEU against the input = MORE diverse wording.
    Higher BLEU against a human reference = better quality reproduction.
    """
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    from nltk.tokenize import word_tokenize

    smoother = SmoothingFunction().method1
    bleu_1_list, bleu_2_list, bleu_3_list, bleu_4_list = [], [], [], []

    for pred, ref in zip(predictions, references):
        ref_tokens = word_tokenize(ref.lower())
        hyp_tokens = word_tokenize(pred.lower())
        bleu_1_list.append(sentence_bleu([ref_tokens], hyp_tokens, weights=(1, 0, 0, 0), smoothing_function=smoother))
        bleu_2_list.append(sentence_bleu([ref_tokens], hyp_tokens, weights=(0.5, 0.5, 0, 0), smoothing_function=smoother))
        bleu_3_list.append(sentence_bleu([ref_tokens], hyp_tokens, weights=(0.33, 0.33, 0.33, 0), smoothing_function=smoother))
        bleu_4_list.append(sentence_bleu([ref_tokens], hyp_tokens, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoother))

    def avg(lst):
        return round(sum(lst) / len(lst), 4) if lst else 0.0

    return {
        "bleu_1": avg(bleu_1_list),
        "bleu_2": avg(bleu_2_list),
        "bleu_3": avg(bleu_3_list),
        "bleu_4": avg(bleu_4_list),
        "bleu": avg(bleu_4_list),   # alias used by evaluate-style callers
    }


def compute_meteor(original: str, paraphrase: str) -> float:
    """METEOR score (synonym- and stemming-aware). Higher = more similar."""
    from nltk.translate.meteor_score import meteor_score
    from nltk.tokenize import word_tokenize

    reference_tokens = word_tokenize(original.lower())
    hypothesis_tokens = word_tokenize(paraphrase.lower())
    return round(meteor_score([reference_tokens], hypothesis_tokens), 4)


def compute_rouge(predictions: List[str], references: List[str]) -> dict:
    """ROUGE-1, ROUGE-2, ROUGE-L scores."""
    result = _get_rouge().compute(
        predictions=predictions,
        references=references,
        use_stemmer=True,
    )
    return {
        "rouge1": round(result["rouge1"], 4),
        "rouge2": round(result["rouge2"], 4),
        "rougeL": round(result["rougeL"], 4),
    }


def compute_cosine_similarity(original: str, paraphrase: str) -> float:
    """
    Cosine similarity via sentence-transformers.
    Higher = more semantically similar (typically 0.7–1.0 for good paraphrases).
    """
    from sentence_transformers import SentenceTransformer
    import numpy as np

    if not hasattr(compute_cosine_similarity, "_model"):
        compute_cosine_similarity._model = SentenceTransformer(config.SENTENCE_TRANSFORMER_MODEL)

    model = compute_cosine_similarity._model
    emb_orig = model.encode(original, convert_to_numpy=True)
    emb_para = model.encode(paraphrase, convert_to_numpy=True)

    cosine_sim = float(
        np.dot(emb_orig, emb_para) / (np.linalg.norm(emb_orig) * np.linalg.norm(emb_para))
    )
    return round(cosine_sim, 4)


# ─────────────────────────────────────────────────────────────
#  Aggregated helpers
# ─────────────────────────────────────────────────────────────

def compute_all_quality_metrics(original: str, paraphrase: str) -> dict:
    """
    Compute the full set of quality metrics for a single (original, paraphrase) pair.

    Returns a nested dict with a flat "summary" sub-dict for easy table display.
    """
    results = {}

    logger.info("Computing BERTScore...")
    results["bertscore"] = compute_bertscore([paraphrase], [original])

    logger.info("Computing BLEU...")
    results["bleu"] = compute_bleu([paraphrase], [original])

    logger.info("Computing METEOR...")
    results["meteor"] = compute_meteor(original, paraphrase)

    logger.info("Computing cosine similarity...")
    results["cosine_similarity"] = compute_cosine_similarity(original, paraphrase)

    logger.info("Computing word overlap stats...")
    results["word_overlap"] = compute_word_overlap(original, paraphrase)

    results["summary"] = {
        "bertscore_f1": results["bertscore"]["bertscore_f1"],
        "cosine_similarity": results["cosine_similarity"],
        "meteor": results["meteor"],
        "bleu_4": results["bleu"]["bleu_4"],
        "novel_word_ratio": results["word_overlap"]["novel_word_ratio"],
        "length_ratio": results["word_overlap"]["length_ratio"],
        "meets_length_requirement": results["word_overlap"]["length_ratio"] >= config.MIN_OUTPUT_LENGTH_RATIO,
    }

    return results


def run_full_evaluation(
    pipeline,
    passages: List[dict],
    reference_outputs: Optional[List[str]] = None,
) -> List[dict]:
    """
    Run the full evaluation suite over a list of passages.

    Each passage dict must have: {"name": str, "text": str}

    Reference-free metrics (BERTScore output-vs-input, lexical diversity) are
    always computed.  Reference-based metrics (BLEU, ROUGE, BERTScore vs human
    reference) are only computed when reference_outputs is provided.
    """
    results = []

    for i, passage in enumerate(passages):
        logger.info("Evaluating: %s", passage["name"])
        source = passage["text"]
        result = pipeline.paraphrase(source)
        prediction = result["output"]

        entry = {
            "name": passage["name"],
            "input": source,
            "output": prediction,
            "latency_ms": result["latency_ms"],
            "input_tokens": result["input_tokens"],
            "output_tokens": result["output_tokens"],
            "output_length_ratio": round(result["output_tokens"] / result["input_tokens"], 3),
        }

        entry["semantic_fidelity_f1"] = compute_semantic_fidelity(prediction, source)
        entry.update(compute_lexical_diversity(prediction, source))

        if reference_outputs:
            reference = reference_outputs[i]
            entry.update(compute_bleu([prediction], [reference]))
            entry.update(compute_rouge([prediction], [reference]))
            entry["ref_bertscore_f1"] = compute_bertscore([prediction], [reference])["bertscore_f1"]

        results.append(entry)

    return results


# ─────────────────────────────────────────────────────────────
#  Performance metrics
# ─────────────────────────────────────────────────────────────

def measure_latency(pipeline, texts: List[str], warmup_runs: int = 2) -> dict:
    """
    Measure per-text latency with proper warmup.

    Returns avg, max, min latencies and throughput.
    """
    logger.info("Running %d warmup inference(s)...", warmup_runs)
    for text in texts[:warmup_runs]:
        pipeline.paraphrase(text)

    latencies = []
    for text in texts:
        result = pipeline.paraphrase(text)
        latencies.append(result["latency_ms"])
        logger.info("Text length %d words | Latency: %.1f ms", len(text.split()), result["latency_ms"])

    return {
        "latencies_ms": latencies,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2),
        "max_latency_ms": round(max(latencies), 2),
        "min_latency_ms": round(min(latencies), 2),
        "throughput_per_sec": round(1000 / (sum(latencies) / len(latencies)), 3),
    }


def measure_memory(pipeline, text: str) -> dict:
    """
    Measure RSS memory delta during a single inference call.

    RSS delta is the meaningful number: model weights and ONNX Runtime buffers
    live in native memory, which tracemalloc cannot see.  peak_python_alloc is
    reported for completeness but will be small.
    """
    tracemalloc.start()
    process = psutil.Process()
    mem_before = process.memory_info().rss / (1024 * 1024)

    pipeline.paraphrase(text)

    mem_after = process.memory_info().rss / (1024 * 1024)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "rss_before_mb": round(mem_before, 1),
        "rss_after_mb": round(mem_after, 1),
        "rss_delta_mb": round(mem_after - mem_before, 1),
        "peak_python_alloc_mb": round(peak / (1024 * 1024), 1),
    }
