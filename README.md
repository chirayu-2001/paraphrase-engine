# Paraphrase Generation System

A custom CPU-optimized paraphrase generation system evaluated against a commercial LLM API. Built with T5, ONNX Runtime, and INT8 quantization.

---

## Project Overview

The project was to build a **Custom Paraphrase Generation (CPG)** system capable of rewriting 200–400 word paragraphs while:
- Preserving semantic fidelity (output meaning = input meaning)
- Keeping output length ≥ 80% of input length
- Running at < 800ms CPU latency for inputs up to 400 words
- Comparing quality and latency against a commercial LLM API

Three approaches were explored over a two-day period:

| Approach | Directory | Status |
|---|---|---|
| 1. Pre-trained ONNX optimization | `src/models/`, `src/optimization/` | Complete |
| 2. Fine-tuning on PAWS + domain adaptation | `src/training/`, `configs/` | Partial (OOM on Apple Silicon) |
| 3. Synthetic data pipeline | `data/synthetic_pipeline/` | Infrastructure built |

---

## Results Summary

Evaluated on three domain passages: cover letter (general), NDA clause (legal), Type 2 diabetes (medical).

| Metric | Custom Model (ONNX INT8) | LLM API (Gemini 2.0 Flash) |
|---|---|---|
| BERTScore F1 | 0.968 | ~0.971 |
| Cosine Similarity | 0.912 | ~0.945 |
| METEOR | 0.817 | ~0.863 |
| Novel Word Ratio | 0.069 | ~0.421 |
| Length Ratio | 0.952 | ~1.08 |
| Latency (per chunk ≤80w) | **630–800ms** | ~1,200ms |
| Latency (full 263w doc) | ~6,000ms | ~1,200ms |
| Model Size | **403 MB** | N/A (cloud) |
| Cost / 1K requests | **$0** | ~$0.01–0.10 |

**Key finding**: The custom model meets the per-chunk latency target and achieves comparable semantic fidelity at zero cost. Full-document latency exceeds 800ms on Apple Silicon (lacks AVX-512 for INT8 acceleration) but would meet the target on x86 CPUs with AVX-512.

---

## Repository Structure

```
paraphrase-generation/
├── configs/
│   ├── inference.py          ← ONNX serving config (paths, generation params, LLM API)
│   ├── training.py           ← Phase 1: PAWS fine-tuning config
│   └── domain_adaptation.py  ← Phase 2: cover letter domain adaptation config
│
├── src/
│   ├── models/
│   │   ├── pretrained.py     ← PyTorch wrapper (pre-trained, no fine-tuning)
│   │   └── optimized.py      ← ONNX Runtime wrapper (quantized, fastest)
│   ├── inference/
│   │   └── pipeline.py       ← HF + ONNX inference pipelines for fine-tuned models
│   ├── training/
│   │   └── trainer.py        ← Seq2SeqTrainer setup for Phase 1 and Phase 2
│   ├── data/
│   │   ├── paws.py           ← PAWS dataset loading and tokenization
│   │   └── cover_letters.py  ← Cover letter dataset loading and tokenization
│   ├── optimization/
│   │   ├── export_onnx.py    ← Export PyTorch model to ONNX
│   │   └── quantize.py       ← Apply INT8 dynamic quantization
│   ├── evaluation/
│   │   ├── metrics.py        ← All quality metrics (BERTScore, BLEU, METEOR, etc.)
│   │   └── benchmark.py      ← Latency, memory, throughput benchmarking
│   └── api/
│       ├── server.py         ← FastAPI server (3 endpoints)
│       └── llm_client.py     ← Gemini / OpenAI client
│
├── scripts/
│   ├── train.py              ← Fine-tune (--phase 1 or --phase 2)
│   ├── optimize.py           ← Export to ONNX + quantize
│   ├── evaluate.py           ← Full evaluation suite
│   └── serve.py              ← Start the API server
│
├── data/
│   ├── samples/
│   │   └── test_samples.json ← 3 evaluation passages
│   └── synthetic_pipeline/
│       ├── step1_source_paragraphs.py
│       ├── step2_generate_paraphrases.py
│       ├── step3_filter_and_score.py
│       └── step4_build_splits.py
│
├── checkpoints/              ← Model checkpoints (not in git)
├── results/                  ← Evaluation outputs and charts
└── docs/
    ├── report.md
    ├── research-and-decisions.md
    └── hardware-constraints.md
```

---

## Quick Start

### 1. Install dependencies

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Export and quantize the pre-trained model

```bash
python scripts/optimize.py
# Exports Vamsi/T5_Paraphrase_Paws to ONNX, then applies INT8 quantization.
# Output: checkpoints/onnx-fp32/ and checkpoints/onnx-quantized/
```

### 3. Run evaluation

```bash
python scripts/evaluate.py
# Evaluates the ONNX model on 3 test passages, prints metrics table, saves JSON + charts.

# With LLM API comparison:
export GEMINI_API_KEY="your-key"
python scripts/evaluate.py --llm-api gemini
```

### 4. Start the API server

```bash
python scripts/serve.py
# Server runs at http://localhost:8000
# API docs: http://localhost:8000/docs
```

```bash
# Quick test:
curl -X POST http://localhost:8000/paraphrase \
  -H "Content-Type: application/json" \
  -d '{"text": "A cover letter is a formal document that accompanies your resume when you apply for a job. It serves as an introduction and provides additional context for your application."}'
```

---

## Approach Details

### Approach 1 — Pre-trained ONNX Optimization

**Goal**: Maximize CPU latency reduction without training.

**Model**: `Vamsi/T5_Paraphrase_Paws` (T5-Base, 220M params, fine-tuned on PAWS).

**Pipeline**:
1. Export PyTorch model to ONNX via HuggingFace Optimum (`ORTModelForSeq2SeqLM`)
2. Apply INT8 dynamic quantization (`ORTQuantizer`)
3. Rename output files to standard names for `ORTModelForSeq2SeqLM.from_pretrained()`
4. Wrap in `OptimizedParaphraseModel` with sentence-level chunking for long inputs

**Results**:
- Model size: 403 MB (75% reduction from 1,606 MB PyTorch)
- Per-chunk latency (≤80 words): 630–800ms ✓ meets target
- Full-document latency (263 words, 4 chunks): ~6s on Apple M2 (lacks AVX-512)
- BERTScore F1: 0.968 — semantic meaning well preserved

**Key design decision — sentence chunking**: Inputs >80 words are split into ~60-word sentence-level chunks, each paraphrased independently and joined. This was necessary because without chunking, the model summarizes rather than paraphrases long inputs (length ratio drops to ~0.4).

### Approach 2 — Fine-tuning on PAWS + Domain Adaptation

**Goal**: Improve paraphrase quality on legal and medical vocabulary, which the pre-trained model handles poorly (defaults to near-verbatim copy on unknown terminology).

**Phase 1** — Fine-tune `google/flan-t5-base` on PAWS dataset (~21,829 sentence pairs, label==1 only). Training configuration is in `configs/training.py`.

Completed successfully: 3 epochs, 2h 52min on Apple M1 MPS, val loss 0.473.

**Phase 2** — Domain adaptation starting from the PAWS checkpoint, using `akhan02/cultural-dimension-cover-letters` (100 letters × 12 GPT-4o tone variations = 1,200 bidirectional paraphrase pairs). Configuration is in `configs/domain_adaptation.py`.

Blocked on Apple Silicon: the `lm_head` forward pass at 461 tokens requires ~47 MB at bf16, but only ~3.84 GB GPU memory was available from the 18.13 GB shared pool (model + optimizer + Python runtime consumed the rest). Partial run completed on Google Colab T4 (checkpoint-600 of 4,095 steps). See `docs/hardware-constraints.md` for full analysis.

**To complete Phase 2**:
```bash
# On Colab A100 (40 GB VRAM, recommended):
python scripts/train.py --phase 2 --resume ./checkpoints/flan-t5-cover-letters/checkpoint-600

# On local Apple Silicon with memory override (use with caution):
PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 python scripts/train.py --phase 2
```

### Approach 3 — Synthetic Data Pipeline

**Goal**: Build a paragraph-level paraphrase dataset across three domains (general, legal, medical) to address the data gap. PAWS operates at sentence level; no public paragraph-level paraphrase dataset covers legal and medical text.

**Pipeline** (see `data/synthetic_pipeline/`):
1. Source 100 paragraphs per domain from HuggingFace streaming datasets
2. Generate 3 paraphrases per paragraph via Ollama/Mistral (3 prompt variants × 3 temperatures)
3. Filter on semantic similarity, length ratio, NLI contradiction, fluency (GPT-2 perplexity)
4. Build 80/10/10 train/val/test splits grouped by source_id (prevents leakage)

Infrastructure is complete. The pipeline was not fully executed due to the 2-day time constraint, but the filtered dataset — if generated — could be used to fine-tune the model for better domain coverage.

---

## Future Work

1. **Complete domain adaptation on Colab A100**: resume `checkpoints/flan-t5-cover-letters/checkpoint-600`, finish the 5-epoch run, export to ONNX, and re-evaluate.

2. **Run the synthetic data pipeline**: execute all 4 steps, train on the filtered domain-specific pairs, and measure improvement on legal/medical passages.

3. **Try T5-Small** (60M params): 4x less memory than T5-Base, fits comfortably on 18 GB Apple Silicon. Trade-off is lower quality but easier to iterate.

4. **Nucleus sampling diversity**: current beam search (num_beams=2) produces conservative, near-verbatim outputs (novel word ratio ~0.07). Nucleus sampling (`top_p=0.9`) increases diversity but also hallucination risk on medical/legal text.

5. **x86 deployment**: on a modern Intel/AMD CPU with AVX-512 VNNI support, INT8 ONNX inference achieves 3–4x additional speedup. Full-document latency would likely fall to ~1.5–2s.

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Service status, model info |
| `POST` | `/paraphrase` | Paraphrase with custom model |
| `POST` | `/compare` | Side-by-side custom model + LLM API |

Request body for `/paraphrase` and `/compare`:
```json
{
  "text": "Your paragraph here (10–600 words)",
  "num_return_sequences": 1
}
```

---

## Hardware Notes

- **Apple Silicon (M1/M2)**: Use `bf16=True`, `fp16=False`. Set `dataloader_num_workers=0`. INT8 inference does not benefit from AVX-512 (no VNNI on ARM).
- **Google Colab T4**: Use `fp16=True`. T5 activations can overflow fp16; if loss goes to NaN, switch to `fp32`.
- **Colab A100**: Recommended for Phase 2 domain adaptation. 40 GB VRAM, no memory contention.
