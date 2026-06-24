# Paraphrase Generation System — Research Notes & Decisions

## Table of Contents
1. [Task Overview](#task-overview)
2. [Fine-Tuning Techniques](#fine-tuning-techniques)
3. [Base Model Selection](#base-model-selection)
4. [Model Architecture & Key Concepts](#model-architecture--key-concepts)
5. [Hardware & Training Time](#hardware--training-time)
6. [Flan-T5 vs T5 Decision](#flan-t5-vs-t5-decision)
7. [Epochs, Batch Size & Data Strategy](#epochs-batch-size--data-strategy)
8. [Final Training Plan](#final-training-plan)

---

## Task Overview

**Objective:** Build a Custom Paraphrase Generation (CPG) system that rewrites medium-length paragraphs (200–400 words) while preserving meaning, then compare it against a commercial LLM API.

**Core Requirements:**
- Transformer-based encoder-decoder model, trained or fine-tuned for paragraph-level paraphrasing
- Input up to 400 words, output at least 80% of input length
- CPU latency target: < 800ms for inputs under 400 words
- Optimization via quantization, distillation, or pruning
- Evaluate on 3 test passages: cover letter (provided), legal domain text, medical domain text
- Compare CPG vs LLM API on: latency, memory, throughput, and output quality

**Deliverables:**
- Modular repo/notebook: training, inference, API, evaluation as separate components
- Report: model choices, evaluation results, trade-offs, optimization steps, error analysis, improvements

**Key constraint not to miss:**
- Output length must be at least 80% of input — enforce via `min_length` in generation config
- Paraphrasing is NOT summarization — all key information must be preserved
- Latency target is specifically on CPU — benchmark accordingly, after model warm-up

---

## Fine-Tuning Techniques

### Decision: Full Fine-Tuning (not LoRA / QLoRA)

**LoRA and QLoRA** were designed to solve one problem: fine-tuning very large models (7B+ parameters) on limited GPU memory. They freeze the base model and only train small low-rank adapter matrices.

**Why they are not the right choice here:**

| Model | Params | Full Fine-tune feasible? |
|---|---|---|
| `t5-small` | 60M | Yes, easily |
| `t5-base` | 220M | Yes, comfortably on single GPU |
| `flan-t5-base` | 248M | Yes |
| `t5-large` | 770M | Borderline — LoRA starts making sense |
| `llama-3-8B` | 8B | QLoRA shines here |

For T5/BART scale models, full fine-tuning gives better task-specific performance than LoRA adapters.

**Correct workflow:**
```
Fine-tune at full precision  →  Quantize post-training for CPU speed
```
This separation is cleaner and more controllable than mixing quantization into training via QLoRA.

**When to use each technique:**

| Base model | Use |
|---|---|
| T5-small / T5-base / BART-base | Full fine-tuning |
| Flan-T5-large / T5-XL | LoRA (saves GPU memory) |
| Llama / Mistral 7B+ | QLoRA |

---

## Base Model Selection

### Architecture Decision: Encoder-Decoder

Paraphrasing is a sequence-to-sequence task. This determines the architecture:

| Architecture | Fit | Reason |
|---|---|---|
| Encoder-Decoder (T5, BART) | Best | Reads full input, then generates full output |
| Decoder-only (GPT, Llama) | Poor | No dedicated encoding phase — prompting-based only |
| Encoder-only (BERT) | No | Cannot generate text |

### Size vs CPU Latency (most critical constraint)

| Model | Params | Raw CPU | After ONNX + INT8 | Quality |
|---|---|---|---|---|
| `t5-small` | 60M | ~150ms | ~60ms | Low |
| `t5-base` | 220M | ~500ms | ~180ms | Good |
| `bart-base` | 139M | ~350ms | ~130ms | Good |
| `flan-t5-base` | 248M | ~550ms | ~200ms | Better |
| `t5-large` | 770M | ~1800ms | ~700ms | High |
| `bart-large` | 406M | ~1000ms | ~400ms | High |

After ONNX export + INT8 quantization: roughly 3–5x speedup on CPU.

### Pre-training Alignment

| Model | Pre-training | Paraphrase Alignment |
|---|---|---|
| T5 | Text-to-Text on C4, denoising + multi-task | High |
| Flan-T5 | T5 + instruction tuning on 1800+ tasks | Very High |
| BART | Denoising autoencoder (mask, shuffle, delete, rotate) | High |
| PEGASUS | Gap-sentence prediction | Moderate — designed for summarization, tends to compress |

### Pre-fine-tuned Checkpoints on HuggingFace

Worth evaluating before training from scratch:

| Model | HF ID | Notes |
|---|---|---|
| Parrot | `prithivida/parrot_paraphraser_on_T5` | T5-base, good diversity |
| Vamsi T5 | `Vamsi/T5_Paraphrase_Paws` | T5-base on PAWS |
| Humarin | `humarin/chatgpt_paraphraser_on_T5_base` | T5-base, strong semantic fidelity |

**Strategy:** Run these on the 3 test passages first. If quality is sufficient, skip fine-tuning and go straight to ONNX optimization.

### Final Model Decision: `google/flan-t5-base`

- Best quality at this size due to instruction tuning
- 248M params — hits CPU target after ONNX + INT8
- Same code as vanilla T5, just swap the model name

---

## Model Architecture & Key Concepts

### The Transformer Building Block

Every modern NLP model (T5, BART, GPT) is built on the Transformer. The core mechanism is **Self-Attention**:

For every token, the model asks: "which other tokens in this sequence are most relevant to me?" and weights them accordingly. This is what enables context understanding.

### Encoder-Decoder Flow

```
Input text
    ↓
[ENCODER] — reads entire input, builds rich representation
    ↓
[DECODER] — generates output token by token,
             attending back to encoder's representation
```

"Read everything first, then write" — exactly suited to paraphrasing.

### T5 Design Choices

| Component | Detail | Impact |
|---|---|---|
| Task prefix | `"paraphrase: "` prepended to input | Essential — tells T5 which task to perform |
| Relative position bias | Learned positional biases, not absolute | Handles variable-length inputs well |
| Shared embeddings | Input and output vocabulary are shared | Efficient, fixed vocabulary |
| Pre-norm | Layer norm before attention | More stable training |

**T5 model sizes:**
```
t5-small:   6 encoder +  6 decoder layers,  512 hidden, 64 heads  =  60M params
t5-base:   12 encoder + 12 decoder layers,  768 hidden, 12 heads  = 220M params
t5-large:  24 encoder + 24 decoder layers, 1024 hidden, 16 heads  = 770M params
```

Flan-T5 is identical architecture to T5 but with additional instruction tuning.

### What Fine-Tuning Actually Does

```
Pre-trained weights (general language knowledge)
    ↓
Feed (input, target) pairs
    ↓
Compute cross-entropy loss per output token:
  loss = -log(probability assigned to the correct token)
    ↓
Backpropagate — nudge all weights slightly
    ↓
Fine-tuned weights (paraphrase-specialized)
```

- ALL weights update in full fine-tuning
- Tokenizer does NOT change
- Architecture does NOT change — only weight values shift

### Key Hyperparameters

**Learning rate — most critical:**
```
Too high (> 5e-4):  loss spikes, catastrophic forgetting
Too low (< 1e-5):   barely learns
Sweet spot:         1e-4 to 3e-4 for flan-t5-base full fine-tune
```
Always use warmup + linear decay: `warmup_steps=200`

**Batch size:**
- `flan-t5-base`: batch 8–16 ideal
- Use `gradient_accumulation_steps` to simulate large batches without memory cost

**Epochs:**
```
1 epoch:   fast, sometimes enough
3 epochs:  standard
5+ epochs: overfitting risk — monitor validation loss
```

**Sequence length:**
```python
max_input_length = 512   # Covers 400 words (1 word ~= 1.3 tokens)
max_target_length = 512
```

### Generation Parameters (Inference)

| Parameter | Recommended | Purpose |
|---|---|---|
| `num_beams` | 4 | Beam search quality/speed tradeoff |
| `max_new_tokens` | 512 | Hard output cap |
| `min_length` | `int(input_len * 0.8)` | Enforce 80% output length requirement |
| `length_penalty` | 1.5 | Favor longer outputs |
| `no_repeat_ngram_size` | 3 | Prevent repetitive paraphrases |
| `early_stopping` | True | Stop when all beams complete |

### Tokenization

T5 uses SentencePiece (32K vocab). Words split into subword pieces:
```
"paraphrasing"   → ["▁para", "phrase", "ing"]
"constitutional" → ["▁constitution", "al"]
```

`max_length=512` is in **tokens**, not words. Always verify inputs are not being truncated:
```python
encoded = tokenizer(text, return_tensors="pt")
print(f"Token count: {encoded['input_ids'].shape[1]}")  # Must be < 512
```

### T5 vs BART Architectural Difference

| | T5 | BART |
|---|---|---|
| Pre-training | Masked span prediction | Denoising (mask, delete, shuffle, rotate) |
| Input format | Requires task prefix `"paraphrase: "` | No prefix needed |
| Tokenizer | SentencePiece (32K vocab) | BPE (50K vocab) |
| Better at | Instruction-following tasks | Fluent text reconstruction |

---

## Hardware & Training Time

### Apple M1 Mac (16GB Unified Memory)

Uses **MPS (Metal Performance Shaders)** backend in PyTorch — not CUDA.

**Critical M1 setup rules:**
- Use `bf16=True`, never `fp16=True` — MPS does not support float16 training well
- Set `PYTORCH_ENABLE_MPS_FALLBACK=1` env variable for unsupported ops
- Set `dataloader_num_workers=0` — MPS + multiprocessing can cause crashes

```python
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

training_args = Seq2SeqTrainingArguments(
    bf16=True,
    fp16=False,
    gradient_checkpointing=True,
    dataloader_num_workers=0,
    ...
)
```

**Memory usage on M1:**

| Model | Total RAM needed | Risk |
|---|---|---|
| flan-t5-base | ~5–6 GB | Comfortable |
| t5-large | ~14 GB | Very tight on 16GB |

### Google Colab Free Tier (T4 GPU)

| Resource | Value |
|---|---|
| GPU | NVIDIA T4 (15GB VRAM) — not guaranteed |
| System RAM | ~12GB |
| Session limit | ~12 hours, idle timeout ~90 min |
| Storage | ~78GB (temporary — save to Drive) |

**T4-specific setup:**
```python
training_args = Seq2SeqTrainingArguments(
    fp16=True,   # T4 CUDA supports fp16
    bf16=False,
    ...
)
```

Always save to Google Drive — storage is lost when session ends.

### Time Comparison: M1 vs Colab T4 (flan-t5-base, PAWS filtered ~24.7K examples)

| Platform | Time per epoch | 3 epochs total |
|---|---|---|
| Colab T4 (fp16) | ~28–32 min | ~1.5 hrs |
| M1 Mac (bf16, MPS) | ~55–65 min | ~3 hrs |
| Colab Pro A100 | ~8–10 min | ~25 min |

---

## Flan-T5 vs T5 Decision

### Decision: Use `google/flan-t5-base`

**Why Flan-T5 is a better starting point:**

```
Vanilla T5:   Knows language, task instructions are vague
Flan-T5:      Already knows "paraphrase:", "translate:", "summarize:" etc.
              Instruction-tuned on 1800+ tasks
```

Fine-tuning on top of Flan-T5 means:
- Fewer training steps needed
- Faster convergence
- Better final model quality
- Identical code — just swap the model name

**On catastrophic forgetting concern:**
This is only a real risk when fine-tuning on a huge dataset for many epochs, or when fine-tuning data is very different from instruction tuning format. For PAWS (24.7K examples, 3 epochs), the scale is small enough that you are nudging Flan-T5 toward paraphrasing, not replacing what it knows.

```python
# Switch from:
model = T5ForConditionalGeneration.from_pretrained("t5-base")

# To:
model = T5ForConditionalGeneration.from_pretrained("google/flan-t5-base")
tokenizer = T5Tokenizer.from_pretrained("google/flan-t5-base")
```

---

## Epochs, Batch Size & Data Strategy

### Key Insight: Steps Matter More Than Epochs

An epoch is an arbitrary unit. What matters is **total steps** (total examples seen):

```
3 epochs  × 49K examples = 147K total examples seen
15 epochs × 10K examples ≈ 150K total examples seen  (roughly equivalent)
```

For Colab reliability, use `max_steps` instead of `num_train_epochs` — this gives precise control and clean resume points:

```python
training_args = Seq2SeqTrainingArguments(
    max_steps=6000,
    save_steps=300,          # Save every ~10 min on T4
    eval_steps=300,
    save_total_limit=5,
    load_best_model_at_end=True,
    ...
)
```

### Resume from Checkpoint

If Colab disconnects, resume from the last saved checkpoint:

```python
trainer.train(resume_from_checkpoint="./cpg-flan-t5/checkpoint-2400")
```

### Smaller Subset Strategy (if needed)

Using a smaller subset per run gives more checkpoints within a fixed time budget:

| | Full dataset (49K) | Subset (15K) |
|---|---|---|
| Diversity | High | Lower |
| Overfitting risk (3 epochs) | Low | Moderate |
| Checkpoints available | 3 | 10+ |
| Colab session risk | Moderate | Low |

If using a subset, always `shuffle(seed=42)` before selecting, and use early stopping.

---

## Final Training Plan

### Final Configuration

| Parameter | Value |
|---|---|
| Model | `google/flan-t5-base` |
| Dataset | PAWS `labeled_final`, filter `label==1` only |
| Train examples | ~24,700 |
| Epochs | 3 |
| Batch size | 8 |
| Gradient accumulation | 2 (effective batch = 16) |
| Learning rate | 2e-4 |
| Warmup steps | 200 |
| Max sequence length | 512 tokens (input and output) |
| Precision (Colab) | `fp16=True` |
| Precision (M1) | `bf16=True` |
| Gradient checkpointing | True |
| Save strategy | Every epoch + every 500 steps |

### Dataset Numbers

```
Steps per epoch (batch=8):  ~3,087
Total steps (3 epochs):     ~9,261
Checkpoint size:            ~950 MB
```

### Parallel Training Strategy

```
t=0 min    Start BOTH simultaneously
           ┌──────────────────────┐    ┌──────────────────────┐
           │  Colab T4            │    │  M1 Local            │
           │  fp16, batch=8       │    │  bf16, batch=8       │
           │  Save to Drive       │    │  Save to ./checkpts  │
           └──────────────────────┘    └──────────────────────┘
                    ↓                           ↓
t=30 min   Colab finishes Epoch 1     M1 still on Epoch 1
                    ↓
           Download checkpoint-3087 from Drive to M1
                    ↓
           Stop M1 training (if still on Epoch 1)
           Resume M1 from Colab's Epoch 1 checkpoint
           Continue Epochs 2 and 3 locally (~2 more hours)
```

**In Colab — save to Drive:**
```python
from google.colab import drive
drive.mount('/content/drive')

training_args = Seq2SeqTrainingArguments(
    output_dir="/content/drive/MyDrive/cpg-flan-t5",
    save_strategy="epoch",
    ...
)
```

**On M1 — resume from Drive checkpoint:**
```python
trainer.train(resume_from_checkpoint="./cpg-flan-t5/checkpoint-3087")
```

### Expected Training Behaviour per Epoch

| Checkpoint | Train Loss | Val Loss | Quality |
|---|---|---|---|
| Epoch 1 | ~1.2–1.5 | ~1.3–1.6 | Noticeably better than zero-shot |
| Epoch 2 | ~0.9–1.1 | ~1.0–1.2 | Solid paraphrases, good diversity |
| Epoch 3 | ~0.7–0.9 | ~0.8–1.0 | Best quality — use for final eval |

If val loss at Epoch 3 is higher than Epoch 2 — use Epoch 2 checkpoint. `load_best_model_at_end=True` handles this automatically.

### Post-Training Pipeline

```
Fine-tuned model (~950MB fp32)
    ↓
Export to ONNX (optimum library)
    ↓
Apply INT8 quantization (ORTQuantizer)  →  ~250MB quantized model
    ↓
Benchmark CPU latency on M1
(target: < 800ms on the 3 test passages)
    ↓
Compare against GPT/Gemini/Claude API
    ↓
Compute BLEU, ROUGE-L, BERTScore
```

**ONNX export:**
```python
from optimum.onnxruntime import ORTModelForSeq2SeqLM

ort_model = ORTModelForSeq2SeqLM.from_pretrained("./cpg-flan-t5-finetuned", export=True)
ort_model.save_pretrained("./cpg-flan-t5-onnx")
```

### Evaluation Metrics

| Metric | Purpose | Tool |
|---|---|---|
| BLEU | N-gram overlap with reference | `evaluate` library |
| ROUGE-L | Longest common subsequence | `evaluate` library |
| BERTScore | Semantic similarity via embeddings | `bert-score` library |
| Latency (ms) | Time to generate on CPU | `time.perf_counter()` |
| Memory (MB) | Peak RAM usage | `tracemalloc` / `psutil` |
| Throughput | Paragraphs/second | Derived from latency |

BERTScore is essential — BLEU/ROUGE alone are insufficient since paraphrases can differ lexically but be semantically equivalent.

### Overall Project Timeline

| Time | Activity |
|---|---|
| Day 1, ~1.5 hrs | Fine-tune on Colab (all 3 epochs) |
| Day 1, parallel | Fine-tune on M1 as backup |
| Day 1, +1 hr | ONNX export + INT8 quantization |
| Day 1, +30 min | CPU latency benchmarking |
| Day 1–2 | LLM API comparison + metric evaluation |
| Day 2–3 | Report writing + code cleanup |

### Required Packages

```bash
pip install transformers datasets evaluate accelerate rouge-score bert-score sentencepiece optimum[onnxruntime]
```
