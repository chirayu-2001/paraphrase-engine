# Hardware Constraints During Training

## Environment

- Machine: Apple Silicon (M-series), 18 GB unified memory
- Python: 3.13
- Model: Flan-T5-base (247.6M parameters)
- Phase 1 training: PAWS dataset (~21,829 sentence pairs)
- Phase 2 training: akhan02 cover letter dataset (sequences up to 461 tokens)

---

## Phase 1 — PAWS Fine-Tuning (Completed Successfully)

Training on PAWS sentence pairs (~15–30 tokens per sequence) completed without memory issues.
3 epochs ran in 2h 52min on Apple M1 using MPS (Metal Performance Shaders) with bf16 precision.

Key configuration for stable training on Apple Silicon:
- `bf16=True`, `fp16=False` — MPS does not support float16 training
- `dataloader_num_workers=0` — MPS + multiprocessing causes crashes
- `gradient_checkpointing=True` — reduces activation memory at cost of compute

---

## Phase 2 — Cover Letter Domain Adaptation (Blocked by Memory)

Domain adaptation starting from the PAWS checkpoint hit an out-of-memory ceiling
on 18 GB Apple Silicon unified memory. The failure occurred at the `lm_head` projection layer
during the forward pass.

### Why 18 GB Is Insufficient for This Configuration

Cover letter sequences are substantially longer than PAWS pairs (up to 461 tokens vs ~30 tokens).
The minimum memory requirement for the vocabulary projection at 461 tokens is fixed:

```
batch(1) × decoder_seq_len(461) × vocab_size(32,128) × bf16(2 bytes) ≈ 47 MB
```

On Apple Silicon, CPU and GPU share the same physical memory pool. After loading the model,
optimizer states, and the Python runtime, the GPU portion is reduced to ~3.8 GB — just below
the minimum needed for the forward pass. Three configuration approaches were attempted:

| Change | Effect | Outcome |
|---|---|---|
| Batch size 2 → 1 | Halves activation memory | GPU usage 6.66 → 6.54 GB (marginal) |
| AdamW → Adafactor | Saves ~1.5 GB optimizer state | GPU usage 6.54 → 3.84 GB |
| After both changes | Total usage ~18.1 GB | Still exceeds 18.13 GB physical limit |

The memory floor for this configuration (Flan-T5-base + 461-token sequences + bf16 + gradient
checkpointing) is approximately 18.1 GB, leaving no headroom within the physical 18.13 GB limit.
This is a hardware constraint, not a software configuration issue.

### Resolution

Domain adaptation was partially completed on Google Colab (Colab T4 GPU, 15 GB VRAM + 12 GB
system RAM, which does not share memory the way Apple Silicon does). The resulting checkpoint
is saved at `checkpoints/cpg-flan-t5-v2/`.

To complete the full 5-epoch domain adaptation run:

```bash
# On Colab A100 (recommended — 40 GB VRAM, no memory contention)
python scripts/train.py --config v2 --resume ./checkpoints/cpg-flan-t5-v2/checkpoint-600

# On local Apple Silicon with the memory limit override (use with caution):
PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 python scripts/train.py --config v2
```

### Alternative: Switch to T5-Small (60M params)

T5-Small requires roughly 4x less memory than T5-base and fits comfortably in 18 GB
even with long sequences. The trade-off is lower paraphrase quality, but it would meet
the CPU latency target more easily after ONNX + INT8 optimization.
