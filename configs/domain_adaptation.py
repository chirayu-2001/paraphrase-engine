"""
Configuration for Phase 2: cover letter domain adaptation.

Dataset strategy:
  akhan02/cultural-dimension-cover-letters  (training)
    100 original cover letters × 12 GPT-4o tone variations = 1,200 paraphrase pairs.
    Each (original, variation) pair preserves content while varying expression —
    exactly the paraphrase signal the PAWS-trained model lacks for this domain.

  ShashiVish/cover-letter-dataset  (test / evaluation)
    813 real cover letters used as the held-out evaluation corpus.

Training strategy: continual fine-tuning from the PAWS checkpoint.
  - Starts from ./checkpoints/flan-t5-paws (already knows paraphrasing)
  - Adapts to cover letter vocabulary and structure
  - Lower LR prevents overwriting the PAWS generalisation
  - More epochs compensate for the small dataset (960 train pairs)
"""
from dataclasses import dataclass, field
from typing import Optional
import platform


def _is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


@dataclass
class DataConfigV2:
    train_dataset_name: str = "akhan02/cultural-dimension-cover-letters"
    eval_dataset_name: str = "ShashiVish/cover-letter-dataset"
    max_input_length: int = 384
    max_target_length: int = 384
    train_val_split: float = 0.2       # 80% train / 20% val from akhan02
    seed: int = 42
    task_prefix: str = "paraphrase: "
    # Variation columns in akhan02 used as paraphrase targets
    variation_columns: tuple = (
        "Individualism_Cover_Letter",
        "Collectivism_Cover_Letter",
        "Long_Term_Orientation_Cover_Letter",
        "Short_Term_Orientation_Cover_Letter",
        "Masculinity_Cover_Letter",
        "Femininity_Cover_Letter",
        "High_Power_Distance_Cover_Letter",
        "Low_Power_Distance_Cover_Letter",
        "High_Uncertainty_Avoidance_Index_Cover_Letter",
        "Low_Uncertainty_Avoidance_Index_Cover_Letter",
        "Indulgence_Cover_Letter",
        "Restraint_Cover_Letter",
    )


@dataclass
class ModelConfigV2:
    # Load weights from the PAWS-trained checkpoint as the starting point.
    # from_pretrained() loads weights only — no optimizer/scheduler state —
    # so training begins fresh on the cover letter data.
    model_name: str = "./checkpoints/flan-t5-paws"
    resume_from_checkpoint: Optional[str] = None


@dataclass
class TrainingConfigV2:
    output_dir: str = "./checkpoints/flan-t5-cover-letters"
    num_train_epochs: int = 5
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    # Larger effective batch for stability on a small dataset (960 pairs)
    gradient_accumulation_steps: int = 16
    # Lower LR than Phase 1 (2e-4) — we are adapting, not training from scratch
    learning_rate: float = 8e-5
    warmup_steps: int = 50
    weight_decay: float = 0.01
    bf16: bool = field(default_factory=_is_apple_silicon)
    fp16: bool = field(default_factory=lambda: not _is_apple_silicon())
    gradient_checkpointing: bool = True
    predict_with_generate: bool = False
    eval_strategy: str = "epoch"
    save_strategy: str = "epoch"
    logging_steps: int = 20
    save_total_limit: int = 3
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_loss"
    greater_is_better: bool = False
    dataloader_num_workers: int = field(default_factory=lambda: 0 if _is_apple_silicon() else 4)
    dataloader_pin_memory: bool = field(default_factory=lambda: not _is_apple_silicon())
    report_to: str = "none"
    optim: str = "adafactor"    # saves ~1.5 GB vs AdamW on Apple Silicon
    freeze_encoder: bool = True  # freeze encoder; only adapt the decoder


@dataclass
class ProjectConfigV2:
    data: DataConfigV2 = field(default_factory=DataConfigV2)
    model: ModelConfigV2 = field(default_factory=ModelConfigV2)
    training: TrainingConfigV2 = field(default_factory=TrainingConfigV2)


def colab_config_v2() -> ProjectConfigV2:
    """Colab (A100 recommended) configuration for domain adaptation."""
    cfg = ProjectConfigV2()
    cfg.training.bf16 = False
    cfg.training.fp16 = True
    cfg.training.per_device_train_batch_size = 8
    cfg.training.per_device_eval_batch_size = 8
    cfg.training.gradient_accumulation_steps = 4
    cfg.training.dataloader_num_workers = 4
    cfg.training.dataloader_pin_memory = True
    cfg.training.output_dir = "/content/drive/MyDrive/flan-t5-cover-letters"
    cfg.model.model_name = "/content/drive/MyDrive/flan-t5-paws"
    return cfg
