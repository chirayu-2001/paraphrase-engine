"""Configuration for Phase 1 fine-tuning: PAWS general paraphrase training."""
from dataclasses import dataclass, field
from typing import Optional
import platform


def _is_apple_silicon() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "arm64"


@dataclass
class DataConfig:
    dataset_name: str = "paws"
    dataset_config: str = "labeled_final"
    # 400 words ~= 520 tokens at 1.3 tokens/word, plus the task prefix.
    # 640 leaves headroom for the longest in-spec inputs.
    max_input_length: int = 640
    max_target_length: int = 640
    # None = use full dataset; set an int to use a random subset
    train_subset_size: Optional[int] = None
    val_subset_size: Optional[int] = None
    seed: int = 42
    task_prefix: str = "paraphrase: "


@dataclass
class ModelConfig:
    model_name: str = "google/flan-t5-base"
    # Path to resume from a saved checkpoint; None = train from scratch
    resume_from_checkpoint: Optional[str] = None


@dataclass
class TrainingConfig:
    output_dir: str = "./checkpoints/flan-t5-paws"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 8
    # Effective batch = per_device_train_batch_size × gradient_accumulation_steps
    gradient_accumulation_steps: int = 2
    learning_rate: float = 2e-4
    warmup_steps: int = 200
    weight_decay: float = 0.01
    # bf16 is the right choice for Apple MPS; fp16 is for CUDA (Colab T4)
    bf16: bool = field(default_factory=_is_apple_silicon)
    fp16: bool = field(default_factory=lambda: not _is_apple_silicon())
    gradient_checkpointing: bool = True
    # Turn off generation during training — eval_loss is sufficient for checkpoint selection
    predict_with_generate: bool = False
    eval_strategy: str = "epoch"
    save_strategy: str = "epoch"
    logging_steps: int = 50
    save_total_limit: int = 3
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_loss"
    greater_is_better: bool = False
    # Must be 0 on Apple MPS — multiprocessing + MPS causes crashes
    dataloader_num_workers: int = field(default_factory=lambda: 0 if _is_apple_silicon() else 4)
    # pin_memory is not supported on MPS
    dataloader_pin_memory: bool = field(default_factory=lambda: not _is_apple_silicon())
    report_to: str = "none"
    freeze_encoder: bool = False


@dataclass
class GenerationConfig:
    num_beams: int = 4
    max_new_tokens: int = 512
    length_penalty: float = 1.5
    no_repeat_ngram_size: int = 3
    early_stopping: bool = True
    # Output must be at least 80% of input token length (task requirement)
    min_length_ratio: float = 0.8
    # Must match DataConfig.max_input_length so inference does not truncate inputs
    # that training was able to see in full
    max_input_length: int = 640


@dataclass
class ProjectConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)


def colab_config(precision: str = "fp16") -> ProjectConfig:
    """
    Colab (T4 GPU) configuration.

    WARNING on precision: T5 / Flan-T5 were trained in bf16 and their activations
    routinely overflow fp16, which causes NaN/inf losses. The T4 (Turing) has no
    bf16 support, so the only fully stable option on T4 is fp32. fp16 is faster
    but risky; if you see the loss go to NaN, switch to precision="fp32".

      precision="fp16"  -> fast, lower memory, may NaN on T5 (default)
      precision="fp32"  -> stable, ~1.6x memory, slower
    """
    cfg = ProjectConfig()
    cfg.training.bf16 = False
    cfg.training.fp16 = (precision == "fp16")
    cfg.training.dataloader_num_workers = 4
    cfg.training.dataloader_pin_memory = True
    cfg.training.output_dir = "/content/drive/MyDrive/flan-t5-paws"
    return cfg
