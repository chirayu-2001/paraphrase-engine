"""PAWS dataset loading and tokenization for Phase 1 fine-tuning."""
import logging
from typing import Optional

from datasets import load_dataset, DatasetDict, Dataset
from transformers import PreTrainedTokenizerBase

from configs.training import DataConfig

logger = logging.getLogger(__name__)


def load_paws(cfg: DataConfig) -> DatasetDict:
    """Load PAWS and keep only positive paraphrase pairs (label == 1)."""
    logger.info("Loading PAWS dataset (%s)...", cfg.dataset_config)
    raw = load_dataset(cfg.dataset_name, cfg.dataset_config)

    filtered = DatasetDict({
        split: raw[split].filter(lambda x: x["label"] == 1)
        for split in raw
    })

    counts = {k: len(v) for k, v in filtered.items()}
    logger.info("Filtered dataset sizes (positives only): %s", counts)
    return filtered


def _maybe_subset(dataset: Dataset, size: Optional[int], seed: int) -> Dataset:
    if size is not None and size < len(dataset):
        return dataset.shuffle(seed=seed).select(range(size))
    return dataset


def tokenize_dataset(
    dataset: DatasetDict,
    tokenizer: PreTrainedTokenizerBase,
    cfg: DataConfig,
) -> DatasetDict:
    """Tokenize PAWS sentence pairs for seq2seq training."""
    logger.info("Tokenizing dataset...")

    def preprocess(batch):
        inputs = [cfg.task_prefix + s for s in batch["sentence1"]]
        model_inputs = tokenizer(
            inputs,
            max_length=cfg.max_input_length,
            truncation=True,
            padding=False,
        )
        labels = tokenizer(
            batch["sentence2"],
            max_length=cfg.max_target_length,
            truncation=True,
            padding=False,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized = dataset.map(
        preprocess,
        batched=True,
        remove_columns=dataset["train"].column_names,
        desc="Tokenizing",
    )

    if cfg.train_subset_size is not None:
        tokenized["train"] = _maybe_subset(tokenized["train"], cfg.train_subset_size, cfg.seed)
        logger.info("Train subset size: %d", len(tokenized["train"]))

    if cfg.val_subset_size is not None:
        tokenized["validation"] = _maybe_subset(tokenized["validation"], cfg.val_subset_size, cfg.seed)
        logger.info("Validation subset size: %d", len(tokenized["validation"]))

    return tokenized
