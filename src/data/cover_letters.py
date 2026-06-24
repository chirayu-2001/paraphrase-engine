"""Cover letter dataset loading and tokenization for Phase 2 domain adaptation."""
import logging
from typing import Tuple

from datasets import Dataset, DatasetDict, load_dataset
from transformers import PreTrainedTokenizerBase

from configs.domain_adaptation import DataConfigV2

logger = logging.getLogger(__name__)


def load_cover_letter_pairs(cfg: DataConfigV2) -> DatasetDict:
    """
    Build paraphrase pairs from two datasets:

    Training pairs — akhan02/cultural-dimension-cover-letters
      100 original cover letters, each rewritten 12 times by GPT-4o into different
      cultural tones. Each (original, variation) pair is a high-quality paraphrase:
      same content, different vocabulary and sentence structure.
      Total pairs: 100 × 12 = 1,200 → 960 train / 240 val (80/20 split).
      Bidirectional pairs are added, doubling this to 2,400.

    Test evaluation — ShashiVish/cover-letter-dataset
      813 real cover letters used as held-out test data to check whether the
      domain-adapted model generalises beyond the 100 training letters.
    """
    logger.info("Loading akhan02/cultural-dimension-cover-letters for training pairs...")
    akhan_ds = load_dataset(cfg.train_dataset_name)["train"]

    pairs = []
    original_col = "Cover_Letter"
    for row in akhan_ds:
        original = row[original_col].strip()
        if not original:
            continue
        for col in cfg.variation_columns:
            variation = row.get(col, "").strip()
            if variation and variation != original:
                pairs.append({"sentence1": original, "sentence2": variation})
                # Bidirectional: model should paraphrase in both directions
                pairs.append({"sentence1": variation, "sentence2": original})

    logger.info("Created %d paraphrase pairs from akhan02 (includes bidirectional)", len(pairs))

    full_ds = Dataset.from_list(pairs).shuffle(seed=cfg.seed)
    split = full_ds.train_test_split(test_size=cfg.train_val_split, seed=cfg.seed)

    logger.info("Train pairs: %d | Validation pairs: %d", len(split["train"]), len(split["test"]))

    logger.info("Loading ShashiVish/cover-letter-dataset for test evaluation...")
    shashi_ds = load_dataset(cfg.eval_dataset_name)
    test_ds = shashi_ds.get("test", shashi_ds[list(shashi_ds.keys())[0]])

    return DatasetDict({
        "train": split["train"],
        "validation": split["test"],
        "test": test_ds,
    })


def tokenize_cover_letter_dataset(
    dataset: DatasetDict,
    tokenizer: PreTrainedTokenizerBase,
    cfg: DataConfigV2,
) -> Tuple[DatasetDict, Dataset]:
    """
    Tokenize the train/validation splits for training.

    Returns:
      tokenized: DatasetDict with tokenized train and validation splits
      test_raw:  Raw ShashiVish test split (for inference evaluation, not training)
    """
    logger.info("Tokenizing cover letter paraphrase pairs...")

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

    train_val = DatasetDict({
        "train": dataset["train"],
        "validation": dataset["validation"],
    })

    tokenized = train_val.map(
        preprocess,
        batched=True,
        remove_columns=["sentence1", "sentence2"],
        desc="Tokenizing",
    )

    return tokenized, dataset["test"]
