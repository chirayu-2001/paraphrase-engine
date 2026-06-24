"""
Fine-tune Flan-T5 for paraphrasing.

Phase 1 — PAWS general paraphrase fine-tuning (default):
    python scripts/train.py
    python scripts/train.py --resume ./checkpoints/flan-t5-paws/checkpoint-3087

Phase 2 — Cover letter domain adaptation (continues from Phase 1 checkpoint):
    python scripts/train.py --phase 2
    python scripts/train.py --phase 2 --resume ./checkpoints/flan-t5-cover-letters/checkpoint-600
"""
import argparse
import logging
import os
import sys

os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

# Allow imports from the project root regardless of where the script is called from
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune Flan-T5 for paraphrasing",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=(
            "phases:\n"
            "  1  PAWS general paraphrase fine-tuning (default)\n"
            "  2  Cover letter domain adaptation (continues from Phase 1 checkpoint)\n"
        ),
    )
    parser.add_argument(
        "--phase",
        type=int,
        default=1,
        choices=[1, 2],
        help="Training phase (default: 1)",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to a checkpoint directory to resume training from",
    )
    parser.add_argument(
        "--subset",
        type=int,
        default=None,
        help="(Phase 1 only) Use a random subset of N training examples",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override the default checkpoint output directory",
    )
    return parser.parse_args()


def run_phase1(args):
    from configs.training import ProjectConfig
    from src.data.paws import load_paws, tokenize_dataset
    from src.training.trainer import load_model_and_tokenizer, run_training

    cfg = ProjectConfig()

    if args.subset:
        cfg.data.train_subset_size = args.subset
        logger.info("Using training subset: %d examples", args.subset)

    if args.output_dir:
        cfg.training.output_dir = args.output_dir

    dataset = load_paws(cfg.data)
    _, tokenizer = load_model_and_tokenizer(cfg)
    tokenized = tokenize_dataset(dataset, tokenizer, cfg.data)

    logger.info("Train examples     : %d", len(tokenized["train"]))
    logger.info("Validation examples: %d", len(tokenized["validation"]))
    logger.info("Output dir         : %s", cfg.training.output_dir)

    run_training(cfg, tokenized, resume_from_checkpoint=args.resume)


def run_phase2(args):
    from configs.domain_adaptation import ProjectConfigV2
    from src.data.cover_letters import load_cover_letter_pairs, tokenize_cover_letter_dataset
    from src.training.trainer import load_model_and_tokenizer, run_training

    cfg = ProjectConfigV2()

    if args.output_dir:
        cfg.training.output_dir = args.output_dir

    # Phase 2 loads model weights from the Phase 1 checkpoint via model_name
    # (from_pretrained loads weights only — no optimizer/scheduler state).
    # args.resume is only used if resuming a mid-run Phase 2 checkpoint.
    dataset = load_cover_letter_pairs(cfg.data)
    _, tokenizer = load_model_and_tokenizer(cfg)
    tokenized, test_raw = tokenize_cover_letter_dataset(dataset, tokenizer, cfg.data)

    logger.info("Train pairs        : %d", len(tokenized["train"]))
    logger.info("Validation pairs   : %d", len(tokenized["validation"]))
    logger.info("Test cover letters : %d (ShashiVish, held out)", len(test_raw))
    logger.info("Output dir         : %s", cfg.training.output_dir)
    logger.info("Starting from      : %s (weights only)", cfg.model.model_name)

    run_training(cfg, tokenized, resume_from_checkpoint=args.resume)


def main():
    args = parse_args()
    logger.info("Training phase: %d", args.phase)

    if args.phase == 1:
        run_phase1(args)
    else:
        run_phase2(args)

    logger.info("Training complete.")


if __name__ == "__main__":
    main()
