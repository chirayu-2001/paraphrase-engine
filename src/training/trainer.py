"""Seq2Seq trainer setup and training loop for both Phase 1 and Phase 2."""
import logging
import os
from typing import Optional, Union

from transformers import (
    T5ForConditionalGeneration,
    AutoTokenizer,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
)
from datasets import DatasetDict

from configs.training import ProjectConfig
from configs.domain_adaptation import ProjectConfigV2

logger = logging.getLogger(__name__)


def build_training_args(cfg: Union[ProjectConfig, ProjectConfigV2]) -> Seq2SeqTrainingArguments:
    tc = cfg.training
    os.makedirs(tc.output_dir, exist_ok=True)

    return Seq2SeqTrainingArguments(
        output_dir=tc.output_dir,
        num_train_epochs=tc.num_train_epochs,
        per_device_train_batch_size=tc.per_device_train_batch_size,
        per_device_eval_batch_size=tc.per_device_eval_batch_size,
        gradient_accumulation_steps=tc.gradient_accumulation_steps,
        learning_rate=tc.learning_rate,
        warmup_steps=tc.warmup_steps,
        weight_decay=tc.weight_decay,
        bf16=tc.bf16,
        fp16=tc.fp16,
        gradient_checkpointing=tc.gradient_checkpointing,
        predict_with_generate=tc.predict_with_generate,
        eval_strategy=tc.eval_strategy,
        save_strategy=tc.save_strategy,
        logging_steps=tc.logging_steps,
        save_total_limit=tc.save_total_limit,
        load_best_model_at_end=tc.load_best_model_at_end,
        metric_for_best_model=tc.metric_for_best_model,
        greater_is_better=tc.greater_is_better,
        dataloader_num_workers=tc.dataloader_num_workers,
        dataloader_pin_memory=tc.dataloader_pin_memory,
        report_to=tc.report_to,
        optim=getattr(tc, "optim", "adamw_torch"),
    )


def load_model_and_tokenizer(cfg: Union[ProjectConfig, ProjectConfigV2]):
    logger.info("Loading model: %s", cfg.model.model_name)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.model_name)
    model = T5ForConditionalGeneration.from_pretrained(cfg.model.model_name)
    logger.info(
        "Model loaded — parameters: %s M",
        round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
    )

    if getattr(cfg.training, "freeze_encoder", False):
        logger.info("Freezing encoder parameters...")
        for param in model.get_encoder().parameters():
            param.requires_grad = False

    return model, tokenizer


def run_training(
    cfg: Union[ProjectConfig, ProjectConfigV2],
    tokenized_datasets: DatasetDict,
    resume_from_checkpoint: Optional[str] = None,
) -> Seq2SeqTrainer:
    model, tokenizer = load_model_and_tokenizer(cfg)
    training_args = build_training_args(cfg)
    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model, padding=True)

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    checkpoint = resume_from_checkpoint or cfg.model.resume_from_checkpoint
    logger.info("Starting training (resume_from_checkpoint=%s)...", checkpoint)
    trainer.train(resume_from_checkpoint=checkpoint)

    logger.info("Saving best model to %s", training_args.output_dir)
    trainer.save_model(training_args.output_dir)
    tokenizer.save_pretrained(training_args.output_dir)

    return trainer
