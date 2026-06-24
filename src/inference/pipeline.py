"""
HuggingFace and ONNX inference pipelines for fine-tuned models.

Use this module to run inference on the fine-tuned Flan-T5 checkpoints
(produced by scripts/train.py).  For the pre-trained ONNX model, use
src/models/optimized.py instead.
"""
import logging
import time
from typing import Union

import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration

from configs.training import GenerationConfig

logger = logging.getLogger(__name__)


class ParaphraseInferencePipeline:
    """
    Standard HuggingFace inference pipeline for fine-tuned checkpoints.
    Used for quality evaluation before ONNX export.
    """

    def __init__(self, model_path: str, gen_cfg: GenerationConfig, force_cpu: bool = False):
        self.gen_cfg = gen_cfg
        logger.info("Loading HF model from %s", model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = T5ForConditionalGeneration.from_pretrained(model_path)
        self.model.eval()

        # The latency target is CPU-specific.  force_cpu makes the benchmark
        # honest on machines that would otherwise select MPS/CUDA.
        if force_cpu:
            self.device = torch.device("cpu")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        self.model.to(self.device)
        logger.info("Model running on: %s", self.device)

    def paraphrase(self, text: str, task_prefix: str = "paraphrase: ") -> dict:
        input_text = task_prefix + text
        max_len = self.gen_cfg.max_input_length

        full_len = self.tokenizer(input_text, return_tensors="pt")["input_ids"].shape[1]
        if full_len > max_len:
            logger.warning(
                "Input truncated: %d tokens > max_input_length %d.",
                full_len, max_len,
            )

        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            max_length=max_len,
            truncation=True,
        ).to(self.device)

        input_token_count = inputs["input_ids"].shape[1]
        min_len = int(input_token_count * self.gen_cfg.min_length_ratio)

        start = time.perf_counter()
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                num_beams=self.gen_cfg.num_beams,
                max_new_tokens=self.gen_cfg.max_new_tokens,
                min_length=min_len,
                length_penalty=self.gen_cfg.length_penalty,
                no_repeat_ngram_size=self.gen_cfg.no_repeat_ngram_size,
                early_stopping=self.gen_cfg.early_stopping,
            )
        latency_ms = (time.perf_counter() - start) * 1000

        paraphrased = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)

        return {
            "output": paraphrased,
            "latency_ms": round(latency_ms, 2),
            "input_tokens": input_token_count,
            "output_tokens": output_ids.shape[1],
        }


class ONNXParaphrasePipeline:
    """
    ONNX Runtime inference pipeline for optimized CPU deployment.
    Use this for benchmarking and production — targets < 800ms on CPU.
    """

    def __init__(self, onnx_model_path: str, gen_cfg: GenerationConfig):
        try:
            from optimum.onnxruntime import ORTModelForSeq2SeqLM
        except ImportError as e:
            raise ImportError("Install optimum[onnxruntime] to use the ONNX pipeline.") from e

        self.gen_cfg = gen_cfg
        logger.info("Loading ONNX model from %s", onnx_model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(onnx_model_path)
        self.model = ORTModelForSeq2SeqLM.from_pretrained(onnx_model_path)
        logger.info("ONNX model loaded")

    def paraphrase(self, text: str, task_prefix: str = "paraphrase: ") -> dict:
        input_text = task_prefix + text
        max_len = self.gen_cfg.max_input_length

        full_len = self.tokenizer(input_text, return_tensors="pt")["input_ids"].shape[1]
        if full_len > max_len:
            logger.warning(
                "Input truncated: %d tokens > max_input_length %d.",
                full_len, max_len,
            )

        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            max_length=max_len,
            truncation=True,
        )

        input_token_count = inputs["input_ids"].shape[1]
        min_len = int(input_token_count * self.gen_cfg.min_length_ratio)

        start = time.perf_counter()
        output_ids = self.model.generate(
            **inputs,
            num_beams=self.gen_cfg.num_beams,
            max_new_tokens=self.gen_cfg.max_new_tokens,
            min_length=min_len,
            length_penalty=self.gen_cfg.length_penalty,
            no_repeat_ngram_size=self.gen_cfg.no_repeat_ngram_size,
            early_stopping=self.gen_cfg.early_stopping,
        )
        latency_ms = (time.perf_counter() - start) * 1000

        paraphrased = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)

        return {
            "output": paraphrased,
            "latency_ms": round(latency_ms, 2),
            "input_tokens": input_token_count,
            "output_tokens": output_ids.shape[1],
        }


def get_pipeline(
    model_path: str,
    gen_cfg: GenerationConfig,
    use_onnx: bool = False,
    force_cpu: bool = False,
) -> Union[ParaphraseInferencePipeline, ONNXParaphrasePipeline]:
    if use_onnx:
        return ONNXParaphrasePipeline(model_path, gen_cfg)
    return ParaphraseInferencePipeline(model_path, gen_cfg, force_cpu=force_cpu)
