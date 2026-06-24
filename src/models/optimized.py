"""ONNX-optimized paraphrase model wrapper (same interface as ParaphraseModel)."""
import logging
import os
import re
import time

from configs import inference as config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _has_onnx_files(directory: str) -> bool:
    return any(f.endswith(".onnx") for f in os.listdir(directory))


class OptimizedParaphraseModel:
    """
    Wrapper for the INT8-quantized ONNX T5 paraphrase model.
    Provides the same interface as ParaphraseModel but uses ONNX Runtime
    for faster CPU inference.

    Auto-selects the best available model:
      quantized ONNX  (PRETRAINED_ONNX_DIR)       ← preferred
      plain ONNX      (PRETRAINED_ONNX_FP32_DIR)  ← fallback
    """

    def __init__(self, model_path: str = None):
        from optimum.onnxruntime import ORTModelForSeq2SeqLM
        from transformers import T5Tokenizer

        if model_path is None:
            if os.path.exists(config.PRETRAINED_ONNX_DIR) and _has_onnx_files(config.PRETRAINED_ONNX_DIR):
                model_path = config.PRETRAINED_ONNX_DIR
                self.model_variant = "quantized_onnx"
            elif os.path.exists(config.PRETRAINED_ONNX_FP32_DIR) and _has_onnx_files(config.PRETRAINED_ONNX_FP32_DIR):
                model_path = config.PRETRAINED_ONNX_FP32_DIR
                self.model_variant = "onnx"
                logger.warning("Quantized model not found; using plain ONNX model.")
            else:
                raise FileNotFoundError(
                    "Neither quantized nor plain ONNX model found. "
                    "Run: python scripts/optimize.py"
                )

        self.model_path = model_path
        logger.info("Loading optimized model from: %s", model_path)

        self.tokenizer = T5Tokenizer.from_pretrained(model_path, legacy=False)
        self.model = ORTModelForSeq2SeqLM.from_pretrained(model_path)

        logger.info("Optimized model loaded (%s)", self.model_variant)

    def _prepare_input(self, text: str) -> str:
        return f"paraphrase: {text.strip()}"

    def _paraphrase_chunk(self, chunk: str) -> str:
        inputs = self.tokenizer(
            self._prepare_input(chunk),
            max_length=config.MAX_INPUT_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        outputs = self.model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=config.MAX_OUTPUT_LENGTH,
            min_length=config.MIN_LENGTH,
            num_beams=config.NUM_BEAMS,
            num_return_sequences=1,
            no_repeat_ngram_size=config.NO_REPEAT_NGRAM_SIZE,
            length_penalty=config.LENGTH_PENALTY,
            early_stopping=config.EARLY_STOPPING,
        )
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True, clean_up_tokenization_spaces=True)

    def _paraphrase_long(self, text: str) -> str:
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text.strip())
        chunks, current_chunk, current_count = [], [], 0
        for sent in sentences:
            wc = len(sent.split())
            if current_count + wc > config.CHUNK_SIZE and current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk, current_count = [sent], wc
            else:
                current_chunk.append(sent)
                current_count += wc
        if current_chunk:
            chunks.append(" ".join(current_chunk))
        return " ".join(self._paraphrase_chunk(c) for c in chunks)

    def paraphrase(self, text: str, num_return_sequences: int = 1) -> dict:
        """
        Generate a paraphrase of the input text using the ONNX model.

        Long inputs (> CHUNK_THRESHOLD words) are sentence-chunked to maintain
        the 80% length requirement and stay within the latency target.
        Returns the same dict schema as ParaphraseModel.paraphrase().
        """
        input_word_count = len(text.split())
        start = time.perf_counter()

        if input_word_count > config.CHUNK_THRESHOLD:
            output_text = self._paraphrase_long(text)
        else:
            output_text = self._paraphrase_chunk(text)

        latency_ms = (time.perf_counter() - start) * 1000

        primary_output = output_text[0] if isinstance(output_text, list) else output_text
        output_word_count = len(primary_output.split())
        length_ratio = output_word_count / input_word_count if input_word_count > 0 else 0.0

        return {
            "input_text": text,
            "output_text": output_text,
            "input_word_count": input_word_count,
            "output_word_count": output_word_count,
            "length_ratio": round(length_ratio, 4),
            "latency_ms": round(latency_ms, 2),
            "meets_length_requirement": length_ratio >= config.MIN_OUTPUT_LENGTH_RATIO,
            "model_variant": self.model_variant,
        }

    def get_model_info(self) -> dict:
        onnx_size_mb = sum(
            os.path.getsize(os.path.join(self.model_path, f)) / (1024 ** 2)
            for f in os.listdir(self.model_path)
            if f.endswith(".onnx")
        )
        return {
            "model_path": self.model_path,
            "model_variant": self.model_variant,
            "onnx_files_size_mb": round(onnx_size_mb, 1),
        }
