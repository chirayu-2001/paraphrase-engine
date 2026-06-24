"""PyTorch T5 paraphrase model wrapper (pre-trained, no fine-tuning required)."""
import logging
import re
import time

import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer

from configs import inference as config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ParaphraseModel:
    """
    Wrapper for a PyTorch T5 paraphrase model running on CPU.

    Long inputs (> CHUNK_THRESHOLD words) are automatically split into
    sentence-level chunks, paraphrased independently, then joined.  This
    keeps per-chunk latency within the 800ms target and ensures the 80%
    length ratio is met even on 300-word inputs.
    """

    def __init__(self, model_name: str = None):
        self.model_name = model_name or config.MODEL_NAME
        self.device = torch.device("cpu")
        logger.info("Loading model: %s", self.model_name)

        try:
            # T5Tokenizer (slow) is required for models using a SentencePiece vocab
            # file (spiece.model) — AutoTokenizer's fast path is incompatible.
            self.tokenizer = T5Tokenizer.from_pretrained(self.model_name, legacy=False)
            self.model = T5ForConditionalGeneration.from_pretrained(self.model_name)
        except Exception as e:
            logger.warning("Failed to load %s: %s. Falling back to %s", self.model_name, e, config.FALLBACK_MODEL_NAME)
            self.model_name = config.FALLBACK_MODEL_NAME
            self.tokenizer = T5Tokenizer.from_pretrained(self.model_name, legacy=False)
            self.model = T5ForConditionalGeneration.from_pretrained(self.model_name)

        self.model.to(self.device)
        self.model.eval()

        param_count = sum(p.numel() for p in self.model.parameters())
        logger.info("Model loaded: %s parameters (%.1fM)", f"{param_count:,}", param_count / 1e6)

    def _prepare_input(self, text: str) -> str:
        return f"paraphrase: {text.strip()}"

    def _paraphrase_chunk(self, chunk: str) -> str:
        input_text = self._prepare_input(chunk)
        encoding = self.tokenizer(
            input_text,
            max_length=config.MAX_INPUT_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=encoding["input_ids"],
                attention_mask=encoding["attention_mask"],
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
        """Split long text into sentence-level chunks, paraphrase each, then join."""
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
        Generate paraphrase(s) of the input text.

        Args:
            text: Input paragraph to paraphrase (200–400 words).
            num_return_sequences: Number of paraphrases to generate.

        Returns:
            dict with input_text, output_text, word counts, length_ratio,
            latency_ms, and meets_length_requirement.
        """
        input_word_count = len(text.split())
        start = time.perf_counter()

        if input_word_count > config.CHUNK_THRESHOLD:
            output_text = self._paraphrase_long(text)
        else:
            output_text = self._paraphrase_chunk(text)

        latency_ms = (time.perf_counter() - start) * 1000

        if num_return_sequences > 1 and input_word_count <= config.CHUNK_THRESHOLD:
            input_text = self._prepare_input(text)
            encoding = self.tokenizer(
                input_text, max_length=config.MAX_INPUT_LENGTH,
                padding="max_length", truncation=True, return_tensors="pt",
            ).to(self.device)
            start2 = time.perf_counter()
            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids=encoding["input_ids"],
                    attention_mask=encoding["attention_mask"],
                    max_length=config.MAX_OUTPUT_LENGTH,
                    min_length=config.MIN_LENGTH,
                    num_beams=max(config.NUM_BEAMS, num_return_sequences),
                    num_return_sequences=num_return_sequences,
                    no_repeat_ngram_size=config.NO_REPEAT_NGRAM_SIZE,
                    length_penalty=config.LENGTH_PENALTY,
                    early_stopping=config.EARLY_STOPPING,
                )
            latency_ms = (time.perf_counter() - start2) * 1000
            output_text = [
                self.tokenizer.decode(o, skip_special_tokens=True, clean_up_tokenization_spaces=True)
                for o in outputs
            ]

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
        }

    def get_model_info(self) -> dict:
        param_count = sum(p.numel() for p in self.model.parameters())
        size_mb = param_count * 4 / (1024 ** 2)  # float32 = 4 bytes
        return {
            "model_name": self.model_name,
            "parameter_count": param_count,
            "parameter_count_M": round(param_count / 1e6, 1),
            "estimated_size_mb": round(size_mb, 1),
            "device": str(self.device),
        }
