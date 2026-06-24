"""LLM API client for paraphrase generation (Gemini / OpenAI)."""
import logging
import os
import time

from configs import inference as config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LLMClient:
    """Client for calling external LLM APIs for paraphrase comparison."""

    def __init__(self, provider: str = None):
        """
        Args:
            provider: "gemini" or "openai". Reads LLM_PROVIDER from config if not given.
        """
        self.provider = (provider or config.LLM_PROVIDER).lower()
        self._client = None

        if self.provider == "gemini":
            self._init_gemini()
        elif self.provider == "openai":
            self._init_openai()
        else:
            raise ValueError(f"Unsupported provider: {self.provider}. Use 'gemini' or 'openai'.")

    def _init_gemini(self):
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GEMINI_API_KEY is not set.\n"
                "Get a free key at https://aistudio.google.com/app/apikey and run:\n"
                "  export GEMINI_API_KEY='your-key-here'"
            )
        try:
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            self._client = genai.GenerativeModel(config.GEMINI_MODEL)
            self.model_id = config.GEMINI_MODEL
            logger.info("Gemini client initialized: %s", self.model_id)
        except ImportError:
            raise ImportError("Run: pip install google-generativeai")

    def _init_openai(self):
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "OPENAI_API_KEY is not set.\n"
                "Get a key at https://platform.openai.com/api-keys and run:\n"
                "  export OPENAI_API_KEY='your-key-here'"
            )
        try:
            from openai import OpenAI
            self._client = OpenAI(api_key=api_key)
            self.model_id = config.OPENAI_MODEL
            logger.info("OpenAI client initialized: %s", self.model_id)
        except ImportError:
            raise ImportError("Run: pip install openai")

    def paraphrase(self, text: str) -> dict:
        """
        Generate a paraphrase using the configured LLM API.

        Returns:
            dict with input_text, output_text, word counts, length_ratio,
            latency_ms, provider, model, and meets_length_requirement.
        """
        prompt = config.LLM_PARAPHRASE_PROMPT.format(text=text)
        input_word_count = len(text.split())

        start = time.perf_counter()
        try:
            output_text = self._call_gemini(prompt) if self.provider == "gemini" else self._call_openai(prompt)
        except Exception as e:
            logger.error("LLM API call failed: %s", e)
            raise
        latency_ms = (time.perf_counter() - start) * 1000

        output_text = output_text.strip()
        output_word_count = len(output_text.split())
        length_ratio = output_word_count / input_word_count if input_word_count > 0 else 0.0

        return {
            "input_text": text,
            "output_text": output_text,
            "input_word_count": input_word_count,
            "output_word_count": output_word_count,
            "length_ratio": round(length_ratio, 4),
            "latency_ms": round(latency_ms, 2),
            "provider": self.provider,
            "model": self.model_id,
            "meets_length_requirement": length_ratio >= config.MIN_OUTPUT_LENGTH_RATIO,
        }

    def _call_gemini(self, prompt: str) -> str:
        response = self._client.generate_content(
            prompt,
            generation_config={"temperature": 0.7, "max_output_tokens": 1024},
        )
        return response.text

    def _call_openai(self, prompt: str) -> str:
        response = self._client.chat.completions.create(
            model=self.model_id,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=1024,
        )
        return response.choices[0].message.content
