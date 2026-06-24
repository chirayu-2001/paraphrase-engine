"""Export a PyTorch T5 model to ONNX format using HuggingFace Optimum."""
import logging
import os
import time

from configs import inference as config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def export_to_onnx(model_name: str = None, output_dir: str = None) -> str:
    """
    Export a HuggingFace seq2seq model to ONNX format.

    Args:
        model_name: HuggingFace model name or path to a local checkpoint.
        output_dir: Directory to save the ONNX model files.

    Returns:
        Path to the saved ONNX model directory.
    """
    from optimum.onnxruntime import ORTModelForSeq2SeqLM
    from transformers import T5Tokenizer

    model_name = model_name or config.MODEL_NAME
    output_dir = output_dir or config.PRETRAINED_ONNX_FP32_DIR
    os.makedirs(output_dir, exist_ok=True)

    logger.info("Exporting %s to ONNX...", model_name)
    logger.info("Output directory: %s", output_dir)

    start = time.perf_counter()

    # export=True triggers the ONNX trace via optimum
    model = ORTModelForSeq2SeqLM.from_pretrained(model_name, export=True)
    model.save_pretrained(output_dir)

    # Save tokenizer alongside the ONNX model so the directory is self-contained
    tokenizer = T5Tokenizer.from_pretrained(model_name, legacy=False)
    tokenizer.save_pretrained(output_dir)

    elapsed = time.perf_counter() - start
    logger.info("ONNX export completed in %.1fs", elapsed)

    total_size = 0
    for fname in os.listdir(output_dir):
        fpath = os.path.join(output_dir, fname)
        if os.path.isfile(fpath):
            size_mb = os.path.getsize(fpath) / (1024 ** 2)
            total_size += size_mb
            if fname.endswith(".onnx"):
                logger.info("  %s: %.1f MB", fname, size_mb)
    logger.info("  Total ONNX model size: %.1f MB", total_size)

    return output_dir


def verify_onnx_output(onnx_dir: str, test_text: str = None) -> bool:
    """
    Run a quick forward pass through the ONNX model to confirm the export is valid.

    Args:
        onnx_dir: Path to the ONNX model directory.
        test_text: Optional text to run through the model.

    Returns:
        True if verification passes.
    """
    from optimum.onnxruntime import ORTModelForSeq2SeqLM
    from transformers import T5Tokenizer

    test_text = test_text or (
        "paraphrase: A cover letter is a formal document that accompanies your resume "
        "when you apply for a job. It serves as an introduction to the hiring manager. </s>"
    )

    logger.info("Verifying ONNX model output...")
    tokenizer = T5Tokenizer.from_pretrained(onnx_dir, legacy=False)
    model = ORTModelForSeq2SeqLM.from_pretrained(onnx_dir)

    inputs = tokenizer(test_text, return_tensors="pt", max_length=512, truncation=True)
    outputs = model.generate(**inputs, max_length=256, num_beams=2)
    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)

    logger.info("ONNX verification output: %s...", decoded[:100])
    assert len(decoded) > 10, "ONNX output is too short — export may have failed"
    logger.info("ONNX verification PASSED")
    return True
