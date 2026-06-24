"""Apply INT8 dynamic quantization to an ONNX model using HuggingFace Optimum."""
import logging
import os
import re
import time

from configs import inference as config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def quantize_onnx_model(onnx_dir: str = None, output_dir: str = None) -> str:
    """
    Apply INT8 dynamic quantization to the ONNX model.

    Tries Optimum's ORTQuantizer first; falls back to raw onnxruntime
    quantize_dynamic if needed.

    Args:
        onnx_dir: Directory containing the plain ONNX model files.
        output_dir: Directory to save the quantized model.

    Returns:
        Path to the quantized model directory.
    """
    onnx_dir = onnx_dir or config.PRETRAINED_ONNX_FP32_DIR
    output_dir = output_dir or config.PRETRAINED_ONNX_DIR
    os.makedirs(output_dir, exist_ok=True)

    onnx_files = [f for f in os.listdir(onnx_dir) if f.endswith(".onnx")]
    if not onnx_files:
        raise FileNotFoundError(
            f"No .onnx files found in {onnx_dir}. "
            "Run: python scripts/optimize.py --export-only"
        )

    logger.info("Quantizing ONNX model from: %s", onnx_dir)
    logger.info("Found ONNX files: %s", onnx_files)

    try:
        _quantize_with_optimum(onnx_dir, output_dir)
    except Exception as e:
        logger.warning("Optimum quantization failed (%s). Falling back to raw onnxruntime.", e)
        _quantize_with_onnxruntime(onnx_dir, output_dir)

    # Rename *_quantized.onnx → standard names so ORTModelForSeq2SeqLM can find them
    _normalize_onnx_filenames(output_dir)
    _copy_tokenizer_files(onnx_dir, output_dir)
    _report_size_comparison(onnx_dir, output_dir)

    return output_dir


def _quantize_with_optimum(onnx_dir: str, output_dir: str):
    from optimum.onnxruntime import ORTQuantizer, ORTModelForSeq2SeqLM
    from optimum.onnxruntime.configuration import AutoQuantizationConfig

    logger.info("Using optimum ORTQuantizer...")
    start = time.perf_counter()

    try:
        qconfig = AutoQuantizationConfig.avx512_vnni(is_static=False, per_channel=False)
    except Exception:
        try:
            qconfig = AutoQuantizationConfig.arm64(is_static=False, per_channel=False)
        except Exception:
            from optimum.onnxruntime.configuration import QuantizationConfig
            from onnxruntime.quantization import QuantType
            qconfig = QuantizationConfig(
                is_static=False,
                per_channel=False,
                weights_dtype=QuantType.QInt8,
                activations_dtype=QuantType.QInt8,
            )

    for component in ["encoder_model", "decoder_model", "decoder_with_past_model"]:
        component_path = os.path.join(onnx_dir, f"{component}.onnx")
        if not os.path.exists(component_path):
            logger.warning("Component %s.onnx not found, skipping.", component)
            continue
        quantizer = ORTQuantizer.from_pretrained(onnx_dir, file_name=f"{component}.onnx")
        quantizer.quantize(save_dir=output_dir, quantization_config=qconfig)
        logger.info("Quantized: %s.onnx", component)

    logger.info("Optimum quantization done in %.1fs", time.perf_counter() - start)


def _quantize_with_onnxruntime(onnx_dir: str, output_dir: str):
    import shutil
    from onnxruntime.quantization import quantize_dynamic, QuantType

    logger.info("Using onnxruntime quantize_dynamic fallback...")
    start = time.perf_counter()

    for fname in os.listdir(onnx_dir):
        if not fname.endswith(".onnx"):
            continue
        src = os.path.join(onnx_dir, fname)
        dst = os.path.join(output_dir, fname)
        try:
            quantize_dynamic(
                model_input=src,
                model_output=dst,
                weight_type=QuantType.QInt8,
                optimize_model=True,
            )
            logger.info("Quantized: %s", fname)
        except Exception as e:
            logger.warning("Could not quantize %s: %s. Copying original.", fname, e)
            shutil.copy2(src, dst)

    logger.info("Raw quantization done in %.1fs", time.perf_counter() - start)


def _normalize_onnx_filenames(directory: str):
    """
    Rename *_quantized.onnx files to their standard names so that
    ORTModelForSeq2SeqLM.from_pretrained() can discover them automatically.

    e.g.  encoder_model_quantized.onnx → encoder_model.onnx
    """
    for fname in os.listdir(directory):
        if not fname.endswith(".onnx"):
            continue
        new_name = re.sub(r"_quantized(\.onnx)$", r"\1", fname)
        if new_name != fname:
            src = os.path.join(directory, fname)
            dst = os.path.join(directory, new_name)
            os.rename(src, dst)
            logger.info("Renamed: %s → %s", fname, new_name)


def _copy_tokenizer_files(src_dir: str, dst_dir: str):
    import shutil
    for fname in [
        "tokenizer_config.json", "tokenizer.json", "special_tokens_map.json",
        "spiece.model", "config.json", "generation_config.json",
    ]:
        src = os.path.join(src_dir, fname)
        dst = os.path.join(dst_dir, fname)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)


def _report_size_comparison(onnx_dir: str, quantized_dir: str):
    def onnx_size_mb(d):
        return sum(
            os.path.getsize(os.path.join(d, f)) / (1024 ** 2)
            for f in os.listdir(d)
            if os.path.isfile(os.path.join(d, f)) and f.endswith(".onnx")
        )

    original_mb = onnx_size_mb(onnx_dir)
    quantized_mb = onnx_size_mb(quantized_dir)

    if original_mb > 0 and quantized_mb > 0:
        reduction = (1 - quantized_mb / original_mb) * 100
        logger.info("Size comparison:")
        logger.info("  Original ONNX:   %.1f MB", original_mb)
        logger.info("  Quantized ONNX:  %.1f MB", quantized_mb)
        logger.info("  Reduction:        %.1f%%", reduction)
