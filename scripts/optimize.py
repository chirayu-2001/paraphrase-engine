"""
Export a T5 model to ONNX and optionally apply INT8 quantization.

Export only:
    python scripts/optimize.py --model Vamsi/T5_Paraphrase_Paws

Export + quantize (default):
    python scripts/optimize.py
    python scripts/optimize.py --model ./checkpoints/flan-t5-paws

Export a fine-tuned checkpoint to a custom output path:
    python scripts/optimize.py --model ./checkpoints/flan-t5-paws \\
        --onnx-dir ./checkpoints/onnx-fp32-finetuned \\
        --quantized-dir ./checkpoints/onnx-quantized-finetuned
"""
import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args():
    from configs import inference as config

    parser = argparse.ArgumentParser(description="Export and quantize T5 to ONNX")
    parser.add_argument(
        "--model",
        type=str,
        default=config.MODEL_NAME,
        help="HuggingFace model name or path to a local checkpoint",
    )
    parser.add_argument(
        "--onnx-dir",
        type=str,
        default=config.PRETRAINED_ONNX_FP32_DIR,
        help="Directory to save the plain ONNX model",
    )
    parser.add_argument(
        "--quantized-dir",
        type=str,
        default=config.PRETRAINED_ONNX_DIR,
        help="Directory to save the quantized ONNX model",
    )
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Export to ONNX only; skip quantization",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        default=True,
        help="Run a quick forward pass after export to verify the model (default: True)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    from src.optimization.export_onnx import export_to_onnx, verify_onnx_output

    logger.info("Step 1: Exporting %s to ONNX...", args.model)
    onnx_dir = export_to_onnx(model_name=args.model, output_dir=args.onnx_dir)

    if args.verify:
        logger.info("Verifying ONNX export...")
        verify_onnx_output(onnx_dir)

    if not args.export_only:
        from src.optimization.quantize import quantize_onnx_model

        logger.info("Step 2: Applying INT8 quantization...")
        quantized_dir = quantize_onnx_model(onnx_dir=onnx_dir, output_dir=args.quantized_dir)
        logger.info("Quantized model saved to: %s", quantized_dir)

    logger.info("Done. Run 'python scripts/serve.py' to start the API server.")


if __name__ == "__main__":
    main()
