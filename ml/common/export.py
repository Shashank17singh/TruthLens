import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import onnxruntime

TOLERANCE = 1e-3
# A trace with one sample can hard-code the batch size into the graph.
TRACE_BATCH = 2
VERIFY_BATCH_SIZES = (1, 4, 2)


class ExportMismatch(ValueError):
    """ONNX and PyTorch outputs differ by more than the tolerance."""


def session(path: Path, threads: int | None = None) -> onnxruntime.InferenceSession:
    options = onnxruntime.SessionOptions()
    if threads:
        options.intra_op_num_threads = threads
    return onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def run_export_cli(description: str | None, export_checkpoint: Callable[[Path, Path], dict]) -> None:
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/onnx"))
    args = parser.parse_args()
    print(json.dumps(export_checkpoint(args.checkpoint, args.output_dir), indent=2))

def verify_outputs(predictions) -> dict[str, float]:
    largest, highest = 0.0, 0.0
    for expected, actual in predictions:
        if actual.shape != expected.shape:
            raise ExportMismatch(f"output shape {actual.shape} differs from {expected.shape}")
        largest = max(largest, float(np.abs(actual - expected).max()))
        highest = max(highest, float(np.abs(expected).max()))
    if largest > TOLERANCE:
        raise ExportMismatch(f"largest difference {largest:.2e} is above {TOLERANCE:.0e}")
    return {"max_output_difference": largest, "max_abs_logit": highest}

def write_export_report(path: Path, report: dict) -> dict:
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
