import argparse
from pathlib import Path

from ml.common.manifest import read_manifest
from ml.common.training import resolve_device


def load_evaluation_inputs(load_checkpoint, checkpoint_path, manifest, data_root):
    device = resolve_device("auto")
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    config = checkpoint["config"]
    frame = read_manifest(manifest or Path(config["manifest"]))
    root = data_root or Path(config["data_root"])
    return model, checkpoint, frame, root, device


def evaluation_parser(description: str | None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--manifest", type=Path, help="defaults to the manifest used in training")
    parser.add_argument("--data-root", type=Path)
    return parser
