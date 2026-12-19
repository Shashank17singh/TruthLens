"""Read evaluation artifacts in JSON or gzip-compressed JSON."""

import gzip
import json
from pathlib import Path


def _artifact_path(path: Path) -> Path:
    if path.suffix == ".json" and not path.exists():
        archive = path.with_suffix(".json.gz")
        if archive.exists():
            return archive
    return path


def read_json(path: Path) -> dict:
    path = _artifact_path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)

def write_json(path: Path, payload: dict) -> None:
    path = _artifact_path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
