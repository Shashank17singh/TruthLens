"""Hydra configuration for small training fixtures."""

from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


def experiment_config(
    config_dir: str, tmp_path: Path, values: dict[str, str], overrides: tuple[str, ...],
) -> dict:
    settings = {
        **values,
        "manifest": (tmp_path / "toy.csv").as_posix(),
        "data_root": (tmp_path / "data").as_posix(),
        "checkpoint_dir": (tmp_path / "checkpoints").as_posix(),
    }
    settings.update(override.split("=", 1) for override in overrides)
    with initialize_config_dir(config_dir, version_base=None):
        config = compose("train", overrides=[f"{key}={value}" for key, value in settings.items()])
    return OmegaConf.to_container(config, resolve=True)
