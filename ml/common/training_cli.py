from collections.abc import Callable
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf


def training_cli(train: Callable[[dict], Path], module_file: str):
    config_dir = Path(module_file).resolve().with_name("configs")

    @hydra.main(version_base=None, config_path=str(config_dir), config_name="train")
    def run(config: DictConfig) -> None:
        print(train(OmegaConf.to_container(config, resolve=True)))

    return run
