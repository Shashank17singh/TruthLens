"""Train one image detector.

    python -m ml.image.train model=convnext_tiny use_frequency=true
    python -m ml.image.train -m model=efficientnet_b0,convnext_tiny,vit_b16 use_frequency=true,false
    python -m ml.image.train augment=none

Re-running the same command resumes from the last epoch, so a Colab session that
ends mid-training loses at most one epoch.
"""

from pathlib import Path

from ml.common.training import fit, prepare_training_data
from ml.common.training_cli import training_cli
from ml.image.augment import eval_transform, train_transform
from ml.image.data import eval_loader, train_loader
from ml.image.model import build_model


def run_name(config: dict) -> str:
    branch = "freq" if config["use_frequency"] else "rgb"
    return f"image-{config['model']['name']}-{branch}-{config['augment']['name']}-{config['version']}"


def train(config: dict) -> Path:
    """Train until early stopping and return the path of the best checkpoint."""
    root, training, validation = prepare_training_data(config)
    model = build_model(config)
    batch_size = config["model"]["batch_size"]

    loader = train_loader(
        training,
        root,
        train_transform(config["augment"], config["image_size"], model.mean, model.std, config["seed"]),
        batch_size,
        config["num_workers"],
        config["seed"],
    )
    validation_loader = eval_loader(validation, root, eval_transform(model.mean, model.std), batch_size * 2, config["num_workers"])
    return fit(
        model, loader, validation_loader, validation["label"].to_numpy(), config, run_name(config),
        {"mean": model.mean, "std": model.std},
    )


main = training_cli(train, __file__)


if __name__ == "__main__":
    main()
