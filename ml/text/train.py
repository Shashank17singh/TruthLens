"""Fine-tune one transformer AI-text detector.

    python -m ml.text.train model=roberta
    python -m ml.text.train model=deberta steps_per_epoch=2000

Re-running the same command resumes from the last epoch.
"""

from pathlib import Path

from ml.common.training import fit, prepare_training_data
from ml.common.training_cli import training_cli
from ml.text.data import eval_loader, train_loader
from ml.text.model import build_model


def run_name(config: dict) -> str:
    return f"text-{config['model']['name']}-{config['version']}"


def train(config: dict) -> Path:
    """Train until early stopping and return the path of the best checkpoint."""
    root, training, validation = prepare_training_data(config)
    model, tokenizer = build_model(config)
    batch_size = config["model"]["batch_size"]
    return fit(
        model,
        train_loader(training, root, tokenizer, config, batch_size),
        eval_loader(validation, root, tokenizer, config, batch_size * 2),
        validation["label"].to_numpy(),
        config,
        run_name(config),
        {},
    )


main = training_cli(train, __file__)


if __name__ == "__main__":
    main()
