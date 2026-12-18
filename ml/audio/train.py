"""Train one audio detector.

    python -m ml.audio.train model=lcnn feature=lfcc
    python -m ml.audio.train -m model=resnet18,lcnn feature=mel,lfcc,cqt
    python -m ml.audio.train model=wav2vec2
    python -m ml.audio.train augment=none

Re-running the same command resumes from the last epoch.
"""

from pathlib import Path

from ml.audio.data import eval_loader, train_loader
from ml.audio.model import build_model, checkpoint_metadata, unfreeze_schedule
from ml.common.training import fit, prepare_training_data
from ml.common.training_cli import training_cli


def run_name(config: dict) -> str:
    feature = "wave" if config["model"]["kind"] == "ssl" else config["feature"]["name"]
    return f"audio-{config['model']['name']}-{feature}-{config['augment']['name']}-{config['version']}"


def train(config: dict) -> Path:
    """Train until early stopping and return the path of the best checkpoint."""
    root, training, validation = prepare_training_data(config)
    model = build_model(config)
    batch_size = config["model"]["batch_size"]
    return fit(
        model,
        train_loader(training, root, config, batch_size),
        eval_loader(validation, root, config, batch_size * 2),
        validation["label"].to_numpy(),
        config,
        run_name(config),
        checkpoint_metadata(model),
        before_epoch=unfreeze_schedule(config),
    )


main = training_cli(train, __file__)


if __name__ == "__main__":
    main()
