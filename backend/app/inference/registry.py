"""Model registry: loads models once per worker process from models.yaml."""

import logging
from pathlib import Path
from typing import Any

import joblib
import onnxruntime
import yaml

from backend.app.core.config import settings

logger = logging.getLogger(__name__)


def local_or_hub(relative: str, hub_repo: str | None) -> Path:
    """A checkpoint on disk, or else downloaded from `hub_repo`: the Space's 1 GB storage can't hold the large models."""
    path = settings.repo_root / relative
    if path.exists() or not hub_repo:
        return path
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(hub_repo, path.name))


class ModelRegistry:
    def __init__(self, config_path: str | Path | None = None):
        self.config_path = Path(config_path or (settings.repo_root / settings.MODELS_YAML_PATH))
        self.config: dict[str, Any] = {}
        self._image_session: onnxruntime.InferenceSession | None = None
        self._image_explainer: tuple[Any, dict] | None = None
        self._audio_session: onnxruntime.InferenceSession | None = None
        self._text_meta: Any = None
        self._text_pair: Any = None
        self._text_ensemble: tuple[Any, Any] | None = None
        self.load_config()

    def load_config(self) -> None:
        """Load and parse models.yaml."""
        if not self.config_path.exists():
            # No built-in defaults: the only fallback files are untrained benchmark exports.
            raise FileNotFoundError(f"models.yaml not found at {self.config_path}")
        with open(self.config_path, encoding="utf-8") as file:
            self.config = yaml.safe_load(file) or {}

    def get_model_info(self, modality: str) -> dict[str, Any]:
        return self.config.get("models", {}).get(modality, {})

    def get_image_session(self) -> tuple[onnxruntime.InferenceSession, dict[str, Any]]:
        info = self.get_model_info("image")
        if self._image_session is None:
            onnx_path = local_or_hub(info["onnx_file"], info.get("hub_repo"))
            if not onnx_path.exists():
                raise FileNotFoundError(f"Image ONNX model not found: {onnx_path}")
            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = int(info.get("threads", 2))
            self._image_session = onnxruntime.InferenceSession(
                str(onnx_path), options, providers=["CPUExecutionProvider"]
            )
            logger.info("Loaded Image ONNX session from %s", onnx_path)
        return self._image_session, info

    def get_image_explainer(self) -> tuple[Any, dict] | None:
        """The trained PyTorch model for Grad-CAM, or None when models.yaml names no checkpoint."""
        checkpoint_rel = self.get_model_info("image").get("pytorch_checkpoint")
        if not checkpoint_rel:
            return None
        if self._image_explainer is None:
            from ml.image.model import load_checkpoint

            self._image_explainer = load_checkpoint(settings.repo_root / checkpoint_rel)
            logger.info("Loaded image PyTorch checkpoint from %s", checkpoint_rel)
        return self._image_explainer

    def get_audio_session(self) -> tuple[onnxruntime.InferenceSession, dict[str, Any]]:
        info = self.get_model_info("audio")
        if self._audio_session is None:
            onnx_path = local_or_hub(info["onnx_file"], info.get("hub_repo"))
            if not onnx_path.exists():
                raise FileNotFoundError(f"Audio ONNX model not found: {onnx_path}")
            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = int(info.get("threads", 2))
            self._audio_session = onnxruntime.InferenceSession(
                str(onnx_path), options, providers=["CPUExecutionProvider"]
            )
            logger.info("Loaded Audio ONNX session from %s", onnx_path)
        return self._audio_session, info

    def get_text_components(self) -> tuple[Any, Any, dict[str, Any]]:
        info = self.get_model_info("text")
        if self._text_meta is None:
            meta_rel = info["meta_file"]
            meta_path = settings.repo_root / meta_rel
            if not meta_path.exists():
                raise FileNotFoundError(f"Text meta pipeline not found: {meta_path}")
            self._text_meta = joblib.load(meta_path)
            logger.info("Loaded Text meta pipeline from %s", meta_path)

        if self._text_pair is None:
            from ml.text.features import ModelPair

            self._text_pair = ModelPair.pretrained(device="cpu")
            logger.info("Loaded Text GPT-2 / DistilGPT-2 model pair")

        return self._text_meta, self._text_pair, info

    def get_text_ensemble(self) -> tuple[Any, Any]:
        """(ensemble meta, text -> transformer logit), or (None, None) when models.yaml names no transformer."""
        info = self.get_model_info("text")
        if not info.get("transformer_checkpoint"):
            return None, None
        if self._text_ensemble is None:
            from ml.text.model import load_checkpoint, score_text

            ensemble = joblib.load(settings.repo_root / info["ensemble_meta_file"])
            checkpoint = local_or_hub(info["transformer_checkpoint"], info.get("transformer_hub_repo"))
            model, tokenizer, config = load_checkpoint(checkpoint, device="cpu")
            transformer = lambda text: score_text(model, tokenizer, text, config["max_length"], config["stride"])  # noqa: E731
            self._text_ensemble = (ensemble, transformer)
            logger.info("Loaded Text transformer %s", info["transformer_checkpoint"])
        return self._text_ensemble

    def get_catalog(self) -> list[dict[str, Any]]:
        catalog = []
        for modality, data in self.config.get("models", {}).items():
            catalog.append(
                {
                    "modality": modality,
                    "name": data.get("name"),
                    "version": data.get("version"),
                    "decision_threshold": data.get("decision_threshold", 0.50),
                }
            )
        return catalog


registry = ModelRegistry()
