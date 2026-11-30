"""Tests for model registry and configuration."""

from backend.app.inference.registry import registry


def test_model_registry_loads_config():
    assert "models" in registry.config
    assert "image" in registry.config["models"]
    assert "audio" in registry.config["models"]
    assert "text" in registry.config["models"]


def test_model_catalog():
    catalog = registry.get_catalog()
    assert len(catalog) == 3
    modalities = {item["modality"] for item in catalog}
    assert modalities == {"image", "audio", "text"}


def test_missing_models_yaml_is_an_error_not_an_untrained_default(tmp_path):
    import pytest

    from backend.app.inference.registry import ModelRegistry

    with pytest.raises(FileNotFoundError):
        ModelRegistry(tmp_path / "missing.yaml")


def test_missing_checkpoint_comes_from_the_hub_repo(tmp_path, monkeypatch):
    import huggingface_hub

    from backend.app.inference import registry as module

    calls = []
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo, name: calls.append((repo, name)) or str(tmp_path / name))
    assert module.local_or_hub("checkpoints/nowhere/model.onnx", "me/models") == tmp_path / "model.onnx"
    assert calls == [("me/models", "model.onnx")]
    present = module.settings.repo_root / "backend" / "models.yaml"
    assert module.local_or_hub("backend/models.yaml", "me/models") == present and len(calls) == 1


def test_text_threshold_is_the_one_the_label_uses():
    from ml.text.detector import AI_FROM

    assert registry.get_model_info("text")["decision_threshold"] == AI_FROM
