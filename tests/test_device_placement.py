from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sd_task.task_runner import device_placement


@pytest.mark.parametrize("offload_device", ["cpu", "disk", torch.device("meta")])
def test_auto_map_rejects_offload(offload_device):
    component = torch.nn.Module()
    component.hf_device_map = {"encoder": 0, "decoder": offload_device}

    with pytest.raises(RuntimeError, match="Component transformer must run entirely on CUDA"):
        device_placement.validate_cuda_placement("transformer", component)


def test_move_preserves_auto_map_and_moves_remaining_components(monkeypatch):
    monkeypatch.setattr(device_placement, "use_multi_gpu", lambda: True)
    monkeypatch.setattr(device_placement.utils, "get_accelerator", lambda: "cuda")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    sharded = torch.nn.Module()
    sharded.hf_device_map = {"encoder": 0, "decoder": 1}
    sharded.to = Mock(side_effect=AssertionError("A dispatched model must retain its devices"))
    unsharded = torch.nn.Module()
    unsharded.to = Mock()
    pipeline = SimpleNamespace(
        components={"transformer": sharded, "vae": unsharded, "tokenizer": object()},
        to=Mock(side_effect=AssertionError("The pipeline must retain its devices")),
    )

    assert device_placement.move_pipeline_to_device(pipeline, "Image") is pipeline
    assert device_placement.validate_cuda_placement("transformer", sharded) == {
        "cuda:0",
        "cuda:1",
    }
    unsharded.to.assert_called_once_with(torch.device("cuda"))
    sharded.to.assert_not_called()
    pipeline.to.assert_not_called()


def test_load_sharded_diffusion_pipeline_uses_auto_and_balanced(tmp_path, monkeypatch):
    import json

    from diffusers import ModelMixin

    index_path = tmp_path / "model_index.json"
    index_path.write_text(
        json.dumps(
            {
                "_class_name": "FakePipeline",
                "transformer": ["diffusers", "AutoCapableModel"],
                "vae": ["diffusers", "WholeDeviceModel"],
                "tokenizer": ["transformers", "CLIPTokenizer"],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        device_placement,
        "hf_hub_download",
        lambda *args, **kwargs: str(index_path),
    )

    class AutoCapableModel(ModelMixin):
        _no_split_modules = ["Block"]

        @classmethod
        def from_pretrained(cls, model_name, **kwargs):
            inst = cls()
            inst.hf_device_map = {"block0": 0, "block1": 1}
            inst.loaded_kwargs = kwargs
            return inst

    class WholeDeviceModel(ModelMixin):
        @classmethod
        def from_pretrained(cls, model_name, **kwargs):
            raise AssertionError("Whole-device modules should be loaded via balanced pipeline")

    captured = {}

    class FakePipeline:
        _load_connected_pipes = False

        @staticmethod
        def _get_signature_keys(cls):
            return {"transformer", "vae", "tokenizer"}, set()

        @classmethod
        def from_pretrained(cls, model_name, **kwargs):
            captured["model_name"] = model_name
            captured["kwargs"] = kwargs
            return SimpleNamespace(components=kwargs)

    def fake_resolve(library_name, class_name):
        if class_name == "AutoCapableModel":
            return AutoCapableModel
        if class_name == "WholeDeviceModel":
            return WholeDeviceModel
        return object

    monkeypatch.setattr(
        "sd_task.task_runner.image_task.quantization.component_class.resolve_component_class",
        fake_resolve,
    )
    pipeline = device_placement.load_sharded_diffusion_pipeline(
        FakePipeline,
        "org/model",
        {"cache_dir": "/cache", "local_files_only": True, "dtype": torch.bfloat16},
        {},
    )

    assert captured["model_name"] == str(tmp_path)
    assert captured["kwargs"]["device_map"] == "balanced"
    assert isinstance(captured["kwargs"]["transformer"], AutoCapableModel)
    assert captured["kwargs"]["transformer"].loaded_kwargs["device_map"] == "auto"
    assert "vae" not in captured["kwargs"]
    assert pipeline.components["device_map"] == "balanced"


def test_load_sharded_diffusion_pipeline_cleans_up_on_partial_failure(
    tmp_path, monkeypatch
):
    import json

    from diffusers import ModelMixin

    index_path = tmp_path / "model_index.json"
    index_path.write_text(
        json.dumps(
            {
                "_class_name": "FakePipeline",
                "transformer": ["diffusers", "FirstAutoModel"],
                "text_encoder": ["diffusers", "FailingAutoModel"],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        device_placement,
        "hf_hub_download",
        lambda *args, **kwargs: str(index_path),
    )
    removed_hooks: list[torch.nn.Module] = []

    class FirstAutoModel(ModelMixin):
        _no_split_modules = ["Block"]

        @classmethod
        def from_pretrained(cls, model_name, **kwargs):
            inst = cls()
            inst.hf_device_map = {"": 0}
            return inst

    class FailingAutoModel(ModelMixin):
        _no_split_modules = ["Block"]

        @classmethod
        def from_pretrained(cls, model_name, **kwargs):
            raise RuntimeError("boom on second component")

    class FakePipeline:
        @staticmethod
        def _get_signature_keys(cls):
            return {"transformer", "text_encoder"}, set()

    def fake_resolve(library_name, class_name):
        return FirstAutoModel if class_name == "FirstAutoModel" else FailingAutoModel

    monkeypatch.setattr(
        "sd_task.task_runner.image_task.quantization.component_class.resolve_component_class",
        fake_resolve,
    )
    import accelerate.hooks

    orig_remove = accelerate.hooks.remove_hook_from_module

    def spy_remove(module, recurse=False):
        removed_hooks.append(module)
        return orig_remove(module, recurse=recurse)

    monkeypatch.setattr(accelerate.hooks, "remove_hook_from_module", spy_remove)

    with pytest.raises(RuntimeError, match="boom on second component"):
        device_placement.load_sharded_diffusion_pipeline(
            FakePipeline,
            "org/model",
            {"cache_dir": "/cache", "local_files_only": True, "dtype": torch.bfloat16},
            {},
        )

    assert len(removed_hooks) == 1
    assert isinstance(removed_hooks[0], FirstAutoModel)
