from types import SimpleNamespace

import pytest
import torch
from diffusers import AutoencoderKL
from diffusers.loaders.single_file_utils import SingleFileComponentError
from safetensors.torch import save_file

from sd_task.task_args.image_task import ComponentSource, ImageTaskArgs
from sd_task.task_runner.image_task import download_model as image_download_model
from sd_task.task_runner.image_task import pipeline as pipeline_module
from sd_task.task_runner.image_task.errors import (
    TaskExecutionError,
    TaskInvalid,
    wrap_model_load_error,
)
from sd_task.task_runner.image_task.quantization.errors import (
    UnsupportedComponentFormat,
)
from sd_task.task_runner.image_task.quantization.registry import (
    FILE_COMPONENT_FORMATS,
    resolve_component_filename,
    resolve_component_loader,
)
from sd_task.task_runner.image_task.quantization.single_file import (
    load_single_file_component,
    resolve_single_file_component_class,
    resolve_single_file_filename,
)
from sd_task.task_runner.video_task import pipeline as video_pipeline

SINGLE_FILE_MODULE = "sd_task.task_runner.image_task.quantization.single_file"
META_TENSOR_MESSAGE = "Cannot copy out of meta tensor; no data!"


def make_args(**updates) -> ImageTaskArgs:
    data = {
        "version": "3.7.0",
        "base_model": {"name": "org/base"},
        "prompt": "test",
        "task_config": {},
    }
    data.update(updates)
    return ImageTaskArgs.model_validate(data)


def single_file_source(filename: str = "model.safetensors") -> ComponentSource:
    return ComponentSource(
        format="single_file",
        repo="org/repo",
        format_kwargs={"filename": filename},
    )


def tiny_vae(config_dir) -> AutoencoderKL:
    model = AutoencoderKL(
        in_channels=3,
        out_channels=3,
        down_block_types=("DownEncoderBlock2D",),
        up_block_types=("UpDecoderBlock2D",),
        block_out_channels=(32,),
        layers_per_block=1,
        latent_channels=4,
        norm_num_groups=8,
        sample_size=32,
    )
    model.save_config(str(config_dir))
    return model


def save_checkpoint(path, state_dict) -> str:
    save_file({k: v.contiguous() for k, v in state_dict.items()}, str(path))
    return str(path)


@pytest.mark.parametrize("filename", ["model.safetensors", "dir/model.safetensors"])
def test_resolve_single_file_filename_accepts_safetensors(filename):
    assert resolve_single_file_filename(single_file_source(filename)) == filename


@pytest.mark.parametrize(
    "format_kwargs",
    [{}, {"filename": ""}, {"filename": "model.ckpt"}, {"filename": 3}],
)
def test_resolve_single_file_filename_rejects_invalid_filename(format_kwargs):
    source = ComponentSource(
        format="single_file", repo="org/repo", format_kwargs=format_kwargs
    )
    with pytest.raises(TaskInvalid):
        resolve_single_file_filename(source)


def test_registry_accepts_single_file():
    source = single_file_source()
    assert resolve_component_loader(source) == "single_file"
    assert resolve_component_filename(source) == "model.safetensors"
    assert "single_file" in FILE_COMPONENT_FORMATS


def test_registry_rejects_single_file_without_filename():
    source = ComponentSource(format="single_file", repo="org/repo")
    with pytest.raises(TaskInvalid):
        resolve_component_loader(source)


def test_resolve_component_filename_rejects_non_file_format():
    source = ComponentSource(
        format="diffusers", repo="org/repo", format_kwargs={"subfolder": "vae"}
    )
    with pytest.raises(UnsupportedComponentFormat):
        resolve_component_filename(source)


def test_component_class_accepts_registered_single_file_class():
    assert (
        resolve_single_file_component_class(
            {"vae": ["diffusers", "AutoencoderKL"]}, "vae"
        )
        is AutoencoderKL
    )


@pytest.mark.parametrize(
    "entry",
    [
        ["diffusers", "AutoencoderKLQwenImage"],
        ["transformers", "CLIPTextModel"],
    ],
)
def test_component_class_rejects_unregistered_single_file_class(entry):
    with pytest.raises(TaskInvalid, match="does not support single-file loading"):
        resolve_single_file_component_class({"vae": entry}, "vae")


def test_load_single_file_component_passes_config_and_dtype(monkeypatch):
    loaded = object()
    captured = {}

    class FakeTransformer(AutoencoderKL):
        @classmethod
        def from_single_file(cls, path, **kwargs):
            captured["path"] = path
            captured["kwargs"] = kwargs
            return loaded

    monkeypatch.setattr(
        f"{SINGLE_FILE_MODULE}.component_class_from_pipeline_config",
        lambda config, name: FakeTransformer,
    )
    monkeypatch.setattr(
        f"{SINGLE_FILE_MODULE}.resolve_component_config_dir",
        lambda **kwargs: "/cache/transformer",
    )

    result = load_single_file_component(
        pipeline_config={"transformer": ["diffusers", "FakeTransformer"]},
        component_name="transformer",
        base_model_name="org/base",
        base_model_revision=None,
        component_path="/cache/org/repo/model.safetensors",
        cache_dir="/cache",
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )

    assert result is loaded
    assert captured["path"] == "/cache/org/repo/model.safetensors"
    assert captured["kwargs"]["config"] == "/cache/transformer"
    assert captured["kwargs"]["cache_dir"] == "/cache"
    assert captured["kwargs"]["local_files_only"] is True
    assert captured["kwargs"]["dtype"] is torch.bfloat16
    assert "quantization_config" not in captured["kwargs"]


@pytest.mark.parametrize(
    "raised",
    [
        SingleFileComponentError("Weights for this component appear to be missing"),
        NotImplementedError(META_TENSOR_MESSAGE),
    ],
)
def test_load_single_file_component_maps_mismatch_to_task_invalid(monkeypatch, raised):
    class MismatchedTransformer(AutoencoderKL):
        @classmethod
        def from_single_file(cls, path, **kwargs):
            raise raised

    monkeypatch.setattr(
        f"{SINGLE_FILE_MODULE}.component_class_from_pipeline_config",
        lambda config, name: MismatchedTransformer,
    )
    monkeypatch.setattr(
        f"{SINGLE_FILE_MODULE}.resolve_component_config_dir",
        lambda **kwargs: "/cache/transformer",
    )

    with pytest.raises(TaskInvalid) as info:
        load_single_file_component(
            pipeline_config={"transformer": ["diffusers", "MismatchedTransformer"]},
            component_name="transformer",
            base_model_name="org/base",
            base_model_revision=None,
            component_path="/cache/model.safetensors",
            cache_dir="/cache",
            torch_dtype=torch.float32,
            local_files_only=True,
        )
    assert info.value.__cause__ is raised


@pytest.mark.parametrize(
    "raised",
    [
        NotImplementedError("operator is not implemented for MPS"),
        ValueError("This is a pruned MiniMax-H3 checkpoint"),
    ],
)
def test_load_single_file_component_keeps_other_errors(monkeypatch, raised):
    class FailingTransformer(AutoencoderKL):
        @classmethod
        def from_single_file(cls, path, **kwargs):
            raise raised

    monkeypatch.setattr(
        f"{SINGLE_FILE_MODULE}.component_class_from_pipeline_config",
        lambda config, name: FailingTransformer,
    )
    monkeypatch.setattr(
        f"{SINGLE_FILE_MODULE}.resolve_component_config_dir",
        lambda **kwargs: "/cache/transformer",
    )

    with pytest.raises(type(raised)) as info:
        load_single_file_component(
            pipeline_config={"transformer": ["diffusers", "FailingTransformer"]},
            component_name="transformer",
            base_model_name="org/base",
            base_model_revision=None,
            component_path="/cache/model.safetensors",
            cache_dir="/cache",
            torch_dtype=torch.float32,
            local_files_only=True,
        )
    assert info.value is raised
    assert not isinstance(info.value, TaskInvalid)


def test_real_single_file_loads_matching_checkpoint(tmp_path, monkeypatch):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    model = tiny_vae(config_dir)
    checkpoint = save_checkpoint(tmp_path / "vae.safetensors", model.state_dict())
    monkeypatch.setattr(
        f"{SINGLE_FILE_MODULE}.resolve_component_config_dir",
        lambda **kwargs: str(config_dir),
    )

    result = load_single_file_component(
        pipeline_config={"vae": ["diffusers", "AutoencoderKL"]},
        component_name="vae",
        base_model_name="org/base",
        base_model_revision=None,
        component_path=checkpoint,
        cache_dir=str(tmp_path),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )

    assert isinstance(result, AutoencoderKL)
    assert next(result.parameters()).dtype is torch.bfloat16


def test_real_single_file_with_unrelated_keys_is_task_invalid(tmp_path, monkeypatch):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    tiny_vae(config_dir)
    checkpoint = save_checkpoint(
        tmp_path / "unrelated.safetensors", {"unrelated.weight": torch.zeros(1)}
    )
    monkeypatch.setattr(
        f"{SINGLE_FILE_MODULE}.resolve_component_config_dir",
        lambda **kwargs: str(config_dir),
    )

    with pytest.raises(TaskInvalid):
        load_single_file_component(
            pipeline_config={"vae": ["diffusers", "AutoencoderKL"]},
            component_name="vae",
            base_model_name="org/base",
            base_model_revision=None,
            component_path=checkpoint,
            cache_dir=str(tmp_path),
            torch_dtype=torch.float32,
            local_files_only=True,
        )


def test_real_single_file_missing_weight_is_task_invalid(tmp_path, monkeypatch):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    model = tiny_vae(config_dir)
    state_dict = dict(model.state_dict())
    state_dict.pop(next(k for k in state_dict if k.startswith("decoder.conv_out")))
    checkpoint = save_checkpoint(tmp_path / "partial.safetensors", state_dict)
    monkeypatch.setattr(
        f"{SINGLE_FILE_MODULE}.resolve_component_config_dir",
        lambda **kwargs: str(config_dir),
    )

    with pytest.raises(TaskInvalid):
        load_single_file_component(
            pipeline_config={"vae": ["diffusers", "AutoencoderKL"]},
            component_name="vae",
            base_model_name="org/base",
            base_model_revision=None,
            component_path=checkpoint,
            cache_dir=str(tmp_path),
            torch_dtype=torch.float32,
            local_files_only=True,
        )


def test_download_component_file_fetches_single_file(monkeypatch):
    captured = {}

    def fake_hf_hub_download(**kwargs):
        captured.update(kwargs)
        return "/cache/model.safetensors"

    monkeypatch.setattr(image_download_model, "hf_hub_download", fake_hf_hub_download)

    path = image_download_model.download_component_file(
        single_file_source(), "/cache", None
    )

    assert path == "/cache/model.safetensors"
    assert captured["repo_id"] == "org/repo"
    assert captured["filename"] == "model.safetensors"
    assert captured["cache_dir"] == "/cache"
    assert captured["local_files_only"] is False


def test_cache_download_of_single_file_is_local_only(monkeypatch):
    captured = {}

    def fake_hf_hub_download(**kwargs):
        captured.update(kwargs)
        return "/cache/model.safetensors"

    monkeypatch.setattr(image_download_model, "hf_hub_download", fake_hf_hub_download)

    image_download_model._download_file_component(
        single_file_source(), "/cache", local_files_only=True
    )

    assert captured["local_files_only"] is True


def test_load_pipeline_injects_single_file_component(monkeypatch):
    injected = object()
    captured = {}

    class FakePipeline:
        @classmethod
        def from_pretrained(cls, name, **kwargs):
            captured["kwargs"] = kwargs
            return SimpleNamespace(name=name)

    monkeypatch.setattr(
        "sd_task.task_runner.image_task.quantization.gguf.pipeline_config_from_base",
        lambda *args, **kwargs: {"vae": ["diffusers", "AutoencoderKL"]},
    )
    monkeypatch.setattr(
        f"{SINGLE_FILE_MODULE}.load_single_file_component",
        lambda **kwargs: injected,
    )

    args = make_args(
        components={
            "vae": {
                "format": "single_file",
                "repo": "org/repo",
                "format_kwargs": {"filename": "vae.safetensors"},
            }
        },
    )
    pipeline_module.load_pipeline(
        FakePipeline,
        args,
        cache_dir="/cache",
        torch_dtype=torch.float16,
        local_files_only=True,
        component_paths={"vae": "/cache/org/repo/vae.safetensors"},
    )

    assert captured["kwargs"]["vae"] is injected


def test_load_pipeline_single_file_allows_any_component_name(monkeypatch):
    seen = {}

    class FakePipeline:
        @classmethod
        def from_pretrained(cls, name, **kwargs):
            return SimpleNamespace(name=name)

    monkeypatch.setattr(
        "sd_task.task_runner.image_task.quantization.gguf.pipeline_config_from_base",
        lambda *args, **kwargs: {"text_encoder": ["transformers", "Foo"]},
    )

    def fake_load(**kwargs):
        seen["component_name"] = kwargs["component_name"]
        return object()

    monkeypatch.setattr(f"{SINGLE_FILE_MODULE}.load_single_file_component", fake_load)

    args = make_args(
        components={
            "text_encoder": {
                "format": "single_file",
                "repo": "org/repo",
                "format_kwargs": {"filename": "te.safetensors"},
            }
        },
    )
    pipeline_module.load_pipeline(
        FakePipeline,
        args,
        cache_dir="/cache",
        torch_dtype=torch.float16,
        local_files_only=True,
        component_paths={"text_encoder": "/cache/te.safetensors"},
    )

    assert seen["component_name"] == "text_encoder"


def test_video_custom_components_dispatch_single_file(monkeypatch):
    sentinel = object()
    seen = {}

    monkeypatch.setattr(
        video_pipeline,
        "pipeline_config_from_base",
        lambda *args, **kwargs: {"transformer": ["diffusers", "Foo"]},
    )

    def fake_load(**kwargs):
        seen.update(kwargs)
        return sentinel

    monkeypatch.setattr(video_pipeline, "load_single_file_component", fake_load)

    args = SimpleNamespace(
        base_model=SimpleNamespace(name="org/base", revision=None),
        components={"transformer": single_file_source("transformer.safetensors")},
    )
    loaded = video_pipeline._load_custom_components(
        args,
        cache_dir="/cache",
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        component_paths={"transformer": "/cache/transformer.safetensors"},
    )

    assert loaded == {"transformer": sentinel}
    assert seen["component_name"] == "transformer"
    assert seen["component_path"] == "/cache/transformer.safetensors"
    assert seen["torch_dtype"] is torch.bfloat16


class FakeSpec:
    def __init__(self, path):
        self.pretrained_model_name_or_path = path


class FakeModularPipeline:
    def __init__(self, specs, null_names):
        self._specs = specs
        self.null_component_names = null_names

    def get_component_spec(self, name):
        return self._specs[name]


def test_missing_components_check_passes_when_all_loaded():
    pipeline = FakeModularPipeline({"transformer": FakeSpec("org/base")}, null_names=[])
    video_pipeline._raise_if_components_missing(pipeline)


def test_missing_components_check_ignores_components_without_path():
    pipeline = FakeModularPipeline({"safety": FakeSpec(None)}, null_names=["safety"])
    video_pipeline._raise_if_components_missing(pipeline)


def test_missing_components_check_reports_failed_component():
    pipeline = FakeModularPipeline(
        {
            "transformer": FakeSpec("org/base"),
            "vae": FakeSpec("org/base"),
            "safety": FakeSpec(None),
        },
        null_names=["transformer", "safety"],
    )
    with pytest.raises(RuntimeError, match="transformer") as info:
        video_pipeline._raise_if_components_missing(pipeline)
    assert not isinstance(info.value, TaskInvalid)
    assert "safety" not in str(info.value)


@pytest.mark.parametrize("local_files_only", [False, True])
def test_missing_components_become_task_execution_error(local_files_only):
    pipeline = FakeModularPipeline(
        {"transformer": FakeSpec("org/base")}, null_names=["transformer"]
    )
    with pytest.raises(TaskExecutionError) as info:
        with wrap_model_load_error(local_files_only):
            video_pipeline._raise_if_components_missing(pipeline)
    assert not isinstance(info.value, TaskInvalid)
    assert "transformer" in str(info.value.__cause__)


def test_missing_components_chain_local_entry_not_found_to_model_not_downloaded():
    from huggingface_hub.errors import LocalEntryNotFoundError

    from sd_task.task_runner.image_task.errors import ModelNotDownloaded

    pipeline = FakeModularPipeline(
        {"transformer": FakeSpec("org/base")}, null_names=["transformer"]
    )
    cause = ValueError("Failed to load ValueError('missing')")
    cause.__cause__ = LocalEntryNotFoundError("snapshot missing")
    pipeline._component_load_errors = {"transformer": cause}

    with pytest.raises(ModelNotDownloaded):
        with wrap_model_load_error(local_files_only=True):
            video_pipeline._raise_if_components_missing(pipeline)


def test_missing_components_chain_runtime_error_to_task_execution_error():
    pipeline = FakeModularPipeline(
        {"transformer": FakeSpec("org/base")}, null_names=["transformer"]
    )
    oom = torch.OutOfMemoryError("CUDA out of memory")
    cause = ValueError("Failed to load")
    cause.__cause__ = oom
    pipeline._component_load_errors = {"transformer": cause}

    with pytest.raises(TaskExecutionError) as info:
        with wrap_model_load_error(local_files_only=True):
            video_pipeline._raise_if_components_missing(pipeline)
    assert not isinstance(info.value, TaskInvalid)
    assert info.value.__cause__.__cause__.__cause__ is oom
