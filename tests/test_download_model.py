import pytest

from sd_task import download_model
from sd_task.download_model import (
    _is_modular_pipeline_class,
    _modular_component_subfolders,
    check_and_download_hf_pipeline,
    local_modular_snapshot_dir,
)

REPO = "MiniMaxAI/MiniMax-H3"
OTHER_REPO = "org/other-repo"


def _spec_entry(library: str, class_name: str, repo: str, subfolder: str):
    return [
        library,
        class_name,
        {
            "type_hint": [library, class_name],
            "pretrained_model_name_or_path": repo,
            "subfolder": subfolder,
            "variant": None,
            "revision": None,
        },
    ]


def _modular_config() -> dict:
    return {
        "_class_name": "MiniMaxH3ModularPipeline",
        "_diffusers_version": "0.36.0.dev0",
        "_blocks_class_name": "MiniMaxH3Blocks",
        "text_encoder": _spec_entry("transformers", "Qwen3VLForConditionalGeneration", REPO, "text_encoder"),
        "tokenizer": _spec_entry("transformers", "Qwen2TokenizerFast", REPO, "tokenizer"),
        "processor": _spec_entry("transformers", "Qwen3VLProcessor", REPO, "processor"),
        "vae": _spec_entry("diffusers", "AutoencoderKLMiniMaxH3", REPO, "vae"),
        "audio_vae": _spec_entry("diffusers", "AutoencoderKLMiniMaxH3Audio", REPO, "audio_vae"),
        "transformer": _spec_entry("diffusers", "MiniMaxH3Transformer3DModel", REPO, "transformer"),
        "transformer_ref": _spec_entry("diffusers", "MiniMaxH3Transformer3DModel", REPO, "transformer_ref"),
        "scheduler": _spec_entry("diffusers", "MiniMaxH3Scheduler", REPO, "scheduler"),
        "audio_scheduler": _spec_entry("diffusers", "MiniMaxH3Scheduler", REPO, "audio_scheduler"),
        "external_vae": _spec_entry("diffusers", "AutoencoderKL", OTHER_REPO, "external_subfolder"),
    }


def test_modular_component_subfolders_follow_index_and_skip_other_repos():
    subfolders = _modular_component_subfolders(REPO, _modular_config())

    assert subfolders == [
        "text_encoder",
        "tokenizer",
        "processor",
        "vae",
        "audio_vae",
        "transformer",
        "transformer_ref",
        "scheduler",
        "audio_scheduler",
    ]


def test_modular_component_subfolders_use_key_name_for_classic_index_entries():
    config = {
        "_class_name": "ModularPipeline",
        "transformer": ["diffusers", "SomeTransformer"],
        "vae": ["diffusers", "SomeVAE"],
    }

    assert _modular_component_subfolders(REPO, config) == ["transformer", "vae"]


def test_modular_component_subfolders_match_repo_name_case_insensitively():
    subfolders = _modular_component_subfolders(REPO.lower(), _modular_config())

    assert subfolders == _modular_component_subfolders(REPO, _modular_config())
    assert "text_encoder" in subfolders
    assert "external_subfolder" not in subfolders


@pytest.mark.parametrize(
    "class_name, expected",
    [
        ("ModularPipeline", True),
        ("StableDiffusionPipeline", False),
        ("NotAPipelineClass", False),
    ],
)
def test_is_modular_pipeline_class(class_name, expected):
    assert _is_modular_pipeline_class(class_name) is expected


def test_modular_repo_downloads_only_index_and_component_subfolders(monkeypatch):
    calls = {}

    def fake_load_pipeline_config(model_name, **kwargs):
        calls["load_config"] = (model_name, kwargs)
        return _modular_config(), None

    def fake_snapshot_download(**kwargs):
        calls["snapshot"] = kwargs

    def fail_diffusion_download(*args, **kwargs):
        raise AssertionError("DiffusionPipeline.download must not be used for modular repositories")

    monkeypatch.setattr(
        download_model.ModularPipeline,
        "_load_pipeline_config",
        staticmethod(fake_load_pipeline_config),
    )
    monkeypatch.setattr(download_model, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(download_model.DiffusionPipeline, "download", fail_diffusion_download)

    result = check_and_download_hf_pipeline(
        REPO, revision="abc123", hf_model_cache_dir="/cache", proxy=None
    )

    assert result == REPO
    assert calls["load_config"] == (
        REPO,
        {"cache_dir": "/cache", "revision": "abc123"},
    )

    snapshot = calls["snapshot"]
    assert snapshot["repo_id"] == REPO
    assert snapshot["cache_dir"] == "/cache"
    assert snapshot["revision"] == "abc123"
    assert snapshot["ignore_patterns"] == ["*.msgpack", "*.h5", "*.ot"]

    allow_patterns = snapshot["allow_patterns"]
    assert "model_index.json" in allow_patterns
    assert "modular_model_index.json" in allow_patterns
    assert "transformer/*" in allow_patterns
    assert "transformer_ref/*" in allow_patterns
    assert "text_encoder/*" in allow_patterns
    assert "vae/*" in allow_patterns
    assert "external_subfolder/*" not in allow_patterns
    assert not any(pattern.startswith(("FL2VA", "Ref2VA")) for pattern in allow_patterns)


def test_classic_repo_keeps_diffusion_pipeline_download(monkeypatch):
    calls = {}

    def fake_load_pipeline_config(model_name, **kwargs):
        return None, {"_class_name": "StableDiffusionPipeline", "unet": ["diffusers", "UNet2DConditionModel"]}

    def fake_diffusion_download(model_name, **kwargs):
        calls["diffusion"] = (model_name, kwargs)

    def fail_snapshot_download(**kwargs):
        raise AssertionError("snapshot_download must not be used for classic repositories")

    monkeypatch.setattr(
        download_model.ModularPipeline,
        "_load_pipeline_config",
        staticmethod(fake_load_pipeline_config),
    )
    monkeypatch.setattr(download_model.DiffusionPipeline, "download", staticmethod(fake_diffusion_download))
    monkeypatch.setattr(download_model, "snapshot_download", fail_snapshot_download)

    check_and_download_hf_pipeline("org/classic", hf_model_cache_dir="/cache", proxy=None)

    assert calls["diffusion"] == ("org/classic", {"cache_dir": "/cache"})


def test_classic_index_with_modular_class_uses_modular_download(monkeypatch):
    calls = {}

    def fake_load_pipeline_config(model_name, **kwargs):
        return None, {
            "_class_name": "ModularPipeline",
            "transformer": ["diffusers", "SomeTransformer"],
        }

    def fake_snapshot_download(**kwargs):
        calls["snapshot"] = kwargs

    monkeypatch.setattr(
        download_model.ModularPipeline,
        "_load_pipeline_config",
        staticmethod(fake_load_pipeline_config),
    )
    monkeypatch.setattr(download_model, "snapshot_download", fake_snapshot_download)

    check_and_download_hf_pipeline("org/classic-modular", hf_model_cache_dir="/cache", proxy=None)

    assert "transformer/*" in calls["snapshot"]["allow_patterns"]
    assert "revision" not in calls["snapshot"]


def test_local_modular_snapshot_dir_resolves_pinned_revision(tmp_path):
    commit = "b" * 40
    snapshot = tmp_path / "models--org--repo" / "snapshots" / commit
    snapshot.mkdir(parents=True)
    (snapshot / "modular_model_index.json").write_text("{}", encoding="utf-8")

    resolved = local_modular_snapshot_dir("org/repo", str(tmp_path), revision=commit)

    assert resolved == str(snapshot)


def test_local_modular_snapshot_dir_requires_cached_index(tmp_path):
    with pytest.raises(FileNotFoundError):
        local_modular_snapshot_dir("org/repo", str(tmp_path), revision="c" * 40)
