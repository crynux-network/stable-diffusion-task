from __future__ import annotations

import os
from typing import Any

import torch
from diffusers.loaders.single_file_model import (
    _get_single_file_loadable_mapping_class,
)
from diffusers.loaders.single_file_utils import SingleFileComponentError
from huggingface_hub import hf_hub_download

from sd_task.task_args.image_task import ComponentSource
from sd_task.task_runner.image_task.errors import TaskInvalid, match_exception

from .component_class import component_class_from_pipeline_config
from .errors import UnsupportedComponentFormat

SINGLE_FILE_COMPONENT_FORMAT = "single_file"

META_TENSOR_ERROR_MESSAGE = "Cannot copy out of meta tensor"

__all__ = [
    "SINGLE_FILE_COMPONENT_FORMAT",
    "load_single_file_component",
    "resolve_component_config_dir",
    "resolve_single_file_component_class",
    "resolve_single_file_filename",
]


def resolve_single_file_filename(source: ComponentSource) -> str:
    if source.format != SINGLE_FILE_COMPONENT_FORMAT:
        raise UnsupportedComponentFormat(source.format)
    filename = source.format_kwargs.get("filename")
    if not isinstance(filename, str) or not filename.endswith(".safetensors"):
        raise TaskInvalid(
            "Single-file component requires format_kwargs.filename ending with .safetensors"
        )
    return filename


def resolve_single_file_component_class(
    pipeline_config: dict[str, Any], component_name: str
) -> type[Any]:
    component_cls = component_class_from_pipeline_config(
        pipeline_config, component_name
    )
    # Diffusers loads a single file only for classes registered in
    # SINGLE_FILE_LOADABLE_CLASSES; inheriting from_single_file is not enough.
    if _get_single_file_loadable_mapping_class(component_cls) is None:
        raise TaskInvalid(
            f"Component class {component_cls.__name__} does not support single-file loading"
        )
    return component_cls


def resolve_component_config_dir(
    *,
    base_model_name: str,
    base_model_revision: str | None,
    component_name: str,
    cache_dir: str,
    local_files_only: bool,
) -> str:
    download_args: dict[str, Any] = {
        "repo_id": base_model_name,
        "filename": f"{component_name}/config.json",
        "cache_dir": cache_dir,
        "local_files_only": local_files_only,
    }
    if base_model_revision is not None:
        download_args["revision"] = base_model_revision
    config_file = hf_hub_download(**download_args)
    return os.path.dirname(config_file)


def load_single_file_component(
    *,
    pipeline_config: dict[str, Any],
    component_name: str,
    base_model_name: str,
    base_model_revision: str | None,
    component_path: str,
    cache_dir: str,
    torch_dtype: torch.dtype,
    local_files_only: bool,
) -> Any:
    component_cls = resolve_single_file_component_class(pipeline_config, component_name)
    config_dir = resolve_component_config_dir(
        base_model_name=base_model_name,
        base_model_revision=base_model_revision,
        component_name=component_name,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    from sd_task.task_runner.device_placement import use_multi_gpu

    load_kwargs = {"device": "cuda"} if use_multi_gpu() else {}
    try:
        return component_cls.from_single_file(
            component_path,
            config=config_dir,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            dtype=torch_dtype,
            **load_kwargs,
        )
    except SingleFileComponentError as exc:
        raise TaskInvalid(
            f"Checkpoint does not match component {component_name}: {exc}"
        ) from exc
    except NotImplementedError as exc:
        if match_exception(exc, NotImplementedError, META_TENSOR_ERROR_MESSAGE) is None:
            raise
        raise TaskInvalid(
            f"Checkpoint is missing weights required by component {component_name}"
        ) from exc
