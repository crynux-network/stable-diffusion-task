from __future__ import annotations

import gc
import logging
from pathlib import Path
from typing import Any

import torch
from diffusers import DiffusionPipeline, ModelMixin
from huggingface_hub import hf_hub_download
from transformers import PreTrainedModel

from sd_task import utils

logger = logging.getLogger(__name__)


def use_multi_gpu() -> bool:
    return utils.get_accelerator() == "cuda" and torch.cuda.device_count() > 1


def supports_auto_device_map(component_class: type | None) -> bool:
    if not isinstance(component_class, type):
        return False
    if issubclass(component_class, ModelMixin):
        return component_class._no_split_modules is not None
    return issubclass(component_class, PreTrainedModel)


def validate_cuda_placement(name: str, component: torch.nn.Module) -> set[str]:
    device_map = getattr(component, "hf_device_map", None) or {}
    mapped_devices = {
        f"cuda:{device}" if isinstance(device, int) else str(device)
        for device in device_map.values()
    }
    tensor_devices = {str(param.device) for param in component.parameters()}
    tensor_devices.update(str(buffer.device) for buffer in component.buffers())
    devices = mapped_devices | tensor_devices
    if any(device.split(":", 1)[0] != "cuda" for device in devices):
        raise RuntimeError(
            f"Component {name} must run entirely on CUDA GPUs; got {sorted(devices)}"
        )
    return tensor_devices or mapped_devices


def cleanup_loaded_modules(*items: Any) -> None:
    from accelerate.hooks import remove_hook_from_module

    for item in items:
        if item is None:
            continue
        if isinstance(item, torch.nn.Module):
            remove_hook_from_module(item, recurse=True)
        elif hasattr(item, "unload_components") and hasattr(item, "components"):
            loaded_names = [
                name for name, comp in item.components.items() if comp is not None
            ]
            if loaded_names:
                item.unload_components(loaded_names)
        elif isinstance(item, dict):
            for value in item.values():
                if isinstance(value, torch.nn.Module):
                    remove_hook_from_module(value, recurse=True)
            item.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_sharded_diffusion_pipeline(
    pipeline_class: type[DiffusionPipeline],
    model_name: str,
    load_args: dict[str, Any],
    overrides: dict[str, Any],
) -> DiffusionPipeline:
    from sd_task.task_runner.image_task.quantization.component_class import (
        component_class_from_pipeline_config,
    )

    source = Path(model_name)
    if not source.is_dir() and not load_args["local_files_only"]:
        source = Path(
            pipeline_class.download(
                model_name,
                cache_dir=load_args["cache_dir"],
                revision=load_args.get("revision"),
                variant=load_args.get("variant"),
                **overrides,
            )
        )
    elif not source.is_dir():
        index = hf_hub_download(
            model_name,
            DiffusionPipeline.config_name,
            cache_dir=load_args["cache_dir"],
            local_files_only=load_args["local_files_only"],
            revision=load_args.get("revision"),
        )
        source = Path(index).parent

    config = DiffusionPipeline.load_config(str(source))
    expected_modules, _ = pipeline_class._get_signature_keys(pipeline_class)
    components = dict(overrides)
    quantization = load_args.get("quantization_config")
    try:
        for name, entry in config.items():
            if name not in expected_modules or name in components:
                continue
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                continue
            if entry[0] not in ("diffusers", "transformers") or entry[1] is None:
                continue
            component_class = component_class_from_pipeline_config(config, name)
            if not supports_auto_device_map(component_class):
                continue

            component_args = {
                "cache_dir": load_args["cache_dir"],
                "local_files_only": load_args["local_files_only"],
                "dtype": load_args["dtype"],
                "device_map": "auto",
            }
            component_dir = source / name
            if not component_dir.is_dir():
                component_dir = source
            variant = load_args.get("variant")
            if variant is not None and any(component_dir.glob(f"*.{variant}*")):
                component_args["variant"] = variant
            if quantization is not None:
                component_quantization = quantization._resolve_quant_config(
                    is_diffusers=issubclass(component_class, ModelMixin),
                    module_name=name,
                )
                if component_quantization is not None:
                    component_args["quantization_config"] = component_quantization
            component = component_class.from_pretrained(
                str(component_dir), **component_args
            )
            validate_cuda_placement(name, component)
            components[name] = component

        final_load_args = dict(load_args)
        if not getattr(pipeline_class, "_load_connected_pipes", False):
            final_load_args["device_map"] = "balanced"
        return pipeline_class.from_pretrained(
            str(source), **final_load_args, **components
        )
    except Exception:
        cleanup_loaded_modules(components)
        raise


def move_pipeline_to_device(pipeline: Any, task_kind: str) -> Any:
    device = torch.device(utils.get_accelerator())
    if not use_multi_gpu():
        return pipeline.to(device)

    placements = {}
    for name, component in pipeline.components.items():
        if not isinstance(component, torch.nn.Module):
            continue
        if not getattr(component, "hf_device_map", None):
            try:
                component.to(device)
            except torch.OutOfMemoryError as exc:
                exc.add_note(f"Could not place component {name} on {device}")
                raise
        placements[name] = sorted(validate_cuda_placement(name, component))
    logger.info(
        "%s pipeline %s with %d visible GPUs: %s",
        task_kind, type(pipeline).__name__, torch.cuda.device_count(), placements,
    )
    return pipeline
