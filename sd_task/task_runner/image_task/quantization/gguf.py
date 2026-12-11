from __future__ import annotations

from typing import Any

import torch
from diffusers import GGUFQuantizationConfig

from sd_task.task_args.image_task import ComponentSource
from sd_task.task_runner.image_task.errors import TaskInvalid

from .component_class import pipeline_config_from_base
from .errors import UnsupportedComponentFormat
from .single_file import (
    resolve_component_config_dir,
    resolve_single_file_component_class,
)

SUPPORTED_GGUF_TENSOR_TYPES = frozenset(
    {
        "BF16",
        "Q4_0",
        "Q4_1",
        "Q5_0",
        "Q5_1",
        "Q8_0",
        "Q2_K",
        "Q3_K",
        "Q4_K",
        "Q5_K",
        "Q6_K",
    }
)

__all__ = [
    "SUPPORTED_GGUF_TENSOR_TYPES",
    "load_gguf_transformer",
    "pipeline_config_from_base",
    "resolve_gguf_filename",
]


def resolve_gguf_filename(source: ComponentSource) -> str:
    if source.format != "gguf":
        raise UnsupportedComponentFormat(source.format)
    filename = source.format_kwargs.get("filename")
    if not isinstance(filename, str) or not filename:
        raise TaskInvalid("GGUF component requires format_kwargs.filename")
    return filename


def load_gguf_transformer(
    *,
    pipeline_config: dict[str, Any],
    source: ComponentSource,
    base_model_name: str,
    base_model_revision: str | None,
    cache_dir: str,
    torch_dtype: torch.dtype,
    local_files_only: bool,
    component_path: str,
    component_name: str = "transformer",
) -> Any:
    if source.format != "gguf":
        raise UnsupportedComponentFormat(source.format)

    transformer_cls = resolve_single_file_component_class(
        pipeline_config, component_name
    )
    config_dir = resolve_component_config_dir(
        base_model_name=base_model_name,
        base_model_revision=base_model_revision,
        component_name=component_name,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    load_args: dict[str, Any] = {
        "config": config_dir,
        "cache_dir": cache_dir,
        "local_files_only": local_files_only,
        "quantization_config": GGUFQuantizationConfig(compute_dtype=torch_dtype),
        "dtype": torch_dtype,
    }
    from sd_task.task_runner.device_placement import use_multi_gpu

    if use_multi_gpu():
        load_args["device"] = "cuda"
    transformer = transformer_cls.from_single_file(component_path, **load_args)
    return _materialize_unquantized_gguf_parameters(transformer, torch_dtype)


def _materialize_unquantized_gguf_parameters(
    model: Any, compute_dtype: torch.dtype
) -> Any:
    """Convert F32/F16/BF16 GGUFParameter tensors into plain Parameters.

    Diffusers keeps unquantized GGUF tensors as byte-backed GGUFParameter
    values. Modules such as RMSNorm call ``weight.float()`` directly, which
    keeps the byte storage shape (for BF16, logical N becomes 2N) and breaks
    inference. Linear layers avoid this by dequantizing through GGUFLinear.
    """
    from diffusers.quantizers.gguf.utils import (
        GGUFParameter,
        UNQUANTIZED_TYPES,
        dequantize_gguf_tensor,
    )

    for module in model.modules():
        for param_name, param in list(module._parameters.items()):
            if param is None or not isinstance(param, GGUFParameter):
                continue
            if param.quant_type not in UNQUANTIZED_TYPES:
                continue
            dequantized = dequantize_gguf_tensor(param).to(dtype=compute_dtype)
            module._parameters[param_name] = torch.nn.Parameter(
                dequantized, requires_grad=False
            )
    return model
