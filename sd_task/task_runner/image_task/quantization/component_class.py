from __future__ import annotations

from typing import Any, Iterable, Type

import torch
from diffusers import AutoModel, DiffusionPipeline

from sd_task.task_runner.image_task.errors import TaskInvalid


def resolve_component_class(library_name: str, class_name: str) -> Type[Any]:
    if library_name == "diffusers":
        module = __import__("diffusers")
    elif library_name == "transformers":
        module = __import__("transformers")
    else:
        raise TaskInvalid(f"Unsupported component library: {library_name}")
    component_cls = getattr(module, class_name, None)
    if component_cls is None:
        raise TaskInvalid(f"Component class {class_name} is unavailable")
    return component_cls


def pipeline_config_from_base(
    model_name: str,
    cache_dir: str,
    local_files_only: bool,
    revision: str | None = None,
) -> dict[str, Any]:
    load_args: dict[str, Any] = {
        "cache_dir": cache_dir,
        "local_files_only": local_files_only,
    }
    if revision is not None:
        load_args["revision"] = revision
    try:
        config = DiffusionPipeline.load_config(model_name, **load_args)
    except Exception:
        from diffusers import ModularPipeline

        modular_config, fallback_config = ModularPipeline._load_pipeline_config(
            model_name, **load_args
        )
        config = modular_config if modular_config is not None else fallback_config
    if not isinstance(config, dict):
        raise TaskInvalid("Pipeline config is invalid")
    return config


def component_class_from_pipeline_config(
    pipeline_config: dict[str, Any], component_name: str
) -> Type[Any]:
    entry = pipeline_config.get(component_name)
    if not isinstance(entry, (list, tuple)) or len(entry) < 2:
        raise TaskInvalid(
            f"Pipeline config does not declare {component_name}"
        )
    library_name, class_name = entry[0], entry[1]
    if not isinstance(library_name, str) or not isinstance(class_name, str):
        raise TaskInvalid(
            f"Pipeline {component_name} class declaration is invalid"
        )
    return resolve_component_class(library_name, class_name)


def validate_diffusion_quantized_components(
    *,
    pipeline_class: Type[Any],
    model_name: str,
    cache_dir: str,
    local_files_only: bool,
    quantization: dict[str, Any] | None,
    custom_component_names: Iterable[str] = (),
    revision: str | None = None,
    pipeline_config: dict[str, Any] | None = None,
) -> None:
    if quantization is None or not quantization.get("components_to_quantize"):
        return

    custom_names = set(custom_component_names)
    for component_name in quantization["components_to_quantize"]:
        if component_name in custom_names:
            raise TaskInvalid(
                f"Component {component_name} cannot use both independent "
                "model files and task quantization"
            )

    if pipeline_config is None:
        if not (
            isinstance(pipeline_class, type)
            and issubclass(pipeline_class, DiffusionPipeline)
        ):
            return
        pipeline_config = pipeline_config_from_base(
            model_name,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            revision=revision,
        )

    expected_modules: set[str] | None = None
    if hasattr(pipeline_class, "_get_signature_keys"):
        expected_modules = set(pipeline_class._get_signature_keys(pipeline_class)[0])

    for component_name in quantization["components_to_quantize"]:
        if expected_modules is not None and component_name not in expected_modules:
            raise TaskInvalid(
                f"Component '{component_name}' in components_to_quantize "
                f"does not belong to {pipeline_class.__name__}"
            )
        entry = pipeline_config.get(component_name)
        if (
            not isinstance(entry, (list, tuple))
            or len(entry) < 2
            or not isinstance(entry[0], str)
            or not isinstance(entry[1], str)
        ):
            raise TaskInvalid(
                f"Component '{component_name}' in components_to_quantize "
                f"is not declared in {pipeline_class.__name__} config"
            )
        component_cls = component_class_from_pipeline_config(
            pipeline_config, component_name
        )
        if not (
            isinstance(component_cls, type)
            and issubclass(component_cls, (torch.nn.Module, AutoModel))
        ):
            raise TaskInvalid(
                f"Component '{component_name}' ({component_cls.__name__}) "
                "does not support weight quantization"
            )


def validate_modular_quantized_components(
    *,
    modular_pipeline: Any,
    quantization: dict[str, Any] | None,
    custom_component_names: Iterable[str] = (),
) -> None:
    if quantization is None or not quantization.get("components_to_quantize"):
        return

    custom_names = set(custom_component_names)
    component_specs = getattr(modular_pipeline, "_component_specs", None) or {}
    for component_name in quantization["components_to_quantize"]:
        if component_name in custom_names:
            raise TaskInvalid(
                f"Component {component_name} cannot use both independent "
                "model files and task quantization"
            )
        spec = component_specs.get(component_name)
        if spec is None or not getattr(spec, "pretrained_model_name_or_path", None):
            raise TaskInvalid(
                f"Component '{component_name}' in components_to_quantize "
                "is not part of the active pipeline workflow"
            )
        type_hint = getattr(spec, "type_hint", None)
        if isinstance(type_hint, type) and not issubclass(
            type_hint, (torch.nn.Module, AutoModel)
        ):
            raise TaskInvalid(
                f"Component '{component_name}' ({type_hint.__name__}) "
                "does not support weight quantization"
            )
