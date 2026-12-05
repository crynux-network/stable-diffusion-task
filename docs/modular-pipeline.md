# Modular Pipeline Compatibility

## Authority and scope

This document specifies how this package downloads, resolves, and loads a
Diffusers `ModularPipeline` repository.

`VideoTaskArgs` field meanings, `input_mode` derivation from conditioning
inputs, and call-argument mapping remain in
[video/task-args.md](./video/task-args.md). Image execution for
`DiffusionPipeline` repositories remains in
[model-compatibility.md](./model-compatibility.md).

Model names in this document are verification samples and MUST NOT become a
runtime allowlist.

## Difference from `DiffusionPipeline`

A `DiffusionPipeline` repository declares one pipeline class and a fixed set of
components in `model_index.json`. Component entries name the library and class
only. They do not store a Hugging Face repository identity. Download and load
both use the task's `base_model.name`.

A `ModularPipeline` repository declares a modular pipeline class, block class,
and component specs in `modular_model_index.json`, or in `model_index.json`
when the declared class is a `ModularPipeline` subclass. A component entry MAY
store its own `pretrained_model_name_or_path`, `subfolder`, `variant`, and
`revision`. One modular repository MAY contain multiple workflows that load
different component partitions for different conditioning inputs.

The runtime MUST treat these as two repository kinds. It MUST NOT use the
`DiffusionPipeline` download or load path for a modular repository.

## Repository metadata

The runtime MUST identify a modular repository before downloading component
weights or allocating VRAM.

A repository is modular when either of the following is true:

- Diffusers returns a modular config for the repository; or
- the declared `_class_name` resolves to an installed subclass of
  `ModularPipeline`.

Otherwise the repository is a classic `DiffusionPipeline` repository.

## Download

For a classic repository, the runtime MUST download through
`DiffusionPipeline.download`.

For a modular repository, the runtime MUST download only:

- the modular index filenames `model_index.json` and
  `modular_model_index.json`; and
- the subfolders of components whose repository identity matches the task's
  `base_model.name`.

Repository identity comparison MUST be case-insensitive. Relay lowercases
Hugging Face repository names before dispatch. The modular index keeps the
publisher's letter case. A case-sensitive comparison MUST NOT be used.

Components whose repository identity differs from `base_model.name`, compared
case-insensitively, MUST NOT be downloaded as part of the base model snapshot.
Those components are independent sources and MUST be obtained through their own
download path when the task requires them.

## Workflow resolution

Clients MUST NOT pass a Diffusers `workflow` name in TaskArgs.

When the resolved modular blocks define `_workflow_map`, the runtime MUST map
the task's active conditioning inputs to one workflow in that map before
loading component weights. The resolved workflow MUST be passed into
`ModularPipeline.from_pretrained(..., workflow=resolved_workflow)` so unused
checkpoint partitions are not loaded.

If no workflow matches the supplied conditioning combination, resolution MUST
fail with `TaskInvalid` before weight loading.

When the blocks do not define `_workflow_map`, the runtime MUST load the
modular pipeline without a workflow selection.

Video tasks derive a canonical `input_mode` from `VideoTaskArgs` conditioning
fields. That derivation and its use in cache identity are specified in
[video/task-args.md](./video/task-args.md).

## Component loading

After `ModularPipeline.from_pretrained`, the runtime MUST load remaining null
components through `load_components`.

When a null component's `pretrained_model_name_or_path` matches the task's
`base_model.name` case-insensitively, the runtime MUST load that component from
the local snapshot directory of the task's `base_model` at the task's pinned
`revision`. It MUST NOT pass the repository name written in the modular index
as the load identity for that component.

Loading from the local snapshot directory is required for two reasons:

1. The modular index keeps the publisher's letter case, while the local cache
   is keyed by the Relay-normalized lowercase repository name.
2. Offline loading MUST NOT perform Hub lookups for optional tokenizer or
   processor files that the repository does not contain.

Components whose repository identity differs from `base_model.name`, compared
case-insensitively, MUST keep the repository declared in the modular index and
MUST load through that independent source.

After `load_components`, any required component that remains null MUST fail the
task.

## Call-time routing

On a `DiffusionPipeline`, accepted call keys are forwarded to
`pipeline.__call__`.

On a `ModularPipeline`, guidance and scale fields that live on registered
guider configs MUST update a per-call guider clone. Remaining accepted keys
MUST be forwarded as block inputs. The cached pipeline instance MUST NOT be
mutated across tasks.

The TaskArgs field that carries these optional keys for video tasks is
`pipeline_args`, specified in [video/task-args.md](./video/task-args.md).
