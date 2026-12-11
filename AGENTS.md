## Coding Requirements

### Full Picture

Before making any changes, consult `./docs/AGENTS.md` for a high-level project overview. All modifications must be consistent with the existing architecture and design.

### Clean Code

Before adding new code, first check whether existing logic can be reused. Prefer extracting reusable code into a dedicated function, class, or file, and place it in the most appropriate location. Remove duplicated code and avoid adding redundant implementations of the same functionality.

Comments must describe final behavior only. Do not add comments that explain change history, such as what was added, removed, or why code was deleted. Keep comments concise and use them only for complex or non-obvious logic.

Do not add defensive fallback logic unless its purpose is explicit, requirement-backed, and tied to a concrete failure mode.

### Package Design

For every feature, keep `sd-task` a thin adapter between the Crynux task contract and Diffusers. Reuse Diffusers' public APIs and defaults wherever they satisfy the task contract. Limit package-specific logic to what Crynux requires, such as validating task inputs, resolving pinned model files, and producing the required result format. Select behavior from task inputs, checkpoint metadata, and pipeline capabilities. Do not branch on model or repository names.

Examples from the existing runners:

- Model loading: resolve the pipeline from checkpoint metadata and load it with `from_pretrained`. For modular pipelines, use `load_components` to load the declared components.
- Image and video generation: translate task arguments into the inputs accepted by the selected pipeline, call the pipeline to generate the output, and convert its result to the Crynux task format.
- Task-time quantization: translate the requested components and quantization settings into the loading configuration accepted by Diffusers and pass it to the loader.
- LoRA inference: pass the requested adapter files and weights to the pipeline through `load_lora_weights` and `set_adapters`.

### Model Names

Relay lowercases HuggingFace model and repository names inside TaskArgs before a task is dispatched. This package receives that lowercase form for task execution and for model download. Names stored inside a Hugging Face repository keep the publisher's original letter case. This includes `pretrained_model_name_or_path` in `model_index.json` and `modular_model_index.json`. Hugging Face treats the two spellings as the same repository.

Every code path in this repository that compares, matches, or checks equality of a HuggingFace model or repository name MUST do so case-insensitively. Do not use a case-sensitive string comparison between a Relay-supplied name and a name read from repository metadata.

## Debug Requirements

Follow a root-cause-first bugfix protocol: analyze the code path, form a clear hypothesis, validate it, and then apply a precise and minimal fix tied directly to the confirmed cause. Avoid speculative or broad defensive changes.
