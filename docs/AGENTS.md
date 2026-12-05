## Documentation Index

| Document | Description |
|----------|-------------|
| [model-compatibility.md](./model-compatibility.md) | Image execution from validated `ImageTaskArgs` to the ordered image result: pipeline resolution, dtype loading, and the shared image execution contract |
| [modular-pipeline.md](./modular-pipeline.md) | Diffusers `ModularPipeline` download, workflow resolution, component loading, and call-time routing relative to `DiffusionPipeline` |
| [quantization.md](./quantization.md) | Quantized image execution, task-time quantization, component overrides, platform restrictions, and the quantization contract shared with video tasks |
| [video/task-args.md](./video/task-args.md) | `VideoTaskArgs` and video execution from validated arguments to the canonical encoded `.mp4` artifact |
| [video/vss-validation.md](./video/vss-validation.md) | Video result score for VSS: canonical `.mp4` encoding, sampled-frame perceptual hashes, and the optional audio hash |

## Model Compatibility Authority

The Crynux AS OpenAI-compatible flow, canonical task ownership boundaries, public response normalization, and OpenAI-to-task tool-history adaptation MUST use `crynux-as/docs/model-compatibility/` in the standalone AS repository as their authority. Bridge legacy endpoint behavior and raw-task transport boundaries MUST use `crynux-bridge/docs/model-compatibility/`.

Prompt rendering, chat templates, processor behavior, the model-input requirements for tools and tool history after task delivery, thinking template controls, AutoClass, remote `auto_map`, execution backends, tensor-parallel fallback, generation, and raw decoding MUST use `gpt-task/docs/model-compatibility/` in the standalone gpt-task repository as their authority.

stable-diffusion-task documentation MUST retain the image and video execution owned by this package: image task arguments and pipeline execution, modular pipeline download and loading, quantization, video task arguments, and the video result score computed by this package. It MUST NOT duplicate or redefine Crynux AS public API adaptation, Bridge transport, Relay scheduling, or gpt-task execution facts. Model names in these documents MUST NOT become a runtime model-ID allowlist.

## Doc Update Requirements

When updating documentation files:

1. Read the entire document first to understand its structure, sections, and flow
2. Find the most appropriate location to integrate new content based on:
   - Logical relationship with existing sections
   - Document flow and narrative
   - Where readers would naturally expect to find the information
3. Integrate new content into the dedicated normative section that owns the topic
4. Do NOT simply create a new top-level section and place all new content there
5. Only create a new section if the topic is truly distinct from all existing content
6. Do NOT introduce a new feature by appending it to an example list, an illustrative phrase, an index blurb, an overview paragraph, or any other summary-style text. Write the full contract in the dedicated document or section that owns the topic. Update a summary or index line only when that line's own wording must change to stay accurate, and keep it as a short pointer rather than a growing feature catalog
7. Overview paragraphs and document introductions MUST describe the document's own scope. They MUST NOT list every related specialty document or restate specialty-topic rules. Link to a dedicated document only when the reader needs that pointer to navigate, and keep the pointer short

Write documentation as a specification.

Documentation MUST state clear, final decisions and requirements.

Documentation MUST NOT include:
- Recommendations or advice.
- Options or alternatives.
- Speculation or uncertainty.
- Future-facing placeholders.

Documentation MUST use definitive language that can be implemented and tested:
- Requirement keywords: MUST, MUST NOT, SHALL, SHOULD. Use SHOULD only when a requirement level is intended.
- Exact behavior, constraints, and interfaces.

## Chat Content Isolation

Documentation MUST be generated from task requirements and authoritative project sources only.
User chat instructions about removing content are editing actions, not document content.
The final document MUST NOT restate removal instructions.
If a content type is removed, it must be absent from the final document.

Example chat cycle:
- AI draft includes setup commands.
- User says remove setup commands and keep only flow.
- Wrong final doc line: This document does not include setup commands.
- Right final doc line: Run the flow in order: prepare environment, start services, execute deposit and withdraw, then verify results.
