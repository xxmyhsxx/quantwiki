# Quantization Knowledge Base

[简体中文](README.md) | English

A research knowledge base on quantization for large language models and multimodal models. The Wiki connects algorithm principles, code implementations, deployment, and inference acceleration. Its explanations draw on papers, technical documentation, and source code analysis to support systematic learning, research decisions, and engineering work.

**[Browse the Wiki](wiki/INDEX.md)** · [Scope and current coverage](SELF.md) · [Source materials](raw/README.md)

Most Wiki pages and contributor guides are currently written in Chinese. This English README introduces the project and links to those pages.

## Topics and starting points

| Topic | Coverage and example pages |
| --- | --- |
| Quantization fundamentals | Scales, rounding, clipping, grouping, and error: [Uniform quantization and groups](wiki/fundamentals/quantization/uniform-quantization-and-groups.md) |
| Quantization methods | Objectives, mechanisms, derivations, and assumptions: [AWQ](wiki/methods/awq.md), [GPTQ](wiki/methods/gptq.md), [SmoothQuant](wiki/methods/smoothquant.md) |
| Multimodal quantization | Visual tokens, model components, and differences between modalities: [Quantization targets in vision-language models](wiki/fundamentals/model/vision-language-model-tokens-and-quantization.md) |
| Key-value (KV) cache | Key/value errors, quantization granularity, and cache constraints: [KV cache quantization targets and granularity](wiki/theory/kv-cache-quantization-objects-and-granularity.md) |
| Implementation and deployment | Quantized model artifacts, framework loading, and kernel calls: [AWQ deployment path](wiki/implementation/awq-implementation.md) |
| GPUs and kernels | Low-bit execution, data layouts, and parallel work distribution: [Weight-only dequantization kernels](wiki/implementation/weight-only-dequant-kernels.md) |
| Diagnostics and evaluation | Error diagnosis, quality metrics, and performance measurement: [Quantization error diagnosis](wiki/implementation/quantization-error-diagnosis.md) |

## Reading paths

- **Learn the fundamentals:** Start with uniform quantization and groups, then read the classic methods. Follow links for prerequisite knowledge.
- **Study a method:** Read its method page, then explore shared mechanisms, comparisons, and implementation analysis.
- **Understand deployment:** Follow the path from quantized model artifacts through framework loading, kernels, and GPU execution.

## Repository structure

`wiki/` organizes the knowledge pages. `raw/` preserves source materials so readers can trace the explanations to their sources. See the [Wiki guidelines](wiki/README.md) for page structure and citations, and the [source material guidelines](raw/README.md) for storage and versioning.

`wiki/research/` contains research questions, explanations that connect mechanisms and methods, and evidence-based conclusions. Research plans, experiment code, deployment configurations, and run results belong in separate application or experiment projects. [READING](wiki/READING.md) tracks source reading coverage, and [LOG](wiki/LOG.md) records Wiki maintenance.

[SELF](SELF.md) describes the project's responsibilities, coverage, gaps, and next priorities. [AGENTS](AGENTS.md) defines how agents collaborate in this repository, and [Skills](.agents/skills/) provides task instructions.

See the [review checklist](REVIEW.md) for the scope and progress of content reviews.

## Use the Wiki from another project

The [use-quant-wiki](.agents/skills/use-quant-wiki/SKILL.md) skill package provides knowledge queries, research support, inference performance analysis, and GPU kernel development workflows. Application projects read the original Wiki, keep their code, environments, and run records in their own directories, and send usage feedback to the Wiki.

To integrate the package, specify the destination directory and install the complete package. The workflow prepares a package version, uses the required capability, and returns feedback. See the [package guide](.agents/skills/use-quant-wiki/README.md) for installation and maintenance, and [package.json](.agents/skills/use-quant-wiki/package.json) for the current version and file manifest.
