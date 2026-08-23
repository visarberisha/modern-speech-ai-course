# Week 14 — Responsible evaluation and deployment

## Central question

For whom, under what conditions, and under what legal and computational constraints is a speech system fit for use?

## Learning goals

- Audit subgroup performance without treating demographic labels as simple acoustic causes.
- Distinguish privacy of local inference from privacy of training data or generated outputs.
- Read code, model, and dataset licenses separately.
- Analyze quantization, memory, energy proxy, latency, and accuracy as joint deployment constraints.
- Create a concrete misuse and failure analysis for voice cloning and speech agents.

## Read before class

1. Koenecke et al., [Racial Disparities in Automated Speech Recognition](https://doi.org/10.1073/pnas.1915768117).
2. Moonshine, [`docs/models/quantization.md`](https://github.com/moonshine-ai/moonshine/blob/main/docs/models/quantization.md) and [`docs/license.md`](https://github.com/moonshine-ai/moonshine/blob/main/docs/license.md).
3. Moonshine repository license and model tables; verify current terms rather than copying an older summary.

## Clone

Primary repositories: [stanford-policylab/asr-disparities](https://github.com/stanford-policylab/asr-disparities) and pinned Moonshine.

Moonshine targets include `LICENSE`, `docs/license.md`, model documentation, quantization documentation and scripts, model catalog metadata, and local-inference examples. The disparities repository is used to inspect how a published audit operationalized groups, normalization, errors, and uncertainty.

## Repository questions

1. Which licenses govern code, English weights, non-English weights, TTS assets, and third-party components?
2. What evidence supports “runs locally” and what privacy risks remain?
3. How does per-channel quantization change the accuracy/storage tradeoff, and where is it configured?
4. Which population claims are justified by the available evaluation data?

## Exercises

### A. Reproduce one audit statistic

Trace one table or metric from the disparities paper into its code and data preparation. Recompute a small portion or explain precisely why it cannot be reproduced in the course environment.

### B. Model choice under constraints

Choose a concrete use case such as captions, assistive communication, clinical documentation, or an offline appliance. Compare at least three model/configuration choices across accuracy, subgroup evidence, memory, latency, license, privacy, and failure cost.

### C. Red-team the capstone

Create five realistic failure/misuse scenarios. For each, specify detection, mitigation, residual risk, and the evidence still missing. At least one must concern consent or voice identity and one must concern unequal performance.

## Deliverable

A system card, license table, constrained model-selection matrix, subgroup or reproducibility analysis, and revised capstone plan.

