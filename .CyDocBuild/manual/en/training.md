---
id: training
title: Train a neural optimizer
description: Choose a preset and run self-supervised CPU or GPU training.
section: Manual
parent: overview
order: 40
revision: 1
---

## Training workflow {#workflow}

Training uses procedurally generated cloth and the physical incremental-potential loss. No external dataset or teacher trajectory is required. The replay pool varies scenes and stiffness; soft-body training is disabled by default in `SelfSupervisedTrainConfig`.

The network consumes normalized gradient/history features, contact information, pin masks and graph degree. It does not consume an explicit Hessian. Generalization to another mesh or material is something to evaluate for your workload.

## CLI options {#cli}

```sh
./build/vk-release/cyndo-train --backend gpu --preset balanced --steps 300 --device "RTX 3090" --out build/balanced.cyndo
```

For CPU training use the CPU executable and `--backend cpu`. A device filter is an optional case-insensitive substring of the GPU name.

| Option | Default | Purpose |
| --- | --- | --- |
| `--backend` | `auto` | `auto`, `gpu` or `cpu` |
| `--preset` | `balanced` | `tiny`, `balanced` or `ultra` |
| `--steps` | `200` | Number of optimization steps |
| `--unroll` | `6` | Unrolled iterations; configuration documents the range 2–12 |
| `--grid` | `16` | Cloth grid resolution per side |
| `--lr` | `0.002` | Learning rate |
| `--seed` | `2026` | Random seed |
| `--device` | Empty | GPU name filter |
| `--out` | `cyndo_model.cyndo` | Output model path |

Use positive sizes, counts and a writable output directory. With `auto`, inspect the completion message to see which backend actually ran. Explicit `gpu` requests report initialization failures instead of silently turning into CPU runs.

## Presets {#presets}

All presets use 20 input features, 32 latent channels and SiLU activations.

| Preset | Hidden width | Message-passing stages | Hidden layers | Parameters |
| --- | --- | --- | --- | --- |
| Tiny | 32 | 2 | 2 | 13,379 |
| Balanced | 48 | 2 | 3 | 32,499 |
| Ultra | 64 | 3 | 4 | 86,851 |

Tiny is a useful starting point for short CPU experiments. GPU inference selects among available CyNNL backends; do not assume cooperative-vector support on every GPU. See [Vulkan](doc:vulkan#backends).

## Use the C++ trainer {#cpp}

Include `cyndo/train/trainer.hpp`, link `cyndo::train`, configure `SelfSupervisedTrainConfig` and call `trainSelfSupervised(model, config, callback)`. The optional callback receives loss, energy ratio and step duration. `TrainSummary` identifies the backend, device, parameter count and recorded history.

Save the model using [the serialization API](doc:models#files). Keep the preset, seed and training settings with your experiment records.
