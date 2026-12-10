---
id: benchmarks
title: Benchmarks and exports
description: Export procedural meshes and compare measured solver costs.
section: Manual
parent: overview
order: 90
revision: 1
---

## Run a benchmark {#run}

After the [Vulkan build](doc:build#vulkan), run from the project root:

```sh
./build/vk-release/cyndo-bench --device "RTX 3090" --model results/cyndo_balanced_mit.cyndo --dump-meshes build/exports
```

Choose a substring matching your GPU instead of the example filter. The command compares presets and iteration budgets, records GPU timestamps and exports procedural scene outputs. Use a new directory for experiments.

## Read the results {#results}

The supplied `results/` directory contains GPU timing CSVs for an NVIDIA GeForce RTX 3090 and AMD Radeon(TM) Graphics, convergence curves, a Balanced model and cloth/soft-body OBJ examples.

Timing CSV columns include preset, selected backend, vertex count, iteration count, milliseconds per frame/iteration and equivalent FPS. Equivalent FPS is derived from solver timing; it does not include an application's rendering cost. GPU timestamps and CPU wall-clock measurements represent different scopes.

Compare runs using the same mesh, iteration budget, model, backend and timing method. Driver, GPU load, warm-up and scene contact complexity affect measurements. The supplied files describe their recorded runs and do not guarantee performance on another device.

## Mesh output {#mesh}

OBJ files contain surface positions and triangles, with normals when provided. Open them in a mesh viewer or your own application. The tetrahedral simulation exports its surface; OBJ is not a volumetric simulation checkpoint.
