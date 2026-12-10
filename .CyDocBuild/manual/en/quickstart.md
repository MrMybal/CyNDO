---
id: quickstart
title: First model
description: Train a small CPU model, then connect it to a procedural simulation.
section: Manual
parent: overview
order: 20
revision: 1
---

## First run {#first-run}

First complete the [CPU build](doc:build#cpu). Run these commands from the CyNDO root; on Windows use `cyndo-train.exe`.

```sh
./build/cpu-release/cyndo-train --help
./build/cpu-release/cyndo-train --backend cpu --preset tiny --steps 2 --unroll 2 --grid 4 --out build/first_model.cyndo
```

The CLI prints the preset, parameter count and energy/loss progress, then writes `build/first_model.cyndo`. Two steps are a short introduction to the workflow, not a fully trained model. Increase the training budget for practical experiments.

## Use the model {#use-model}

Load the saved file with `cyndo::loadModelFromFile`, create a scene and a `CpuNdoSession`, then call `step` once per simulation frame. The [simulation example](doc:simulation#session) shows the required lifetimes and error checks.

The repository also includes `results/cyndo_balanced_mit.cyndo`, a Balanced model, and OBJ/CSV example outputs. Keep these files separate from new experiment outputs to preserve the supplied examples.

## Next steps {#next}

- [Training options](doc:training#cli) explain longer runs and preset choices.
- [Model files](doc:models#files) explain serialization and compatibility.
- [Benchmarks and exports](doc:benchmarks#run) explain how to generate mesh and timing outputs.
- [Troubleshooting](doc:troubleshooting#training) covers common failures.
