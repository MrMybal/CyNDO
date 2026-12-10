---
id: troubleshooting
title: Troubleshooting
description: Resolve missing dependencies, GPU initialization and model-loading errors.
section: Manual
parent: overview
order: 100
revision: 1
---

## Build problems {#build}

| Symptom | Check and remedy |
| --- | --- |
| CMake cannot find CyNNL | Point `CYNNL_DIR` at CyNNL 0.4.0 sources, or provide its installed CMake package. Access to the private dependency repository is required. |
| Windows compiler or Ninja missing | Start an x64 Visual Studio developer terminal and install its C++/CMake tools. |
| Vulkan or Slang missing in a CPU workflow | Configure with the `cpu-release` preset or `CYNDO_ENABLE_VULKAN=OFF`. |
| Build cache references another compiler | Configure a new build directory for the new toolchain. |
| GitHub CI cannot clone CyNNL | The workflow needs `CYNNL_READ_TOKEN`, a repository Actions secret with read access to the private dependency. Do not put credentials in source files. |

## Training problems {#training}

Run `cyndo-train --help` to check option spelling. Use valid positive counts and choose a writable output directory. A short run proves the pipeline can execute but does not establish model quality.

If GPU initialization fails, inspect the device filter, driver capabilities and Vulkan build configuration. Use `--backend cpu` for an explicit CPU run; inspect the completion message for `auto` runs.

## Model loading problems {#models}

Check that the path points to a complete `.cyndo` file, not a Git LFS pointer or an individual `.cynnl` network. Format/version/CRC errors indicate an incompatible or damaged file. Restore a known copy or train a new model; do not bypass the checks by editing CRC fields.

## Simulation problems {#simulation}

Begin with a small procedural scene and default protection options. Verify mesh indices, nondegenerate rest geometry, positive masses, initial contact separation and model lifetime. Review time step, material stiffness and contact thresholds if energies become nonfinite or many fallback steps occur.

Report reproducible problems through the [issue tracker](https://github.com/MrMybal/CyNDO/issues), including the CyNDO/CyNNL revisions, backend and a minimal nonprivate scene.
