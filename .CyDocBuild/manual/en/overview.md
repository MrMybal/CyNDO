---
id: overview
title: CyNDO
description: Build, train and integrate the Cy Neural Deformable Optimizer.
section: Manual
order: 0
revision: 1
---

## What CyNDO does {#about}

CyNDO is a C++20 library for simulating cloth and tetrahedral soft bodies with an iterative neural optimizer. A message-passing graph network proposes position updates; the solver combines them with physical energies, collision detection and energy line search. CyNNL 0.4.0 supplies the neural-network runtime.

The project provides a CPU implementation, an optional Vulkan/Slang implementation, a self-supervised training CLI and procedural scenes. It has no graphical editor. Applications supply their own scene presentation and integration.

## Choose a workflow {#workflows}

1. [Build the CPU tools](doc:build#cpu) to work without a GPU or Vulkan SDK.
2. [Run the first example](doc:quickstart#first-run) to train a small model.
3. [Integrate a simulation](doc:simulation#session) into a C++ application.
4. [Train a model](doc:training#cli) for procedural cloth scenes.
5. [Use Vulkan](doc:vulkan#integration) when the host already manages its Vulkan device and queues.

## Components {#components}

| Target | Public alias | Purpose |
| --- | --- | --- |
| `cyndo_core` | `cyndo::core` | Topology, physics, CPU GNN, simulation, model files and solver baselines |
| `cyndo_train` | `cyndo::train` | CPU training and optional GPU training |
| `cyndo_vk` | `cyndo::vk` | Optional Vulkan compute sessions and Slang shaders |
| `cyndo-train` | — | Command-line model training |
| `cyndo-bench` | — | Solver comparison, GPU timings and OBJ/CSV export |

CyNDO's source version is **0.1.0**. Its model file format is **v1**. The reader used for this manual is **CyDoc 0.2.0**; that version is separate from the library.

See [public interfaces](doc:api#headers), [architecture](doc:architecture#solver), [troubleshooting](doc:troubleshooting#build) and [licenses](doc:license#project).
