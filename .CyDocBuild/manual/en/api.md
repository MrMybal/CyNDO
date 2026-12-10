---
id: api
title: Public C++ API
description: Find the public interfaces for topology, simulation, training and Vulkan.
section: Reference
parent: overview
kind: api
order: 80
revision: 1
---

## Headers and responsibilities {#headers}

| Include | Main interface |
| --- | --- |
| `cyndo/core/types.hpp` | `Vec3`, `Mat3`, `Status`, `Result<T>` and feature dimensions |
| `cyndo/core/topology.hpp` | `DeformableMeshDesc`, `DeformableTopology::build`, `CsrGraph` |
| `cyndo/core/energies.hpp` | `PhysicsMaterial` and physical energy/gradient evaluation |
| `cyndo/core/colliders.hpp` | Analytic colliders and contact queries |
| `cyndo/core/ccd.hpp` | Collision detection and step limiting |
| `cyndo/core/gnn.hpp` | `GnnConfig`, `CpuGnnModel`, nodal features and aggregation |
| `cyndo/core/session.hpp` | `CpuNdoSession`, `SolverOptions`, `StepMetrics` |
| `cyndo/core/serializer.hpp` | Model serialization and file loading/saving |
| `cyndo/core/scenes.hpp` | Procedural scenes and `exportMeshObj` |
| `cyndo/core/baselines.hpp` | Gradient descent, L-BFGS and VBD comparisons |
| `cyndo/train/trainer.hpp` | Training configuration, callbacks and summary |
| `cyndo/vk/session.hpp` | `VkNdoSession` and compute recording |
| `cyndo/vk/shader_source.hpp` | External SPIR-V loading |

## Creation and error handling {#errors}

```cpp
static Result<DeformableTopology> DeformableTopology::build(
    const DeformableMeshDesc& desc);

static Result<CpuNdoSession> CpuNdoSession::create(
    DeformableTopology topology, PhysicsMaterial material,
    const CpuGnnModel* model);

Result<CpuGnnModel> loadModelFromFile(const std::filesystem::path& path);
```

`build` consumes a mesh description and returns a prepared topology or a failure status. `create` takes ownership of the supplied topology and retains a non-owning model pointer. `loadModelFromFile` returns the decoded model after format/integrity validation.

Check `result.ok()`; on failure, read `result.status().message`. Only access `result.value()` after success. Keep the model at a stable address for the duration of a CPU session. Session getters returning spans expose session-owned memory.

## Advance the simulation {#step}

```cpp
StepMetrics CpuNdoSession::step(
    std::span<const AnalyticCollider> colliders,
    const SolverOptions& opts = {});
```

`colliders` contains the frame's analytic collision objects. `opts` controls time step, gravity, iteration count and protections. The method advances the state and returns energy/timing metrics. Read the resulting state through `positions()`, `velocities()` and `normals()`.

For host-owned Vulkan commands and resource lifetimes, follow [Vulkan integration](doc:vulkan#integration). For a complete CPU example, follow [simulation integration](doc:simulation#session).
