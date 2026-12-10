---
id: simulation
title: Integrate a CPU simulation
description: Create a session, keep the model alive and advance a procedural cloth scene.
section: Manual
parent: quickstart
order: 30
revision: 1
---

## Link the library {#cmake}

Add CyNDO as a CMake subdirectory and link your application to `cyndo::core`. Set `CYNDO_ENABLE_VULKAN=OFF` before adding the subdirectory for a CPU-only host. `CYNNL_DIR` selects the compatible CyNNL sources.

```cmake
set(CYNDO_ENABLE_VULKAN OFF CACHE BOOL "" FORCE)
set(CYNDO_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(CYNDO_BUILD_CLI OFF CACHE BOOL "" FORCE)
set(CYNDO_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
add_subdirectory(external/CyNDO)
add_executable(my-simulation main.cpp)
target_link_libraries(my-simulation PRIVATE cyndo::core)
```

## Create and step a session {#session}

Run the following program from the repository root after the [first training run](doc:quickstart#first-run). The model remains alive for the whole session: `CpuNdoSession` stores a non-owning pointer to it.

```cpp
#include <cyndo/core/scenes.hpp>
#include <cyndo/core/serializer.hpp>
#include <cyndo/core/session.hpp>
#include <iostream>
#include <utility>

int main() {
    auto modelResult = cyndo::loadModelFromFile("build/first_model.cyndo");
    if (!modelResult.ok()) {
        std::cerr << modelResult.status().message << '\n';
        return 1;
    }
    auto model = std::move(modelResult.value());
    auto sceneResult = cyndo::makeClothDrapeScene(8, 8);
    if (!sceneResult.ok()) return 1;
    auto scene = std::move(sceneResult.value());
    auto sessionResult = cyndo::CpuNdoSession::create(
        std::move(scene.topology), scene.material, &model);
    if (!sessionResult.ok()) return 1;
    auto session = std::move(sessionResult.value());

    cyndo::SolverOptions options;
    options.dt = scene.dt;
    options.gravity = scene.gravity;
    options.iterations = 8;
    for (unsigned frame = 0; frame < 60; ++frame) {
        auto metrics = session.step(scene.colliders, options);
        std::cout << frame << ": " << metrics.finalEnergy << '\n';
    }
    auto status = cyndo::exportMeshObj("build/cloth.obj",
        session.topology(), session.positions(), session.normals());
    return status.ok() ? 0 : 1;
}
```

## Supply your own mesh {#mesh}

Fill `DeformableMeshDesc` with rest positions and triangle or tetrahedron indices, then call `DeformableTopology::build`. Optional arrays supply masses, pinned vertices and layer IDs; otherwise densities determine masses. The topology builder creates rest-state data, bending hinges and the CSR neighbor graph.

Read `positions()`, `velocities()` and `normals()` after stepping to update your renderer. `resetToRest()` restores the initial configuration. Set pinned targets through `setPinnedTarget()`.

## Solver controls {#controls}

`SolverOptions` defaults to eight iterations, a 1/60 s time step, CCD, energy line search, gradient-descent fallback and EMA weights. Use the scene's time step and gravity unless you intentionally change the experiment. Inspect `StepMetrics` for energy, iteration times, fallback count and the smallest accepted step.

Collision protection depends on valid initial geometry, appropriate contact parameters and enabled CCD/line search. Check your own scenes and time steps rather than extrapolating from a single sample.
