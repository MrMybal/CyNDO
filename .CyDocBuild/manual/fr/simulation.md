---
id: simulation
title: Intégrer une simulation CPU
description: Créer une session, conserver le modèle et faire avancer une scène de tissu procédurale.
section: Manuel
parent: quickstart
order: 30
sourceRevision: 1
---

## Lier la bibliothèque {#cmake}

Ajoutez CyNDO comme sous-répertoire CMake et liez l’application à `cyndo::core`. Définissez `CYNDO_ENABLE_VULKAN=OFF` avant l’ajout pour un hôte exclusivement CPU. `CYNNL_DIR` désigne les sources CyNNL compatibles.

```cmake
set(CYNDO_ENABLE_VULKAN OFF CACHE BOOL "" FORCE)
set(CYNDO_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(CYNDO_BUILD_CLI OFF CACHE BOOL "" FORCE)
set(CYNDO_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
add_subdirectory(external/CyNDO)
add_executable(my-simulation main.cpp)
target_link_libraries(my-simulation PRIVATE cyndo::core)
```

## Créer et faire avancer une session {#session}

Exécutez ce programme depuis la racine du dépôt après le [premier entraînement](doc:quickstart#first-run). Le modèle doit rester vivant pendant toute la session : `CpuNdoSession` conserve un pointeur non propriétaire vers celui-ci.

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

## Fournir son maillage {#mesh}

Renseignez `DeformableMeshDesc` avec les positions au repos et les indices des triangles ou tétraèdres, puis appelez `DeformableTopology::build`. Des tableaux optionnels précisent les masses, les sommets fixés et les couches ; sinon, les densités déterminent les masses. Le constructeur de topologie calcule les données au repos, les charnières de flexion et le graphe de voisinage CSR.

Lisez `positions()`, `velocities()` et `normals()` après chaque pas pour actualiser le rendu. `resetToRest()` rétablit la configuration initiale. Définissez les cibles des sommets fixés avec `setPinnedTarget()`.

## Réglages du solveur {#controls}

Par défaut, `SolverOptions` utilise huit itérations, un pas de 1/60 s, la CCD, la recherche linéaire en énergie, le repli par descente de gradient et les poids EMA. Conservez le pas et la gravité de la scène sauf modification volontaire de l’expérience. `StepMetrics` expose l’énergie, le temps des itérations, le nombre de replis et le plus petit pas accepté.

La protection contre les collisions dépend d’une géométrie initiale valide, de paramètres de contact adaptés et de l’activation de la CCD et de la recherche linéaire. Vérifiez vos scènes et pas de temps sans extrapoler à partir d’un seul exemple.
