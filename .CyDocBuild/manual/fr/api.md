---
id: api
title: API C++ publique
description: Retrouver les interfaces publiques de topologie, simulation, entraînement et Vulkan.
section: Référence
parent: overview
kind: api
order: 80
sourceRevision: 1
---

## En-têtes et responsabilités {#headers}

| Inclusion | Interface principale |
| --- | --- |
| `cyndo/core/types.hpp` | `Vec3`, `Mat3`, `Status`, `Result<T>` et dimensions des caractéristiques |
| `cyndo/core/topology.hpp` | `DeformableMeshDesc`, `DeformableTopology::build`, `CsrGraph` |
| `cyndo/core/energies.hpp` | `PhysicsMaterial` et évaluation de l’énergie et du gradient physiques |
| `cyndo/core/colliders.hpp` | Colliders analytiques et requêtes de contact |
| `cyndo/core/ccd.hpp` | Détection des collisions et limitation du pas |
| `cyndo/core/gnn.hpp` | `GnnConfig`, `CpuGnnModel`, caractéristiques nodales et agrégation |
| `cyndo/core/session.hpp` | `CpuNdoSession`, `SolverOptions`, `StepMetrics` |
| `cyndo/core/serializer.hpp` | Sérialisation des modèles et lecture/écriture des fichiers |
| `cyndo/core/scenes.hpp` | Scènes procédurales et `exportMeshObj` |
| `cyndo/core/baselines.hpp` | Comparaisons par descente de gradient, L-BFGS et VBD |
| `cyndo/train/trainer.hpp` | Configuration d’entraînement, rappels et bilan |
| `cyndo/vk/session.hpp` | `VkNdoSession` et enregistrement des calculs |
| `cyndo/vk/shader_source.hpp` | Chargement des SPIR-V externes |

## Création et gestion des erreurs {#errors}

```cpp
static Result<DeformableTopology> DeformableTopology::build(
    const DeformableMeshDesc& desc);

static Result<CpuNdoSession> CpuNdoSession::create(
    DeformableTopology topology, PhysicsMaterial material,
    const CpuGnnModel* model);

Result<CpuGnnModel> loadModelFromFile(const std::filesystem::path& path);
```

`build` transforme une description de maillage en topologie préparée ou renvoie un état d’échec. `create` prend possession de la topologie fournie et conserve un pointeur non propriétaire vers le modèle. `loadModelFromFile` renvoie le modèle décodé après validation du format et de l’intégrité.

Vérifiez `result.ok()` ; en cas d’échec, lisez `result.status().message`. N’accédez à `result.value()` qu’après réussite. Conservez le modèle à une adresse stable pendant toute la session CPU. Les accesseurs renvoyant des spans exposent une mémoire appartenant à la session.

## Faire avancer la simulation {#step}

```cpp
StepMetrics CpuNdoSession::step(
    std::span<const AnalyticCollider> colliders,
    const SolverOptions& opts = {});
```

`colliders` contient les objets de collision analytiques de l’image. `opts` règle le pas de temps, la gravité, le nombre d’itérations et les protections. La méthode fait avancer l’état et renvoie les mesures d’énergie et de temps. Lisez le nouvel état avec `positions()`, `velocities()` et `normals()`.

Pour les commandes Vulkan et les durées de vie des ressources, suivez l’[intégration Vulkan](doc:vulkan#integration). Pour un exemple CPU complet, consultez l’[intégration de simulation](doc:simulation#session).
