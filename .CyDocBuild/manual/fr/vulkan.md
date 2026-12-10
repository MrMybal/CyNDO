---
id: vulkan
title: Intégration Vulkan
description: Enregistrer les calculs dans les commandes de l’hôte et choisir le stockage des shaders.
section: Manuel
parent: overview
order: 50
sourceRevision: 1
---

## Intégration dans l’hôte {#integration}

Liez `cyndo::vk` et incluez `cyndo/vk/session.hpp`. Compilez avec `CYNDO_ENABLE_VULKAN=ON`. L’hôte fournit un `cynnl::vk::VkContext` compatible, la topologie et le matériau via `VkNdoSessionCreateInfo`.

`VkNdoSession` ne possède ni l’instance, ni le périphérique, ni la file Vulkan. Conservez le contexte hôte et toute source externe de shaders jusqu’à leur dernière utilisation par la session. L’application gère les soumissions, la synchronisation et la réutilisation des emplacements d’images.

1. Créez la session avec `VkNdoSession::create(context, info)` et vérifiez le résultat.
2. Transférez un modèle CPU compatible et les positions et vitesses initiales.
3. Transférez les colliders analytiques et appelez `beginFrame(frameSlot)`.
4. Appelez `recordStep(commandBuffer, colliderCount, options)` dans un tampon de commandes en cours d’enregistrement.
5. Soumettez et synchronisez côté hôte, puis utilisez les tampons de positions et normales ou rapatriez les résultats.

Les méthodes simplifiées de transfert sont synchrones. Pour gérer les transferts côté hôte, utilisez `recordUploadPositions`, `recordDownloadPositions`, `BufferSlice` et `StagingRange`, avec la synchronisation nécessaire.

## Chemins d’inférence {#backends}

`VkInferMode` expose `Auto`, `BatchedCynnl` et `FusedInline`. Le choix dépend des capacités CyNNL et des dimensions du modèle. Tiny et Ultra disposent de variantes à vecteurs coopératifs ; Balanced utilise les matrices coopératives ou les chemins FP16. L’inférence fusionnée utilise les adresses de tampons GPU.

Consultez `activeInferBackend()`, `isInlineCoopVecActive()` et `isInlineFp16Active()` pour afficher le chemin réellement sélectionné. Demander un mode ne prouve pas sa disponibilité sur un autre GPU.

## SPIR-V externes {#external-spirv}

```sh
cmake -S . -B build/vk-noembed -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNDO_ENABLE_VULKAN=ON -DCYNDO_EMBED_SPIRV=OFF -DCYNNL_DIR=../CyNNL
cmake --build build/vk-noembed --target cyndo_vk
```

Les shaders compilés sont écrits par défaut dans `build/vk-noembed/src/vk/spirv/`. Incluez `cyndo/vk/shader_source.hpp`, chargez ce répertoire avec `SpirvLibrary::loadDirectory()` et transmettez un pointeur via `VkNdoSessionCreateInfo::shaderSource`. Vérifiez les erreurs de chargement et distribuez les fichiers `.spv` nécessaires avec l’application.

## Entraînement GPU {#training}

Activez `enableTraining` à la création d’une session destinée à l’entraînement. L’[entraîneur de haut niveau](doc:training#cpp) gère les passes déroulées avant et arrière. L’API d’enregistrement expose aussi `recordTrainUnrollIteration` et `recordTrainBackwardIteration` pour les applications qui pilotent elles-mêmes cette séquence.
