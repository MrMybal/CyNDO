---
id: build
title: Compiler les sources
description: Préparer CyNNL et compiler les cibles CPU ou Vulkan avec CMake.
section: Manuel
parent: overview
order: 10
sourceRevision: 1
---

## Prérequis {#requirements}

Utilisez CMake 3.23+, un compilateur C++20 et Ninja. Sous Windows, ouvrez un terminal développeur Visual Studio x64. La compilation CPU ne demande ni SDK Vulkan, ni Slang, ni Python, ni CUDA, ni PyTorch.

CyNDO nécessite [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL). Placez une copie compatible à côté de CyNDO, indiquez ses sources avec `CYNNL_DIR`, ou fournissez un paquet CMake installé via `CMAKE_PREFIX_PATH`. L’intégration initiale utilise le commit CyNNL `e2d1a90b2505ab5409361ef04d010060493e0131`.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git -C CyNNL checkout e2d1a90b2505ab5409361ef04d010060493e0131
git clone https://github.com/MrMybal/CyNDO.git
cd CyNDO
```

## Compilation CPU {#cpu}

```sh
cmake --preset cpu-release -DCYNNL_DIR=../CyNNL
cmake --build --preset cpu-release
ctest --preset cpu-release
```

La compilation produit `cyndo-train` et `cyndo-tests-cpu` dans `build/cpu-release/` (avec l’extension `.exe` sous Windows). Passez à la [première exécution](doc:quickstart#first-run).

## Compilation Vulkan {#vulkan}

Installez un SDK Vulkan et un compilateur Slang compatible avec la compilation des shaders de CyNNL. Un pilote et un GPU compatibles sont nécessaires pour exécuter le chemin GPU ; les moteurs neuronaux accélérés dépendent des capacités du périphérique.

```sh
cmake --preset vk-release -DCYNNL_DIR=../CyNNL
cmake --build --preset vk-release
ctest --preset vk-release
```

Cette compilation fournit également `cyndo-tests-vulkan` et `cyndo-bench`. Consultez l’[intégration Vulkan](doc:vulkan#integration).

## Options {#options}

| Option CMake | Valeur par défaut | Effet |
| --- | --- | --- |
| `CYNDO_ENABLE_VULKAN` | `ON` | Compiler les cibles Vulkan et l’entraînement GPU |
| `CYNDO_EMBED_SPIRV` | `ON` | Intégrer les shaders compilés ; voir les [SPIR-V externes](doc:vulkan#external-spirv) |
| `CYNDO_BUILD_TESTS` | Projet principal | Compiler les tests CPU et les tests GPU optionnels |
| `CYNDO_BUILD_CLI` | Projet principal | Compiler `cyndo-train` |
| `CYNDO_BUILD_BENCHMARKS` | Projet principal | Compiler `cyndo-bench` |
| `CYNDO_WARNINGS_AS_ERRORS` | `OFF` | Traiter les avertissements des cibles CyNDO comme des erreurs |

Les préréglages CPU désactivent explicitement Vulkan. Utilisez des répertoires de compilation distincts lorsque vous changez de chaîne d’outils ou de moteur d’exécution.
