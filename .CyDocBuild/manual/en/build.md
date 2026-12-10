---
id: build
title: Build from source
description: Prepare CyNNL and build CPU or Vulkan targets with CMake.
section: Manual
parent: overview
order: 10
revision: 1
---

## Requirements {#requirements}

Use CMake 3.23+, a C++20 compiler and Ninja. On Windows, run from an x64 Visual Studio developer terminal. The CPU build needs no Vulkan SDK, Slang, Python, CUDA or PyTorch.

CyNDO requires [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL). Keep a compatible checkout next to CyNDO, set `CYNNL_DIR` to its sources, or provide an installed CMake package through `CMAKE_PREFIX_PATH`. The initial source integration uses CyNNL commit `e2d1a90b2505ab5409361ef04d010060493e0131`.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git -C CyNNL checkout e2d1a90b2505ab5409361ef04d010060493e0131
git clone https://github.com/MrMybal/CyNDO.git
cd CyNDO
```

## CPU build {#cpu}

```sh
cmake --preset cpu-release -DCYNNL_DIR=../CyNNL
cmake --build --preset cpu-release
ctest --preset cpu-release
```

The build produces `cyndo-train` and `cyndo-tests-cpu` under `build/cpu-release/` (`.exe` on Windows). Continue with the [first run](doc:quickstart#first-run).

## Vulkan build {#vulkan}

Install a Vulkan SDK and a Slang compiler compatible with CyNNL's shader build. A compatible driver and GPU are required to run the GPU path; accelerated network backends depend on device capabilities.

```sh
cmake --preset vk-release -DCYNNL_DIR=../CyNNL
cmake --build --preset vk-release
ctest --preset vk-release
```

The Vulkan build also provides `cyndo-tests-vulkan` and `cyndo-bench`. See [Vulkan integration](doc:vulkan#integration).

## Options {#options}

| CMake option | Default | Effect |
| --- | --- | --- |
| `CYNDO_ENABLE_VULKAN` | `ON` | Build Vulkan targets and GPU training |
| `CYNDO_EMBED_SPIRV` | `ON` | Embed compiled shaders; see [external SPIR-V](doc:vulkan#external-spirv) |
| `CYNDO_BUILD_TESTS` | Top-level project | Build CPU tests and optional GPU tests |
| `CYNDO_BUILD_CLI` | Top-level project | Build `cyndo-train` |
| `CYNDO_BUILD_BENCHMARKS` | Top-level project | Build `cyndo-bench` |
| `CYNDO_WARNINGS_AS_ERRORS` | `OFF` | Treat warnings in CyNDO targets as errors |

The CPU presets explicitly disable Vulkan. Use separate build directories when switching toolchains or backends.
