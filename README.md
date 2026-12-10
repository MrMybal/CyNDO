<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/en/overview">Manual</a><br>
      <a href="https://github.com/MrMybal/CyNDO">Repository</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>CyNDO</strong><br><sub>Cy Neural Deformable Optimizer</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Library license</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.md"><strong>0.1.0</strong></a><br><strong>Source distribution</strong></p>
      <p><sub>C++20 · CPU / optional Vulkan</sub></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNDO — Cy Neural Deformable Optimizer</h1>

An engine-independent C++20 library for cloth and tetrahedral soft-body simulation using an iterative neural physics optimizer. It is intended for developers integrating deformable simulation into their own applications.

> **0.1.0 · Source distribution**
>
> Build from source with access to the private CyNNL dependency. No packaged CyNDO executable release is provided. Read the [version notes and limitations](VERSION.md).

## About CyNDO

CyNDO combines physical energy/gradient evaluation with a compact message-passing graph network that proposes solver updates. Collision detection, energy line search and a CPU gradient-descent fallback control accepted steps. Self-supervised training uses procedural scenes and physical energy, without an external dataset or teacher trajectory.

The host application supplies rendering and manages its Vulkan resources when using the optional GPU API. CyNDO provides simulation, training, procedural examples and benchmark/export tools.

The [English manual](Documentation/Documentation.html#/en/overview) and [French manual](Documentation/Documentation.html#/fr/overview) use **CyDoc 0.2.0**. After cloning, open `Documentation/Documentation.html` directly from disk, with its complete `DocData/` directory alongside it. GitHub's file viewer does not run the HTML reader.

## Features

- **Cloth and soft bodies:** anisotropic StVK membrane, quadratic bending and Stable Neo-Hookean tetrahedral energies.
- **Contacts:** analytic plane/sphere/capsule colliders, spatial-hash self-contact, IPC barrier, CCD and optional friction.
- **Neural optimization:** normalized gradient/history features, CSR graph aggregation and Tiny/Balanced/Ultra presets.
- **Training:** CPU and optional GPU self-supervised training through CyNNL 0.4.0.
- **Integration:** CPU sessions, host-owned Vulkan compute recording, embedded/external SPIR-V, and versioned `.cyndo` files with CRC32 checks.
- **Examples:** cloth, multilayer cloth, tetrahedral beam and finer/stiffer cloth; OBJ meshes and CSV measurements under [`results/`](results/).

| Target | Alias | Purpose |
| --- | --- | --- |
| `cyndo_core` | `cyndo::core` | CPU topology, physics, GNN, simulation, serialization and baselines |
| `cyndo_train` | `cyndo::train` | CPU training and optional GPU training |
| `cyndo_vk` | `cyndo::vk` | Optional Vulkan compute sessions |
| `cyndo-train` | — | Training CLI |
| `cyndo-bench` | — | Measurements and OBJ/CSV export |

| Preset | Hidden width | Message-passing stages | Hidden layers | Parameters |
| --- | --- | --- | --- | --- |
| Tiny | 32 | 2 | 2 | 13,379 |
| Balanced | 48 | 2 | 3 | 32,499 |
| Ultra | 64 | 3 | 4 | 86,851 |

---

## Installation

CyNDO is supplied as source. Use a C++20 toolchain on Windows or Linux; the repository contains CPU CI configurations for both. The CPU path needs no Vulkan SDK. The GPU path requires a compatible Vulkan driver/SDK and Slang compiler.

Access to [CyNNL](https://github.com/MrMybal/CyNNL), a **private repository**, is required. The initial integration uses CyNNL **0.4.0**, commit `e2d1a90b2505ab5409361ef04d010060493e0131`.

## Source, build and required libraries

### Requirements

- CMake 3.23+, Ninja and a C++20 compiler.
- CyNNL 0.4.0 sources, or a compatible installed CMake package.
- For Vulkan: a compatible SDK/driver and Slang compiler resolved by CyNNL.
- For regenerating the manual only: Node.js 22+ and the local CyDoc 0.2.0 package in [`.CyDocBuild/`](.CyDocBuild/README.md).

### Get the source

```sh
git clone https://github.com/MrMybal/CyNNL.git
git -C CyNNL checkout e2d1a90b2505ab5409361ef04d010060493e0131
git clone https://github.com/MrMybal/CyNDO.git
cd CyNDO
```

### Build and run on CPU

On Windows, use an x64 Visual Studio developer terminal and add `.exe` to executable names.

```sh
cmake --preset cpu-release -DCYNNL_DIR=../CyNNL
cmake --build --preset cpu-release
ctest --preset cpu-release
./build/cpu-release/cyndo-train --backend cpu --preset tiny --steps 2 --unroll 2 --grid 4 --out build/first_model.cyndo
```

This short run demonstrates model creation; use a larger training budget for practical experiments.

<details>
<summary>Vulkan build, GPU training and mesh export</summary>

```sh
cmake --preset vk-release -DCYNNL_DIR=../CyNNL
cmake --build --preset vk-release
ctest --preset vk-release
./build/vk-release/cyndo-train --backend gpu --preset balanced --steps 300 --out build/balanced.cyndo
./build/vk-release/cyndo-bench --device "RTX 3090" --model results/cyndo_balanced_mit.cyndo --dump-meshes build/exports
```

Replace the example device filter with your GPU's name. Available backends depend on the device. For external shaders, configure `CYNDO_EMBED_SPIRV=OFF` and load the generated `.spv` directory through `SpirvLibrary`.

</details>

The manual includes integration examples, training options, public API guidance and troubleshooting. The [architecture specification](docs/ARCHITECTURE.md) retains the detailed layout and model format. Supplied [GPU timing CSVs](results/) describe particular runs; equivalent FPS excludes application rendering.

---

## License

CyNDO uses the [MIT license](LICENSE), including its supplied procedural examples and model.

### Third-party libraries

| Library · source | License · terms | Use / scope |
| --- | --- | --- |
| [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL) (private) | [MIT](third_party/licenses/CyNNL.txt) | Neural runtime; CPU and optional Vulkan |
| [volk](https://github.com/zeux/volk) | [MIT](third_party/licenses/volk.txt) | Vulkan entry-point loading through CyNNL; GPU only |
| [Vulkan headers](https://github.com/KhronosGroup/Vulkan-Headers) | [Apache-2.0 / MIT, per file](third_party/licenses/Vulkan-Headers.md) | Optional GPU compilation |
| [Vulkan loader](https://github.com/KhronosGroup/Vulkan-Loader) | [Apache-2.0 with per-file exceptions](https://github.com/KhronosGroup/Vulkan-Loader/blob/main/LICENSE.txt) | System/SDK GPU runtime |
| [Slang](https://github.com/shader-slang/slang) | [Apache-2.0 WITH LLVM-exception](https://github.com/shader-slang/slang/blob/master/LICENSE) | Optional shader compiler |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc/tree/v0.2.0) | [MIT](Documentation/DocData/assets/licenses/CyDoc.txt) | Manual generator and reader |
| [marked](https://github.com/markedjs/marked), [PrismJS](https://github.com/PrismJS/prism), [esbuild](https://github.com/evanw/esbuild) | [Retained MIT notices](Documentation/DocData/assets/licenses/) | Documentation generation |

Preserve complete dependency notices when distributing builds. This table is an index; SDK/system distributions may include additional components and terms.

## References and links

- [Manual — open the local HTML reader](Documentation/Documentation.html#/en/overview)
- [Version notes and limitations](VERSION.md)
- [Architecture specification](docs/ARCHITECTURE.md)
- [Example model, meshes and measurements](results/)
- [Source repository](https://github.com/MrMybal/CyNDO)
- [Issue tracker](https://github.com/MrMybal/CyNDO/issues)
