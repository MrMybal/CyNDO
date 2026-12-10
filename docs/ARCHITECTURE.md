# CyNDO Architecture Specification

## 1. CMake & Directory Layout

```text
CyNDO/
├── CMakeLists.txt
├── CMakePresets.json
├── LICENSE                                 # 100% Clean-Room MIT
├── README.md
├── .github/workflows/ci.yml                # Headless CPU CI (Linux/Windows)
├── docs/
│   └── ARCHITECTURE.md
├── include/cyndo/
│   ├── core/
│   │   ├── types.hpp                       # Vec3, Mat3, Status/Result aliases, constants
│   │   ├── topology.hpp                    # MeshDesc, CsrGraph (1-ring + rest weights), BendingHinge, TetRestData
│   │   ├── colliders.hpp                   # AnalyticCollider (Plane/Sphere/Capsule) + TriangleColliderMesh
│   │   ├── energies.hpp                    # Inertia, StVK/Baraff-Witkin, Bending, Stable Neo-Hookean, IPC Barrier + Friction
│   │   ├── spatial_hash.hpp                # Uniform 3D spatial hash for VF & EE broadphase contacts
│   │   ├── ccd.hpp                         # Exact analytic CCD (point-collider, VF, EE) + Divide-and-Truncate line search
│   │   ├── gnn.hpp                         # GnnConfig/Presets, CpuGnnModel (on cynnl::CpuNetwork), GraphNeighborAggregate fwd/bwd
│   │   ├── serializer.hpp                  # Versioned .cyndo binary format with IEEE CRC32 (zero Vulkan)
│   │   ├── baselines.hpp                   # Preconditioned GD, L-BFGS, VBD (Vertex Block Descent) baselines
│   │   ├── session.hpp                     # CpuNdoSession (unified Cloth + SoftBody + IPC + CCD)
│   │   ├── scenes.hpp                      # 4 procedural MIT validation scenes + OBJ exporter
│   │   └── grad_check.hpp                  # Central finite-difference verifier (energies + GNN message passing)
│   ├── train/
│   │   └── trainer.hpp                     # Self-supervised replay-buffer trainer (CPU & GPU backends)
│   └── vk/
│       ├── shader_source.hpp               # CyNDO SPIR-V registry & SpirvLibrary (CYNDO_EMBED_SPIRV=OFF support)
│       └── session.hpp                     # VkNdoSession (ExternalVkContext, BufferSlice, Split Fwd/Bwd, CoopMat/CoopVec/Inline)
├── shaders/
│   ├── public/
│   │   └── cyndo.slang                     # Public Slang module (common structs, IPC barrier, CSR agg, inline hooks)
│   └── kernels/
│       ├── cyndo_physics.slang             # Inertia, StVK, Bending, Stable Neo-Hookean, Analytic + SpatialHash IPC
│       ├── cyndo_gnn.slang                 # FeatureBuild, GraphNeighborAggregate Fwd/Bwd, ResidualAdd, MlpInputGrad, InlineEval
│       └── cyndo_step.slang                # CCD Line Search, Backtracking, Position/Velocity/Normal update
├── src/
│   ├── core/                               # cyndo_core (ALIAS cyndo::core, links cynnl::core, zero Vulkan)
│   ├── train/                              # cyndo_train (ALIAS cyndo::train) + CLI cyndo-train
│   └── vk/                                 # cyndo_vk (ALIAS cyndo::vk, links cyndo::core + cynnl::vk)
├── tests/
│   ├── test_cpu.cpp                        # cyndo-tests-cpu (Headless CI)
│   └── test_vulkan.cpp                     # cyndo-tests-vulkan (RTX 3090 & AMD parity + validation)
└── bench/
    └── bench_cyndo.cpp                     # cyndo-bench (--dump-meshes <dir>, CSV convergence, GPU timestamps)
```

## 2. Neutral C++20 API

- `cyndo::core` links ONLY `cynnl::core` (no Vulkan, no engine dependencies). Uses `cynnl::Vector<T>`, `cynnl::parallelFor`, `cynnl::IParallelExecutor`, `cynnl::setHostAllocator`.
- `cyndo::vk` accepts a non-owning `cynnl::vk::VkContext` (built from `ExternalVkContext`), operates on `cynnl::vk::BufferSlice` and `StagingRange`, supports `CYNDO_EMBED_SPIRV=OFF` via `cyndo::vk::SpirvLibrary`.
- `cyndo::train` builds CPU-only when `CYNDO_ENABLE_VULKAN=OFF` and adds GPU training when `CYNDO_ENABLE_VULKAN=ON`.

## 3. Binary `.cyndo` Format Specification (v1, Little-Endian, IEEE CRC32)

```text
[CyndoFileHeader: 64 bytes]
  char     magic[8]        = "CYNDO\0\r\n"
  uint32_t formatVersion   = 1
  uint32_t presetId        = 0 (Tiny) | 1 (Balanced) | 2 (Ultra) | 255 (Custom)
  uint32_t sectionCount
  uint32_t headerSize      = 64
  uint64_t totalFileSize
  uint32_t payloadCrc32    // IEEE 802.3 CRC32 of bytes [headerSize .. totalFileSize)
  uint32_t headerCrc32     // IEEE 802.3 CRC32 of bytes [0 .. 36)
  uint8_t  reserved[24]    = 0

[Section Table: sectionCount * 32 bytes]
  char     tag[4]          // "META", "ENCD", "UPD0", "UPD1", ("UPD2"), "DECD"
  uint32_t flags
  uint64_t offset          // 64-byte aligned from start of file
  uint64_t byteSize
  uint32_t crc32           // IEEE 802.3 CRC32 of section payload
  uint32_t reserved        = 0

[Section Payloads: 64-byte aligned]
  META : CyndoMetaPayload (nodeInputDim, nodeDim, hiddenWidth, hiddenLayers, messagePassingSteps,
                           activation, stepScale, gradLogScale, aggMode, flags)
  ENCD : Embedded .cynnl byte image of NodeEncoder
  UPDk : Embedded .cynnl byte image of NodeUpdate[k] (k = 0..L-1)
  DECD : Embedded .cynnl byte image of NodeDecoder
```

## 4. CSR Message Passing GNN on CyNNL 0.4.0

- **Strict Hessian-free, translation-invariant nodal features** (`kNodeInputDim = 20`):
  - `g_hat^(k)` (3): `sign(g) * log1p(|g| / rms_g)` (scale-invariant across stiffnesses `10^2 .. 10^7`)
  - `g_hat^(k-1)`, `g_hat^(k-2)` (6): short gradient history
  - `dX_hat^(k-1)`, `dX_hat^(k-2)` (6): short displacement history (`sign(dX) * log1p(|dX| / rms_dX)`)
  - `log1p(||g_i|| / rms_g)` (1), `clamp(log1p(rms_g) * 0.1, 0, 2)` (1), `isPinned` (1), `contactIndicator` (1), `invDegree` (1)
- **Latent node dimension `nodeDim = 32`** (so `[h_i (32), agg_i (32)]` has `inputDim = 64 <= cynnl::kMaxEncodingInputDim` and `outputDim = 32 <= 64`, enabling `cynnlEvalInlineCoopVec` on Tiny & Ultra and `cynnlEvalInlineFp16` / `GpuCoopMat` on all presets!):
  - **Tiny**: `H = 32`, `L = 2`, `hiddenLayers = 2` (`13,379` params) — CoopVec / CoopMat / FP16
  - **Balanced**: `H = 48`, `L = 2`, `hiddenLayers = 3` (`32,499` params) — CoopMat / FP16
  - **Ultra**: `H = 64`, `L = 3`, `hiddenLayers = 4` (`86,851` params) — CoopVec / CoopMat / FP16
- **GraphNeighborAggregate (CSR 1-ring + optional dynamic contact edges)**:
  - Channels `[0..15]`: inverse-rest-length weighted mean over 1-ring neighbors (plus contact neighbors when active)
  - Channels `[16..31]`: channel-wise max over 1-ring neighbors (with exact argmax routing in backward)
- **Residual update**: `h_i <- h_i + NodeUpdate[l]([h_i, agg_i])`
- **Decoder & step scaling**: `raw = NodeDecoder(h_i)` -> `dX_i = -stepScale * charStep * raw` (zeroed on pinned vertices), where `charStep` adapts to the current gradient scale without ever computing a Hessian.

## 5. IPC Barrier + Analytic CCD & Line Search Strategy

1. **Incremental Potential Energy**:
   - Inertia: $\frac{1}{2h^2} \sum_i m_i \|x_i - \tilde{x}_i\|^2$
   - Cloth membrane (triangles): StVK / Baraff-Witkin anisotropic stretch + shear on rest inverse deformation matrix $D_m^{-1}$
   - Cloth bending (hinges): quadratic dihedral / isometric bending $\frac{1}{2} k_b \sum_e w_e \|\sum_{a=0}^3 c_a x_a\|^2$ (exact smooth analytic gradient, zero singularities!)
   - Soft body (tetrahedra): Stable Neo-Hookean (Smith et al. 2018) with inversion robustness
   - IPC Contact Barrier ($C^2$, compact support $0 < d < \hat{d}$):
     $$b(d) = -\kappa (d - \hat{d})^2 \ln(d / \hat{d}), \quad b'(d) = -\kappa \left(2(d - \hat{d})\ln(d/\hat{d}) + \frac{(d - \hat{d})^2}{d}\right)$$
     Evaluated for vertex-analytic collider (plane, sphere, capsule) and spatial-hash accelerated vertex-triangle (VF) & edge-edge (EE) pairs, plus optional $C^1$ tangential IPC friction.
2. **Penetration-Free CCD & Backtracking Line Search**:
   - Exact analytic TOI (time-of-impact) for every moving vertex against all analytic colliders + spatial-hash broadphase VF/EE pairs (cubic root solver via interval bisection / conservative advancement with safety margin `0.8 * toi`).
   - Divide-and-Truncate / Armijo-like energy backtracking: halves $\alpha \le \alpha_{\text{ccd}}$ until $E(X^{(k)} + \alpha \Delta X^{(k)}) \le E(X^{(k)})$ (with preconditioned gradient descent fallback if the GNN step is non-descent) — guaranteeing **zero penetrations** and **monotonic energy decrease** on every iteration.
