---
id: vulkan
title: Vulkan integration
description: Record compute work into host-owned command buffers and choose shader storage.
section: Manual
parent: overview
order: 50
revision: 1
---

## Host integration {#integration}

Link `cyndo::vk` and include `cyndo/vk/session.hpp`. Build with `CYNDO_ENABLE_VULKAN=ON`. The host supplies a compatible `cynnl::vk::VkContext`, topology and material through `VkNdoSessionCreateInfo`.

`VkNdoSession` does not own the Vulkan instance, device or queue. Keep the host context and any external shader source alive until their last use by the session. The application is responsible for submission, synchronization and frame-slot reuse.

1. Create a session with `VkNdoSession::create(context, info)` and check its result.
2. Upload a compatible CPU model and initial positions/velocities.
3. Upload analytic colliders and call `beginFrame(frameSlot)`.
4. Record `recordStep(commandBuffer, colliderCount, options)` into a recording command buffer.
5. Submit and synchronize in the host, then consume the position/normal buffers or download the results.

Convenience upload/download methods are synchronous. For host-managed transfers use `recordUploadPositions`, `recordDownloadPositions`, `BufferSlice` and `StagingRange`, with the required host synchronization.

## Inference paths {#backends}

`VkInferMode` exposes `Auto`, `BatchedCynnl` and `FusedInline`. Backend selection depends on CyNNL capabilities and model dimensions. Tiny and Ultra have cooperative-vector variants; Balanced uses cooperative-matrix or FP16 paths. Fused inline inference uses buffer device addresses.

Inspect `activeInferBackend()`, `isInlineCoopVecActive()` and `isInlineFp16Active()` to report the path actually selected. Requesting a mode does not establish support on another GPU.

## External SPIR-V {#external-spirv}

```sh
cmake -S . -B build/vk-noembed -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNDO_ENABLE_VULKAN=ON -DCYNDO_EMBED_SPIRV=OFF -DCYNNL_DIR=../CyNNL
cmake --build build/vk-noembed --target cyndo_vk
```

Compiled shaders are written under `build/vk-noembed/src/vk/spirv/` by default. Include `cyndo/vk/shader_source.hpp`, load that directory with `SpirvLibrary::loadDirectory()` and pass a pointer through `VkNdoSessionCreateInfo::shaderSource`. Check loading errors and distribute the required `.spv` files with your application.

## GPU training {#training}

Set `enableTraining` when creating a session used for training. The high-level [trainer](doc:training#cpp) manages unrolled forward/backward work. The recording API also exposes `recordTrainUnrollIteration` and `recordTrainBackwardIteration` for applications that manage the training sequence themselves.
