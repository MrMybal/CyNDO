// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cyndo/core/colliders.hpp"
#include "cyndo/core/energies.hpp"
#include "cyndo/core/gnn.hpp"
#include "cyndo/core/session.hpp"
#include "cyndo/core/topology.hpp"
#include "cyndo/core/types.hpp"
#include "cyndo/vk/shader_source.hpp"

#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/context.hpp"
#include "cynnl/vk/network.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace cyndo::vk {

enum class VkInferMode : uint32_t {
    Auto = 0,          // Fused inline (CoopVec/FP16 BDA) when available, else Batched CyNNL
    BatchedCynnl = 1,  // VkNetwork::recordInfer (CoopMat / CoopVec / FP16)
    FusedInline = 2    // cynnlEvalInline (FP16 / CoopVec via CynnlInlineAddresses BDA)
};

struct VkNdoSessionCreateInfo {
    DeformableTopology topology;
    PhysicsMaterial material;
    GnnConfig gnnConfig = GnnConfig::fromPreset(ModelPreset::Balanced);
    uint32_t maxColliders = 16u;
    uint32_t maxSelfContacts = 131072u;
    uint32_t maxFramesInFlight = 0u;
    bool enableTraining = false;
    cynnl::ExecutionBackend inferBackend = cynnl::ExecutionBackend::Auto;
    cynnl::ExecutionBackend trainBackend = cynnl::ExecutionBackend::Auto;
    VkInferMode inferMode = VkInferMode::Auto;
    const IShaderBinarySource* shaderSource = nullptr; // Required when CYNDO_EMBED_SPIRV=OFF
};

struct VkGpuStatsSnapshot {
    float energy = 0.0f;
    float trialEnergy = 0.0f;
    float gradRms = 0.0f;
    float dxRms = 0.0f;
    float charStep = 0.0f;
    float ccdAlpha = 1.0f;
    float dirDeriv = 0.0f;
    uint32_t activeContacts = 0u;
};

// Engine-agnostic, non-owning Vulkan 1.3/1.4 CyNDO session built strictly on CyNNL 0.4.0.
// Never creates or destroys VkInstance / VkDevice / VkQueue.
class VkNdoSession {
public:
    VkNdoSession();
    ~VkNdoSession();
    VkNdoSession(const VkNdoSession&) = delete;
    VkNdoSession& operator=(const VkNdoSession&) = delete;
    VkNdoSession(VkNdoSession&&) noexcept;
    VkNdoSession& operator=(VkNdoSession&&) noexcept;

    [[nodiscard]] static Result<VkNdoSession> create(const cynnl::vk::VkContext& ctx,
                                                     const VkNdoSessionCreateInfo& info);

    void beginFrame(uint32_t frameSlot) noexcept;
    void setMaterial(const PhysicsMaterial& mat) noexcept;
    void setInferMode(VkInferMode mode) noexcept;

    // Synchronous weight & state transfers (convenience for tools/tests)
    Status uploadModelFromCpu(VkQueue queue, VkCommandPool cmdPool, const CpuGnnModel& model);
    Status downloadModelToCpu(VkQueue queue, VkCommandPool cmdPool, CpuGnnModel& model) const;
    Status uploadPositionsAndVelocities(VkQueue queue, VkCommandPool cmdPool,
                                        std::span<const Vec3> x, std::span<const Vec3> v);
    Status uploadColliders(VkQueue queue, VkCommandPool cmdPool, std::span<const AnalyticCollider> colliders);
    Status downloadPositions(VkQueue queue, VkCommandPool cmdPool, std::span<Vec3> outX) const;
    Status downloadVelocities(VkQueue queue, VkCommandPool cmdPool, std::span<Vec3> outV) const;
    Status downloadNormals(VkQueue queue, VkCommandPool cmdPool, std::span<Vec3> outNormals) const;
    Status downloadGradient(VkQueue queue, VkCommandPool cmdPool, std::span<Vec3> outGrad) const;
    Result<VkGpuStatsSnapshot> readStats(VkQueue queue, VkCommandPool cmdPool) const;

    // Non-blocking Cyngine-style StagingRange recording API (zero waits, zero Vulkan object creation)
    [[nodiscard]] uint64_t positionsByteSize() const noexcept;
    Status recordUploadPositions(VkCommandBuffer cmd, std::span<const Vec3> x,
                                 const cynnl::vk::StagingRange& staging);
    Status recordDownloadPositions(VkCommandBuffer cmd, cynnl::vk::BufferSlice stagingDst) const;

    // -----------------------------------------------------------------------
    // Fine-grained command-buffer recording API (for parity tests, benchmarks & engine integration)
    // -----------------------------------------------------------------------
    Status recordResetHistory(VkCommandBuffer cmd);

    // Evaluates E(X) and exact gradient dE/dX on GPU (Inertia + StVK + Bending + Neo-Hookean + Analytic & SpatialHash IPC)
    Status recordComputeEnergyAndGrad(VkCommandBuffer cmd,
                                      cynnl::vk::BufferSlice posBuf,
                                      cynnl::vk::BufferSlice xTildeBuf,
                                      float dt,
                                      uint32_t colliderCount,
                                      bool writeGrad = true,
                                      uint32_t statEnergySlot = 0u);

    // Runs FeatureBuild -> NodeEncoder -> L * (GraphNeighborAggregate + NodeUpdate) -> NodeDecoder on GPU
    Status recordGnnForwardInfer(VkCommandBuffer cmd,
                                 cynnl::vk::BufferSlice rawOutBuf,
                                 bool useEmaWeights = true);

    // Runs K CyNDO iterations (Energy+Grad -> GNN -> CombineStep -> CCD -> Trial Energy -> Commit) on GPU
    Status recordSolveIterations(VkCommandBuffer cmd,
                                 uint32_t iterations,
                                 float dt,
                                 uint32_t colliderCount,
                                 bool enableCcd = true,
                                 bool useEmaWeights = true);

    // Full implicit Euler frame step on GPU (Predict -> Warm-start CCD -> K CyNDO iters -> Velocity + Normals)
    Status recordStep(VkCommandBuffer cmd,
                      uint32_t colliderCount,
                      const SolverOptions& opts);

    // -----------------------------------------------------------------------
    // GPU Self-Supervised Training via CyNNL 0.4.0 Split Forward / Backward
    // -----------------------------------------------------------------------
    // Records 1 unrolled forward iteration k: stores features[k], caches CSR argMax[k] & stage inputs,
    // updates X -> X + alpha * dX on GPU, and evaluates next energy/grad.
    Status recordTrainUnrollIteration(VkCommandBuffer cmd,
                                      uint32_t iterSlot,
                                      float dt,
                                      uint32_t colliderCount,
                                      bool enableCcd);

    // Records exact backward pass for unrolled iteration `iterSlot` through:
    //   AccumulatePhysicsLossGrad -> NodeDecoder (MlpInputGrad + recordTrainBackward)
    //   -> L * (NodeUpdate MlpInputGrad + recordTrainBackward + GraphNeighborAggregateBwd)
    //   -> NodeEncoder recordTrainBackward
    Status recordTrainBackwardIteration(VkCommandBuffer cmd,
                                        uint32_t iterSlot,
                                        float wOverNorm,
                                        float chainScale,
                                        float gradScale,
                                        bool resetAccum);

    // Direct GPU BufferSlice accessors (zero-copy engine integration)
    [[nodiscard]] cynnl::vk::BufferSlice positionsBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice velocitiesBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice normalsBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice xTildeBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice gradBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice featuresBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice rawOutBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice statsBuffer() const noexcept;

    [[nodiscard]] const DeformableTopology& topology() const noexcept;
    [[nodiscard]] const PhysicsMaterial& material() const noexcept;
    [[nodiscard]] const GnnConfig& gnnConfig() const noexcept;
    [[nodiscard]] cynnl::ExecutionBackend activeInferBackend() const noexcept;
    [[nodiscard]] cynnl::ExecutionBackend activeTrainBackend() const noexcept;
    [[nodiscard]] bool isInlineCoopVecActive() const noexcept;
    [[nodiscard]] bool isInlineFp16Active() const noexcept;
    [[nodiscard]] uint64_t allocatedDeviceMemoryBytes() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cyndo::vk
