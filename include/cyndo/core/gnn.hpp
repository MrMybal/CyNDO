// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cyndo/core/topology.hpp"
#include "cyndo/core/types.hpp"

#include "cynnl/core/network.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace cyndo {

enum class ModelPreset : uint32_t {
    Tiny = 0,     // H=32, L=2, hiddenLayers=2 (~13.4k params, CoopVec + CoopMat + FP16)
    Balanced = 1, // H=48, L=2, hiddenLayers=3 (~32.5k params, CoopMat + FP16)
    Ultra = 2,    // H=64, L=3, hiddenLayers=4 (~86.9k params, CoopVec + CoopMat + FP16)
    Custom = 255
};

[[nodiscard]] constexpr const char* modelPresetName(ModelPreset p) noexcept {
    switch (p) {
    case ModelPreset::Tiny:     return "tiny";
    case ModelPreset::Balanced: return "balanced";
    case ModelPreset::Ultra:    return "ultra";
    case ModelPreset::Custom:   return "custom";
    }
    return "unknown";
}

struct GnnConfig {
    ModelPreset preset = ModelPreset::Balanced;
    uint32_t nodeInputDim = kNodeInputDim;       // 20
    uint32_t nodeDim = kNodeLatentDim;           // 32 (so [h, agg] = 64 <= cynnl::kMaxEncodingInputDim)
    uint32_t hiddenWidth = 48;                   // 32 (Tiny), 48 (Balanced), 64 (Ultra)
    uint32_t hiddenLayers = 3;                   // 2 (Tiny), 3 (Balanced), 4 (Ultra)
    uint32_t messagePassingSteps = 2;            // L in [1, kMaxMessagePassingSteps]
    cynnl::Activation hiddenActivation = cynnl::Activation::SiLU;
    float stepScale = 0.015f;                    // Characteristic step multiplier
    float gradLogScale = 1.0f;                   // Scale inside sign(g) * log1p(|g| / (rms * gradLogScale))
    float learningRate = 1e-3f;
    float weightDecay = 1e-5f;
    uint64_t seed = 2026ull;

    [[nodiscard]] static GnnConfig fromPreset(ModelPreset preset, uint64_t seed = 2026ull) noexcept;
};

[[nodiscard]] Status validateGnnConfig(const GnnConfig& cfg);

// Short optimizer history per vertex (strictly Hessian-free, translation-invariant)
struct OptimizerHistory {
    Vector<Vec3> prevGrad1;
    Vector<Vec3> prevGrad2;
    Vector<Vec3> prevDx1;
    Vector<Vec3> prevDx2;
    Vector<float> localCurv; // Per-vertex Barzilai-Borwein secant estimate from (g_k - g_{k-1}, dX_{k-1})

    void reset(uint32_t vertexCount);
    void push(std::span<const Vec3> grad, std::span<const Vec3> dx);
    void updateSecant(std::span<const Vec3> currGrad);
};

// Dynamic contact neighbor list (optional augmentation to 1-ring CSR message passing)
struct ContactEdgeList {
    std::vector<uint32_t> src;
    std::vector<uint32_t> dst;
};

// Scale-invariant nodal feature builder (identical formula in Slang FeatureBuild)
struct FeatureScaleInfo {
    float gradRms = 1.0f;
    float dxRms = 1.0f;
    float charStep = 1.0f; // Heuristic step scale derived solely from mesh/gradient scale (zero Hessian)
};

FeatureScaleInfo buildNodalFeatures(const DeformableTopology& topo,
                                    const GnnConfig& cfg,
                                    std::span<const Vec3> grad,
                                    std::span<const float> contactMag,
                                    const OptimizerHistory& history,
                                    std::span<float> outFeatures);

// 1-ring CSR neighbor aggregation:
//   channels [0 .. halfDim)       : rest-length-weighted mean of neighbors h_j (plus optional contact edges)
//   channels [halfDim .. nodeDim) : channel-wise max of neighbors h_j (exact argmax cached for backward)
void graphNeighborAggregateForward(const CsrGraph& graph,
                                   std::span<const float> hIn,
                                   uint32_t nodeDim,
                                   std::span<float> outConcatHAndAgg,
                                   std::span<uint32_t> outArgMax = {},
                                   const ContactEdgeList* contactEdges = nullptr);

// Exact adjoint (transpose) of graphNeighborAggregateForward:
//   dConcat [V * 2*nodeDim] -> writes dH [V * nodeDim] = dH_self + Agg^T(dAgg)
void graphNeighborAggregateBackward(const CsrGraph& graph,
                                    std::span<const float> dConcatHAndAgg,
                                    uint32_t nodeDim,
                                    std::span<const uint32_t> argMax,
                                    std::span<float> outDH,
                                    const ContactEdgeList* contactEdges = nullptr);

// Scratch & forward cache for zero-allocation CPU GNN forward & exact backprop
struct CpuGnnTrainCache {
    uint32_t vertexCount = 0;
    std::vector<float> h0;
    std::vector<std::vector<float>> concatIn;       // [L][V * 2 * nodeDim]
    std::vector<std::vector<uint32_t>> argMax;      // [L][V * (nodeDim/2)]
    std::vector<std::vector<float>> hAfterStage;    // [L][V * nodeDim]
    std::vector<std::vector<float>> updDelta;       // [L][V * nodeDim]
    cynnl::MlpForwardCache encCache;
    std::vector<cynnl::MlpForwardCache> updCaches;
    cynnl::MlpForwardCache decCache;
};

struct CpuGnnGradAccum {
    std::vector<float> dEncParams;
    std::vector<std::vector<float>> dUpdParams;
    std::vector<float> dDecParams;

    void zero(const GnnConfig& cfg, const class CpuGnnModel& model);
};

// Complete iterative GNN optimizer model built strictly on cynnl::CpuNetwork MLPs
class CpuGnnModel {
public:
    CpuGnnModel() = default;

    [[nodiscard]] static Result<CpuGnnModel> create(const GnnConfig& cfg);

    [[nodiscard]] const GnnConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] uint64_t totalParameterCount() const noexcept;

    [[nodiscard]] cynnl::CpuNetwork& encoder() noexcept { return encoder_; }
    [[nodiscard]] const cynnl::CpuNetwork& encoder() const noexcept { return encoder_; }
    [[nodiscard]] cynnl::CpuNetwork& update(uint32_t l) noexcept { return updates_[l]; }
    [[nodiscard]] const cynnl::CpuNetwork& update(uint32_t l) const noexcept { return updates_[l]; }
    [[nodiscard]] cynnl::CpuNetwork& decoder() noexcept { return decoder_; }
    [[nodiscard]] const cynnl::CpuNetwork& decoder() const noexcept { return decoder_; }

    // Inference: features [V * 20] -> rawOutputs [V * 3]
    void forwardInfer(const CsrGraph& graph,
                      std::span<const float> features,
                      std::span<float> rawOut3,
                      bool useEmaWeights = true,
                      cynnl::CpuPrecisionMode mode = cynnl::CpuPrecisionMode::Fp32,
                      const ContactEdgeList* contactEdges = nullptr) const;

    // Training forward (caches activations for exact backprop)
    void forwardTrain(const CsrGraph& graph,
                      std::span<const float> features,
                      std::span<float> rawOut3,
                      CpuGnnTrainCache& cache,
                      const ContactEdgeList* contactEdges = nullptr) const;

    // Exact backward through Decoder -> L * (NodeUpdate + GraphNeighborAggregate) -> Encoder.
    // Accumulates parameter gradients into `accum` (+=). Optionally writes dL/dFeatures into `outDFeatures`.
    void backwardAccumulate(const CsrGraph& graph,
                            std::span<const float> features,
                            std::span<const float> dRawOut3,
                            const CpuGnnTrainCache& cache,
                            CpuGnnGradAccum& accum,
                            std::span<float> outDFeatures = {},
                            const ContactEdgeList* contactEdges = nullptr) const;

    // Applies Adam/SGD step + EMA + FP16 weight sync across all CyNNL MLPs using accumulated gradients.
    // Returns false if any gradient was non-finite (step skipped).
    bool applyAccumulatedGrads(const CpuGnnGradAccum& accum, float gradScale = 1.0f);

    void syncDerivedWeights();

private:
    friend class CyndoSerializerAccess;

    GnnConfig cfg_{};
    cynnl::CpuNetwork encoder_;
    std::vector<cynnl::CpuNetwork> updates_;
    cynnl::CpuNetwork decoder_;
};

} // namespace cyndo
