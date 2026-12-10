// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#include "cyndo/core/gnn.hpp"

#include "cynnl/core/optimizer.hpp"
#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace cyndo {

namespace {

inline float signedLog1p(float x, float scale) noexcept {
    const float ax = std::abs(x) / std::max(scale, 1e-8f);
    return std::copysign(std::log1p(ax), x);
}

cynnl::NetworkConfig makeSubMlpConfig(uint32_t inDim, uint32_t outDim, const GnnConfig& cfg,
                                      uint64_t seedOffset, float outInitScale = 1.0f) {
    cynnl::NetworkConfig nc{};
    nc.encoding = cynnl::EncodingConfig::makeIdentity(inDim);
    nc.mlp.hiddenWidth = cfg.hiddenWidth;
    nc.mlp.hiddenLayers = cfg.hiddenLayers;
    nc.mlp.outputDim = outDim;
    nc.mlp.hiddenActivation = cfg.hiddenActivation;
    nc.mlp.outputActivation = cynnl::Activation::None;
    nc.mlp.useBias = true;
    nc.mlp.outputLayerInitScale = outInitScale;
    nc.loss = cynnl::LossType::External;
    nc.optimizer.type = cynnl::OptimizerType::Adam;
    nc.optimizer.learningRate = cfg.learningRate;
    nc.optimizer.encodingLearningRate = cfg.learningRate;
    nc.optimizer.beta1 = 0.9f;
    nc.optimizer.beta2 = 0.999f;
    nc.optimizer.epsilon = 1e-8f;
    nc.optimizer.weightDecay = cfg.weightDecay;
    nc.optimizer.lossScale = 1.0f;
    nc.optimizer.dynamicLossScale = false;
    nc.ema.enabled = true;
    nc.ema.decay = 0.99f;
    nc.ema.biasCorrectedWarmup = true;
    nc.networkCount = 1u;
    nc.seed = cfg.seed + seedOffset;
    return nc;
}

} // namespace

GnnConfig GnnConfig::fromPreset(ModelPreset preset, uint64_t seed) noexcept {
    GnnConfig cfg;
    cfg.preset = preset;
    cfg.nodeInputDim = kNodeInputDim;
    cfg.nodeDim = kNodeLatentDim;
    cfg.seed = seed;
    switch (preset) {
    case ModelPreset::Tiny:
        cfg.hiddenWidth = 32u;
        cfg.hiddenLayers = 2u;
        cfg.messagePassingSteps = 2u;
        break;
    case ModelPreset::Balanced:
        cfg.hiddenWidth = 48u;
        cfg.hiddenLayers = 3u;
        cfg.messagePassingSteps = 2u;
        break;
    case ModelPreset::Ultra:
        cfg.hiddenWidth = 64u;
        cfg.hiddenLayers = 4u;
        cfg.messagePassingSteps = 3u;
        break;
    case ModelPreset::Custom:
        cfg.hiddenWidth = 48u;
        cfg.hiddenLayers = 3u;
        cfg.messagePassingSteps = 2u;
        break;
    }
    return cfg;
}

Status validateGnnConfig(const GnnConfig& cfg) {
    if (cfg.nodeInputDim != kNodeInputDim) {
        return Status::error(StatusCode::InvalidArgument, "GnnConfig: nodeInputDim must be 20");
    }
    if (cfg.nodeDim != kNodeLatentDim) {
        return Status::error(StatusCode::InvalidArgument, "GnnConfig: nodeDim must be 32 (so [h, agg]=64 <= kMaxEncodingInputDim)");
    }
    if (cfg.hiddenWidth < 16u || cfg.hiddenWidth > 128u || (cfg.hiddenWidth % 16u) != 0u) {
        return Status::error(StatusCode::InvalidArgument, "GnnConfig: hiddenWidth must be a multiple of 16 in [16, 128]");
    }
    if (cfg.hiddenLayers < 1u || cfg.hiddenLayers > 6u) {
        return Status::error(StatusCode::InvalidArgument, "GnnConfig: hiddenLayers must be in [1, 6]");
    }
    if (cfg.messagePassingSteps < 1u || cfg.messagePassingSteps > kMaxMessagePassingSteps) {
        return Status::error(StatusCode::InvalidArgument, "GnnConfig: messagePassingSteps must be in [1, 4]");
    }
    if (!std::isfinite(cfg.stepScale) || cfg.stepScale <= 0.0f) {
        return Status::error(StatusCode::InvalidArgument, "GnnConfig: stepScale must be finite and > 0");
    }
    if (!std::isfinite(cfg.gradLogScale) || cfg.gradLogScale <= 0.0f) {
        return Status::error(StatusCode::InvalidArgument, "GnnConfig: gradLogScale must be finite and > 0");
    }
    return Status::success();
}

void OptimizerHistory::reset(uint32_t vertexCount) {
    prevGrad1.assign(vertexCount, Vec3{});
    prevGrad2.assign(vertexCount, Vec3{});
    prevDx1.assign(vertexCount, Vec3{});
    prevDx2.assign(vertexCount, Vec3{});
    localCurv.assign(vertexCount, 0.0f);
}

void OptimizerHistory::push(std::span<const Vec3> grad, std::span<const Vec3> dx) {
    const size_t n = grad.size();
    if (prevGrad1.size() != n) {
        reset(static_cast<uint32_t>(n));
    }
    prevGrad2 = prevGrad1;
    prevGrad1.assign(grad.begin(), grad.end());
    prevDx2 = prevDx1;
    prevDx1.assign(dx.begin(), dx.end());
}

void OptimizerHistory::updateSecant(std::span<const Vec3> currGrad) {
    const size_t n = currGrad.size();
    if (prevGrad1.size() != n || prevDx1.size() != n) {
        return;
    }
    if (localCurv.size() != n) {
        localCurv.assign(n, 0.0f);
    }
    for (size_t i = 0; i < n; ++i) {
        const Vec3 s = prevDx1[i];
        const float sSq = lengthSq(s);
        if (sSq <= 1e-16f) {
            continue;
        }
        const Vec3 y = currGrad[i] - prevGrad1[i];
        const float sy = dot(s, y);
        const float ySq = lengthSq(y);
        // BB1 / BB2 safeguarded positive secant curvature estimate (strictly Hessian-free!)
        float cEst = 0.0f;
        if (sy > 1e-16f) {
            cEst = sy / sSq;
        } else if (ySq > 1e-16f) {
            cEst = std::sqrt(ySq / sSq);
        }
        if (std::isfinite(cEst) && cEst > 1e-4f) {
            cEst = std::clamp(cEst, 1e-3f, 1e9f);
            localCurv[i] = (localCurv[i] > 0.0f) ? (0.4f * localCurv[i] + 0.6f * cEst) : cEst;
        }
    }
}

FeatureScaleInfo buildNodalFeatures(const DeformableTopology& topo,
                                    const GnnConfig& cfg,
                                    std::span<const Vec3> grad,
                                    std::span<const float> contactMag,
                                    const OptimizerHistory& history,
                                    std::span<float> outFeatures) {
    const uint32_t V = topo.vertexCount;
    double sumGradSq = 0.0;
    double sumDxSq = 0.0;
    uint32_t freeCount = 0u;
    const bool hasHist = (history.prevGrad1.size() == V && history.prevDx1.size() == V);

    for (uint32_t i = 0; i < V; ++i) {
        if (topo.pinnedMask[i]) {
            continue;
        }
        ++freeCount;
        sumGradSq += static_cast<double>(lengthSq(grad[i]));
        if (hasHist) {
            sumDxSq += static_cast<double>(lengthSq(history.prevDx1[i]));
        }
    }
    const double denom = static_cast<double>(std::max(1u, freeCount));
    const float gradRms = static_cast<float>(std::sqrt(sumGradSq / denom));
    const float dxRms = static_cast<float>(std::sqrt(sumDxSq / denom));
    const float gScale = std::max(gradRms * cfg.gradLogScale, 1e-6f);
    const float dxScale = std::max(dxRms, topo.graph.meanEdgeLength * 1e-3f);
    const float logGlobalRms = std::min(2.0f, std::log1p(gradRms) * 0.1f);

    // Smoothly vanishes as gradRms -> 0 so converged equilibrium is an exact fixed point,
    // while staying strictly invariant to material stiffness (10^2 .. 10^7) and bounded for coarse meshes.
    const float gate = gradRms / (gradRms + 1e-4f);
    const float charStep = std::min(topo.graph.meanEdgeLength, 0.06f) * gate;

    cynnl::parallelFor(V, [&](uint32_t begin, uint32_t end, uint32_t) {
        for (uint32_t i = begin; i < end; ++i) {
            float* f = &outFeatures[static_cast<size_t>(i) * kNodeInputDim];
            const Vec3 g0 = grad[i];
            const Vec3 g1 = hasHist ? history.prevGrad1[i] : Vec3{};
            const Vec3 g2 = hasHist ? history.prevGrad2[i] : Vec3{};
            const Vec3 d1 = hasHist ? history.prevDx1[i] : Vec3{};
            const Vec3 d2 = hasHist ? history.prevDx2[i] : Vec3{};

            f[0]  = signedLog1p(g0.x, gScale);
            f[1]  = signedLog1p(g0.y, gScale);
            f[2]  = signedLog1p(g0.z, gScale);
            f[3]  = signedLog1p(g1.x, gScale);
            f[4]  = signedLog1p(g1.y, gScale);
            f[5]  = signedLog1p(g1.z, gScale);
            f[6]  = signedLog1p(g2.x, gScale);
            f[7]  = signedLog1p(g2.y, gScale);
            f[8]  = signedLog1p(g2.z, gScale);
            f[9]  = signedLog1p(d1.x, dxScale);
            f[10] = signedLog1p(d1.y, dxScale);
            f[11] = signedLog1p(d1.z, dxScale);
            f[12] = signedLog1p(d2.x, dxScale);
            f[13] = signedLog1p(d2.y, dxScale);
            f[14] = signedLog1p(d2.z, dxScale);

            f[15] = std::log1p(length(g0) / gScale);
            f[16] = logGlobalRms;
            f[17] = topo.pinnedMask[i] ? 1.0f : 0.0f;
            const float cMag = (!contactMag.empty()) ? contactMag[i] : 0.0f;
            f[18] = std::min(2.0f, std::log1p(cMag / gScale));
            f[19] = topo.graph.invDegree[i];
        }
    });

    return FeatureScaleInfo{gradRms, dxRms, charStep};
}

void graphNeighborAggregateForward(const CsrGraph& graph,
                                   std::span<const float> hIn,
                                   uint32_t nodeDim,
                                   std::span<float> outConcatHAndAgg,
                                   std::span<uint32_t> outArgMax,
                                   const ContactEdgeList* contactEdges) {
    const uint32_t V = graph.vertexCount;
    const uint32_t halfDim = nodeDim / 2u;
    const uint32_t concatDim = nodeDim * 2u;
    const bool recordArgMax = !outArgMax.empty();

    // Optional contact edge adjacency lookup (only when contactEdges is non-empty)
    std::vector<std::vector<uint32_t>> extraNbrs;
    const bool hasContactEdges = (contactEdges != nullptr && !contactEdges->src.empty());
    if (hasContactEdges) {
        extraNbrs.resize(V);
        const size_t ec = std::min(contactEdges->src.size(), contactEdges->dst.size());
        for (size_t e = 0; e < ec; ++e) {
            const uint32_t u = contactEdges->src[e];
            const uint32_t v = contactEdges->dst[e];
            if (u < V && v < V && u != v) {
                extraNbrs[u].push_back(v);
                extraNbrs[v].push_back(u);
            }
        }
    }

    cynnl::parallelFor(V, [&](uint32_t begin, uint32_t end, uint32_t) {
        for (uint32_t i = begin; i < end; ++i) {
            const float* hi = &hIn[static_cast<size_t>(i) * nodeDim];
            float* dst = &outConcatHAndAgg[static_cast<size_t>(i) * concatDim];

            // First nodeDim channels: self features h_i
            for (uint32_t d = 0; d < nodeDim; ++d) {
                dst[d] = hi[d];
            }

            float* aggMean = dst + nodeDim;
            float* aggMax = dst + nodeDim + halfDim;
            uint32_t* argMaxRow = recordArgMax ? &outArgMax[static_cast<size_t>(i) * halfDim] : nullptr;

            const uint32_t rowStart = graph.rowOffsets[i];
            const uint32_t rowEnd = graph.rowOffsets[i + 1u];
            const size_t extraCount = hasContactEdges ? extraNbrs[i].size() : 0u;

            if (rowStart == rowEnd && extraCount == 0u) {
                // Isolated vertex: zero aggregation, invalid argmax
                for (uint32_t d = 0; d < nodeDim; ++d) {
                    aggMean[d] = 0.0f;
                }
                if (argMaxRow) {
                    for (uint32_t d = 0; d < halfDim; ++d) {
                        argMaxRow[d] = ~0u;
                    }
                }
                continue;
            }

            for (uint32_t d = 0; d < halfDim; ++d) {
                aggMean[d] = 0.0f;
                aggMax[d] = -std::numeric_limits<float>::infinity();
                if (argMaxRow) {
                    argMaxRow[d] = ~0u;
                }
            }

            float wScale = 1.0f;
            float extraW = 0.0f;
            if (extraCount > 0u) {
                // Blend 80% structural 1-ring + 20% dynamic contact neighbors when contacts are present
                if (rowStart < rowEnd) {
                    wScale = 0.8f;
                    extraW = 0.2f / static_cast<float>(extraCount);
                } else {
                    wScale = 0.0f;
                    extraW = 1.0f / static_cast<float>(extraCount);
                }
            }

            for (uint32_t e = rowStart; e < rowEnd; ++e) {
                const uint32_t j = graph.neighbors[e];
                const float w = graph.weights[e] * wScale;
                const float* hj = &hIn[static_cast<size_t>(j) * nodeDim];
                for (uint32_t d = 0; d < halfDim; ++d) {
                    aggMean[d] += w * hj[d];
                    const float val = hj[halfDim + d];
                    if (val > aggMax[d]) {
                        aggMax[d] = val;
                        if (argMaxRow) {
                            argMaxRow[d] = j;
                        }
                    }
                }
            }

            if (extraCount > 0u) {
                for (uint32_t j : extraNbrs[i]) {
                    const float* hj = &hIn[static_cast<size_t>(j) * nodeDim];
                    for (uint32_t d = 0; d < halfDim; ++d) {
                        aggMean[d] += extraW * hj[d];
                        const float val = hj[halfDim + d];
                        if (val > aggMax[d]) {
                            aggMax[d] = val;
                            if (argMaxRow) {
                                argMaxRow[d] = j;
                            }
                        }
                    }
                }
            }
        }
    });
}

void graphNeighborAggregateBackward(const CsrGraph& graph,
                                    std::span<const float> dConcatHAndAgg,
                                    uint32_t nodeDim,
                                    std::span<const uint32_t> argMax,
                                    std::span<float> outDH,
                                    const ContactEdgeList* contactEdges) {
    const uint32_t V = graph.vertexCount;
    const uint32_t halfDim = nodeDim / 2u;
    const uint32_t concatDim = nodeDim * 2u;

    std::vector<std::vector<uint32_t>> extraNbrs;
    const bool hasContactEdges = (contactEdges != nullptr && !contactEdges->src.empty());
    if (hasContactEdges) {
        extraNbrs.resize(V);
        const size_t ec = std::min(contactEdges->src.size(), contactEdges->dst.size());
        for (size_t e = 0; e < ec; ++e) {
            const uint32_t u = contactEdges->src[e];
            const uint32_t v = contactEdges->dst[e];
            if (u < V && v < V && u != v) {
                extraNbrs[u].push_back(v);
                extraNbrs[v].push_back(u);
            }
        }
    }

    // 1. Copy self-gradient slice dH[i] = dConcat[i, 0..nodeDim)
    for (uint32_t i = 0; i < V; ++i) {
        const float* srcSelf = &dConcatHAndAgg[static_cast<size_t>(i) * concatDim];
        float* dst = &outDH[static_cast<size_t>(i) * nodeDim];
        for (uint32_t d = 0; d < nodeDim; ++d) {
            dst[d] = srcSelf[d];
        }
    }

    // 2. Scatter adjoint of mean & max from each receiver i back to its neighbors j
    for (uint32_t i = 0; i < V; ++i) {
        const float* dAggMean = &dConcatHAndAgg[static_cast<size_t>(i) * concatDim + nodeDim];
        const float* dAggMax = dAggMean + halfDim;
        const uint32_t rowStart = graph.rowOffsets[i];
        const uint32_t rowEnd = graph.rowOffsets[i + 1u];
        const size_t extraCount = hasContactEdges ? extraNbrs[i].size() : 0u;

        float wScale = 1.0f;
        float extraW = 0.0f;
        if (extraCount > 0u) {
            if (rowStart < rowEnd) {
                wScale = 0.8f;
                extraW = 0.2f / static_cast<float>(extraCount);
            } else {
                wScale = 0.0f;
                extraW = 1.0f / static_cast<float>(extraCount);
            }
        }

        // Mean backward
        for (uint32_t e = rowStart; e < rowEnd; ++e) {
            const uint32_t j = graph.neighbors[e];
            const float w = graph.weights[e] * wScale;
            float* dHj = &outDH[static_cast<size_t>(j) * nodeDim];
            for (uint32_t d = 0; d < halfDim; ++d) {
                dHj[d] += w * dAggMean[d];
            }
        }
        if (extraCount > 0u) {
            for (uint32_t j : extraNbrs[i]) {
                float* dHj = &outDH[static_cast<size_t>(j) * nodeDim];
                for (uint32_t d = 0; d < halfDim; ++d) {
                    dHj[d] += extraW * dAggMean[d];
                }
            }
        }

        // Max backward via cached argMax
        if (!argMax.empty()) {
            const uint32_t* argRow = &argMax[static_cast<size_t>(i) * halfDim];
            for (uint32_t d = 0; d < halfDim; ++d) {
                const uint32_t j = argRow[d];
                if (j < V) {
                    outDH[static_cast<size_t>(j) * nodeDim + halfDim + d] += dAggMax[d];
                }
            }
        }
    }
}

void CpuGnnGradAccum::zero(const GnnConfig& cfg, const CpuGnnModel& model) {
    dEncParams.assign(model.encoder().mlpParamsPerNetwork(), 0.0f);
    dUpdParams.resize(cfg.messagePassingSteps);
    for (uint32_t l = 0; l < cfg.messagePassingSteps; ++l) {
        dUpdParams[l].assign(model.update(l).mlpParamsPerNetwork(), 0.0f);
    }
    dDecParams.assign(model.decoder().mlpParamsPerNetwork(), 0.0f);
}

Result<CpuGnnModel> CpuGnnModel::create(const GnnConfig& cfg) {
    if (auto st = validateGnnConfig(cfg); !st.ok()) {
        return st;
    }

    CpuGnnModel m;
    m.cfg_ = cfg;

    auto encRes = cynnl::CpuNetwork::create(makeSubMlpConfig(cfg.nodeInputDim, cfg.nodeDim, cfg, 11ull, 1.0f));
    if (!encRes.ok()) {
        return encRes.status();
    }
    m.encoder_ = std::move(encRes.value());

    m.updates_.reserve(cfg.messagePassingSteps);
    for (uint32_t l = 0; l < cfg.messagePassingSteps; ++l) {
        // Small residual output scale for stable deep message passing at init
        auto updRes = cynnl::CpuNetwork::create(
            makeSubMlpConfig(cfg.nodeDim * 2u, cfg.nodeDim, cfg, 101ull + l * 37ull, 0.2f));
        if (!updRes.ok()) {
            return updRes.status();
        }
        m.updates_.push_back(std::move(updRes.value()));
    }

    // Small initial output scale so untrained model starts near the stable normalized descent baseline
    auto decRes = cynnl::CpuNetwork::create(makeSubMlpConfig(cfg.nodeDim, kNodeOutputDim, cfg, 997ull, 0.1f));
    if (!decRes.ok()) {
        return decRes.status();
    }
    m.decoder_ = std::move(decRes.value());

    return m;
}

uint64_t CpuGnnModel::totalParameterCount() const noexcept {
    uint64_t total = encoder_.mlpParamsPerNetwork() + decoder_.mlpParamsPerNetwork();
    for (const auto& u : updates_) {
        total += u.mlpParamsPerNetwork();
    }
    return total;
}

void CpuGnnModel::forwardInfer(const CsrGraph& graph,
                               std::span<const float> features,
                               std::span<float> rawOut3,
                               bool useEmaWeights,
                               cynnl::CpuPrecisionMode mode,
                               const ContactEdgeList* contactEdges) const {
    const uint32_t V = graph.vertexCount;
    const uint32_t D = cfg_.nodeDim;

    std::vector<float> h(static_cast<size_t>(V) * D);
    std::vector<float> concat(static_cast<size_t>(V) * D * 2u);
    std::vector<float> delta(static_cast<size_t>(V) * D);

    encoder_.infer(features, h, V, useEmaWeights, mode, 0u);

    for (uint32_t l = 0; l < cfg_.messagePassingSteps; ++l) {
        graphNeighborAggregateForward(graph, h, D, concat, {}, contactEdges);
        updates_[l].infer(concat, delta, V, useEmaWeights, mode, 0u);
        for (size_t i = 0; i < h.size(); ++i) {
            h[i] += delta[i];
        }
    }

    decoder_.infer(h, rawOut3, V, useEmaWeights, mode, 0u);
}

void CpuGnnModel::forwardTrain(const CsrGraph& graph,
                               std::span<const float> features,
                               std::span<float> rawOut3,
                               CpuGnnTrainCache& cache,
                               const ContactEdgeList* contactEdges) const {
    const uint32_t V = graph.vertexCount;
    const uint32_t D = cfg_.nodeDim;
    const uint32_t L = cfg_.messagePassingSteps;

    cache.vertexCount = V;
    cache.h0.resize(static_cast<size_t>(V) * D);
    cache.concatIn.resize(L);
    cache.argMax.resize(L);
    cache.hAfterStage.resize(L);
    cache.updDelta.resize(L);
    cache.updCaches.resize(L);

    encoder_.mlp().forwardTrain(features, encoder_.mlpMasterParams(), cache.h0, cache.encCache, V, 0u);

    const std::vector<float>* hCurr = &cache.h0;
    for (uint32_t l = 0; l < L; ++l) {
        cache.concatIn[l].resize(static_cast<size_t>(V) * D * 2u);
        cache.argMax[l].resize(static_cast<size_t>(V) * (D / 2u));
        cache.updDelta[l].resize(static_cast<size_t>(V) * D);
        cache.hAfterStage[l].resize(static_cast<size_t>(V) * D);

        graphNeighborAggregateForward(graph, *hCurr, D, cache.concatIn[l], cache.argMax[l], contactEdges);
        updates_[l].mlp().forwardTrain(cache.concatIn[l], updates_[l].mlpMasterParams(),
                                       cache.updDelta[l], cache.updCaches[l], V, 0u);

        for (size_t i = 0; i < cache.hAfterStage[l].size(); ++i) {
            cache.hAfterStage[l][i] = (*hCurr)[i] + cache.updDelta[l][i];
        }
        hCurr = &cache.hAfterStage[l];
    }

    decoder_.mlp().forwardTrain(*hCurr, decoder_.mlpMasterParams(), rawOut3, cache.decCache, V, 0u);
}

void CpuGnnModel::backwardAccumulate(const CsrGraph& graph,
                                     std::span<const float> features,
                                     std::span<const float> dRawOut3,
                                     const CpuGnnTrainCache& cache,
                                     CpuGnnGradAccum& accum,
                                     std::span<float> outDFeatures,
                                     const ContactEdgeList* contactEdges) const {
    const uint32_t V = graph.vertexCount;
    const uint32_t D = cfg_.nodeDim;
    const uint32_t L = cfg_.messagePassingSteps;

    std::vector<float> dH(static_cast<size_t>(V) * D, 0.0f);
    std::vector<float> dConcat(static_cast<size_t>(V) * D * 2u, 0.0f);
    std::vector<float> dHFromAgg(static_cast<size_t>(V) * D, 0.0f);

    // 1. Decoder backward
    const std::vector<float>& hFinal = cache.hAfterStage[L - 1u];
    decoder_.mlp().backwardNetwork(hFinal, decoder_.mlpMasterParams(), cache.decCache,
                                   dRawOut3, accum.dDecParams, dH, 0u);

    // 2. Message passing stages backward in reverse order
    for (int l = static_cast<int>(L) - 1; l >= 0; --l) {
        const uint32_t ul = static_cast<uint32_t>(l);
        // Residual: hAfter = hPrev + delta -> both branches receive dH
        updates_[ul].mlp().backwardNetwork(cache.concatIn[ul], updates_[ul].mlpMasterParams(),
                                           cache.updCaches[ul], dH, accum.dUpdParams[ul], dConcat, 0u);
        graphNeighborAggregateBackward(graph, dConcat, D, cache.argMax[ul], dHFromAgg, contactEdges);
        for (size_t i = 0; i < dH.size(); ++i) {
            dH[i] += dHFromAgg[i];
        }
    }

    // 3. Encoder backward
    encoder_.mlp().backwardNetwork(features, encoder_.mlpMasterParams(), cache.encCache,
                                   dH, accum.dEncParams, outDFeatures, 0u);
}

bool CpuGnnModel::applyAccumulatedGrads(const CpuGnnGradAccum& accum, float gradScale) {
    if (!std::isfinite(gradScale) || gradScale <= 0.0f) {
        return false;
    }

    // Check finiteness across all MLPs before mutating any weight
    if (!cynnl::allFinite(accum.dEncParams) || !cynnl::allFinite(accum.dDecParams)) {
        return false;
    }
    for (const auto& g : accum.dUpdParams) {
        if (!cynnl::allFinite(g)) {
            return false;
        }
    }

    auto stepOne = [&](cynnl::CpuNetwork& net, const std::vector<float>& rawGrads) {
        std::vector<float> scaled(rawGrads.size());
        // Global gradient clipping per MLP for robust self-supervised physics training
        double normSq = 0.0;
        for (size_t i = 0; i < rawGrads.size(); ++i) {
            const float g = rawGrads[i] * gradScale;
            scaled[i] = g;
            normSq += static_cast<double>(g) * static_cast<double>(g);
        }
        const double norm = std::sqrt(normSq);
        constexpr double kMaxGradNorm = 5.0;
        if (norm > kMaxGradNorm) {
            const float clip = static_cast<float>(kMaxGradNorm / norm);
            for (float& g : scaled) {
                g *= clip;
            }
        }
        auto& st = net.mlpOptimStates()[0];
        cynnl::applyOptimizerStep(net.mlpMasterParams(), scaled, st,
                                  net.config().optimizer, net.config().optimizer.learningRate,
                                  1.0f, net.mlp().weightDecayMask());
        if (net.config().ema.enabled) {
            cynnl::updateEma(net.mlpEmaParams(), net.mlpMasterParams(), net.config().ema, st.step);
        }
        net.syncDerivedWeights();
    };

    stepOne(encoder_, accum.dEncParams);
    for (uint32_t l = 0; l < cfg_.messagePassingSteps; ++l) {
        stepOne(updates_[l], accum.dUpdParams[l]);
    }
    stepOne(decoder_, accum.dDecParams);
    return true;
}

void CpuGnnModel::syncDerivedWeights() {
    encoder_.syncDerivedWeights();
    for (auto& u : updates_) {
        u.syncDerivedWeights();
    }
    decoder_.syncDerivedWeights();
}

} // namespace cyndo
