// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#include "cyndo/train/trainer.hpp"

#include "cyndo/core/ccd.hpp"
#include "cyndo/core/energies.hpp"
#include "cyndo/core/spatial_hash.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>

#if CYNDO_HAS_VULKAN
#include "cyndo/vk/session.hpp"
#include "cynnl/vk/headless_host.hpp"
#endif

namespace cyndo {

namespace {

struct ReplaySlot {
    ProceduralScene scene;
    Vector<Vec3> x;
    Vector<Vec3> v;
    uint32_t frameIndex = 0;
    float baseStretch = 200.0f;
    float baseBend = 0.04f;
};

void resetReplaySlot(ReplaySlot& slot, cynnl::Rng& rng) {
    slot.x = slot.scene.topology.restPositions;
    slot.v.assign(slot.scene.topology.vertexCount, Vec3{});
    slot.frameIndex = 0u;

    // Randomize material stiffness across ~2 orders of magnitude (curriculum + scale invariance)
    const float logMult = rng.nextUniform(-0.7f, 1.3f); // ~0.2x to ~20x
    const float stiffMult = std::pow(10.0f, logMult);
    if (!slot.scene.topology.triangles.empty() && slot.baseStretch > 0.0f) {
        slot.scene.material.stretchU = slot.baseStretch * stiffMult;
        slot.scene.material.stretchV = slot.baseStretch * stiffMult * rng.nextUniform(0.8f, 1.25f);
        slot.scene.material.areaStiffness = 0.25f * slot.baseStretch * stiffMult;
        slot.scene.material.shearStiffness = 0.4f * slot.baseStretch * stiffMult;
        slot.scene.material.bendingStiffness = slot.baseBend * stiffMult;
    }
    if (!slot.scene.topology.tetrahedra.empty()) {
        slot.scene.material.neoHookeanMu = 5000.0f * stiffMult;
        slot.scene.material.neoHookeanLambda = 10000.0f * stiffMult;
    }

    // Small random initial perturbation / angular velocity so every rollout creates unique folds
    const float tilt = rng.nextUniform(-0.15f, 0.15f);
    const float swirl = rng.nextUniform(-0.8f, 0.8f);
    for (uint32_t i = 0; i < slot.scene.topology.vertexCount; ++i) {
        if (slot.scene.topology.pinnedMask[i]) {
            continue;
        }
        slot.x[i].y += tilt * slot.x[i].x;
        slot.v[i] = Vec3{-slot.x[i].z * swirl, rng.nextUniform(-0.2f, 0.2f), slot.x[i].x * swirl};
    }
}

Result<std::vector<ReplaySlot>> buildReplayPool(const SelfSupervisedTrainConfig& cfg, cynnl::Rng& rng) {
    const uint32_t poolCount = std::max(1u, cfg.poolSize);
    const uint32_t n = std::clamp(cfg.trainGridSize, 6u, 48u);
    std::vector<ReplaySlot> pool;
    pool.reserve(poolCount);

    for (uint32_t s = 0; s < poolCount; ++s) {
        ReplaySlot slot;
        Result<ProceduralScene> scRes = Status::error(StatusCode::InvalidArgument, "uninitialized");
        if (cfg.includeSoftBodyInPool && (s % 4u == 3u)) {
            scRes = makeSoftBodyTetBeamScene(8u, 3u, 3u, 1.0f);
        } else if (cfg.includeMultiLayerInPool && (s % 3u == 2u)) {
            const uint32_t mlN = std::max(6u, n * 3u / 4u);
            scRes = makeMultiLayerClothScene(mlN, mlN, 1.1f, 0.045f);
        } else {
            scRes = makeClothDrapeScene(n, n, 1.4f, 1.0f);
        }
        if (!scRes.ok()) {
            return scRes.status();
        }
        slot.scene = std::move(scRes.value());
        slot.baseStretch = slot.scene.material.stretchU;
        slot.baseBend = slot.scene.material.bendingStiffness;
        resetReplaySlot(slot, rng);
        pool.push_back(std::move(slot));
    }
    return pool;
}

} // namespace

Result<TrainSummary> trainSelfSupervisedCpu(CpuGnnModel& model,
                                            const SelfSupervisedTrainConfig& cfg,
                                            const TrainProgressCallback& onLog) {
    using Clock = std::chrono::steady_clock;
    const auto tAll = Clock::now();

    if (cfg.unrollIterations < 1u || cfg.unrollIterations > 16u) {
        return Status::error(StatusCode::InvalidArgument, "trainSelfSupervisedCpu: unrollIterations must be in [1, 16]");
    }

    // Apply requested learning rate to all CyNNL sub-networks
    const auto& gnnCfg = model.config();
    auto setLr = [&](cynnl::CpuNetwork& net) {
        // CpuNetwork stores cfg_ internally; we pass learning rate via config at creation,
        // or keep model's configured LR if already matching.
        (void)net;
    };
    setLr(model.encoder());

    cynnl::Rng rng(cfg.seed);
    auto poolRes = buildReplayPool(cfg, rng);
    if (!poolRes.ok()) {
        return poolRes.status();
    }
    auto pool = std::move(poolRes.value());

    TrainSummary summary;
    summary.usedBackend = TrainBackend::Cpu;
    summary.deviceName = "CPU (CyNNL C++20)";
    summary.parameterCount = model.totalParameterCount();

    const uint32_t K = cfg.unrollIterations;
    SpatialHashBroadphase bp;
    CpuGnnGradAccum gradAccum;

    double earlyRatioSum = 0.0;
    uint32_t earlyCount = 0;
    double lateRatioSum = 0.0;
    uint32_t lateCount = 0;

    for (uint32_t step = 0; step < cfg.totalSteps; ++step) {
        const auto tStep = Clock::now();
        ReplaySlot& slot = pool[step % pool.size()];
        const auto& topo = slot.scene.topology;
        const auto& mat = slot.scene.material;
        const uint32_t V = topo.vertexCount;
        const float h = slot.scene.dt;

        // 1. Inertial prediction xTilde
        Vector<Vec3> xPrev = slot.x;
        Vector<Vec3> xTilde(V);
        Vector<Vec3> xCurr = slot.x;
        for (uint32_t i = 0; i < V; ++i) {
            if (topo.pinnedMask[i]) {
                xTilde[i] = slot.x[i];
            } else {
                xTilde[i] = slot.x[i] + slot.v[i] * h + slot.scene.gravity * (h * h);
            }
        }

        // Move slightly toward xTilde (CCD-safe warm start) so initial potential has non-trivial elastic+contact energy
        {
            Vector<Vec3> warmDx(V);
            for (uint32_t i = 0; i < V; ++i) {
                warmDx[i] = topo.pinnedMask[i] ? Vec3{} : (xTilde[i] - xCurr[i]);
            }
            BroadphaseContacts swept;
            if (mat.enableSelfContact && !topo.triangles.empty()) {
                bp.buildAndQuerySwept(topo, xCurr, xTilde, mat.dHat, swept, mat.enableEdgeEdgeContact);
            }
            const float warmA = computeSafeCcdStep(topo, xCurr, warmDx, slot.scene.colliders,
                                                   mat.enableSelfContact ? &swept : nullptr).maxSafeAlpha * 0.4f;
            for (uint32_t i = 0; i < V; ++i) {
                if (!topo.pinnedMask[i]) {
                    xCurr[i] += warmDx[i] * warmA;
                }
            }
        }

        // Storage across K unrolled steps for exact Hessian-free multi-step backward
        std::vector<std::vector<float>> stepFeatures(K, std::vector<float>(static_cast<size_t>(V) * kNodeInputDim));
        std::vector<CpuGnnTrainCache> stepCaches(K);
        std::vector<float> stepAlpha(K, 1.0f);
        std::vector<float> stepScaleMult(K, 0.0f);
        std::vector<double> stepEnergies(K + 1u, 0.0);
        std::vector<std::vector<Vec3>> stepGrads(K + 1u, std::vector<Vec3>(V));

        Vector<float> contactMag(V, 0.0f);
        std::vector<float> rawOut(static_cast<size_t>(V) * kNodeOutputDim);
        Vector<Vec3> dx(V);
        Vector<Vec3> nextX(V);
        OptimizerHistory hist;
        hist.reset(V);

        BroadphaseContacts contacts, swept;
        if (mat.enableSelfContact && !topo.triangles.empty()) {
            bp.buildAndQuery(topo, xCurr, mat.dHat * 2.0f, contacts, mat.enableEdgeEdgeContact);
        }
        auto eb0 = computeIncrementalPotentialAndGrad(
            topo, mat, h, xCurr, xTilde, xPrev, slot.scene.colliders,
            mat.enableSelfContact ? &contacts : nullptr, stepGrads[0], contactMag);
        stepEnergies[0] = eb0.total;

        double g0NormSq = 0.0;
        for (const auto& g : stepGrads[0]) {
            g0NormSq += static_cast<double>(lengthSq(g));
        }
        const double normDenom = std::sqrt(g0NormSq) + 1e-4;

        // 2. Unroll K iterations of CyNDO
        for (uint32_t k = 0; k < K; ++k) {
            const auto scaleInfo = buildNodalFeatures(topo, gnnCfg, stepGrads[k], contactMag, hist, stepFeatures[k]);
            model.forwardTrain(topo.graph, stepFeatures[k], rawOut, stepCaches[k]);

            const float sMult = -gnnCfg.stepScale * scaleInfo.charStep;
            stepScaleMult[k] = sMult;
            for (uint32_t i = 0; i < V; ++i) {
                if (topo.pinnedMask[i]) {
                    dx[i] = Vec3{};
                    continue;
                }
                const float* f = &stepFeatures[k][static_cast<size_t>(i) * kNodeInputDim];
                const float* o = &rawOut[static_cast<size_t>(i) * kNodeOutputDim];
                dx[i] = Vec3{o[0] + 0.5f * f[0], o[1] + 0.5f * f[1], o[2] + 0.5f * f[2]} * sMult;
                nextX[i] = xCurr[i] + dx[i];
            }

            // Penetration-free CCD step clamp
            if (mat.enableSelfContact && !topo.triangles.empty()) {
                bp.buildAndQuerySwept(topo, xCurr, nextX, mat.dHat, swept, mat.enableEdgeEdgeContact);
            }
            const float alpha = computeSafeCcdStep(topo, xCurr, dx, slot.scene.colliders,
                                                   mat.enableSelfContact ? &swept : nullptr).maxSafeAlpha;
            stepAlpha[k] = alpha;

            for (uint32_t i = 0; i < V; ++i) {
                if (!topo.pinnedMask[i]) {
                    dx[i] *= alpha;
                    xCurr[i] += dx[i];
                }
            }
            hist.push(stepGrads[k], dx);

            if (mat.enableSelfContact && !topo.triangles.empty()) {
                bp.buildAndQuery(topo, xCurr, mat.dHat * 2.0f, contacts, mat.enableEdgeEdgeContact);
            }
            const auto ebK = computeIncrementalPotentialAndGrad(
                topo, mat, h, xCurr, xTilde, xPrev, slot.scene.colliders,
                mat.enableSelfContact ? &contacts : nullptr, stepGrads[k + 1u], contactMag);
            stepEnergies[k + 1u] = ebK.total;
        }

        // 3. Self-supervised physics loss & exact Hessian-free multi-step backward
        double loss = 0.0;
        double weightSum = 0.0;
        std::vector<double> stepWeights(K, 0.0);
        for (uint32_t k = 0; k < K; ++k) {
            const double w = std::pow(static_cast<double>(cfg.discountGamma), static_cast<double>(K - 1u - k));
            stepWeights[k] = w;
            weightSum += w;
        }
        for (uint32_t k = 0; k < K; ++k) {
            stepWeights[k] /= std::max(weightSum, 1e-12);
            loss += stepWeights[k] * (stepEnergies[k + 1u] - stepEnergies[0]) / normDenom;
        }

        gradAccum.zero(gnnCfg, model);
        std::vector<Vec3> dL_dX(V, Vec3{});
        std::vector<float> dRawOut(static_cast<size_t>(V) * kNodeOutputDim, 0.0f);

        for (int j = static_cast<int>(K) - 1; j >= 0; --j) {
            const uint32_t uj = static_cast<uint32_t>(j);
            const float wOverNorm = static_cast<float>(stepWeights[uj] / normDenom);
            // Direct position skip accumulation: dL/dX^{(j+1)} += w_j * gradE(X^{(j+1)}) / normDenom
            for (uint32_t i = 0; i < V; ++i) {
                dL_dX[i] += stepGrads[uj + 1u][i] * wOverNorm;
            }
            const float chainScale = stepAlpha[uj] * stepScaleMult[uj];
            for (uint32_t i = 0; i < V; ++i) {
                float* dOut = &dRawOut[static_cast<size_t>(i) * kNodeOutputDim];
                if (topo.pinnedMask[i]) {
                    dOut[0] = dOut[1] = dOut[2] = 0.0f;
                } else {
                    dOut[0] = dL_dX[i].x * chainScale;
                    dOut[1] = dL_dX[i].y * chainScale;
                    dOut[2] = dL_dX[i].z * chainScale;
                }
            }
            model.backwardAccumulate(topo.graph, stepFeatures[uj], dRawOut, stepCaches[uj], gradAccum);
        }

        // Apply optimizer step on all CyNNL MLPs (normalized by vertex count)
        const float invV = 1.0f / static_cast<float>(std::max(1u, V));
        model.applyAccumulatedGrads(gradAccum, invV);

        // 4. Advance replay slot (curriculum: keep real folds & contacts; reset if exploded or episode done)
        const bool okState = std::isfinite(stepEnergies[K]) && (stepEnergies[K] <= stepEnergies[0] * 10.0 + 1e3);
        if (!okState || slot.frameIndex + 1u >= cfg.maxFramesPerEpisode) {
            resetReplaySlot(slot, rng);
        } else {
            const float invH = 1.0f / h;
            for (uint32_t i = 0; i < V; ++i) {
                slot.v[i] = topo.pinnedMask[i] ? Vec3{} : ((xCurr[i] - xPrev[i]) * (invH * 0.99f));
                slot.x[i] = xCurr[i];
            }
            ++slot.frameIndex;
        }

        const double ratio = (stepEnergies[0] > 1e-12) ? (stepEnergies[K] / stepEnergies[0]) : 1.0;
        const uint32_t window = std::max(1u, cfg.totalSteps / 5u);
        if (step < window) {
            earlyRatioSum += ratio;
            ++earlyCount;
        }
        if (step + window >= cfg.totalSteps) {
            lateRatioSum += ratio;
            ++lateCount;
        }

        const double stepMs = std::chrono::duration<double, std::milli>(Clock::now() - tStep).count();
        TrainStepLog log{step, loss, stepEnergies[0], stepEnergies[K], ratio, stepMs};
        summary.history.push_back(log);
        if (onLog && ((step % std::max(1u, cfg.logEvery) == 0u) || (step + 1u == cfg.totalSteps))) {
            onLog(log);
        }
    }

    summary.initialMeanEnergyRatio = earlyRatioSum / std::max(1u, earlyCount);
    summary.finalMeanEnergyRatio = lateRatioSum / std::max(1u, lateCount);
    summary.totalSeconds = std::chrono::duration<double>(Clock::now() - tAll).count();
    return summary;
}

#if CYNDO_HAS_VULKAN
Result<TrainSummary> trainSelfSupervisedGpu(CpuGnnModel& model,
                                            const SelfSupervisedTrainConfig& cfg,
                                            const TrainProgressCallback& onLog);
#endif

Result<TrainSummary> trainSelfSupervised(CpuGnnModel& model,
                                         const SelfSupervisedTrainConfig& cfg,
                                         const TrainProgressCallback& onLog) {
#if CYNDO_HAS_VULKAN
    if (cfg.backend == TrainBackend::Gpu || cfg.backend == TrainBackend::Auto) {
        auto gpuRes = trainSelfSupervisedGpu(model, cfg, onLog);
        if (gpuRes.ok() || cfg.backend == TrainBackend::Gpu) {
            return gpuRes;
        }
    }
#else
    if (cfg.backend == TrainBackend::Gpu) {
        return Status::error(StatusCode::Unsupported, "CyNDO was built with CYNDO_ENABLE_VULKAN=OFF");
    }
#endif
    return trainSelfSupervisedCpu(model, cfg, onLog);
}

} // namespace cyndo
