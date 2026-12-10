// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#include "cyndo/train/trainer.hpp"
#include "cyndo/vk/session.hpp"

#include "cynnl/vk/headless_host.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

namespace cyndo {

Result<TrainSummary> trainSelfSupervisedGpu(CpuGnnModel& model,
                                            const SelfSupervisedTrainConfig& cfg,
                                            const TrainProgressCallback& onLog) {
    using Clock = std::chrono::steady_clock;
    const auto tAll = Clock::now();

    if (cfg.unrollIterations < 1u || cfg.unrollIterations > 12u) {
        return Status::error(StatusCode::InvalidArgument, "trainSelfSupervisedGpu: unrollIterations must be in [1, 12]");
    }

    cynnl::vk::HeadlessHostOptions hOpts{};
    hOpts.deviceNameFilter = cfg.gpuDeviceFilter;
    auto hostRes = cynnl::vk::HeadlessHost::create(hOpts);
    if (!hostRes.ok()) {
        return hostRes.status();
    }
    auto& host = *hostRes.value();

    // Build a procedural multi-layer cloth mesh for GPU replay buffer training (teaches folds + IPC contacts!)
    const uint32_t gridN = std::clamp(cfg.trainGridSize, 8u, 32u);
    auto sceneRes = cfg.includeMultiLayerInPool
                        ? makeMultiLayerClothScene(gridN, gridN, 1.3f, 0.045f)
                        : makeClothDrapeScene(gridN, gridN, 1.5f, 1.0f);
    if (!sceneRes.ok()) {
        return sceneRes.status();
    }
    auto baseScene = std::move(sceneRes.value());

    vk::VkNdoSessionCreateInfo sInfo{};
    sInfo.topology = baseScene.topology;
    sInfo.material = baseScene.material;
    sInfo.gnnConfig = model.config();
    sInfo.enableTraining = true;
    sInfo.maxColliders = 8u;
    sInfo.maxSelfContacts = 65536u;

    auto sessRes = vk::VkNdoSession::create(host.ctx(), sInfo);
    if (!sessRes.ok()) {
        return sessRes.status();
    }
    auto& sess = sessRes.value();

    if (auto st = sess.uploadModelFromCpu(host.queue(), host.commandPool(), model); !st.ok()) {
        return st;
    }
    if (auto st = sess.uploadColliders(host.queue(), host.commandPool(), baseScene.colliders); !st.ok()) {
        return st;
    }

    // Build replay buffer slots (all sharing the GPU topology, with diverse stiffnesses & initial perturbations)
    struct GpuReplaySlot {
        Vector<Vec3> x;
        Vector<Vec3> v;
        PhysicsMaterial mat;
        uint32_t frameIndex = 0;
    };

    cynnl::Rng rng(cfg.seed);
    const uint32_t poolCount = std::max(2u, cfg.poolSize);
    const uint32_t V = baseScene.topology.vertexCount;
    std::vector<GpuReplaySlot> pool(poolCount);

    auto resetSlot = [&](GpuReplaySlot& slot) {
        slot.x = baseScene.topology.restPositions;
        slot.v.assign(V, Vec3{});
        slot.mat = baseScene.material;
        slot.frameIndex = 0u;

        // Randomize stiffness across ~2 orders of magnitude (0.2x .. 20x) for scale-invariant generalization
        const float stiffMult = std::pow(10.0f, rng.nextUniform(-0.7f, 1.3f));
        slot.mat.stretchU = baseScene.material.stretchU * stiffMult;
        slot.mat.stretchV = baseScene.material.stretchV * stiffMult * rng.nextUniform(0.8f, 1.25f);
        slot.mat.areaStiffness = baseScene.material.areaStiffness * stiffMult;
        slot.mat.shearStiffness = baseScene.material.shearStiffness * stiffMult;
        slot.mat.bendingStiffness = baseScene.material.bendingStiffness * stiffMult;

        const float tilt = rng.nextUniform(-0.15f, 0.15f);
        const float swirl = rng.nextUniform(-0.9f, 0.9f);
        for (uint32_t i = 0; i < V; ++i) {
            if (baseScene.topology.pinnedMask[i]) continue;
            slot.x[i].y += tilt * slot.x[i].x;
            slot.v[i] = Vec3{-slot.x[i].z * swirl, rng.nextUniform(-0.25f, 0.25f), slot.x[i].x * swirl};
        }
    };
    for (auto& slot : pool) resetSlot(slot);

    TrainSummary summary;
    summary.usedBackend = TrainBackend::Gpu;
    summary.deviceName = host.ctx().capabilities().deviceName + " (" +
                         cynnl::executionBackendName(sess.activeTrainBackend()) + ")";
    summary.parameterCount = model.totalParameterCount();

    const uint32_t K = cfg.unrollIterations;
    const float h = baseScene.dt;
    const uint32_t colCount = static_cast<uint32_t>(baseScene.colliders.size());

    std::vector<double> stepWeights(K, 0.0);
    double wSum = 0.0;
    for (uint32_t k = 0; k < K; ++k) {
        stepWeights[k] = std::pow(static_cast<double>(cfg.discountGamma), static_cast<double>(K - 1u - k));
        wSum += stepWeights[k];
    }
    for (double& w : stepWeights) w /= std::max(wSum, 1e-12);

    double earlyRatioSum = 0.0;
    uint32_t earlyCount = 0;
    double lateRatioSum = 0.0;
    uint32_t lateCount = 0;

    std::vector<float> stepCharScale(K, 0.0f);
    std::vector<float> stepAlpha(K, 1.0f);
    std::vector<double> stepE(K + 1u, 0.0);

    for (uint32_t step = 0; step < cfg.totalSteps; ++step) {
        const auto tStep = Clock::now();
        auto& slot = pool[step % poolCount];
        sess.setMaterial(slot.mat);

        // 1. Upload slot state & prepare inertial prediction + warm-start on GPU
        if (auto st = sess.uploadPositionsAndVelocities(host.queue(), host.commandPool(), slot.x, slot.v); !st.ok()) {
            return st;
        }

        // Compute xTilde and safe warm start on CPU (fast, deterministic, avoids extra GPU syncs)
        Vector<Vec3> xPrev = slot.x;
        Vector<Vec3> xStart = slot.x;
        Vector<Vec3> xTilde(V);
        for (uint32_t i = 0; i < V; ++i) {
            if (baseScene.topology.pinnedMask[i]) {
                xTilde[i] = slot.x[i];
            } else {
                xTilde[i] = slot.x[i] + slot.v[i] * h + baseScene.gravity * (h * h);
                xStart[i] = slot.x[i] + (xTilde[i] - slot.x[i]) * 0.35f;
            }
        }
        // Upload xStart into posBuf and xTilde into xTildeBuf via command buffer
        if (auto st = sess.uploadPositionsAndVelocities(host.queue(), host.commandPool(), xTilde, slot.v); !st.ok()) {
            return st;
        }
        // Overwrite posBuf with xStart using staging copy
        {
            const VkDeviceSize v3Bytes = static_cast<VkDeviceSize>(V) * sizeof(Vec3);
            auto stg = cynnl::vk::GpuBuffer::create(
                host.ctx(), v3Bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            if (!stg.ok()) return stg.status();
            if (auto st = stg.value().uploadHost(xStart.data(), v3Bytes); !st.ok()) return st;
            auto subSt = host.submitAndWait([&](VkCommandBuffer cmd) {
                VkBufferCopy cp{0u, 0u, v3Bytes};
                host.ctx().table().vkCmdCopyBuffer(cmd, stg.value().handle(), sess.positionsBuffer().buffer, 1u, &cp);
                host.ctx().barrierTransferToCompute(cmd);
                (void)sess.recordResetHistory(cmd);
                (void)sess.recordComputeEnergyAndGrad(cmd, sess.positionsBuffer(), sess.xTildeBuffer(),
                                                      h, colCount, true, 0u);
            });
            if (!subSt.ok()) return subSt;
        }

        auto st0Res = sess.readStats(host.queue(), host.commandPool());
        if (!st0Res.ok()) return st0Res.status();
        stepE[0] = static_cast<double>(st0Res.value().energy);
        const double g0Norm = static_cast<double>(st0Res.value().gradRms) * std::sqrt(static_cast<double>(V)) + 1e-4;
        float prevCharStep = st0Res.value().charStep;

        // 2. Unroll K iterations on GPU
        for (uint32_t k = 0; k < K; ++k) {
            stepCharScale[k] = -model.config().stepScale * prevCharStep;
            auto subSt = host.submitAndWait([&](VkCommandBuffer cmd) {
                (void)sess.recordTrainUnrollIteration(cmd, k, h, colCount, /*enableCcd=*/true);
            });
            if (!subSt.ok()) return subSt;

            auto stkRes = sess.readStats(host.queue(), host.commandPool());
            if (!stkRes.ok()) return stkRes.status();
            stepAlpha[k] = stkRes.value().ccdAlpha;
            stepE[k + 1u] = static_cast<double>(stkRes.value().energy);
            prevCharStep = stkRes.value().charStep;
        }

        // 3. GPU Self-Supervised Split Backward across all K unrolled steps (1 single GPU submission!)
        const float gradScale = 1.0f / static_cast<float>(std::max(1u, V * K));
        auto bwdSt = host.submitAndWait([&](VkCommandBuffer cmd) {
            for (int j = static_cast<int>(K) - 1; j >= 0; --j) {
                const uint32_t uj = static_cast<uint32_t>(j);
                const float wOverNorm = static_cast<float>(stepWeights[uj] / g0Norm);
                const float chainScale = stepAlpha[uj] * stepCharScale[uj];
                (void)sess.recordTrainBackwardIteration(
                    cmd, uj, wOverNorm, chainScale, gradScale, /*resetAccum=*/(j == static_cast<int>(K) - 1));
            }
        });
        if (!bwdSt.ok()) return bwdSt;

        // 4. Advance replay buffer slot (curriculum!)
        const bool okState = std::isfinite(stepE[K]) && (stepE[K] <= stepE[0] * 10.0 + 1e3);
        if (!okState || slot.frameIndex + 1u >= cfg.maxFramesPerEpisode) {
            resetSlot(slot);
        } else {
            if (auto st = sess.downloadPositions(host.queue(), host.commandPool(), slot.x); !st.ok()) return st;
            const float invH = 1.0f / h;
            for (uint32_t i = 0; i < V; ++i) {
                slot.v[i] = baseScene.topology.pinnedMask[i] ? Vec3{} : ((slot.x[i] - xPrev[i]) * (invH * 0.99f));
            }
            ++slot.frameIndex;
        }

        double loss = 0.0;
        for (uint32_t k = 0; k < K; ++k) {
            loss += stepWeights[k] * (stepE[k + 1u] - stepE[0]) / g0Norm;
        }
        const double ratio = (stepE[0] > 1e-12) ? (stepE[K] / stepE[0]) : 1.0;
        const uint32_t window = std::max(1u, cfg.totalSteps / 5u);
        if (step < window) { earlyRatioSum += ratio; ++earlyCount; }
        if (step + window >= cfg.totalSteps) { lateRatioSum += ratio; ++lateCount; }

        const double stepMs = std::chrono::duration<double, std::milli>(Clock::now() - tStep).count();
        TrainStepLog log{step, loss, stepE[0], stepE[K], ratio, stepMs};
        summary.history.push_back(log);
        if (onLog && ((step % std::max(1u, cfg.logEvery) == 0u) || (step + 1u == cfg.totalSteps))) {
            onLog(log);
        }
    }

    // Download final GPU-trained weights (master + EMA) back into CpuGnnModel
    if (auto st = sess.downloadModelToCpu(host.queue(), host.commandPool(), model); !st.ok()) {
        return st;
    }

    summary.initialMeanEnergyRatio = earlyRatioSum / std::max(1u, earlyCount);
    summary.finalMeanEnergyRatio = lateRatioSum / std::max(1u, lateCount);
    summary.totalSeconds = std::chrono::duration<double>(Clock::now() - tAll).count();
    return summary;
}

} // namespace cyndo
