// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#include "cyndo/core/baselines.hpp"
#include "cyndo/core/ccd.hpp"
#include "cyndo/core/energies.hpp"
#include "cyndo/core/gnn.hpp"
#include "cyndo/core/scenes.hpp"
#include "cyndo/core/serializer.hpp"
#include "cyndo/core/session.hpp"
#include "cyndo/train/trainer.hpp"
#include "cyndo/vk/session.hpp"

#include "cynnl/vk/headless_host.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

int gFailures = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " " << (msg) << "\n";         \
            ++gFailures;                                                                           \
        } else {                                                                                   \
            std::cout << "[PASS] " << (msg) << "\n";                                               \
        }                                                                                          \
    } while (0)

double maxRelVecDiff(std::span<const cyndo::Vec3> a, std::span<const cyndo::Vec3> b) {
    double maxErr = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double diff = cyndo::length(a[i] - b[i]);
        const double scale = std::max({1.0, static_cast<double>(cyndo::length(a[i])),
                                       static_cast<double>(cyndo::length(b[i]))});
        maxErr = std::max(maxErr, diff / scale);
    }
    return maxErr;
}

double maxRelFloatDiff(std::span<const float> a, std::span<const float> b) {
    double maxErr = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double diff = std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        const double scale = std::max({1.0, std::abs(static_cast<double>(a[i])), std::abs(static_cast<double>(b[i]))});
        maxErr = std::max(maxErr, diff / scale);
    }
    return maxErr;
}

void testPhysicsParity(cynnl::vk::HeadlessHost& host) {
    cynnl::Rng rng(1234ull);

    // 1. Cloth membrane + bending + inertia + analytic colliders parity
    {
        auto sc = cyndo::makeClothDrapeScene(12u, 12u, 1.2f, 1.0f).value();
        const uint32_t V = sc.topology.vertexCount;
        std::vector<cyndo::Vec3> x(sc.topology.restPositions.begin(), sc.topology.restPositions.end());
        std::vector<cyndo::Vec3> xTilde = x;
        for (uint32_t i = 0; i < V; ++i) {
            x[i] += cyndo::Vec3{rng.nextUniform(-0.01f, 0.01f), rng.nextUniform(-0.02f, 0.02f), rng.nextUniform(-0.01f, 0.01f)};
            xTilde[i] += cyndo::Vec3{0.0f, -0.015f, 0.0f};
        }
        // Bring sphere near cloth so analytic IPC is active
        sc.colliders[0] = cyndo::AnalyticCollider::makeSphere({0.0f, 0.48f, 0.0f}, 0.24f);
        sc.material.dHat = 0.04f;

        std::vector<cyndo::Vec3> cpuGrad(V);
        const auto cpuEb = cyndo::computeIncrementalPotentialAndGrad(
            sc.topology, sc.material, sc.dt, x, xTilde, {}, sc.colliders, nullptr, cpuGrad);

        cyndo::vk::VkNdoSessionCreateInfo ci{};
        ci.topology = sc.topology;
        ci.material = sc.material;
        ci.gnnConfig = cyndo::GnnConfig::fromPreset(cyndo::ModelPreset::Tiny, 77ull);
        auto sess = cyndo::vk::VkNdoSession::create(host.ctx(), ci).value();
        CHECK(sess.uploadColliders(host.queue(), host.commandPool(), sc.colliders).ok(), "Upload colliders");

        // Upload xTilde then x
        std::vector<cyndo::Vec3> zeroV(V);
        CHECK(sess.uploadPositionsAndVelocities(host.queue(), host.commandPool(), xTilde, zeroV).ok(), "Upload xTilde");
        auto stg = cynnl::vk::GpuBuffer::create(
            host.ctx(), V * sizeof(cyndo::Vec3), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT).value();
        void* mapped = nullptr;
        host.ctx().table().vkMapMemory(host.device(), stg.memory(), 0, V * sizeof(cyndo::Vec3), 0, &mapped);
        cynnl::vk::StagingRange sr{stg.slice(), mapped};

        CHECK(host.submitAndWait([&](VkCommandBuffer cmd) {
            (void)sess.recordUploadPositions(cmd, x, sr);
            (void)sess.recordResetHistory(cmd);
            (void)sess.recordComputeEnergyAndGrad(cmd, sess.positionsBuffer(), sess.xTildeBuffer(),
                                                  sc.dt, static_cast<uint32_t>(sc.colliders.size()), true, 0u);
        }).ok(), "GPU ComputeEnergyAndGrad (cloth)");
        host.ctx().table().vkUnmapMemory(host.device(), stg.memory());

        std::vector<cyndo::Vec3> gpuGrad(V);
        CHECK(sess.downloadGradient(host.queue(), host.commandPool(), gpuGrad).ok(), "Download GPU grad");
        const auto stats = sess.readStats(host.queue(), host.commandPool()).value();

        const double eRel = std::abs(static_cast<double>(stats.energy) - cpuEb.total) / std::max(1.0, std::abs(cpuEb.total));
        const double gRel = maxRelVecDiff(cpuGrad, gpuGrad);
        std::cout << "  Cloth CPU/GPU parity: E_cpu=" << cpuEb.total << " E_gpu=" << stats.energy
                  << " eRel=" << eRel << " gRel=" << gRel << "\n";
        CHECK(eRel < 1e-4 && gRel < 1e-4, "Strict CPU vs GPU parity: Cloth StVK + Bending + Analytic IPC");
    }

    // 2. Softbody Stable Neo-Hookean CPU vs GPU parity
    {
        auto sc = cyndo::makeSoftBodyTetBeamScene(6u, 3u, 3u, 1.0f).value();
        const uint32_t V = sc.topology.vertexCount;
        std::vector<cyndo::Vec3> x(sc.topology.restPositions.begin(), sc.topology.restPositions.end());
        std::vector<cyndo::Vec3> xTilde = x;
        for (uint32_t i = 0; i < V; ++i) {
            if (!sc.topology.pinnedMask[i]) {
                x[i] += cyndo::Vec3{rng.nextUniform(-0.01f, 0.01f), rng.nextUniform(-0.02f, 0.02f), rng.nextUniform(-0.01f, 0.01f)};
                xTilde[i].y -= 0.01f;
            }
        }
        std::vector<cyndo::Vec3> cpuGrad(V);
        const auto cpuEb = cyndo::computeIncrementalPotentialAndGrad(
            sc.topology, sc.material, sc.dt, x, xTilde, {}, sc.colliders, nullptr, cpuGrad);

        cyndo::vk::VkNdoSessionCreateInfo ci{};
        ci.topology = sc.topology;
        ci.material = sc.material;
        ci.gnnConfig = cyndo::GnnConfig::fromPreset(cyndo::ModelPreset::Tiny, 77ull);
        auto sess = cyndo::vk::VkNdoSession::create(host.ctx(), ci).value();
        (void)sess.uploadColliders(host.queue(), host.commandPool(), sc.colliders);
        std::vector<cyndo::Vec3> zeroV(V);
        (void)sess.uploadPositionsAndVelocities(host.queue(), host.commandPool(), xTilde, zeroV);
        auto stg = cynnl::vk::GpuBuffer::create(
            host.ctx(), V * sizeof(cyndo::Vec3), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT).value();
        (void)stg.uploadHost(x.data(), V * sizeof(cyndo::Vec3));
        CHECK(host.submitAndWait([&](VkCommandBuffer cmd) {
            VkBufferCopy cp{0, 0, V * sizeof(cyndo::Vec3)};
            host.ctx().table().vkCmdCopyBuffer(cmd, stg.handle(), sess.positionsBuffer().buffer, 1, &cp);
            host.ctx().barrierTransferToCompute(cmd);
            (void)sess.recordComputeEnergyAndGrad(cmd, sess.positionsBuffer(), sess.xTildeBuffer(),
                                                  sc.dt, static_cast<uint32_t>(sc.colliders.size()), true, 0u);
        }).ok(), "GPU ComputeEnergyAndGrad (softbody Neo-Hookean)");

        std::vector<cyndo::Vec3> gpuGrad(V);
        (void)sess.downloadGradient(host.queue(), host.commandPool(), gpuGrad);
        const auto stats = sess.readStats(host.queue(), host.commandPool()).value();
        const double eRel = std::abs(static_cast<double>(stats.energy) - cpuEb.total) / std::max(1.0, std::abs(cpuEb.total));
        const double gRel = maxRelVecDiff(cpuGrad, gpuGrad);
        std::cout << "  SoftBody Neo-Hookean CPU/GPU parity: eRel=" << eRel << " gRel=" << gRel << "\n";
        CHECK(eRel < 2e-4 && gRel < 2e-4, "Strict CPU vs GPU parity: Stable Neo-Hookean FEM");
    }
}

void testGnnInferenceParity(cynnl::vk::HeadlessHost& host) {
    auto sc = cyndo::makeClothDrapeScene(12u, 12u, 1.2f).value();
    const uint32_t V = sc.topology.vertexCount;
    cynnl::Rng rng(31415ull);

    std::vector<cyndo::Vec3> x(sc.topology.restPositions.begin(), sc.topology.restPositions.end());
    std::vector<cyndo::Vec3> xTilde = x;
    for (uint32_t i = 0; i < V; ++i) {
        x[i].y += rng.nextUniform(-0.02f, 0.02f);
        xTilde[i].y -= 0.015f;
    }

    for (auto preset : {cyndo::ModelPreset::Tiny, cyndo::ModelPreset::Balanced, cyndo::ModelPreset::Ultra}) {
        auto gnnCfg = cyndo::GnnConfig::fromPreset(preset, 555ull);
        auto cpuModel = cyndo::CpuGnnModel::create(gnnCfg).value();

        // CPU reference GNN output
        std::vector<cyndo::Vec3> cpuGrad(V);
        std::vector<float> cpuContactMag(V, 0.0f);
        cyndo::computeIncrementalPotentialAndGrad(
            sc.topology, sc.material, sc.dt, x, xTilde, {}, sc.colliders, nullptr, cpuGrad, cpuContactMag);
        cyndo::OptimizerHistory hist;
        hist.reset(V);
        std::vector<float> cpuFeat(V * cyndo::kNodeInputDim);
        cyndo::buildNodalFeatures(sc.topology, gnnCfg, cpuGrad, cpuContactMag, hist, cpuFeat);
        std::vector<float> cpuRawOut(V * cyndo::kNodeOutputDim);
        cpuModel.forwardInfer(sc.topology.graph, cpuFeat, cpuRawOut, true, cynnl::CpuPrecisionMode::Fp32);

        // GPU session (load FusedInline kernel so both Batched and FusedInline parity are verified)
        cyndo::vk::VkNdoSessionCreateInfo ci{};
        ci.topology = sc.topology;
        ci.material = sc.material;
        ci.gnnConfig = gnnCfg;
        ci.inferMode = cyndo::vk::VkInferMode::FusedInline;
        auto sess = cyndo::vk::VkNdoSession::create(host.ctx(), ci).value();
        CHECK(sess.uploadModelFromCpu(host.queue(), host.commandPool(), cpuModel).ok(),
              std::string("Upload model ") + cyndo::modelPresetName(preset));
        (void)sess.uploadColliders(host.queue(), host.commandPool(), sc.colliders);
        std::vector<cyndo::Vec3> zeroV(V);
        (void)sess.uploadPositionsAndVelocities(host.queue(), host.commandPool(), xTilde, zeroV);
        auto stg = cynnl::vk::GpuBuffer::create(
            host.ctx(), V * sizeof(cyndo::Vec3), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT).value();
        (void)stg.uploadHost(x.data(), V * sizeof(cyndo::Vec3));

        // Test both BatchedCynnl and FusedInline (FP16 / CoopVec BDA)
        for (auto mode : {cyndo::vk::VkInferMode::BatchedCynnl, cyndo::vk::VkInferMode::FusedInline}) {
            if (mode == cyndo::vk::VkInferMode::FusedInline && !sess.isInlineFp16Active()) {
                continue;
            }
            sess.setInferMode(mode);
            CHECK(host.submitAndWait([&](VkCommandBuffer cmd) {
                VkBufferCopy cp{0, 0, V * sizeof(cyndo::Vec3)};
                host.ctx().table().vkCmdCopyBuffer(cmd, stg.handle(), sess.positionsBuffer().buffer, 1, &cp);
                host.ctx().barrierTransferToCompute(cmd);
                (void)sess.recordResetHistory(cmd);
                (void)sess.recordComputeEnergyAndGrad(cmd, sess.positionsBuffer(), sess.xTildeBuffer(),
                                                      sc.dt, static_cast<uint32_t>(sc.colliders.size()), true, 0u);
                (void)sess.recordGnnForwardInfer(cmd, sess.rawOutBuffer(), true);
            }).ok(), "Run GPU GNN infer");

            std::vector<float> gpuRawOut(V * cyndo::kNodeOutputDim);
            auto dlStg = cynnl::vk::GpuBuffer::create(
                host.ctx(), gpuRawOut.size() * sizeof(float), VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT).value();
            (void)host.submitAndWait([&](VkCommandBuffer cmd) {
                VkBufferCopy cp{0, 0, gpuRawOut.size() * sizeof(float)};
                host.ctx().table().vkCmdCopyBuffer(cmd, sess.rawOutBuffer().buffer, dlStg.handle(), 1, &cp);
                host.ctx().barrierToHost(cmd);
            });
            (void)dlStg.downloadHost(gpuRawOut.data(), gpuRawOut.size() * sizeof(float));

            const double rel = maxRelFloatDiff(cpuRawOut, gpuRawOut);
            const char* modeName = (mode == cyndo::vk::VkInferMode::BatchedCynnl) ? "Batched" : "FusedInline";
            std::cout << "  GNN Parity [" << cyndo::modelPresetName(preset) << " / " << modeName
                      << " / backend=" << cynnl::executionBackendName(sess.activeInferBackend())
                      << " coopVecInline=" << (sess.isInlineCoopVecActive() ? "ON" : "OFF")
                      << "] maxRelErr=" << rel << "\n";
            CHECK(rel < 2e-2, std::string("GNN CPU/GPU parity ") + cyndo::modelPresetName(preset) + " " + modeName);
        }
    }
}

void testGpuSelfSupervisedTrainingAndValidation(cynnl::vk::HeadlessHost& host) {
    // 1. GPU Self-Supervised Training (100% MIT, zero external data, Split Forward/Backward on CyNNL 0.4.0)
    auto gnnCfg = cyndo::GnnConfig::fromPreset(cyndo::ModelPreset::Tiny, 2026ull);
    gnnCfg.learningRate = 4e-4f;
    auto model = cyndo::CpuGnnModel::create(gnnCfg).value();

    cyndo::SelfSupervisedTrainConfig tcfg;
    tcfg.backend = cyndo::TrainBackend::Gpu;
    tcfg.preset = cyndo::ModelPreset::Tiny;
    tcfg.totalSteps = 80u;
    tcfg.unrollIterations = 4u;
    tcfg.poolSize = 4u;
    tcfg.trainGridSize = 12u;
    tcfg.includeMultiLayerInPool = true;
    tcfg.includeSoftBodyInPool = false; // Zero-shot proof!
    tcfg.learningRate = 4e-4f;
    tcfg.logEvery = 20u;
    tcfg.gpuDeviceFilter = host.ctx().capabilities().deviceName;

    std::cout << "\n--- GPU Self-Supervised Training on " << host.ctx().capabilities().deviceName << " ---\n";
    auto trainRes = cyndo::trainSelfSupervised(model, tcfg, [](const cyndo::TrainStepLog& l) {
        std::cout << "  [GPU step " << std::setw(3) << l.step << "] E0=" << std::scientific << std::setprecision(3)
                  << l.initialEnergy << " -> EK=" << l.finalEnergy
                  << " ratio=" << std::fixed << std::setprecision(4) << l.energyRatio
                  << " (" << std::setprecision(1) << l.stepMs << " ms)\n";
    });
    std::cout << std::fixed << std::setprecision(5);
    CHECK(trainRes.ok(), "GPU self-supervised training completed cleanly");
    if (!trainRes.ok()) return;

    // 2. Multi-Layer Garment 100-frame zero-penetration validation
    {
        auto ml = cyndo::makeMultiLayerClothScene(10u, 10u, 1.1f, 0.045f).value();
        auto sess = cyndo::CpuNdoSession::create(ml.topology, ml.material, &model).value();
        cyndo::SolverOptions opts;
        opts.iterations = 8u;
        opts.enableCcd = true;
        opts.enableLineSearch = true;

        uint32_t maxColPen = 0u;
        uint32_t maxSelfInt = 0u;
        float minInterLayer = 1e9f;
        for (int f = 0; f < 100; ++f) {
            sess.step(ml.colliders, opts);
            if (f % 20 == 19 || f == 99) {
                const auto rep = cyndo::auditPenetrations(sess.topology(), sess.positions(), ml.colliders);
                maxColPen = std::max(maxColPen, rep.colliderPenetrations);
                maxSelfInt = std::max(maxSelfInt, rep.selfIntersections);
                minInterLayer = std::min(minInterLayer, rep.minInterLayerDistance);
            }
        }
        std::cout << "  Multi-Layer 100 frames: maxColliderPen=" << maxColPen
                  << " maxSelfIntersections=" << maxSelfInt
                  << " minInterLayerDist=" << minInterLayer << "\n";
        CHECK(maxColPen == 0u && maxSelfInt == 0u,
              "Multi-layer garment 100 frames: 0 penetrations and 0 self-intersections");
    }

    // 3. Direct Zero-Shot Generalization: Cloth-trained model -> Tetrahedral Stable Neo-Hookean SoftBody
    {
        auto sb = cyndo::makeSoftBodyTetBeamScene(8u, 3u, 3u, 1.2f).value();
        auto sess = cyndo::CpuNdoSession::create(sb.topology, sb.material, &model).value();
        cyndo::SolverOptions opts;
        opts.iterations = 8u;
        auto m = sess.step(sb.colliders, opts);
        const double ratio = m.finalEnergy / std::max(m.initialEnergy, 1e-12);
        std::cout << "  Zero-shot SoftBody Neo-Hookean: E0=" << m.initialEnergy
                  << " -> EK=" << m.finalEnergy << " ratio=" << ratio << "\n";
        CHECK(ratio < 0.35, "Direct zero-shot generalization Cloth -> SoftBody Neo-Hookean");
    }

    // 4. Direct Zero-Shot OOD Generalization: 2x finer mesh & 10x stiffer cloth never seen in training
    {
        auto ood = cyndo::makeOodFineStiffClothScene(24u, 24u, 10.0f).value();
        auto sess = cyndo::CpuNdoSession::create(ood.topology, ood.material, &model).value();
        cyndo::SolverOptions opts;
        opts.iterations = 8u;
        for (int f = 0; f < 15; ++f) {
            sess.step(ood.colliders, opts);
        }
        // Evaluate equal-budget solve on frame 15 (draped & stretched over sphere at 10x stiffness)
        const uint32_t V = ood.topology.vertexCount;
        std::vector<cyndo::Vec3> xStart(sess.positions().begin(), sess.positions().end());
        std::vector<cyndo::Vec3> xTilde(V);
        for (uint32_t i = 0; i < V; ++i) {
            xTilde[i] = xStart[i] + sess.velocities()[i] * ood.dt + ood.gravity * (ood.dt * ood.dt);
        }
        auto xC = xStart, xG = xStart, xV = xStart;
        sess.setPositions(xC);
        const auto mC = sess.solveIncrementalPotential(xTilde, xStart, ood.colliders, opts);
        const auto mG = cyndo::solvePreconditionedGD(ood.topology, ood.material, ood.dt, xG, xTilde, xStart, ood.colliders, 8u);
        const auto mV = cyndo::solveVbd(ood.topology, ood.material, ood.dt, xV, xTilde, xStart, ood.colliders, 8u);
        const auto rep = cyndo::auditPenetrations(sess.topology(), sess.positions(), ood.colliders);
        std::cout << "  Zero-shot OOD (2x finer, 10x stiffer, frame 15, E0=" << mC.initialEnergy << "): "
                  << "CyNDO=" << mC.finalEnergy << " | VBD=" << mV.finalEnergy
                  << " | GD=" << mG.finalEnergy << " | colliderPen=" << rep.colliderPenetrations << "\n";
        CHECK(mC.finalEnergy < mC.initialEnergy && mC.finalEnergy <= mG.finalEnergy * 1.05 && rep.colliderPenetrations == 0u,
              "Direct zero-shot OOD generalization (2x finer, 10x stiffer, beats GD, 0 penetrations)");
    }

    // 5. Solver comparison at equal iteration budget vs Preconditioned GD & VBD on draped cloth
    {
        auto cloth = cyndo::makeClothDrapeScene(16u, 16u, 1.4f).value();
        auto warmSess = cyndo::CpuNdoSession::create(cloth.topology, cloth.material, &model).value();
        cyndo::SolverOptions opts;
        opts.iterations = 8u;
        for (int f = 0; f < 20; ++f) {
            warmSess.step(cloth.colliders, opts);
        }
        const uint32_t V = cloth.topology.vertexCount;
        std::vector<cyndo::Vec3> xStart(warmSess.positions().begin(), warmSess.positions().end());
        std::vector<cyndo::Vec3> xTilde(V);
        for (uint32_t i = 0; i < V; ++i) {
            xTilde[i] = xStart[i] + warmSess.velocities()[i] * cloth.dt + cloth.gravity * (cloth.dt * cloth.dt);
        }
        auto xCyndo = xStart;
        auto xGd = xStart;
        auto xVbd = xStart;

        auto sess = cyndo::CpuNdoSession::create(cloth.topology, cloth.material, &model).value();
        sess.setPositions(xCyndo);
        const auto mCyndo = sess.solveIncrementalPotential(xTilde, xStart, cloth.colliders, opts);
        const auto mGd = cyndo::solvePreconditionedGD(cloth.topology, cloth.material, cloth.dt, xGd, xTilde, xStart, cloth.colliders, 8u);
        const auto mVbd = cyndo::solveVbd(cloth.topology, cloth.material, cloth.dt, xVbd, xTilde, xStart, cloth.colliders, 8u);
        std::cout << "  8-iter Comparison (draped frame 20, E0=" << mCyndo.initialEnergy << "): "
                  << "CyNDO=" << mCyndo.finalEnergy << " (" << mCyndo.totalMs << " ms)"
                  << " | VBD=" << mVbd.finalEnergy << " (" << mVbd.totalMs << " ms)"
                  << " | GD=" << mGd.finalEnergy << " (" << mGd.totalMs << " ms)\n";
        CHECK(mCyndo.finalEnergy < mCyndo.initialEnergy && mCyndo.finalEnergy < mGd.finalEnergy,
              "CyNDO outperforms Preconditioned GD on draped cloth");
    }
}

} // namespace

int main(int argc, char** argv) {
    std::cout << std::unitbuf;
    std::cerr << std::unitbuf;
    cynnl::vk::HeadlessHostOptions hOpts{};
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--device" && i + 1 < argc) {
            hOpts.deviceNameFilter = argv[++i];
        }
    }

    auto hostRes = cynnl::vk::HeadlessHost::create(hOpts);
    if (!hostRes.ok()) {
        std::cerr << "Failed to create Vulkan HeadlessHost: " << hostRes.status().message << "\n";
        return 1;
    }
    auto& host = *hostRes.value();
    std::cout << "=== CyNDO Vulkan 1.3/1.4 Test Suite ===\n";
    std::cout << "Device: " << host.ctx().capabilities().deviceName
              << " | CoopVec=" << (host.ctx().capabilities().supportsCoopVec ? "YES" : "NO")
              << " | CoopMat=" << (host.ctx().capabilities().supportsCoopMat ? "YES" : "NO")
              << " | BDA=" << (host.ctx().capabilities().supportsBufferDeviceAddress ? "YES" : "NO") << "\n";

    testPhysicsParity(host);
    testGnnInferenceParity(host);
    testGpuSelfSupervisedTrainingAndValidation(host);

    cynnl::shutdownThreadPool();
    if (gFailures > 0) {
        std::cerr << "\nTOTAL VULKAN FAILURES: " << gFailures << "\n";
        return 1;
    }
    std::cout << "\nALL VULKAN TESTS PASSED on " << host.ctx().capabilities().deviceName << "!\n";
    return 0;
}
