// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#include "cyndo/core/baselines.hpp"
#include "cyndo/core/ccd.hpp"
#include "cyndo/core/energies.hpp"
#include "cyndo/core/gnn.hpp"
#include "cyndo/core/grad_check.hpp"
#include "cyndo/core/scenes.hpp"
#include "cyndo/core/serializer.hpp"
#include "cyndo/core/session.hpp"
#include "cyndo/train/trainer.hpp"

#include "cynnl/core/executor.hpp"
#include "cynnl/core/host_allocator.hpp"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <iostream>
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

void testSerializerAndCrc32() {
    for (auto preset : {cyndo::ModelPreset::Tiny, cyndo::ModelPreset::Balanced, cyndo::ModelPreset::Ultra}) {
        auto cfg = cyndo::GnnConfig::fromPreset(preset, 777ull);
        auto mRes = cyndo::CpuGnnModel::create(cfg);
        CHECK(mRes.ok(), std::string("Create preset ") + cyndo::modelPresetName(preset));
        if (!mRes.ok()) continue;

        auto bytesRes = cyndo::serializeModel(mRes.value());
        CHECK(bytesRes.ok(), std::string("Serialize .cyndo ") + cyndo::modelPresetName(preset));
        auto bytes = std::move(bytesRes.value());

        auto loadRes = cyndo::deserializeModel(bytes);
        CHECK(loadRes.ok(), std::string("Deserialize .cyndo ") + cyndo::modelPresetName(preset));
        if (loadRes.ok()) {
            CHECK(loadRes.value().totalParameterCount() == mRes.value().totalParameterCount(),
                  "Round-trip parameter count match");
        }

        // Flip 1 bit in payload -> must reject with ChecksumMismatch
        auto corrupted = bytes;
        corrupted[corrupted.size() / 2] ^= 0x01u;
        auto badRes = cyndo::deserializeModel(corrupted);
        CHECK(!badRes.ok() && badRes.status().code == cyndo::StatusCode::ChecksumMismatch,
              "CRC32 detects payload corruption");

        // Flip 1 bit in header -> must reject with ChecksumMismatch
        auto badHdr = bytes;
        badHdr[12] ^= 0x80u;
        auto badHdrRes = cyndo::deserializeModel(badHdr);
        CHECK(!badHdrRes.ok() && badHdrRes.status().code == cyndo::StatusCode::ChecksumMismatch,
              "CRC32 detects header corruption");
    }
}

void testAllEnergyGradients() {
    cynnl::Rng rng(42ull);

    // 1. Cloth membrane + bending + inertia + analytic colliders (plane, sphere, capsule) + friction
    {
        auto scRes = cyndo::makeClothDrapeScene(4u, 4u, 0.8f, 1.0f);
        CHECK(scRes.ok(), "Build 4x4 cloth scene for grad check");
        auto& sc = scRes.value();
        const uint32_t V = sc.topology.vertexCount;

        std::vector<cyndo::Vec3> x(sc.topology.restPositions.begin(), sc.topology.restPositions.end());
        std::vector<cyndo::Vec3> xTilde = x;
        std::vector<cyndo::Vec3> xPrev = x;
        for (uint32_t i = 0; i < V; ++i) {
            x[i] += cyndo::Vec3{rng.nextUniform(-0.02f, 0.02f), rng.nextUniform(-0.02f, 0.02f), rng.nextUniform(-0.02f, 0.02f)};
            xTilde[i] += cyndo::Vec3{rng.nextUniform(-0.01f, 0.01f), -0.015f, rng.nextUniform(-0.01f, 0.01f)};
            xPrev[i] += cyndo::Vec3{rng.nextUniform(-0.005f, 0.005f), 0.004f, rng.nextUniform(-0.005f, 0.005f)};
        }

        // Place plane, sphere, and capsule strictly below all vertices (0 < d < dHat, never penetrating)
        std::vector<cyndo::AnalyticCollider> cols = {
            cyndo::AnalyticCollider::makePlane({0.0f, 1.0f, 0.0f}, 0.70f, 0.25f),
            cyndo::AnalyticCollider::makeSphere({0.0f, 0.45f, 0.0f}, 0.25f, 0.25f),
            cyndo::AnalyticCollider::makeCapsule({-0.2f, 0.47f, -0.1f}, {0.2f, 0.47f, 0.1f}, 0.23f, 0.25f)
        };
        sc.material.dHat = 0.08f;
        sc.material.ipcStiffness = 200.0f;
        sc.material.enableFriction = true;
        sc.material.enableSelfContact = false;

        auto rep = cyndo::checkEnergyGradients(sc.topology, sc.material, 1.0f / 60.0f, x, xTilde, xPrev, cols, nullptr, 1e-4, 2e-2);
        std::cout << "  " << rep.summary << "\n";
        CHECK(rep.passed, "Finite-diff check: Inertia + StVK Membrane + Bending + Analytic IPC + Friction");
    }

    // 2. Stable Neo-Hookean tetrahedral softbody (including near-inverted deformation!)
    {
        auto scRes = cyndo::makeSoftBodyTetBeamScene(3u, 2u, 2u, 0.6f, 12000.0f, 0.35f);
        CHECK(scRes.ok(), "Build 3x2x2 tet beam for grad check");
        auto& sc = scRes.value();
        const uint32_t V = sc.topology.vertexCount;
        std::vector<cyndo::Vec3> x(sc.topology.restPositions.begin(), sc.topology.restPositions.end());
        std::vector<cyndo::Vec3> xTilde = x;
        for (uint32_t i = 0; i < V; ++i) {
            x[i] += cyndo::Vec3{rng.nextUniform(-0.03f, 0.03f), rng.nextUniform(-0.03f, 0.03f), rng.nextUniform(-0.03f, 0.03f)};
            xTilde[i] += cyndo::Vec3{0.0f, -0.02f, 0.0f};
        }
        auto rep = cyndo::checkEnergyGradients(sc.topology, sc.material, 1.0f / 60.0f, x, xTilde, {}, {}, nullptr, 1e-4, 2e-2);
        std::cout << "  " << rep.summary << "\n";
        CHECK(rep.passed, "Finite-diff check: Stable Neo-Hookean FEM");
    }

    // 3. Self-contact VF + EE IPC barrier gradient check (2 stacked triangles)
    {
        auto scRes = cyndo::makeMultiLayerClothScene(3u, 3u, 0.6f, 0.025f);
        CHECK(scRes.ok(), "Build 2-layer 3x3 cloth for IPC VF+EE grad check");
        auto& sc = scRes.value();
        const uint32_t V = sc.topology.vertexCount;
        std::vector<cyndo::Vec3> x(sc.topology.restPositions.begin(), sc.topology.restPositions.end());
        for (uint32_t i = 0; i < V; ++i) {
            x[i] += cyndo::Vec3{rng.nextUniform(-0.003f, 0.003f), rng.nextUniform(-0.002f, 0.002f), rng.nextUniform(-0.003f, 0.003f)};
        }
        sc.material.dHat = 0.045f;
        sc.material.ipcStiffness = 50.0f;
        sc.material.enableSelfContact = true;
        sc.material.enableEdgeEdgeContact = true;

        cyndo::SpatialHashBroadphase bp;
        cyndo::BroadphaseContacts contacts;
        bp.buildAndQuery(sc.topology, x, sc.material.dHat * 1.5f, contacts, true);
        CHECK(!contacts.vfPairs.empty() && !contacts.eePairs.empty(), "Spatial hash found VF & EE self-contact pairs");

        auto rep = cyndo::checkEnergyGradients(sc.topology, sc.material, 1.0f / 60.0f, x, x, {}, {}, &contacts, 1e-4, 3e-2);
        std::cout << "  " << rep.summary << "\n";
        CHECK(rep.passed, "Finite-diff check: Self-Contact VF + EE IPC Barrier");
    }
}

void testGnnAndGraphAggregateBackward() {
    auto scRes = cyndo::makeClothDrapeScene(4u, 4u, 0.8f);
    CHECK(scRes.ok(), "Build 4x4 mesh for GNN grad check");
    const auto& graph = scRes.value().topology.graph;

    auto aggRep = cyndo::checkGraphAggregateBackward(graph, cyndo::kNodeLatentDim, 1e-4, 1e-2);
    std::cout << "  " << aggRep.summary << "\n";
    CHECK(aggRep.passed, "Finite-diff check: GraphNeighborAggregate backward (mean + max CSR)");

    auto cfg = cyndo::GnnConfig::fromPreset(cyndo::ModelPreset::Tiny, 99ull);
    auto modelRes = cyndo::CpuGnnModel::create(cfg);
    CHECK(modelRes.ok(), "Create Tiny GNN model for full backward grad check");
    auto gnnRep = cyndo::checkGnnModelBackward(graph, modelRes.value(), 1e-3, 3e-2);
    std::cout << "  " << gnnRep.summary << "\n";
    CHECK(gnnRep.passed, "Finite-diff check: End-to-end CpuGnnModel backward");
}

void testStrictCcdZeroPenetration() {
    // High-speed frontal impact against plane, sphere, capsule, and moving triangle
    const auto plane = cyndo::AnalyticCollider::makePlane({0.0f, 1.0f, 0.0f}, 0.0f);
    const auto sphere = cyndo::AnalyticCollider::makeSphere({0.0f, 0.0f, 0.0f}, 0.5f);
    const auto capsule = cyndo::AnalyticCollider::makeCapsule({-1.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, 0.3f);

    const float tPlane = cyndo::ccdPointAnalyticCollider(plane, {0.0f, 0.1f, 0.0f}, {0.0f, -5.0f, 0.0f});
    CHECK(tPlane > 0.0f && tPlane < 0.025f && (0.1f - 5.0f * tPlane * 0.8f) > 0.0f,
          "CCD prevents fast plane tunneling");

    const float tSphere = cyndo::ccdPointAnalyticCollider(sphere, {0.0f, 0.6f, 0.0f}, {0.0f, -4.0f, 0.0f});
    const cyndo::Vec3 pSphere = cyndo::Vec3{0.0f, 0.6f, 0.0f} + cyndo::Vec3{0.0f, -4.0f, 0.0f} * (tSphere * 0.8f);
    CHECK(cyndo::evaluateCollider(sphere, pSphere).distance > 0.0f, "CCD prevents fast sphere tunneling");

    const float tCap = cyndo::ccdPointAnalyticCollider(capsule, {0.0f, 0.4f, 0.0f}, {0.0f, -3.0f, 0.0f});
    const cyndo::Vec3 pCap = cyndo::Vec3{0.0f, 0.4f, 0.0f} + cyndo::Vec3{0.0f, -3.0f, 0.0f} * (tCap * 0.8f);
    CHECK(cyndo::evaluateCollider(capsule, pCap).distance > 0.0f, "CCD prevents fast capsule tunneling");

    // Fast frontal vertex-triangle collision
    const float tVf = cyndo::ccdVertexTriangle(
        {0.2f, 0.1f, 0.2f}, {0.0f, -2.0f, 0.0f},
        {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f},
        {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f});
    CHECK(tVf > 0.0f && tVf < 0.06f && (0.1f - 2.0f * tVf * 0.8f) > 0.0f,
          "CCD prevents fast vertex-triangle tunneling");
}

void testCpuSelfSupervisedTrainingAndZeroPenetration() {
    auto cfg = cyndo::GnnConfig::fromPreset(cyndo::ModelPreset::Tiny, 2026ull);
    cfg.learningRate = 3e-3f;
    auto modelRes = cyndo::CpuGnnModel::create(cfg);
    CHECK(modelRes.ok(), "Create Tiny model for CPU self-supervised training");
    auto model = std::move(modelRes.value());

    cyndo::SelfSupervisedTrainConfig tcfg;
    tcfg.backend = cyndo::TrainBackend::Cpu;
    tcfg.preset = cyndo::ModelPreset::Tiny;
    tcfg.totalSteps = 40u;
    tcfg.unrollIterations = 4u;
    tcfg.poolSize = 3u;
    tcfg.trainGridSize = 8u;
    tcfg.includeMultiLayerInPool = true;
    tcfg.includeSoftBodyInPool = false;
    tcfg.learningRate = 3e-3f;
    tcfg.logEvery = 10u;

    auto trainRes = cyndo::trainSelfSupervisedCpu(model, tcfg, [](const cyndo::TrainStepLog& l) {
        std::cout << "  [CPU train step " << l.step << "] E0=" << l.initialEnergy
                  << " -> EK=" << l.finalEnergy << " ratio=" << l.energyRatio << "\n";
    });
    CHECK(trainRes.ok(), "CPU self-supervised training succeeded");

    // Verify E(X^K) << E(X^0) on cloth drape + multi-layer + zero-shot softbody!
    auto clothSc = cyndo::makeClothDrapeScene(10u, 10u, 1.2f).value();
    auto sess = cyndo::CpuNdoSession::create(clothSc.topology, clothSc.material, &model).value();
    cyndo::SolverOptions opts;
    opts.iterations = 8u;
    opts.enableCcd = true;
    opts.enableLineSearch = true;

    double lastRatio = 1.0;
    for (int f = 0; f < 10; ++f) {
        auto m = sess.step(clothSc.colliders, opts);
        if (m.initialEnergy > 1e-12) {
            lastRatio = m.finalEnergy / m.initialEnergy;
        }
    }
    const auto auditCloth = cyndo::auditPenetrations(sess.topology(), sess.positions(), clothSc.colliders);
    std::cout << "  Cloth drape 10 frames: final E(K)/E(0)=" << lastRatio
              << " colliderPen=" << auditCloth.colliderPenetrations << "\n";
    CHECK(lastRatio < 0.25, "CPU CyNDO drives E(X^K) << E(X^0) on cloth");
    CHECK(auditCloth.colliderPenetrations == 0u, "Zero collider penetrations on cloth drape");

    // Multi-layer garment zero inter-layer penetration test
    auto mlSc = cyndo::makeMultiLayerClothScene(8u, 8u, 1.0f, 0.04f).value();
    auto mlSess = cyndo::CpuNdoSession::create(mlSc.topology, mlSc.material, &model).value();
    for (int f = 0; f < 12; ++f) {
        mlSess.step(mlSc.colliders, opts);
    }
    const auto auditMl = cyndo::auditPenetrations(mlSess.topology(), mlSess.positions(), mlSc.colliders);
    std::cout << "  Multi-layer 12 frames: colliderPen=" << auditMl.colliderPenetrations
              << " selfIntersections=" << auditMl.selfIntersections
              << " minInterLayerDist=" << auditMl.minInterLayerDistance << "\n";
    CHECK(auditMl.colliderPenetrations == 0u && auditMl.selfIntersections == 0u,
          "Zero penetrations and zero self-intersections on multi-layer cloth");

    // Zero-shot Cloth -> SoftBody Neo-Hookean generalization!
    auto sbSc = cyndo::makeSoftBodyTetBeamScene(6u, 3u, 3u, 1.0f).value();
    auto sbSess = cyndo::CpuNdoSession::create(sbSc.topology, sbSc.material, &model).value();
    auto sbM = sbSess.step(sbSc.colliders, opts);
    const double sbRatio = sbM.finalEnergy / std::max(sbM.initialEnergy, 1e-12);
    std::cout << "  Zero-shot SoftBody Neo-Hookean: E0=" << sbM.initialEnergy
              << " -> EK=" << sbM.finalEnergy << " ratio=" << sbRatio << "\n";
    CHECK(sbRatio < 0.5, "Zero-shot Cloth -> SoftBody Neo-Hookean energy decrease");
}

void testHostAllocatorAndParallelExecutor() {
    struct CountingExecutor final : public cynnl::IParallelExecutor {
        std::atomic<uint32_t> calls{0};
        void run(uint32_t taskCount, TaskFn task, void* context) override {
            calls.fetch_add(1u, std::memory_order_relaxed);
            for (uint32_t t = 0; t < taskCount; ++t) {
                task(context, t);
            }
        }
        uint32_t concurrency() const noexcept override { return 4u; }
    };

    CountingExecutor exec;
    cynnl::setParallelExecutor(&exec);
    auto sc = cyndo::makeClothDrapeScene(32u, 32u, 1.2f).value();
    auto cfg = cyndo::GnnConfig::fromPreset(cyndo::ModelPreset::Tiny, 7ull);
    auto model = cyndo::CpuGnnModel::create(cfg).value();
    auto sess = cyndo::CpuNdoSession::create(sc.topology, sc.material, &model).value();
    cyndo::SolverOptions opts;
    opts.iterations = 2u;
    sess.step(sc.colliders, opts);
    cynnl::setParallelExecutor(nullptr);
    CHECK(exec.calls.load() > 0u, "IParallelExecutor host hook invoked by CyNDO + CyNNL");
}

} // namespace

int main() {
    std::cout << "=== CyNDO CPU Headless Test Suite ===\n";
    testSerializerAndCrc32();
    testAllEnergyGradients();
    testGnnAndGraphAggregateBackward();
    testStrictCcdZeroPenetration();
    testCpuSelfSupervisedTrainingAndZeroPenetration();
    testHostAllocatorAndParallelExecutor();

    cynnl::shutdownThreadPool();
    if (gFailures > 0) {
        std::cerr << "\nTOTAL FAILURES: " << gFailures << "\n";
        return 1;
    }
    std::cout << "\nALL CPU TESTS PASSED!\n";
    return 0;
}
