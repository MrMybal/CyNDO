// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#include "cyndo/core/baselines.hpp"
#include "cyndo/core/ccd.hpp"
#include "cyndo/core/gnn.hpp"
#include "cyndo/core/scenes.hpp"
#include "cyndo/core/serializer.hpp"
#include "cyndo/core/session.hpp"
#include "cyndo/train/trainer.hpp"

#if CYNDO_HAS_VULKAN
#include "cyndo/vk/session.hpp"
#include "cynnl/vk/headless_host.hpp"
#include "cynnl/vk/profiler.hpp"
#endif

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

void printUsage() {
    std::cout << "Usage: cyndo-bench [options]\n"
              << "  --device SUBSTR        Vulkan device substring (e.g. 'RTX 3090' or 'AMD')\n"
              << "  --model PATH           Pre-trained .cyndo model (optional)\n"
              << "  --dump-meshes DIR      Export comparative .obj meshes and .csv convergence curves\n"
              << "  --train-steps N        Steps to train if --model not given (default: 150)\n"
              << "  --cpu-only             Run CPU benchmarks only\n";
}

} // namespace

int main(int argc, char** argv) {
    std::cout << std::unitbuf;
    std::cerr << std::unitbuf;
    std::string deviceFilter;
    std::string modelPath;
    std::string dumpDir;
    uint32_t trainSteps = 150u;
    bool cpuOnly = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto nextVal = [&]() -> std::string {
            if (i + 1 >= argc) { std::exit(2); }
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") { printUsage(); return 0; }
        else if (arg == "--device") deviceFilter = nextVal();
        else if (arg == "--model") modelPath = nextVal();
        else if (arg == "--dump-meshes") dumpDir = nextVal();
        else if (arg == "--train-steps") trainSteps = static_cast<uint32_t>(std::stoul(nextVal()));
        else if (arg == "--cpu-only") cpuOnly = true;
    }

    // Load or self-supervised train a Balanced model (for quality/OBJ/convergence benchmarks)
    cyndo::CpuGnnModel model;
    if (!modelPath.empty()) {
        auto mRes = cyndo::loadModelFromFile(modelPath);
        if (!mRes.ok()) {
            std::cerr << "Failed to load model " << modelPath << ": " << mRes.status().message << "\n";
            return 1;
        }
        model = std::move(mRes.value());
        std::cout << "Loaded model: " << modelPath << " (" << model.totalParameterCount() << " params)\n";
    } else {
        auto cfg = cyndo::GnnConfig::fromPreset(cyndo::ModelPreset::Balanced, 2026ull);
        cfg.learningRate = 2e-3f;
        model = cyndo::CpuGnnModel::create(cfg).value();
        if (trainSteps > 0u) {
            cyndo::SelfSupervisedTrainConfig tcfg;
            tcfg.backend = cpuOnly ? cyndo::TrainBackend::Cpu : cyndo::TrainBackend::Auto;
            tcfg.preset = cyndo::ModelPreset::Balanced;
            tcfg.totalSteps = trainSteps;
            tcfg.unrollIterations = 5u;
            tcfg.trainGridSize = 14u;
            tcfg.gpuDeviceFilter = deviceFilter;
            tcfg.logEvery = std::max(1u, trainSteps / 5u);
            std::cout << "Self-supervised training Balanced model (" << trainSteps << " steps)...\n";
            auto tr = cyndo::trainSelfSupervised(model, tcfg, [](const cyndo::TrainStepLog& l) {
                std::cout << "  step " << l.step << " ratio=" << std::fixed << std::setprecision(4)
                          << l.energyRatio << " (" << std::setprecision(1) << l.stepMs << " ms)\n";
            });
            if (!tr.ok()) {
                std::cerr << "Training failed: " << tr.status().message << "\n";
                return 1;
            }
            if (!dumpDir.empty()) {
                std::filesystem::create_directories(dumpDir);
                (void)cyndo::saveModelToFile(model, std::filesystem::path(dumpDir) / "cyndo_balanced_mit.cyndo");
            }
        }
    }

    // -----------------------------------------------------------------------
    // 1. Convergence Curves & OBJ Mesh Dumps (Multi-layer cloth, VBD same time, SoftBody Neo-Hookean)
    // -----------------------------------------------------------------------
    if (!dumpDir.empty()) {
        std::filesystem::create_directories(dumpDir);
        const std::filesystem::path outBase(dumpDir);

        // 1a. Multi-Layer Garment (2 stacked 20x20 sheets, 800 verts) — 60 frames
        std::cout << "\nRunning Multi-Layer Garment (CyNDO vs VBD vs GD) + exporting OBJs & CSV...\n";
        auto ml = cyndo::makeMultiLayerClothScene(20u, 20u, 1.2f, 0.045f).value();
        auto cyndoSess = cyndo::CpuNdoSession::create(ml.topology, ml.material, &model).value();
        cyndo::SolverOptions opts;
        opts.iterations = 8u;
        opts.enableCcd = true;
        opts.enableLineSearch = true;

        for (int f = 0; f < 60; ++f) {
            cyndoSess.step(ml.colliders, opts);
        }
        const auto mlAudit = cyndo::auditPenetrations(cyndoSess.topology(), cyndoSess.positions(), ml.colliders);
        std::cout << "  Multi-Layer CyNDO 60 frames: colliderPen=" << mlAudit.colliderPenetrations
                  << " selfIntersections=" << mlAudit.selfIntersections
                  << " minInterLayerDist=" << mlAudit.minInterLayerDistance << "\n";
        (void)cyndo::exportMeshObj(outBase / "cloth_multilayer_cyndo.obj",
                                   cyndoSess.topology(), cyndoSess.positions(), cyndoSess.normals());

        // Compare VBD on the exact same multi-layer scene (same iteration budget & wall-time budget)
        std::vector<cyndo::Vec3> vbdX(ml.topology.restPositions.begin(), ml.topology.restPositions.end());
        std::vector<cyndo::Vec3> vbdV(ml.topology.vertexCount, cyndo::Vec3{});
        for (int f = 0; f < 60; ++f) {
            std::vector<cyndo::Vec3> xPrev = vbdX;
            std::vector<cyndo::Vec3> xTilde(ml.topology.vertexCount);
            for (uint32_t i = 0; i < ml.topology.vertexCount; ++i) {
                xTilde[i] = vbdX[i] + vbdV[i] * ml.dt + ml.gravity * (ml.dt * ml.dt);
            }
            cyndo::solveVbd(ml.topology, ml.material, ml.dt, vbdX, xTilde, xPrev, ml.colliders, 4u, true);
            for (uint32_t i = 0; i < ml.topology.vertexCount; ++i) {
                vbdV[i] = (vbdX[i] - xPrev[i]) * ((1.0f / ml.dt) * 0.995f);
            }
        }
        (void)cyndo::exportMeshObj(outBase / "cloth_vbd_same_time.obj", ml.topology, vbdX);

        // 1b. Zero-Shot SoftBody Tetrahedral Neo-Hookean Beam (45 frames)
        auto sb = cyndo::makeSoftBodyTetBeamScene(12u, 4u, 4u, 1.2f).value();
        auto sbSess = cyndo::CpuNdoSession::create(sb.topology, sb.material, &model).value();
        for (int f = 0; f < 45; ++f) {
            sbSess.step(sb.colliders, opts);
        }
        (void)cyndo::exportMeshObj(outBase / "softbody_tet_cyndo.obj",
                                   sbSess.topology(), sbSess.positions(), sbSess.normals());

        // 1c. Per-iteration & per-ms convergence CSV (Cloth 32x32, 16 iters: CyNDO vs VBD vs L-BFGS vs GD)
        auto convSc = cyndo::makeClothDrapeScene(32u, 32u, 1.5f).value();
        const uint32_t V = convSc.topology.vertexCount;
        std::vector<cyndo::Vec3> x0(convSc.topology.restPositions.begin(), convSc.topology.restPositions.end());
        std::vector<cyndo::Vec3> xTilde = x0;
        for (uint32_t i = 0; i < V; ++i) {
            xTilde[i].y -= 0.015f;
            x0[i].y -= 0.005f;
        }
        auto xC = x0, xV = x0, xG = x0, xL = x0;
        auto cSess = cyndo::CpuNdoSession::create(convSc.topology, convSc.material, &model).value();
        cSess.setPositions(xC);
        cyndo::SolverOptions cOpts = opts;
        cOpts.iterations = 16u;
        const auto mC = cSess.solveIncrementalPotential(xTilde, x0, convSc.colliders, cOpts);
        const auto mV = cyndo::solveVbd(convSc.topology, convSc.material, convSc.dt, xV, xTilde, x0, convSc.colliders, 16u);
        const auto mG = cyndo::solvePreconditionedGD(convSc.topology, convSc.material, convSc.dt, xG, xTilde, x0, convSc.colliders, 16u);
        const auto mL = cyndo::solveLbfgs(convSc.topology, convSc.material, convSc.dt, xL, xTilde, x0, convSc.colliders, 16u);

        std::ofstream csv(outBase / "convergence_curves.csv", std::ios::trunc);
        csv << "iter,cyndo_energy,cyndo_ms,vbd_energy,vbd_ms,gd_energy,gd_ms,lbfgs_energy,lbfgs_ms\n";
        csv << "0," << mC.initialEnergy << ",0," << mV.initialEnergy << ",0,"
            << mG.initialEnergy << ",0," << mL.initialEnergy << ",0\n";
        for (uint32_t k = 0; k < 16u; ++k) {
            csv << (k + 1u) << ","
                << mC.energyPerIter[k] << "," << mC.msPerIter[k] << ","
                << mV.trace[k].energy << "," << mV.trace[k].elapsedMs << ","
                << mG.trace[k].energy << "," << mG.trace[k].elapsedMs << ","
                << mL.trace[k].energy << "," << mL.trace[k].elapsedMs << "\n";
        }
        std::cout << "  Exported OBJs and convergence_curves.csv to " << dumpDir << "\n";
    }

    // -----------------------------------------------------------------------
    // 2. Vulkan GPU Timestamp Benchmarks (4k, 16k, 50k vertices x K=4, 8, 16 x Tiny/Balanced/Ultra)
    // -----------------------------------------------------------------------
#if CYNDO_HAS_VULKAN
    if (!cpuOnly) {
        cynnl::vk::HeadlessHostOptions hOpts{};
        hOpts.deviceNameFilter = deviceFilter;
        auto hostRes = cynnl::vk::HeadlessHost::create(hOpts);
        if (!hostRes.ok()) {
            std::cerr << "Vulkan benchmark skipped: " << hostRes.status().message << "\n";
            return 0;
        }
        auto& host = *hostRes.value();
        const auto& caps = host.ctx().capabilities();
        std::cout << "\n=== CyNDO Vulkan GPU Benchmark: " << caps.deviceName << " ===\n";
        std::cout << "CoopVec=" << (caps.supportsCoopVec ? "YES" : "NO")
                  << " | CoopMat=" << (caps.supportsCoopMat ? "YES" : "NO")
                  << " | BDA=" << (caps.supportsBufferDeviceAddress ? "YES" : "NO") << "\n\n";

        auto prof = cynnl::vk::VkTimestampProfiler::create(host.ctx(), 64u).value();

        std::ofstream gpuCsv;
        if (!dumpDir.empty()) {
            std::string devTag = caps.deviceName;
            for (char& ch : devTag) {
                if (!std::isalnum(static_cast<unsigned char>(ch))) ch = '_';
            }
            gpuCsv.open(std::filesystem::path(dumpDir) / ("gpu_timings_" + devTag + ".csv"), std::ios::trunc);
            gpuCsv << "device,preset,backend,inline_coopvec,vertices,iterations,ms_per_frame,ms_per_iter,fps_equiv\n";
        }

        const std::vector<std::pair<uint32_t, const char*>> gridSizes = {
            {64u, "4k"},
            {128u, "16k"},
            {224u, "50k"}
        };
        const std::vector<uint32_t> iterCounts = {4u, 8u, 16u};

        std::cout << std::left << std::setw(10) << "Preset"
                  << std::setw(8) << "Mesh"
                  << std::setw(8) << "Verts"
                  << std::setw(6) << "K"
                  << std::setw(12) << "Backend"
                  << std::setw(12) << "ms/frame"
                  << std::setw(12) << "ms/iter"
                  << std::setw(10) << "FPS" << "\n";
        std::cout << std::string(78, '-') << "\n";

        for (auto preset : {cyndo::ModelPreset::Tiny, cyndo::ModelPreset::Balanced, cyndo::ModelPreset::Ultra}) {
            auto gnnCfg = cyndo::GnnConfig::fromPreset(preset, 2026ull);
            auto benchModel = cyndo::CpuGnnModel::create(gnnCfg).value();

            for (const auto& [gridN, label] : gridSizes) {
                auto sc = cyndo::makeClothDrapeScene(gridN, gridN, 1.6f).value();
                cyndo::vk::VkNdoSessionCreateInfo ci{};
                ci.topology = sc.topology;
                ci.material = sc.material;
                ci.gnnConfig = gnnCfg;
                ci.enableTraining = false;
                ci.inferMode = cyndo::vk::VkInferMode::Auto;

                auto sessRes = cyndo::vk::VkNdoSession::create(host.ctx(), ci);
                if (!sessRes.ok()) {
                    std::cerr << "Session failed for " << label << ": " << sessRes.status().message << "\n";
                    continue;
                }
                auto& sess = sessRes.value();
                (void)sess.uploadModelFromCpu(host.queue(), host.commandPool(), benchModel);
                (void)sess.uploadColliders(host.queue(), host.commandPool(), sc.colliders);

                for (uint32_t K : iterCounts) {
                    cyndo::SolverOptions opts;
                    opts.iterations = K;
                    opts.enableCcd = true;

                    // Warmup 2 frames
                    for (int w = 0; w < 2; ++w) {
                        (void)host.submitAndWait([&](VkCommandBuffer cmd) {
                            (void)sess.recordStep(cmd, static_cast<uint32_t>(sc.colliders.size()), opts);
                        });
                    }

                    // Measure 5 frames via hardware Vulkan timestamps
                    constexpr int kRuns = 5;
                    double totalMs = 0.0;
                    for (int r = 0; r < kRuns; ++r) {
                        (void)host.submitAndWait([&](VkCommandBuffer cmd) {
                            prof.reset(cmd, 2u);
                            prof.writeTimestamp(cmd, 0u, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT);
                            (void)sess.recordStep(cmd, static_cast<uint32_t>(sc.colliders.size()), opts);
                            prof.writeTimestamp(cmd, 1u, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT);
                        });
                        auto ticks = prof.readResults(2u);
                        if (ticks.ok()) {
                            totalMs += prof.ticksToMs(ticks.value()[0], ticks.value()[1]);
                        }
                    }
                    const double msFrame = totalMs / static_cast<double>(kRuns);
                    const double msIter = msFrame / static_cast<double>(K);
                    const double fps = (msFrame > 1e-6) ? (1000.0 / msFrame) : 0.0;
                    const std::string beStr = std::string(cynnl::executionBackendName(sess.activeInferBackend())) +
                                              (sess.isInlineCoopVecActive() ? "+CV" : "");

                    std::cout << std::left << std::setw(10) << cyndo::modelPresetName(preset)
                              << std::setw(8) << label
                              << std::setw(8) << sc.topology.vertexCount
                              << std::setw(6) << K
                              << std::setw(12) << beStr
                              << std::fixed << std::setprecision(3) << std::setw(12) << msFrame
                              << std::setw(12) << msIter
                              << std::setprecision(1) << std::setw(10) << fps << "\n";

                    if (gpuCsv.is_open()) {
                        gpuCsv << '"' << caps.deviceName << "\"," << cyndo::modelPresetName(preset) << ","
                               << beStr << "," << (sess.isInlineCoopVecActive() ? 1 : 0) << ","
                               << sc.topology.vertexCount << "," << K << ","
                               << msFrame << "," << msIter << "," << fps << "\n" << std::flush;
                    }
                }
            }
        }
    }
#endif

    cynnl::shutdownThreadPool();
    return 0;
}
