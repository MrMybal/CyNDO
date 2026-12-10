// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#include "cyndo/core/serializer.hpp"
#include "cyndo/train/trainer.hpp"

#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>

namespace {

void printUsage() {
    std::cout << "Usage: cyndo-train [options]\n"
              << "  --backend auto|gpu|cpu    Training backend (default: auto)\n"
              << "  --preset tiny|balanced|ultra  Model preset (default: balanced)\n"
              << "  --steps N                 Training steps (default: 200)\n"
              << "  --unroll K                Unrolled GNN iterations per step (default: 6)\n"
              << "  --grid N                  Procedural cloth grid size NxN (default: 16)\n"
              << "  --lr FLOAT                Learning rate (default: 0.002)\n"
              << "  --seed N                  PRNG seed (default: 2026)\n"
              << "  --device SUBSTR           Vulkan GPU name substring filter\n"
              << "  --out PATH                Output .cyndo file path (default: cyndo_model.cyndo)\n";
}

} // namespace

int main(int argc, char** argv) {
    cyndo::SelfSupervisedTrainConfig cfg;
    std::string outPath = "cyndo_model.cyndo";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto nextVal = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << arg << "\n";
                std::exit(2);
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            printUsage();
            return 0;
        } else if (arg == "--backend") {
            const std::string v = nextVal();
            if (v == "auto") cfg.backend = cyndo::TrainBackend::Auto;
            else if (v == "gpu") cfg.backend = cyndo::TrainBackend::Gpu;
            else if (v == "cpu") cfg.backend = cyndo::TrainBackend::Cpu;
            else { std::cerr << "Unknown backend: " << v << "\n"; return 2; }
        } else if (arg == "--preset") {
            const std::string v = nextVal();
            if (v == "tiny") cfg.preset = cyndo::ModelPreset::Tiny;
            else if (v == "balanced") cfg.preset = cyndo::ModelPreset::Balanced;
            else if (v == "ultra") cfg.preset = cyndo::ModelPreset::Ultra;
            else { std::cerr << "Unknown preset: " << v << "\n"; return 2; }
        } else if (arg == "--steps") {
            cfg.totalSteps = static_cast<uint32_t>(std::stoul(nextVal()));
        } else if (arg == "--unroll") {
            cfg.unrollIterations = static_cast<uint32_t>(std::stoul(nextVal()));
        } else if (arg == "--grid") {
            cfg.trainGridSize = static_cast<uint32_t>(std::stoul(nextVal()));
        } else if (arg == "--lr") {
            cfg.learningRate = std::stof(nextVal());
        } else if (arg == "--seed") {
            cfg.seed = std::stoull(nextVal());
        } else if (arg == "--device") {
            cfg.gpuDeviceFilter = nextVal();
        } else if (arg == "--out") {
            outPath = nextVal();
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            printUsage();
            return 2;
        }
    }

    auto gnnCfg = cyndo::GnnConfig::fromPreset(cfg.preset, cfg.seed);
    gnnCfg.learningRate = cfg.learningRate;
    gnnCfg.weightDecay = cfg.weightDecay;

    auto modelRes = cyndo::CpuGnnModel::create(gnnCfg);
    if (!modelRes.ok()) {
        std::cerr << "Model creation failed: " << modelRes.status().message << "\n";
        return 1;
    }
    auto model = std::move(modelRes.value());

    std::cout << "CyNDO Self-Supervised Training (100% MIT, zero dataset, zero teacher)\n"
              << "  Preset : " << cyndo::modelPresetName(cfg.preset)
              << " (" << model.totalParameterCount() << " params)\n"
              << "  Steps  : " << cfg.totalSteps << " (K_train=" << cfg.unrollIterations << ")\n";

    auto trainRes = cyndo::trainSelfSupervised(model, cfg, [](const cyndo::TrainStepLog& log) {
        std::cout << "  [step " << std::setw(4) << log.step << "] "
                  << "E0=" << std::scientific << std::setprecision(3) << log.initialEnergy
                  << " -> EK=" << log.finalEnergy
                  << " (ratio=" << std::fixed << std::setprecision(4) << log.energyRatio << ")"
                  << " loss=" << std::setprecision(4) << log.loss
                  << " (" << std::setprecision(2) << log.stepMs << " ms)\n";
    });
    if (!trainRes.ok()) {
        std::cerr << "Training failed: " << trainRes.status().message << "\n";
        return 1;
    }

    const auto& sum = trainRes.value();
    std::cout << "Completed on " << sum.deviceName << " in " << std::fixed << std::setprecision(2)
              << sum.totalSeconds << " s | ratio " << std::setprecision(4)
              << sum.initialMeanEnergyRatio << " -> " << sum.finalMeanEnergyRatio << "\n";

    if (auto st = cyndo::saveModelToFile(model, outPath); !st.ok()) {
        std::cerr << "Failed to save " << outPath << ": " << st.message << "\n";
        return 1;
    }
    std::cout << "Saved model to " << outPath << "\n";
    return 0;
}
