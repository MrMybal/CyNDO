// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cyndo/core/gnn.hpp"
#include "cyndo/core/scenes.hpp"
#include "cyndo/core/types.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace cyndo {

enum class TrainBackend : uint32_t {
    Auto = 0,
    Cpu = 1,
    Gpu = 2
};

struct SelfSupervisedTrainConfig {
    TrainBackend backend = TrainBackend::Auto;
    ModelPreset preset = ModelPreset::Balanced;
    uint32_t totalSteps = 200u;
    uint32_t unrollIterations = 6u;       // K_train in [2, 12]
    float discountGamma = 0.85f;          // gamma^{K-k} weighting in self-supervised loss
    uint32_t poolSize = 6u;               // Replay buffer size (diverse meshes & stiffnesses)
    uint32_t maxFramesPerEpisode = 60u;   // Reset replay slot after this many frames
    uint32_t trainGridSize = 16u;         // Grid resolution per side for procedural training cloth
    bool includeMultiLayerInPool = true;
    bool includeSoftBodyInPool = false;   // Keep false by default to prove pure Cloth -> SoftBody zero-shot!
    float learningRate = 2e-3f;
    float weightDecay = 1e-5f;
    uint64_t seed = 2026ull;
    uint32_t logEvery = 25u;
    std::string gpuDeviceFilter;          // Optional substring filter (e.g. "RTX 3090" or "AMD")
};

struct TrainStepLog {
    uint32_t step = 0;
    double loss = 0.0;
    double initialEnergy = 0.0;
    double finalEnergy = 0.0;
    double energyRatio = 1.0; // E(X^K) / max(E(X^0), eps)
    double stepMs = 0.0;
};

struct TrainSummary {
    TrainBackend usedBackend = TrainBackend::Cpu;
    std::string deviceName = "CPU";
    uint64_t parameterCount = 0;
    double initialMeanEnergyRatio = 1.0;
    double finalMeanEnergyRatio = 1.0;
    double totalSeconds = 0.0;
    std::vector<TrainStepLog> history;
};

using TrainProgressCallback = std::function<void(const TrainStepLog&)>;

// 100% Self-Supervised CPU Trainer (zero dataset, zero teacher, pure incremental potential loss)
[[nodiscard]] Result<TrainSummary> trainSelfSupervisedCpu(
    CpuGnnModel& model,
    const SelfSupervisedTrainConfig& cfg,
    const TrainProgressCallback& onLog = {});

#if CYNDO_HAS_VULKAN
namespace vk { class VkNdoSession; }
#endif

// Unified entry point (selects GPU if available & requested, otherwise CPU)
[[nodiscard]] Result<TrainSummary> trainSelfSupervised(
    CpuGnnModel& model,
    const SelfSupervisedTrainConfig& cfg,
    const TrainProgressCallback& onLog = {});

} // namespace cyndo
