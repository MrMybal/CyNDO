// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cyndo/core/gnn.hpp"
#include "cyndo/core/types.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace cyndo {

inline constexpr uint32_t kCyndoFormatVersion = 1u;
inline constexpr uint64_t kCyndoSectionAlignment = 64ull;
inline constexpr uint64_t kCyndoMaxFileSize = 1ull << 30; // 1 GiB limit

struct CyndoFileHeader {
    char magic[8];           // "CYNDO\0\r\n"
    uint32_t formatVersion;  // 1
    uint32_t presetId;       // ModelPreset
    uint32_t sectionCount;
    uint32_t headerSize;     // 64
    uint64_t totalFileSize;
    uint32_t payloadCrc32;   // IEEE 802.3 CRC32 over bytes [headerSize .. totalFileSize)
    uint32_t headerCrc32;    // IEEE 802.3 CRC32 over bytes [0 .. 36)
    uint8_t reserved[24];
};
static_assert(sizeof(CyndoFileHeader) == 64, "CyndoFileHeader must be 64 bytes");

struct CyndoSectionEntry {
    char tag[4];             // "META", "ENCD", "UPD0".."UPD3", "DECD"
    uint32_t flags;
    uint64_t offset;         // 64-byte aligned
    uint64_t byteSize;
    uint32_t crc32;
    uint32_t reserved;
};
static_assert(sizeof(CyndoSectionEntry) == 32, "CyndoSectionEntry must be 32 bytes");

struct CyndoMetaPayload {
    uint32_t presetId = 0;
    uint32_t nodeInputDim = kNodeInputDim;
    uint32_t nodeDim = kNodeLatentDim;
    uint32_t hiddenWidth = 48;
    uint32_t hiddenLayers = 3;
    uint32_t messagePassingSteps = 2;
    uint32_t hiddenActivation = static_cast<uint32_t>(cynnl::Activation::SiLU);
    float stepScale = 0.015f;
    float gradLogScale = 1.0f;
    float learningRate = 1e-3f;
    float weightDecay = 1e-5f;
    uint32_t reserved[5] = {};
};
static_assert(sizeof(CyndoMetaPayload) == 64, "CyndoMetaPayload must be 64 bytes");

[[nodiscard]] Result<std::vector<uint8_t>> serializeModel(
    const CpuGnnModel& model,
    cynnl::SaveFlags cynnlFlags = cynnl::SaveFlags::Default);

[[nodiscard]] Result<CpuGnnModel> deserializeModel(std::span<const uint8_t> bytes);

[[nodiscard]] Status saveModelToFile(const CpuGnnModel& model,
                                     const std::filesystem::path& path,
                                     cynnl::SaveFlags cynnlFlags = cynnl::SaveFlags::Default);

[[nodiscard]] Result<CpuGnnModel> loadModelFromFile(const std::filesystem::path& path);

} // namespace cyndo
