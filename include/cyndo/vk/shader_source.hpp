// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cyndo/core/types.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>

namespace cyndo::vk {

struct SpirvProgramInfo {
    const char* name;         // <name>.spv
    const char* source;       // file in shaders/kernels/
    const char* entryPoint;
    const char* profile;
    const char* capabilities;
    const char* defines;
};

[[nodiscard]] std::span<const SpirvProgramInfo> spirvPrograms() noexcept;
[[nodiscard]] const SpirvProgramInfo* findSpirvProgram(std::string_view name) noexcept;
[[nodiscard]] bool hasEmbeddedSpirv() noexcept;
[[nodiscard]] std::span<const uint32_t> embeddedSpirv(std::string_view name) noexcept;

class IShaderBinarySource {
public:
    virtual ~IShaderBinarySource() = default;
    [[nodiscard]] virtual std::span<const uint32_t> spirv(std::string_view name) const = 0;
};

// Runtime SPIR-V loader for CYNDO_EMBED_SPIRV=OFF (mirrors cynnl::vk::SpirvLibrary)
class SpirvLibrary final : public IShaderBinarySource {
public:
    SpirvLibrary();
    ~SpirvLibrary() override;
    SpirvLibrary(SpirvLibrary&&) noexcept;
    SpirvLibrary& operator=(SpirvLibrary&&) noexcept;
    SpirvLibrary(const SpirvLibrary&) = delete;
    SpirvLibrary& operator=(const SpirvLibrary&) = delete;

    Status add(std::string_view name, std::span<const uint32_t> words);
    Status addBytes(std::string_view name, std::span<const std::byte> bytes);
    Result<uint32_t> loadDirectory(const std::filesystem::path& directory, bool requireAll = false);

    [[nodiscard]] std::span<const uint32_t> spirv(std::string_view name) const override;
    [[nodiscard]] uint32_t size() const noexcept;
    void clear() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cyndo::vk
