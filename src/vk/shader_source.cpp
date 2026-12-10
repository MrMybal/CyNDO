// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#include "cyndo/vk/shader_source.hpp"

#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#if CYNDO_EMBEDDED_SPIRV
#include "cyndo_builtin_spirv.hpp"
#endif

namespace cyndo::vk {

namespace {

constexpr SpirvProgramInfo kPrograms[] = {
#define CYNDO_PROGRAM(name, src, entry, prof, caps, defs) { #name, src, entry, prof, caps, defs },
#include "programs.inc"
#undef CYNDO_PROGRAM
};

} // namespace

std::span<const SpirvProgramInfo> spirvPrograms() noexcept {
    return kPrograms;
}

const SpirvProgramInfo* findSpirvProgram(std::string_view name) noexcept {
    for (const auto& p : kPrograms) {
        if (name == p.name) {
            return &p;
        }
    }
    return nullptr;
}

bool hasEmbeddedSpirv() noexcept {
#if CYNDO_EMBEDDED_SPIRV
    return true;
#else
    return false;
#endif
}

std::span<const uint32_t> embeddedSpirv(std::string_view name) noexcept {
#if CYNDO_EMBEDDED_SPIRV
    for (const auto& e : detail::kBuiltinSpirv) {
        if (name == e.name) {
            return e.words;
        }
    }
#else
    (void)name;
#endif
    return {};
}

struct SpirvLibrary::Impl {
    std::map<std::string, std::vector<uint32_t>, std::less<>> programs;
};

SpirvLibrary::SpirvLibrary() : impl_(std::make_unique<Impl>()) {}
SpirvLibrary::~SpirvLibrary() = default;
SpirvLibrary::SpirvLibrary(SpirvLibrary&&) noexcept = default;
SpirvLibrary& SpirvLibrary::operator=(SpirvLibrary&&) noexcept = default;

Status SpirvLibrary::add(std::string_view name, std::span<const uint32_t> words) {
    if (!findSpirvProgram(name)) {
        return Status::error(StatusCode::InvalidArgument, "SpirvLibrary::add: unknown program name");
    }
    if (words.size() < 5u || words[0] != 0x07230203u) {
        return Status::error(StatusCode::InvalidFormat, "SpirvLibrary::add: invalid SPIR-V magic/size");
    }
    impl_->programs[std::string(name)].assign(words.begin(), words.end());
    return Status::success();
}

Status SpirvLibrary::addBytes(std::string_view name, std::span<const std::byte> bytes) {
    if (bytes.size() < 20u || (bytes.size() % 4u) != 0u) {
        return Status::error(StatusCode::InvalidFormat, "SpirvLibrary::addBytes: invalid SPIR-V byte length");
    }
    std::vector<uint32_t> words(bytes.size() / 4u);
    std::memcpy(words.data(), bytes.data(), bytes.size());
    return add(name, words);
}

Result<uint32_t> SpirvLibrary::loadDirectory(const std::filesystem::path& directory, bool requireAll) {
    std::map<std::string, std::vector<uint32_t>, std::less<>> loaded;
    uint32_t count = 0u;
    for (const auto& info : kPrograms) {
        const auto p = directory / (std::string(info.name) + ".spv");
        std::error_code ec;
        if (!std::filesystem::exists(p, ec)) {
            if (requireAll) {
                return Status::error(StatusCode::IoError, "SpirvLibrary::loadDirectory: missing " + p.string());
            }
            continue;
        }
        const auto sz = std::filesystem::file_size(p, ec);
        if (ec || sz < 20u || (sz % 4u) != 0u) {
            return Status::error(StatusCode::InvalidFormat, "SpirvLibrary::loadDirectory: invalid size " + p.string());
        }
        std::vector<uint32_t> words(static_cast<size_t>(sz / 4u));
        std::ifstream ifs(p, std::ios::binary);
        ifs.read(reinterpret_cast<char*>(words.data()), static_cast<std::streamsize>(sz));
        if (!ifs.good() || words[0] != 0x07230203u) {
            return Status::error(StatusCode::InvalidFormat, "SpirvLibrary::loadDirectory: corrupt SPIR-V " + p.string());
        }
        loaded[info.name] = std::move(words);
        ++count;
    }
    for (auto& [k, v] : loaded) {
        impl_->programs[k] = std::move(v);
    }
    return count;
}

std::span<const uint32_t> SpirvLibrary::spirv(std::string_view name) const {
    auto it = impl_->programs.find(name);
    if (it == impl_->programs.end()) {
        return {};
    }
    return it->second;
}

uint32_t SpirvLibrary::size() const noexcept {
    return static_cast<uint32_t>(impl_->programs.size());
}

void SpirvLibrary::clear() noexcept {
    impl_->programs.clear();
}

} // namespace cyndo::vk
