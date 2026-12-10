// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#include "cyndo/core/serializer.hpp"

#include "cynnl/core/serializer.hpp"

#include <bit>
#include <cstring>
#include <fstream>
#include <string>

namespace cyndo {

static_assert(std::endian::native == std::endian::little, "CyNDO binary format requires little-endian host");

class CyndoSerializerAccess {
public:
    static CpuGnnModel assemble(const GnnConfig& cfg,
                                cynnl::CpuNetwork enc,
                                std::vector<cynnl::CpuNetwork> upds,
                                cynnl::CpuNetwork dec) {
        CpuGnnModel m;
        m.cfg_ = cfg;
        m.encoder_ = std::move(enc);
        m.updates_ = std::move(upds);
        m.decoder_ = std::move(dec);
        return m;
    }
};

namespace {

constexpr char kMagic[8] = {'C', 'Y', 'N', 'D', 'O', '\0', '\r', '\n'};

bool tagEquals(const char a[4], const char b[4]) noexcept {
    return std::memcmp(a, b, 4) == 0;
}

} // namespace

Result<std::vector<uint8_t>> serializeModel(const CpuGnnModel& model, cynnl::SaveFlags cynnlFlags) {
    const GnnConfig& cfg = model.config();
    if (auto st = validateGnnConfig(cfg); !st.ok()) {
        return st;
    }

    struct RawSection {
        char tag[4];
        std::vector<uint8_t> payload;
    };
    std::vector<RawSection> sections;
    sections.reserve(3u + cfg.messagePassingSteps);

    // 1. META section
    {
        CyndoMetaPayload meta{};
        meta.presetId = static_cast<uint32_t>(cfg.preset);
        meta.nodeInputDim = cfg.nodeInputDim;
        meta.nodeDim = cfg.nodeDim;
        meta.hiddenWidth = cfg.hiddenWidth;
        meta.hiddenLayers = cfg.hiddenLayers;
        meta.messagePassingSteps = cfg.messagePassingSteps;
        meta.hiddenActivation = static_cast<uint32_t>(cfg.hiddenActivation);
        meta.stepScale = cfg.stepScale;
        meta.gradLogScale = cfg.gradLogScale;
        meta.learningRate = cfg.learningRate;
        meta.weightDecay = cfg.weightDecay;
        RawSection s{{'M', 'E', 'T', 'A'}, std::vector<uint8_t>(sizeof(CyndoMetaPayload))};
        std::memcpy(s.payload.data(), &meta, sizeof(CyndoMetaPayload));
        sections.push_back(std::move(s));
    }

    // 2. ENCD section
    {
        auto encBytes = cynnl::serializeNetwork(model.encoder(), cynnlFlags);
        if (!encBytes.ok()) {
            return encBytes.status();
        }
        sections.push_back(RawSection{{'E', 'N', 'C', 'D'}, std::move(encBytes.value())});
    }

    // 3. UPD0..UPD(L-1) sections
    for (uint32_t l = 0; l < cfg.messagePassingSteps; ++l) {
        auto updBytes = cynnl::serializeNetwork(model.update(l), cynnlFlags);
        if (!updBytes.ok()) {
            return updBytes.status();
        }
        sections.push_back(RawSection{{'U', 'P', 'D', static_cast<char>('0' + l)}, std::move(updBytes.value())});
    }

    // 4. DECD section
    {
        auto decBytes = cynnl::serializeNetwork(model.decoder(), cynnlFlags);
        if (!decBytes.ok()) {
            return decBytes.status();
        }
        sections.push_back(RawSection{{'D', 'E', 'C', 'D'}, std::move(decBytes.value())});
    }

    const uint32_t sectionCount = static_cast<uint32_t>(sections.size());
    const uint64_t tableOffset = sizeof(CyndoFileHeader);
    const uint64_t tableBytes = static_cast<uint64_t>(sectionCount) * sizeof(CyndoSectionEntry);
    uint64_t cursor = cynnl::alignUp64(tableOffset + tableBytes, kCyndoSectionAlignment);

    std::vector<CyndoSectionEntry> entries(sectionCount);
    for (uint32_t i = 0; i < sectionCount; ++i) {
        std::memcpy(entries[i].tag, sections[i].tag, 4);
        entries[i].flags = 0u;
        entries[i].offset = cursor;
        entries[i].byteSize = sections[i].payload.size();
        entries[i].crc32 = cynnl::crc32(sections[i].payload);
        entries[i].reserved = 0u;
        cursor = cynnl::alignUp64(cursor + entries[i].byteSize, kCyndoSectionAlignment);
    }

    const uint64_t totalSize = cursor;
    std::vector<uint8_t> out(totalSize, 0u);

    std::memcpy(out.data() + tableOffset, entries.data(), tableBytes);
    for (uint32_t i = 0; i < sectionCount; ++i) {
        if (!sections[i].payload.empty()) {
            std::memcpy(out.data() + entries[i].offset, sections[i].payload.data(), sections[i].payload.size());
        }
    }

    CyndoFileHeader hdr{};
    std::memcpy(hdr.magic, kMagic, 8);
    hdr.formatVersion = kCyndoFormatVersion;
    hdr.presetId = static_cast<uint32_t>(cfg.preset);
    hdr.sectionCount = sectionCount;
    hdr.headerSize = sizeof(CyndoFileHeader);
    hdr.totalFileSize = totalSize;
    hdr.payloadCrc32 = cynnl::crc32(std::span<const uint8_t>(out.data() + sizeof(CyndoFileHeader),
                                                             totalSize - sizeof(CyndoFileHeader)));
    hdr.headerCrc32 = cynnl::crc32(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(&hdr), 36u));
    std::memcpy(out.data(), &hdr, sizeof(CyndoFileHeader));

    return out;
}

Result<CpuGnnModel> deserializeModel(std::span<const uint8_t> bytes) {
    if (bytes.size() < sizeof(CyndoFileHeader)) {
        return Status::error(StatusCode::InvalidFormat, "deserializeModel: buffer smaller than header");
    }

    CyndoFileHeader hdr{};
    std::memcpy(&hdr, bytes.data(), sizeof(CyndoFileHeader));

    if (std::memcmp(hdr.magic, kMagic, 8) != 0) {
        return Status::error(StatusCode::InvalidFormat, "deserializeModel: bad magic");
    }
    if (hdr.formatVersion != kCyndoFormatVersion) {
        return Status::error(StatusCode::InvalidFormat, "deserializeModel: unsupported format version");
    }
    if (hdr.headerSize != sizeof(CyndoFileHeader)) {
        return Status::error(StatusCode::InvalidFormat, "deserializeModel: invalid headerSize");
    }
    if (hdr.totalFileSize != bytes.size()) {
        return Status::error(StatusCode::InvalidFormat, "deserializeModel: totalFileSize mismatch");
    }
    for (uint8_t b : hdr.reserved) {
        if (b != 0u) {
            return Status::error(StatusCode::InvalidFormat, "deserializeModel: non-zero reserved header bytes");
        }
    }

    const uint32_t expectedHdrCrc = cynnl::crc32(bytes.subspan(0u, 36u));
    if (expectedHdrCrc != hdr.headerCrc32) {
        return Status::error(StatusCode::ChecksumMismatch, "deserializeModel: header CRC32 mismatch");
    }
    const uint32_t expectedPayloadCrc = cynnl::crc32(bytes.subspan(sizeof(CyndoFileHeader)));
    if (expectedPayloadCrc != hdr.payloadCrc32) {
        return Status::error(StatusCode::ChecksumMismatch, "deserializeModel: payload CRC32 mismatch");
    }

    const uint64_t tableBytes = static_cast<uint64_t>(hdr.sectionCount) * sizeof(CyndoSectionEntry);
    if (hdr.sectionCount < 4u || hdr.sectionCount > 16u || sizeof(CyndoFileHeader) + tableBytes > bytes.size()) {
        return Status::error(StatusCode::InvalidFormat, "deserializeModel: invalid sectionCount");
    }

    std::vector<CyndoSectionEntry> entries(hdr.sectionCount);
    std::memcpy(entries.data(), bytes.data() + sizeof(CyndoFileHeader), tableBytes);

    const uint64_t minPayloadOffset = sizeof(CyndoFileHeader) + tableBytes;
    for (const auto& e : entries) {
        if (e.reserved != 0u || (e.offset % kCyndoSectionAlignment) != 0u ||
            e.offset < minPayloadOffset || e.offset + e.byteSize > bytes.size()) {
            return Status::error(StatusCode::InvalidFormat, "deserializeModel: invalid section bounds or alignment");
        }
        const auto secSpan = bytes.subspan(static_cast<size_t>(e.offset), static_cast<size_t>(e.byteSize));
        if (cynnl::crc32(secSpan) != e.crc32) {
            return Status::error(StatusCode::ChecksumMismatch, "deserializeModel: section CRC32 mismatch");
        }
    }

    // Parse META first
    auto findSection = [&](const char tag[4]) -> std::span<const uint8_t> {
        for (const auto& e : entries) {
            if (tagEquals(e.tag, tag)) {
                return bytes.subspan(static_cast<size_t>(e.offset), static_cast<size_t>(e.byteSize));
            }
        }
        return {};
    };

    const auto metaSpan = findSection("META");
    if (metaSpan.size() != sizeof(CyndoMetaPayload)) {
        return Status::error(StatusCode::InvalidFormat, "deserializeModel: missing or invalid META section");
    }
    CyndoMetaPayload meta{};
    std::memcpy(&meta, metaSpan.data(), sizeof(CyndoMetaPayload));

    GnnConfig cfg;
    cfg.preset = static_cast<ModelPreset>(meta.presetId);
    cfg.nodeInputDim = meta.nodeInputDim;
    cfg.nodeDim = meta.nodeDim;
    cfg.hiddenWidth = meta.hiddenWidth;
    cfg.hiddenLayers = meta.hiddenLayers;
    cfg.messagePassingSteps = meta.messagePassingSteps;
    cfg.hiddenActivation = static_cast<cynnl::Activation>(meta.hiddenActivation);
    cfg.stepScale = meta.stepScale;
    cfg.gradLogScale = meta.gradLogScale;
    cfg.learningRate = meta.learningRate;
    cfg.weightDecay = meta.weightDecay;
    if (auto st = validateGnnConfig(cfg); !st.ok()) {
        return st;
    }

    const auto encSpan = findSection("ENCD");
    if (encSpan.empty()) {
        return Status::error(StatusCode::InvalidFormat, "deserializeModel: missing ENCD section");
    }
    auto encRes = cynnl::deserializeNetwork(encSpan);
    if (!encRes.ok()) {
        return encRes.status();
    }

    std::vector<cynnl::CpuNetwork> upds;
    upds.reserve(cfg.messagePassingSteps);
    for (uint32_t l = 0; l < cfg.messagePassingSteps; ++l) {
        const char tag[4] = {'U', 'P', 'D', static_cast<char>('0' + l)};
        const auto updSpan = findSection(tag);
        if (updSpan.empty()) {
            return Status::error(StatusCode::InvalidFormat, "deserializeModel: missing UPD section");
        }
        auto updRes = cynnl::deserializeNetwork(updSpan);
        if (!updRes.ok()) {
            return updRes.status();
        }
        upds.push_back(std::move(updRes.value()));
    }

    const auto decSpan = findSection("DECD");
    if (decSpan.empty()) {
        return Status::error(StatusCode::InvalidFormat, "deserializeModel: missing DECD section");
    }
    auto decRes = cynnl::deserializeNetwork(decSpan);
    if (!decRes.ok()) {
        return decRes.status();
    }

    return CyndoSerializerAccess::assemble(cfg, std::move(encRes.value()), std::move(upds), std::move(decRes.value()));
}

Status saveModelToFile(const CpuGnnModel& model,
                       const std::filesystem::path& path,
                       cynnl::SaveFlags cynnlFlags) {
    auto bytesRes = serializeModel(model, cynnlFlags);
    if (!bytesRes.ok()) {
        return bytesRes.status();
    }
    const auto& bytes = bytesRes.value();

    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }

    auto tmpPath = path;
    tmpPath += ".tmp";
    {
        std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            return Status::error(StatusCode::IoError, "saveModelToFile: failed to open temp file for writing");
        }
        ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!ofs.good()) {
            return Status::error(StatusCode::IoError, "saveModelToFile: write failed");
        }
    }

    std::filesystem::rename(tmpPath, path, ec);
    if (ec) {
        std::filesystem::remove(tmpPath, ec);
        return Status::error(StatusCode::IoError, "saveModelToFile: atomic rename failed");
    }
    return Status::success();
}

Result<CpuGnnModel> loadModelFromFile(const std::filesystem::path& path) {
    std::error_code ec;
    const auto sz = std::filesystem::file_size(path, ec);
    if (ec || sz == 0u || sz > kCyndoMaxFileSize) {
        return Status::error(StatusCode::IoError, "loadModelFromFile: missing, empty, or oversized file");
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return Status::error(StatusCode::IoError, "loadModelFromFile: failed to open file");
    }
    ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
    if (!ifs.good()) {
        return Status::error(StatusCode::IoError, "loadModelFromFile: read failed");
    }
    return deserializeModel(buf);
}

} // namespace cyndo
