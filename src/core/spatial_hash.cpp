// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#include "cyndo/core/spatial_hash.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace cyndo {

namespace {

struct Aabb {
    Vec3 lo{1e30f, 1e30f, 1e30f};
    Vec3 hi{-1e30f, -1e30f, -1e30f};

    void expand(const Vec3& p) noexcept {
        lo.x = std::min(lo.x, p.x); lo.y = std::min(lo.y, p.y); lo.z = std::min(lo.z, p.z);
        hi.x = std::max(hi.x, p.x); hi.y = std::max(hi.y, p.y); hi.z = std::max(hi.z, p.z);
    }

    void pad(float r) noexcept {
        lo.x -= r; lo.y -= r; lo.z -= r;
        hi.x += r; hi.y += r; hi.z += r;
    }

    [[nodiscard]] bool overlaps(const Aabb& o) const noexcept {
        return lo.x <= o.hi.x && hi.x >= o.lo.x &&
               lo.y <= o.hi.y && hi.y >= o.lo.y &&
               lo.z <= o.hi.z && hi.z >= o.lo.z;
    }
};

inline int64_t packCell(int32_t ix, int32_t iy, int32_t iz) noexcept {
    // 21 bits per signed axis packed into 64-bit hash key
    const uint64_t ux = static_cast<uint64_t>(static_cast<uint32_t>(ix) & 0x1fffffu);
    const uint64_t uy = static_cast<uint64_t>(static_cast<uint32_t>(iy) & 0x1fffffu);
    const uint64_t uz = static_cast<uint64_t>(static_cast<uint32_t>(iz) & 0x1fffffu);
    return static_cast<int64_t>((ux << 42) | (uy << 21) | uz);
}

inline int32_t cellCoord(float x, float invCell) noexcept {
    return static_cast<int32_t>(std::floor(x * invCell));
}

void queryImpl(const DeformableTopology& topo,
               std::span<const Vec3> pos0,
               std::span<const Vec3> pos1,
               float queryRadius,
               BroadphaseContacts& outContacts,
               bool includeEdgeEdge) {
    outContacts.vfPairs.clear();
    outContacts.eePairs.clear();

    const uint32_t V = topo.vertexCount;
    const uint32_t T = static_cast<uint32_t>(topo.triangles.size());
    const uint32_t E = static_cast<uint32_t>(topo.edges.size());
    if (T == 0u || queryRadius <= 0.0f) {
        return;
    }

    // Choose spatial hash cell size from average edge length + queryRadius (avoids huge cell spans)
    float avgEdge = 0.0f;
    if (E > 0u) {
        const uint32_t sampleCount = std::min<uint32_t>(E, 512u);
        for (uint32_t i = 0; i < sampleCount; ++i) {
            avgEdge += topo.edges[i].restLength;
        }
        avgEdge /= static_cast<float>(sampleCount);
    }
    const float cellSize = std::max({queryRadius * 2.0f, avgEdge * 1.5f, 1e-3f});
    const float invCell = 1.0f / cellSize;

    // 1. Vertex-Triangle broadphase: insert vertices into spatial hash, query each triangle AABB
    std::vector<Aabb> vBox(V);
    std::unordered_map<int64_t, std::vector<uint32_t>> vGrid;
    vGrid.reserve(static_cast<size_t>(V) * 2u);

    for (uint32_t i = 0; i < V; ++i) {
        Aabb b;
        b.expand(pos0[i]);
        if (!pos1.empty()) {
            b.expand(pos1[i]);
        }
        vBox[i] = b;
        const int32_t ix0 = cellCoord(b.lo.x, invCell);
        const int32_t iy0 = cellCoord(b.lo.y, invCell);
        const int32_t iz0 = cellCoord(b.lo.z, invCell);
        const int32_t ix1 = cellCoord(b.hi.x, invCell);
        const int32_t iy1 = cellCoord(b.hi.y, invCell);
        const int32_t iz1 = cellCoord(b.hi.z, invCell);
        // Clamp cell span per swept vertex to avoid pathological explosions
        const int32_t cx1 = std::min(ix1, ix0 + 4);
        const int32_t cy1 = std::min(iy1, iy0 + 4);
        const int32_t cz1 = std::min(iz1, iz0 + 4);
        for (int32_t ix = ix0; ix <= cx1; ++ix) {
            for (int32_t iy = iy0; iy <= cy1; ++iy) {
                for (int32_t iz = iz0; iz <= cz1; ++iz) {
                    vGrid[packCell(ix, iy, iz)].push_back(i);
                }
            }
        }
    }

    std::vector<uint32_t> stamp(V, 0u);
    uint32_t curStamp = 1u;

    for (uint32_t t = 0; t < T; ++t) {
        const auto& tri = topo.triangles[t];
        Aabb tb;
        for (int k = 0; k < 3; ++k) {
            tb.expand(pos0[tri.v[k]]);
            if (!pos1.empty()) {
                tb.expand(pos1[tri.v[k]]);
            }
        }
        tb.pad(queryRadius);

        const int32_t ix0 = cellCoord(tb.lo.x, invCell);
        const int32_t iy0 = cellCoord(tb.lo.y, invCell);
        const int32_t iz0 = cellCoord(tb.lo.z, invCell);
        const int32_t ix1 = std::min(cellCoord(tb.hi.x, invCell), ix0 + 6);
        const int32_t iy1 = std::min(cellCoord(tb.hi.y, invCell), iy0 + 6);
        const int32_t iz1 = std::min(cellCoord(tb.hi.z, invCell), iz0 + 6);

        ++curStamp;
        if (curStamp == 0u) {
            std::fill(stamp.begin(), stamp.end(), 0u);
            curStamp = 1u;
        }
        stamp[tri.v[0]] = curStamp;
        stamp[tri.v[1]] = curStamp;
        stamp[tri.v[2]] = curStamp;

        for (int32_t ix = ix0; ix <= ix1; ++ix) {
            for (int32_t iy = iy0; iy <= iy1; ++iy) {
                for (int32_t iz = iz0; iz <= iz1; ++iz) {
                    auto it = vGrid.find(packCell(ix, iy, iz));
                    if (it == vGrid.end()) {
                        continue;
                    }
                    for (uint32_t v : it->second) {
                        if (stamp[v] == curStamp) {
                            continue;
                        }
                        stamp[v] = curStamp;
                        if (tb.overlaps(vBox[v])) {
                            outContacts.vfPairs.push_back(ContactPairVF{v, t});
                        }
                    }
                }
            }
        }
    }

    // 2. Edge-Edge broadphase (optional)
    if (!includeEdgeEdge || E == 0u) {
        return;
    }

    std::vector<Aabb> eBox(E);
    std::unordered_map<int64_t, std::vector<uint32_t>> eGrid;
    eGrid.reserve(static_cast<size_t>(E) * 2u);
    const float halfPad = 0.5f * queryRadius;

    for (uint32_t e = 0; e < E; ++e) {
        const auto& ed = topo.edges[e];
        Aabb b;
        b.expand(pos0[ed.v0]);
        b.expand(pos0[ed.v1]);
        if (!pos1.empty()) {
            b.expand(pos1[ed.v0]);
            b.expand(pos1[ed.v1]);
        }
        b.pad(halfPad);
        eBox[e] = b;

        const int32_t ix0 = cellCoord(b.lo.x, invCell);
        const int32_t iy0 = cellCoord(b.lo.y, invCell);
        const int32_t iz0 = cellCoord(b.lo.z, invCell);
        const int32_t ix1 = std::min(cellCoord(b.hi.x, invCell), ix0 + 4);
        const int32_t iy1 = std::min(cellCoord(b.hi.y, invCell), iy0 + 4);
        const int32_t iz1 = std::min(cellCoord(b.hi.z, invCell), iz0 + 4);
        for (int32_t ix = ix0; ix <= ix1; ++ix) {
            for (int32_t iy = iy0; iy <= iy1; ++iy) {
                for (int32_t iz = iz0; iz <= iz1; ++iz) {
                    eGrid[packCell(ix, iy, iz)].push_back(e);
                }
            }
        }
    }

    std::vector<uint32_t> eStamp(E, 0u);
    uint32_t curEStamp = 1u;

    for (uint32_t ea = 0; ea < E; ++ea) {
        const auto& edgeA = topo.edges[ea];
        const Aabb& ba = eBox[ea];
        const int32_t ix0 = cellCoord(ba.lo.x, invCell);
        const int32_t iy0 = cellCoord(ba.lo.y, invCell);
        const int32_t iz0 = cellCoord(ba.lo.z, invCell);
        const int32_t ix1 = std::min(cellCoord(ba.hi.x, invCell), ix0 + 4);
        const int32_t iy1 = std::min(cellCoord(ba.hi.y, invCell), iy0 + 4);
        const int32_t iz1 = std::min(cellCoord(ba.hi.z, invCell), iz0 + 4);

        ++curEStamp;
        if (curEStamp == 0u) {
            std::fill(eStamp.begin(), eStamp.end(), 0u);
            curEStamp = 1u;
        }

        for (int32_t ix = ix0; ix <= ix1; ++ix) {
            for (int32_t iy = iy0; iy <= iy1; ++iy) {
                for (int32_t iz = iz0; iz <= iz1; ++iz) {
                    auto it = eGrid.find(packCell(ix, iy, iz));
                    if (it == eGrid.end()) {
                        continue;
                    }
                    for (uint32_t eb : it->second) {
                        if (eb <= ea || eStamp[eb] == curEStamp) {
                            continue;
                        }
                        eStamp[eb] = curEStamp;
                        const auto& edgeB = topo.edges[eb];
                        // Skip edges sharing a vertex
                        if (edgeA.v0 == edgeB.v0 || edgeA.v0 == edgeB.v1 ||
                            edgeA.v1 == edgeB.v0 || edgeA.v1 == edgeB.v1) {
                            continue;
                        }
                        if (ba.overlaps(eBox[eb])) {
                            outContacts.eePairs.push_back(ContactPairEE{ea, eb});
                        }
                    }
                }
            }
        }
    }
}

} // namespace

void SpatialHashBroadphase::buildAndQuery(const DeformableTopology& topo,
                                          std::span<const Vec3> positions,
                                          float queryRadius,
                                          BroadphaseContacts& outContacts,
                                          bool includeEdgeEdge) const {
    queryImpl(topo, positions, {}, queryRadius, outContacts, includeEdgeEdge);
}

void SpatialHashBroadphase::buildAndQuerySwept(const DeformableTopology& topo,
                                               std::span<const Vec3> pos0,
                                               std::span<const Vec3> pos1,
                                               float queryRadius,
                                               BroadphaseContacts& outContacts,
                                               bool includeEdgeEdge) const {
    queryImpl(topo, pos0, pos1, queryRadius, outContacts, includeEdgeEdge);
}

} // namespace cyndo
