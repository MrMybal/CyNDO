// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cyndo/core/types.hpp"

#include <array>
#include <cstdint>
#include <span>

namespace cyndo {

struct TriangleRestData {
    uint32_t v[3] = {0, 0, 0};
    // Inverse 2x2 rest edge matrix Dm^-1 = [[a, b], [c, d]]
    float dmInv00 = 0.0f;
    float dmInv01 = 0.0f;
    float dmInv10 = 0.0f;
    float dmInv11 = 0.0f;
    float restArea = 0.0f;
};

struct BendingHinge {
    // Shared edge (v[0], v[1]), opposite vertices v[2], v[3]
    uint32_t v[4] = {0, 0, 0, 0};
    float coeff[4] = {0.0f, 0.0f, 0.0f, 0.0f}; // Isometric bending cotangent weights (sum = 0)
    float weight = 0.0f;                        // 3 / (A0 + A1)
};

struct TetRestData {
    uint32_t v[4] = {0, 0, 0, 0};
    Mat3 dmInv{};
    float restVolume = 0.0f;
};

struct EdgePair {
    uint32_t v0 = 0;
    uint32_t v1 = 0;
    float restLength = 0.0f;
};

// Compact 1-ring CSR adjacency graph with normalized inverse-rest-length weights
struct CsrGraph {
    uint32_t vertexCount = 0;
    float meanEdgeLength = 0.05f;
    Vector<uint32_t> rowOffsets; // size = vertexCount + 1
    Vector<uint32_t> neighbors;  // size = nnz
    Vector<float> weights;       // size = nnz, sum_j weights[e] == 1 for vertices with degree > 0
    Vector<float> invDegree;     // size = vertexCount, 1 / max(1, deg)
};

// Engine-agnostic deformable mesh description (cloth triangles, softbody tetrahedra, or both)
struct DeformableMeshDesc {
    std::span<const Vec3> restPositions;
    std::span<const float> masses;       // optional; if empty, computed from area/volume density
    std::span<const uint8_t> pinnedMask; // optional; 1 = pinned, 0 = free
    std::span<const uint32_t> triangles; // 3 * triCount indices (cloth membrane + self-contact surface)
    std::span<const uint32_t> tetrahedra;// 4 * tetCount indices (FEM volume)
    std::span<const uint32_t> layerIds;  // optional per-vertex layer ID (for multi-layer metrics)
    float surfaceDensity = 0.25f;        // kg/m^2 when masses is empty
    float volumeDensity = 1000.0f;       // kg/m^3 when masses is empty
};

struct DeformableTopology {
    uint32_t vertexCount = 0;
    Vector<Vec3> restPositions;
    Vector<float> masses;
    Vector<uint8_t> pinnedMask;
    Vector<uint32_t> layerIds;

    Vector<TriangleRestData> triangles;
    Vector<BendingHinge> hinges;
    Vector<TetRestData> tetrahedra;
    Vector<EdgePair> edges;
    CsrGraph graph;

    [[nodiscard]] static Result<DeformableTopology> build(const DeformableMeshDesc& desc);
};

} // namespace cyndo
