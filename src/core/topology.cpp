// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#include "cyndo/core/topology.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <utility>

namespace cyndo {

namespace {

uint64_t packUndirectedEdge(uint32_t a, uint32_t b) noexcept {
    if (a > b) {
        std::swap(a, b);
    }
    return (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
}

float cotangent(const Vec3& u, const Vec3& v) noexcept {
    const float crossLen = length(cross(u, v));
    if (crossLen <= 1e-12f) {
        return 0.0f;
    }
    return dot(u, v) / crossLen;
}

} // namespace

Result<DeformableTopology> DeformableTopology::build(const DeformableMeshDesc& desc) {
    if (desc.restPositions.empty()) {
        return Status::error(StatusCode::InvalidArgument, "DeformableTopology::build: restPositions is empty");
    }
    if (desc.triangles.size() % 3u != 0u) {
        return Status::error(StatusCode::InvalidArgument, "DeformableTopology::build: triangles size must be a multiple of 3");
    }
    if (desc.tetrahedra.size() % 4u != 0u) {
        return Status::error(StatusCode::InvalidArgument, "DeformableTopology::build: tetrahedra size must be a multiple of 4");
    }

    const uint32_t V = static_cast<uint32_t>(desc.restPositions.size());
    DeformableTopology topo;
    topo.vertexCount = V;
    topo.restPositions.assign(desc.restPositions.begin(), desc.restPositions.end());

    topo.pinnedMask.assign(V, 0u);
    if (!desc.pinnedMask.empty()) {
        if (desc.pinnedMask.size() != V) {
            return Status::error(StatusCode::InvalidArgument, "DeformableTopology::build: pinnedMask size mismatch");
        }
        for (uint32_t i = 0; i < V; ++i) {
            topo.pinnedMask[i] = desc.pinnedMask[i] ? 1u : 0u;
        }
    }

    topo.layerIds.assign(V, 0u);
    if (!desc.layerIds.empty()) {
        if (desc.layerIds.size() != V) {
            return Status::error(StatusCode::InvalidArgument, "DeformableTopology::build: layerIds size mismatch");
        }
        for (uint32_t i = 0; i < V; ++i) {
            topo.layerIds[i] = desc.layerIds[i];
        }
    }

    topo.masses.assign(V, 0.0f);
    const bool computeMasses = desc.masses.empty();
    if (!computeMasses) {
        if (desc.masses.size() != V) {
            return Status::error(StatusCode::InvalidArgument, "DeformableTopology::build: masses size mismatch");
        }
        for (uint32_t i = 0; i < V; ++i) {
            if (!std::isfinite(desc.masses[i]) || desc.masses[i] <= 0.0f) {
                return Status::error(StatusCode::InvalidArgument, "DeformableTopology::build: mass must be finite and > 0");
            }
            topo.masses[i] = desc.masses[i];
        }
    }

    // Track undirected edges and adjacent triangles for bending hinges and CSR graph
    struct EdgeIncident {
        uint32_t opp0 = ~0u;
        uint32_t opp1 = ~0u;
        uint32_t triCount = 0;
        float area0 = 0.0f;
        float area1 = 0.0f;
    };
    std::map<uint64_t, EdgeIncident> edgeTriMap;
    std::vector<std::set<uint32_t>> adj(V);

    // 1. Build triangles (cloth membrane rest data)
    const size_t triCount = desc.triangles.size() / 3u;
    topo.triangles.reserve(triCount);
    for (size_t t = 0; t < triCount; ++t) {
        const uint32_t i0 = desc.triangles[3 * t + 0];
        const uint32_t i1 = desc.triangles[3 * t + 1];
        const uint32_t i2 = desc.triangles[3 * t + 2];
        if (i0 >= V || i1 >= V || i2 >= V || i0 == i1 || i1 == i2 || i2 == i0) {
            return Status::error(StatusCode::InvalidArgument, "DeformableTopology::build: invalid triangle vertex index");
        }

        const Vec3& p0 = topo.restPositions[i0];
        const Vec3& p1 = topo.restPositions[i1];
        const Vec3& p2 = topo.restPositions[i2];
        const Vec3 e1 = p1 - p0;
        const Vec3 e2 = p2 - p0;
        const Vec3 n = cross(e1, e2);
        const float doubleArea = length(n);
        if (doubleArea <= 1e-12f) {
            return Status::error(StatusCode::InvalidArgument, "DeformableTopology::build: degenerate rest triangle");
        }

        // Local 2D orthonormal tangent frame (uAxis along e1, vAxis perpendicular in triangle plane)
        const float lenE1 = length(e1);
        const Vec3 uAxis = e1 / lenE1;
        const Vec3 nUnit = n / doubleArea;
        const Vec3 vAxis = cross(nUnit, uAxis);

        // Dm = [[du1, du2], [dv1, dv2]] where du1 = lenE1, dv1 = 0
        const float du1 = lenE1;
        const float dv1 = 0.0f;
        const float du2 = dot(e2, uAxis);
        const float dv2 = dot(e2, vAxis);
        const float det = du1 * dv2 - du2 * dv1; // == doubleArea
        const float invDet = 1.0f / det;

        TriangleRestData td;
        td.v[0] = i0;
        td.v[1] = i1;
        td.v[2] = i2;
        td.dmInv00 =  dv2 * invDet;
        td.dmInv01 = -du2 * invDet;
        td.dmInv10 = -dv1 * invDet;
        td.dmInv11 =  du1 * invDet;
        td.restArea = 0.5f * doubleArea;
        topo.triangles.push_back(td);

        if (computeMasses) {
            const float mShare = (td.restArea * desc.surfaceDensity) / 3.0f;
            topo.masses[i0] += mShare;
            topo.masses[i1] += mShare;
            topo.masses[i2] += mShare;
        }

        const std::array<std::pair<uint32_t, uint32_t>, 3> triEdges = {{{i0, i1}, {i1, i2}, {i2, i0}}};
        const std::array<uint32_t, 3> triOpps = {i2, i0, i1};
        for (size_t e = 0; e < 3; ++e) {
            const uint32_t a = triEdges[e].first;
            const uint32_t b = triEdges[e].second;
            adj[a].insert(b);
            adj[b].insert(a);
            auto& inc = edgeTriMap[packUndirectedEdge(a, b)];
            if (inc.triCount == 0) {
                inc.opp0 = triOpps[e];
                inc.area0 = td.restArea;
            } else if (inc.triCount == 1) {
                inc.opp1 = triOpps[e];
                inc.area1 = td.restArea;
            }
            ++inc.triCount;
        }
    }

    // 2. Build quadratic isometric bending hinges for every interior triangle edge
    for (const auto& [key, inc] : edgeTriMap) {
        const uint32_t v0 = static_cast<uint32_t>(key >> 32);
        const uint32_t v1 = static_cast<uint32_t>(key & 0xffffffffull);
        const float restLen = length(topo.restPositions[v1] - topo.restPositions[v0]);
        topo.edges.push_back(EdgePair{v0, v1, restLen});

        if (inc.triCount == 2u && inc.opp0 != inc.opp1) {
            const uint32_t v2 = inc.opp0;
            const uint32_t v3 = inc.opp1;
            const Vec3& x0 = topo.restPositions[v0];
            const Vec3& x1 = topo.restPositions[v1];
            const Vec3& x2 = topo.restPositions[v2];
            const Vec3& x3 = topo.restPositions[v3];

            const Vec3 e0 = x1 - x0;
            const Vec3 e1 = x2 - x0;
            const Vec3 e2 = x3 - x0;
            const Vec3 e3 = x2 - x1;
            const Vec3 e4 = x3 - x1;

            const float c01 = cotangent(e0, e1);
            const float c02 = cotangent(e0, e2);
            const float c03 = cotangent(-e0, e3);
            const float c04 = cotangent(-e0, e4);

            BendingHinge h;
            h.v[0] = v0;
            h.v[1] = v1;
            h.v[2] = v2;
            h.v[3] = v3;
            h.coeff[0] = c03 + c04;
            h.coeff[1] = c01 + c02;
            h.coeff[2] = -(c01 + c03);
            h.coeff[3] = -(c02 + c04);
            const float sumA = inc.area0 + inc.area1;
            h.weight = (sumA > 1e-12f) ? (3.0f / sumA) : 0.0f;
            if (std::isfinite(h.weight) && h.weight > 0.0f) {
                topo.hinges.push_back(h);
            }
        }
    }

    // 3. Build tetrahedra (Stable Neo-Hookean FEM rest data)
    const size_t tetCount = desc.tetrahedra.size() / 4u;
    topo.tetrahedra.reserve(tetCount);
    for (size_t t = 0; t < tetCount; ++t) {
        uint32_t i0 = desc.tetrahedra[4 * t + 0];
        uint32_t i1 = desc.tetrahedra[4 * t + 1];
        uint32_t i2 = desc.tetrahedra[4 * t + 2];
        uint32_t i3 = desc.tetrahedra[4 * t + 3];
        if (i0 >= V || i1 >= V || i2 >= V || i3 >= V) {
            return Status::error(StatusCode::InvalidArgument, "DeformableTopology::build: invalid tet vertex index");
        }

        const Vec3& p0 = topo.restPositions[i0];
        Mat3 dm{topo.restPositions[i1] - p0, topo.restPositions[i2] - p0, topo.restPositions[i3] - p0};
        float det = dm.det();
        if (det < 0.0f) {
            std::swap(i2, i3);
            dm = Mat3{topo.restPositions[i1] - p0, topo.restPositions[i2] - p0, topo.restPositions[i3] - p0};
            det = dm.det();
        }
        if (det <= 1e-12f) {
            return Status::error(StatusCode::InvalidArgument, "DeformableTopology::build: degenerate rest tetrahedron");
        }

        TetRestData td;
        td.v[0] = i0;
        td.v[1] = i1;
        td.v[2] = i2;
        td.v[3] = i3;
        td.dmInv = dm.inverse();
        td.restVolume = det / 6.0f;
        topo.tetrahedra.push_back(td);

        if (computeMasses) {
            const float mShare = (td.restVolume * desc.volumeDensity) * 0.25f;
            topo.masses[i0] += mShare;
            topo.masses[i1] += mShare;
            topo.masses[i2] += mShare;
            topo.masses[i3] += mShare;
        }

        const uint32_t vs[4] = {i0, i1, i2, i3};
        for (int a = 0; a < 4; ++a) {
            for (int b = a + 1; b < 4; ++b) {
                adj[vs[a]].insert(vs[b]);
                adj[vs[b]].insert(vs[a]);
            }
        }
    }

    // Ensure every vertex has a strictly positive mass
    for (uint32_t i = 0; i < V; ++i) {
        if (topo.masses[i] <= 1e-8f) {
            topo.masses[i] = 1e-3f;
        }
    }

    // 4. Build compact 1-ring CSR adjacency graph with normalized inverse-rest-length weights
    topo.graph.vertexCount = V;
    topo.graph.rowOffsets.resize(static_cast<size_t>(V) + 1u);
    topo.graph.invDegree.resize(V);
    uint32_t nnz = 0;
    for (uint32_t i = 0; i < V; ++i) {
        topo.graph.rowOffsets[i] = nnz;
        nnz += static_cast<uint32_t>(adj[i].size());
    }
    topo.graph.rowOffsets[V] = nnz;
    topo.graph.neighbors.resize(nnz);
    topo.graph.weights.resize(nnz);

    double totalEdgeLen = 0.0;
    uint64_t totalEdgeCount = 0;
    for (uint32_t i = 0; i < V; ++i) {
        const uint32_t deg = static_cast<uint32_t>(adj[i].size());
        topo.graph.invDegree[i] = (deg > 0u) ? (1.0f / static_cast<float>(deg)) : 0.0f;
        uint32_t cursor = topo.graph.rowOffsets[i];
        float wSum = 0.0f;
        for (uint32_t nbr : adj[i]) {
            const float dist = std::max(1e-5f, length(topo.restPositions[nbr] - topo.restPositions[i]));
            totalEdgeLen += static_cast<double>(dist);
            ++totalEdgeCount;
            const float w = 1.0f / dist;
            topo.graph.neighbors[cursor] = nbr;
            topo.graph.weights[cursor] = w;
            wSum += w;
            ++cursor;
        }
        if (wSum > 0.0f) {
            const float invSum = 1.0f / wSum;
            for (uint32_t e = topo.graph.rowOffsets[i]; e < cursor; ++e) {
                topo.graph.weights[e] *= invSum;
            }
        }
    }
    topo.graph.meanEdgeLength = (totalEdgeCount > 0u)
        ? static_cast<float>(totalEdgeLen / static_cast<double>(totalEdgeCount))
        : 0.05f;

    return topo;
}

} // namespace cyndo
