// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cyndo/core/topology.hpp"
#include "cyndo/core/types.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace cyndo {

struct ContactPairVF {
    uint32_t vertex = 0;
    uint32_t triIndex = 0;
};

struct ContactPairEE {
    uint32_t edgeA = 0;
    uint32_t edgeB = 0;
};

struct BroadphaseContacts {
    std::vector<ContactPairVF> vfPairs;
    std::vector<ContactPairEE> eePairs;
};

// Uniform 3D spatial hash broadphase for vertex-triangle and edge-edge contact / CCD culling
class SpatialHashBroadphase {
public:
    void buildAndQuery(const DeformableTopology& topo,
                       std::span<const Vec3> positions,
                       float queryRadius,
                       BroadphaseContacts& outContacts,
                       bool includeEdgeEdge = true) const;

    // Swept broadphase for CCD between positions X0 and X1 = X0 + dX
    void buildAndQuerySwept(const DeformableTopology& topo,
                            std::span<const Vec3> pos0,
                            std::span<const Vec3> pos1,
                            float queryRadius,
                            BroadphaseContacts& outContacts,
                            bool includeEdgeEdge = true) const;
};

} // namespace cyndo
