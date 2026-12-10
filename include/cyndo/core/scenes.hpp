// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cyndo/core/colliders.hpp"
#include "cyndo/core/energies.hpp"
#include "cyndo/core/topology.hpp"
#include "cyndo/core/types.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace cyndo {

struct ProceduralScene {
    std::string name;
    DeformableTopology topology;
    PhysicsMaterial material;
    std::vector<AnalyticCollider> colliders;
    Vec3 gravity{0.0f, -9.81f, 0.0f};
    float dt = 1.0f / 60.0f;
};

// 4 mandatory 100% MIT procedural scenes (zero external assets):
// 1. Cloth drape / cape falling onto a sphere / moving capsule (configurable resolution, e.g. 64x64=4096 or 128x128=16384)
[[nodiscard]] Result<ProceduralScene> makeClothDrapeScene(uint32_t nx = 64u,
                                                          uint32_t ny = 64u,
                                                          float size = 1.6f,
                                                          float stiffnessScale = 1.0f);

// 2. Multi-layer garment (2 stacked cloth sheets) dropping onto a sphere -> ultimate zero inter-layer penetration test
[[nodiscard]] Result<ProceduralScene> makeMultiLayerClothScene(uint32_t nx = 32u,
                                                               uint32_t ny = 32u,
                                                               float size = 1.2f,
                                                               float layerGap = 0.04f);

// 3. Softbody tetrahedral Neo-Hookean beam or ball (proves Cloth -> SoftBody zero-shot generalization!)
[[nodiscard]] Result<ProceduralScene> makeSoftBodyTetBeamScene(uint32_t nx = 12u,
                                                               uint32_t ny = 4u,
                                                               uint32_t nz = 4u,
                                                               float lengthX = 1.2f,
                                                               float youngsModulus = 20000.0f,
                                                               float poissonRatio = 0.35f);

// 4. Out-of-distribution generalization scene: 2x finer mesh and 10x higher stiffness unseen during training
[[nodiscard]] Result<ProceduralScene> makeOodFineStiffClothScene(uint32_t nx = 48u,
                                                                 uint32_t ny = 48u,
                                                                 float stiffnessMultiplier = 10.0f);

// Minimal Wavefront .obj exporter (positions + surface triangles, plus optional vertex normals)
[[nodiscard]] Status exportMeshObj(const std::filesystem::path& path,
                                   const DeformableTopology& topo,
                                   std::span<const Vec3> positions,
                                   std::span<const Vec3> normals = {});

} // namespace cyndo
