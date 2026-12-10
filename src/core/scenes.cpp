// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#include "cyndo/core/scenes.hpp"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <vector>

namespace cyndo {

namespace {

void appendClothGrid(uint32_t nx, uint32_t ny, float size, float yHeight, uint32_t layerId,
                     bool pinTopCorners,
                     std::vector<Vec3>& pos,
                     std::vector<uint8_t>& pinned,
                     std::vector<uint32_t>& layers,
                     std::vector<uint32_t>& tris) {
    const uint32_t base = static_cast<uint32_t>(pos.size());
    const float dx = size / static_cast<float>(nx - 1u);
    const float dz = size / static_cast<float>(ny - 1u);
    const float half = 0.5f * size;

    for (uint32_t j = 0; j < ny; ++j) {
        for (uint32_t i = 0; i < nx; ++i) {
            pos.push_back(Vec3{-half + static_cast<float>(i) * dx, yHeight, -half + static_cast<float>(j) * dz});
            const bool isPin = pinTopCorners && (j == 0u) && (i == 0u || i == nx - 1u);
            pinned.push_back(isPin ? 1u : 0u);
            layers.push_back(layerId);
        }
    }

    for (uint32_t j = 0; j + 1u < ny; ++j) {
        for (uint32_t i = 0; i + 1u < nx; ++i) {
            const uint32_t v00 = base + j * nx + i;
            const uint32_t v10 = v00 + 1u;
            const uint32_t v01 = v00 + nx;
            const uint32_t v11 = v01 + 1u;
            // Alternate diagonals for isotropic cloth behavior
            if (((i + j) & 1u) == 0u) {
                tris.insert(tris.end(), {v00, v01, v10, v10, v01, v11});
            } else {
                tris.insert(tris.end(), {v00, v01, v11, v00, v11, v10});
            }
        }
    }
}

} // namespace

Result<ProceduralScene> makeClothDrapeScene(uint32_t nx, uint32_t ny, float size, float stiffnessScale) {
    std::vector<Vec3> pos;
    std::vector<uint8_t> pinned;
    std::vector<uint32_t> layers;
    std::vector<uint32_t> tris;
    appendClothGrid(nx, ny, size, 0.75f, 0u, false, pos, pinned, layers, tris);

    DeformableMeshDesc desc;
    desc.restPositions = pos;
    desc.pinnedMask = pinned;
    desc.layerIds = layers;
    desc.triangles = tris;
    desc.surfaceDensity = 0.25f;

    auto topoRes = DeformableTopology::build(desc);
    if (!topoRes.ok()) {
        return topoRes.status();
    }

    ProceduralScene scene;
    scene.name = "cloth_drape_" + std::to_string(nx) + "x" + std::to_string(ny);
    scene.topology = std::move(topoRes.value());
    scene.material.stretchU = 250.0f * stiffnessScale;
    scene.material.stretchV = 250.0f * stiffnessScale;
    scene.material.areaStiffness = 60.0f * stiffnessScale;
    scene.material.shearStiffness = 100.0f * stiffnessScale;
    scene.material.bendingStiffness = 0.04f * stiffnessScale;
    scene.material.dHat = 0.015f;
    scene.material.ipcStiffness = 1e4f;
    scene.material.enableSelfContact = false; // Single sheet drape onto sphere + floor
    scene.colliders.push_back(AnalyticCollider::makeSphere(Vec3{0.0f, 0.35f, 0.0f}, 0.28f, 0.25f));
    scene.colliders.push_back(AnalyticCollider::makePlane(Vec3{0.0f, 1.0f, 0.0f}, 0.0f, 0.3f));
    return scene;
}

Result<ProceduralScene> makeMultiLayerClothScene(uint32_t nx, uint32_t ny, float size, float layerGap) {
    std::vector<Vec3> pos;
    std::vector<uint8_t> pinned;
    std::vector<uint32_t> layers;
    std::vector<uint32_t> tris;
    // Bottom layer (layer 0) and top layer (layer 1) stacked with initial gap > dHat
    appendClothGrid(nx, ny, size, 0.65f, 0u, false, pos, pinned, layers, tris);
    appendClothGrid(nx, ny, size, 0.65f + layerGap, 1u, false, pos, pinned, layers, tris);

    DeformableMeshDesc desc;
    desc.restPositions = pos;
    desc.pinnedMask = pinned;
    desc.layerIds = layers;
    desc.triangles = tris;
    desc.surfaceDensity = 0.25f;

    auto topoRes = DeformableTopology::build(desc);
    if (!topoRes.ok()) {
        return topoRes.status();
    }

    ProceduralScene scene;
    scene.name = "cloth_multilayer_" + std::to_string(nx) + "x" + std::to_string(ny);
    scene.topology = std::move(topoRes.value());
    scene.material.stretchU = 220.0f;
    scene.material.stretchV = 220.0f;
    scene.material.areaStiffness = 50.0f;
    scene.material.shearStiffness = 90.0f;
    scene.material.bendingStiffness = 0.05f;
    scene.material.dHat = std::min(0.018f, layerGap * 0.45f);
    scene.material.ipcStiffness = 2e4f;
    scene.material.enableSelfContact = true;
    scene.material.enableEdgeEdgeContact = true;
    scene.colliders.push_back(AnalyticCollider::makeSphere(Vec3{0.0f, 0.32f, 0.0f}, 0.26f, 0.25f));
    scene.colliders.push_back(AnalyticCollider::makePlane(Vec3{0.0f, 1.0f, 0.0f}, 0.0f, 0.3f));
    return scene;
}

Result<ProceduralScene> makeSoftBodyTetBeamScene(uint32_t nx, uint32_t ny, uint32_t nz,
                                                 float lengthX, float youngsModulus, float poissonRatio) {
    const float dx = lengthX / static_cast<float>(nx - 1u);
    const float dy = dx;
    const float dz = dx;

    std::vector<Vec3> pos;
    std::vector<uint8_t> pinned;
    pos.reserve(static_cast<size_t>(nx) * ny * nz);
    pinned.reserve(static_cast<size_t>(nx) * ny * nz);

    auto vid = [&](uint32_t i, uint32_t j, uint32_t k) -> uint32_t {
        return (k * ny + j) * nx + i;
    };

    for (uint32_t k = 0; k < nz; ++k) {
        for (uint32_t j = 0; j < ny; ++j) {
            for (uint32_t i = 0; i < nx; ++i) {
                pos.push_back(Vec3{
                    static_cast<float>(i) * dx,
                    0.5f + static_cast<float>(j) * dy,
                    static_cast<float>(k) * dz
                });
                pinned.push_back((i == 0u) ? 1u : 0u); // Cantilever clamped at x = 0
            }
        }
    }

    // 5-tetrahedra decomposition per hex cell (alternating parity so face diagonals match!)
    std::vector<uint32_t> tets;
    tets.reserve(static_cast<size_t>(nx - 1u) * (ny - 1u) * (nz - 1u) * 20u);
    for (uint32_t k = 0; k + 1u < nz; ++k) {
        for (uint32_t j = 0; j + 1u < ny; ++j) {
            for (uint32_t i = 0; i + 1u < nx; ++i) {
                const uint32_t p000 = vid(i, j, k);
                const uint32_t p100 = vid(i + 1, j, k);
                const uint32_t p010 = vid(i, j + 1, k);
                const uint32_t p110 = vid(i + 1, j + 1, k);
                const uint32_t p001 = vid(i, j, k + 1);
                const uint32_t p101 = vid(i + 1, j, k + 1);
                const uint32_t p011 = vid(i, j + 1, k + 1);
                const uint32_t p111 = vid(i + 1, j + 1, k + 1);
                if (((i + j + k) & 1u) == 0u) {
                    tets.insert(tets.end(), {
                        p000, p100, p110, p101,
                        p000, p110, p010, p011,
                        p000, p011, p001, p101,
                        p110, p111, p011, p101,
                        p000, p110, p011, p101
                    });
                } else {
                    tets.insert(tets.end(), {
                        p100, p110, p010, p111,
                        p000, p100, p010, p001,
                        p100, p111, p101, p001,
                        p010, p011, p111, p001,
                        p100, p010, p111, p001
                    });
                }
            }
        }
    }

    // Also add boundary surface triangles for OBJ visualization (with stretch=0 so FEM volume governs physics)
    std::vector<uint32_t> surfTris;
    auto addQuad = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
        surfTris.insert(surfTris.end(), {a, b, c, a, c, d});
    };
    for (uint32_t j = 0; j + 1u < ny; ++j) {
        for (uint32_t i = 0; i + 1u < nx; ++i) {
            addQuad(vid(i, j, 0), vid(i, j + 1, 0), vid(i + 1, j + 1, 0), vid(i + 1, j, 0));
            addQuad(vid(i, j, nz - 1), vid(i + 1, j, nz - 1), vid(i + 1, j + 1, nz - 1), vid(i, j + 1, nz - 1));
        }
    }
    for (uint32_t k = 0; k + 1u < nz; ++k) {
        for (uint32_t i = 0; i + 1u < nx; ++i) {
            addQuad(vid(i, 0, k), vid(i + 1, 0, k), vid(i + 1, 0, k + 1), vid(i, 0, k + 1));
            addQuad(vid(i, ny - 1, k), vid(i, ny - 1, k + 1), vid(i + 1, ny - 1, k + 1), vid(i + 1, ny - 1, k));
        }
    }
    for (uint32_t k = 0; k + 1u < nz; ++k) {
        for (uint32_t j = 0; j + 1u < ny; ++j) {
            addQuad(vid(0, j, k), vid(0, j, k + 1), vid(0, j + 1, k + 1), vid(0, j + 1, k));
            addQuad(vid(nx - 1, j, k), vid(nx - 1, j + 1, k), vid(nx - 1, j + 1, k + 1), vid(nx - 1, j, k + 1));
        }
    }

    DeformableMeshDesc desc;
    desc.restPositions = pos;
    desc.pinnedMask = pinned;
    desc.triangles = surfTris;
    desc.tetrahedra = tets;
    desc.surfaceDensity = 0.0f;
    desc.volumeDensity = 1000.0f;

    auto topoRes = DeformableTopology::build(desc);
    if (!topoRes.ok()) {
        return topoRes.status();
    }

    ProceduralScene scene;
    scene.name = "softbody_tet_beam";
    scene.topology = std::move(topoRes.value());
    scene.material.stretchU = 0.0f;
    scene.material.stretchV = 0.0f;
    scene.material.areaStiffness = 0.0f;
    scene.material.shearStiffness = 0.0f;
    scene.material.bendingStiffness = 0.0f;
    scene.material.neoHookeanMu = youngsModulus / (2.0f * (1.0f + poissonRatio));
    scene.material.neoHookeanLambda = (youngsModulus * poissonRatio) / ((1.0f + poissonRatio) * (1.0f - 2.0f * poissonRatio));
    scene.material.dHat = 0.015f;
    scene.material.ipcStiffness = 1e4f;
    scene.material.enableSelfContact = false;
    scene.colliders.push_back(AnalyticCollider::makePlane(Vec3{0.0f, 1.0f, 0.0f}, 0.0f, 0.3f));
    return scene;
}

Result<ProceduralScene> makeOodFineStiffClothScene(uint32_t nx, uint32_t ny, float stiffnessMultiplier) {
    auto res = makeClothDrapeScene(nx, ny, 1.6f, stiffnessMultiplier);
    if (!res.ok()) {
        return res.status();
    }
    res.value().name = "cloth_ood_fine_stiff";
    return res;
}

Status exportMeshObj(const std::filesystem::path& path,
                     const DeformableTopology& topo,
                     std::span<const Vec3> positions,
                     std::span<const Vec3> normals) {
    if (positions.size() != topo.vertexCount) {
        return Status::error(StatusCode::InvalidArgument, "exportMeshObj: positions size mismatch");
    }
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream ofs(path, std::ios::trunc);
    if (!ofs) {
        return Status::error(StatusCode::IoError, "exportMeshObj: cannot open output file");
    }

    ofs << "# CyNDO Exported Mesh (100% Clean-Room MIT)\n";
    ofs << std::fixed << std::setprecision(6);
    for (uint32_t i = 0; i < topo.vertexCount; ++i) {
        ofs << "v " << positions[i].x << ' ' << positions[i].y << ' ' << positions[i].z << '\n';
    }
    const bool hasNormals = (normals.size() == topo.vertexCount);
    if (hasNormals) {
        for (uint32_t i = 0; i < topo.vertexCount; ++i) {
            ofs << "vn " << normals[i].x << ' ' << normals[i].y << ' ' << normals[i].z << '\n';
        }
    }
    for (const auto& tri : topo.triangles) {
        const uint32_t a = tri.v[0] + 1u;
        const uint32_t b = tri.v[1] + 1u;
        const uint32_t c = tri.v[2] + 1u;
        if (hasNormals) {
            ofs << "f " << a << "//" << a << ' ' << b << "//" << b << ' ' << c << "//" << c << '\n';
        } else {
            ofs << "f " << a << ' ' << b << ' ' << c << '\n';
        }
    }
    return ofs.good() ? Status::success() : Status::error(StatusCode::IoError, "exportMeshObj: write error");
}

} // namespace cyndo
