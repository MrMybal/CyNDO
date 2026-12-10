// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cyndo/core/ccd.hpp"
#include "cyndo/core/colliders.hpp"
#include "cyndo/core/energies.hpp"
#include "cyndo/core/gnn.hpp"
#include "cyndo/core/spatial_hash.hpp"
#include "cyndo/core/topology.hpp"
#include "cyndo/core/types.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace cyndo {

struct SolverOptions {
    uint32_t iterations = 8u;
    float dt = 1.0f / 60.0f;
    Vec3 gravity{0.0f, -9.81f, 0.0f};
    float velocityDamping = 0.995f;
    bool enableCcd = true;
    bool enableLineSearch = true;
    bool enableGdFallback = true;
    bool useEmaWeights = true;
    bool useContactGraphEdges = false;
    cynnl::CpuPrecisionMode precision = cynnl::CpuPrecisionMode::Fp32;
    CcdParams ccd{};
};

struct StepMetrics {
    double initialEnergy = 0.0;
    double finalEnergy = 0.0;
    double totalMs = 0.0;
    uint32_t fallbackCount = 0;
    float minAlpha = 1.0f;
    std::vector<double> energyPerIter;
    std::vector<double> msPerIter;
};

// Pure CPU CyNDO simulation session (zero Vulkan, deterministic, IParallelExecutor-friendly)
class CpuNdoSession {
public:
    CpuNdoSession() = default;

    [[nodiscard]] static Result<CpuNdoSession> create(DeformableTopology topology,
                                                      PhysicsMaterial material,
                                                      const CpuGnnModel* model);

    void setModel(const CpuGnnModel* model) noexcept { model_ = model; }
    void setMaterial(const PhysicsMaterial& mat) noexcept { material_ = mat; }
    void setPositions(std::span<const Vec3> pos);
    void setVelocities(std::span<const Vec3> vel);
    void setPinnedTarget(uint32_t vertex, const Vec3& pos);
    void resetToRest();

    [[nodiscard]] const DeformableTopology& topology() const noexcept { return topo_; }
    [[nodiscard]] const PhysicsMaterial& material() const noexcept { return material_; }
    [[nodiscard]] std::span<const Vec3> positions() const noexcept { return x_; }
    [[nodiscard]] std::span<Vec3> mutablePositions() noexcept { return x_; }
    [[nodiscard]] std::span<const Vec3> velocities() const noexcept { return v_; }
    [[nodiscard]] std::span<Vec3> mutableVelocities() noexcept { return v_; }
    [[nodiscard]] std::span<const Vec3> normals() const noexcept { return normals_; }

    // Runs one full implicit Euler time step (inertial prediction -> K CyNDO iterations + IPC + CCD -> velocity update)
    StepMetrics step(std::span<const AnalyticCollider> colliders, const SolverOptions& opts = {});

    // Runs K CyNDO iterations starting from a given x and xTilde (useful for direct solver comparisons & benchmarks)
    StepMetrics solveIncrementalPotential(std::span<const Vec3> xTilde,
                                          std::span<const Vec3> xPrev,
                                          std::span<const AnalyticCollider> colliders,
                                          const SolverOptions& opts = {});

    void recomputeNormals();

private:
    DeformableTopology topo_;
    PhysicsMaterial material_;
    const CpuGnnModel* model_ = nullptr;

    Vector<Vec3> x_;
    Vector<Vec3> v_;
    Vector<Vec3> xPrev_;
    Vector<Vec3> xTilde_;
    Vector<Vec3> normals_;
    Vector<Vec3> grad_;
    Vector<Vec3> dx_;
    Vector<Vec3> trialX_;
    Vector<float> contactMag_;
    std::vector<float> features_;
    std::vector<float> rawOut_;
    OptimizerHistory history_;
    SpatialHashBroadphase broadphase_;
};

} // namespace cyndo
