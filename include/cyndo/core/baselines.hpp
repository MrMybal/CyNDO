// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cyndo/core/ccd.hpp"
#include "cyndo/core/colliders.hpp"
#include "cyndo/core/energies.hpp"
#include "cyndo/core/topology.hpp"
#include "cyndo/core/types.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace cyndo {

struct BaselineIterationRecord {
    uint32_t iteration = 0;
    double energy = 0.0;
    double gradNorm = 0.0;
    double elapsedMs = 0.0;
    float alpha = 1.0f;
};

struct BaselineSolveResult {
    double initialEnergy = 0.0;
    double finalEnergy = 0.0;
    double totalMs = 0.0;
    std::vector<BaselineIterationRecord> trace;
};

// Preconditioned Gradient Descent with diagonal mass+stiffness scaling + CCD backtracking line search
BaselineSolveResult solvePreconditionedGD(const DeformableTopology& topo,
                                          const PhysicsMaterial& mat,
                                          float dt,
                                          std::span<Vec3> x,
                                          std::span<const Vec3> xTilde,
                                          std::span<const Vec3> xPrev,
                                          std::span<const AnalyticCollider> colliders,
                                          uint32_t iterations,
                                          bool enableCcd = true);

// L-BFGS (m=5 history) with CCD backtracking line search
BaselineSolveResult solveLbfgs(const DeformableTopology& topo,
                               const PhysicsMaterial& mat,
                               float dt,
                               std::span<Vec3> x,
                               std::span<const Vec3> xTilde,
                               std::span<const Vec3> xPrev,
                               std::span<const AnalyticCollider> colliders,
                               uint32_t iterations,
                               uint32_t historyM = 5u,
                               bool enableCcd = true);

// Vertex Block Descent (VBD, Chen et al. 2024): Gauss-Seidel per-vertex 3x3 local Newton step
// with graph coloring / sequential sweep + local CCD safeguard
BaselineSolveResult solveVbd(const DeformableTopology& topo,
                             const PhysicsMaterial& mat,
                             float dt,
                             std::span<Vec3> x,
                             std::span<const Vec3> xTilde,
                             std::span<const Vec3> xPrev,
                             std::span<const AnalyticCollider> colliders,
                             uint32_t iterations,
                             bool enableCcd = true);

} // namespace cyndo
