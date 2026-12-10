// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cyndo/core/colliders.hpp"
#include "cyndo/core/energies.hpp"
#include "cyndo/core/gnn.hpp"
#include "cyndo/core/topology.hpp"

#include <string>

namespace cyndo {

struct GradCheckReport {
    bool passed = false;
    double maxAbsError = 0.0;
    double maxRelError = 0.0;
    uint32_t checkedDofs = 0;
    std::string summary;
};

// Central finite-difference check of computeIncrementalPotentialAndGrad()
[[nodiscard]] GradCheckReport checkEnergyGradients(const DeformableTopology& topo,
                                                   const PhysicsMaterial& mat,
                                                   float dt,
                                                   std::span<const Vec3> x,
                                                   std::span<const Vec3> xTilde,
                                                   std::span<const Vec3> xPrev,
                                                   std::span<const AnalyticCollider> colliders,
                                                   const BroadphaseContacts* selfContacts = nullptr,
                                                   double eps = 1e-4,
                                                   double relTol = 2e-2);

// Central finite-difference check of graphNeighborAggregateBackward()
[[nodiscard]] GradCheckReport checkGraphAggregateBackward(const CsrGraph& graph,
                                                          uint32_t nodeDim = kNodeLatentDim,
                                                          double eps = 1e-3,
                                                          double relTol = 1e-2);

// Central finite-difference check of full CpuGnnModel::backwardAccumulate() (input + parameter grads)
[[nodiscard]] GradCheckReport checkGnnModelBackward(const CsrGraph& graph,
                                                    const CpuGnnModel& model,
                                                    double eps = 1e-3,
                                                    double relTol = 3e-2);

} // namespace cyndo
