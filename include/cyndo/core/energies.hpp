// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cyndo/core/colliders.hpp"
#include "cyndo/core/spatial_hash.hpp"
#include "cyndo/core/topology.hpp"
#include "cyndo/core/types.hpp"

#include <span>

namespace cyndo {

struct PhysicsMaterial {
    // Cloth membrane (Baraff-Witkin / StVK)
    float stretchU = 200.0f;
    float stretchV = 200.0f;
    float areaStiffness = 50.0f;
    float shearStiffness = 80.0f;
    // Cloth quadratic isometric bending
    float bendingStiffness = 0.05f;
    // Softbody Stable Neo-Hookean (Lamé parameters)
    float neoHookeanMu = 5000.0f;
    float neoHookeanLambda = 10000.0f;
    // IPC C2 Contact Barrier
    float dHat = 0.015f;             // Activation distance > 0
    float ipcStiffness = 1e4f;       // Barrier stiffness kappa
    // Optional IPC C1 tangential friction
    bool enableFriction = false;
    float frictionMu = 0.2f;
    float frictionEpsV = 1e-3f;      // Velocity/displacement threshold
    // Self-contact / multi-layer mesh contacts
    bool enableSelfContact = true;
    bool enableEdgeEdgeContact = true;
};

struct EnergyBreakdown {
    double total = 0.0;
    double inertia = 0.0;
    double membrane = 0.0;
    double bending = 0.0;
    double neoHookean = 0.0;
    double ipcCollider = 0.0;
    double ipcSelf = 0.0;
    double friction = 0.0;
};

// IPC C2 logarithmic barrier b(d) = -kappa * (d - dHat)^2 * ln(d / dHat) for 0 < d < dHat
[[nodiscard]] double ipcBarrierEnergy(double d, double dHat, double kappa) noexcept;
[[nodiscard]] double ipcBarrierDeriv(double d, double dHat, double kappa) noexcept;
[[nodiscard]] double ipcBarrierSecondDeriv(double d, double dHat, double kappa) noexcept;

// Smooth C1 IPC friction energy f0(r) and scaled derivative f1(r) = f0'(r)/r
[[nodiscard]] double ipcFrictionF0(double r, double epsV) noexcept;
[[nodiscard]] double ipcFrictionF1(double r, double epsV) noexcept;

// Evaluates exact total incremental potential E(X) and its exact analytic gradient dE/dX.
// If outGrad is non-empty, it is overwritten with the exact gradient (zeroed on pinned vertices if zeroPinnedGrad=true).
// If outContactMag is non-empty (size vertexCount), stores per-vertex contact gradient norm for GNN contact features.
EnergyBreakdown computeIncrementalPotentialAndGrad(
    const DeformableTopology& topo,
    const PhysicsMaterial& mat,
    float dt,
    std::span<const Vec3> x,
    std::span<const Vec3> xTilde,
    std::span<const Vec3> xPrev, // Used only when mat.enableFriction is true
    std::span<const AnalyticCollider> colliders,
    const BroadphaseContacts* selfContacts,
    std::span<Vec3> outGrad,
    std::span<float> outContactMag = {},
    bool zeroPinnedGrad = true);

} // namespace cyndo
