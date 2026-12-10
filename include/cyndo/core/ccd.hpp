// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cyndo/core/colliders.hpp"
#include "cyndo/core/spatial_hash.hpp"
#include "cyndo/core/topology.hpp"
#include "cyndo/core/types.hpp"

#include <span>

namespace cyndo {

struct CcdParams {
    float safetyFactor = 0.8f;      // Conservative truncation factor on TOI in (0, 1)
    float minSeparation = 1e-4f;    // Minimum allowed separation distance
    uint32_t maxBisectIters = 24u;  // Precision for conservative advancement / root refinement
    bool checkSelfContacts = true;
};

struct CcdResult {
    float maxSafeAlpha = 1.0f;      // Maximum penetration-free step fraction in [0, 1]
    uint32_t colliderHits = 0;
    uint32_t vfHits = 0;
    uint32_t eeHits = 0;
};

// Analytic continuous collision detection for a point moving linearly x(t) = x0 + t * dx, t in [0, 1],
// against an analytic collider (plane, sphere, capsule). Returns first TOI in [0, 1] or 1.0 if collision-free.
[[nodiscard]] float ccdPointAnalyticCollider(const AnalyticCollider& c,
                                             const Vec3& x0,
                                             const Vec3& dx,
                                             float minSeparation = 1e-4f) noexcept;

// Continuous vertex-triangle collision detection for p(t) = p0 + t*dp against triangle a(t), b(t), c(t).
// Uses exact cubic coplanarity roots + conservative distance advancement. Returns TOI in [0, 1] or 1.0.
[[nodiscard]] float ccdVertexTriangle(const Vec3& p0, const Vec3& dp,
                                      const Vec3& a0, const Vec3& da,
                                      const Vec3& b0, const Vec3& db,
                                      const Vec3& c0, const Vec3& dc,
                                      float minSeparation = 1e-4f,
                                      uint32_t maxIters = 24u) noexcept;

// Continuous edge-edge collision detection for segment (a0,a1) vs (b0,b1). Returns TOI in [0, 1] or 1.0.
[[nodiscard]] float ccdEdgeEdge(const Vec3& a0, const Vec3& da0,
                                const Vec3& a1, const Vec3& da1,
                                const Vec3& b0, const Vec3& db0,
                                const Vec3& b1, const Vec3& db1,
                                float minSeparation = 1e-4f,
                                uint32_t maxIters = 24u) noexcept;

// Computes global penetration-free step fraction alpha in [0, 1] for X(t) = x0 + t * dx.
[[nodiscard]] CcdResult computeSafeCcdStep(const DeformableTopology& topo,
                                           std::span<const Vec3> x0,
                                           std::span<const Vec3> dx,
                                           std::span<const AnalyticCollider> colliders,
                                           const BroadphaseContacts* sweptContacts,
                                           const CcdParams& params = {});

// Counts exact static penetrations / intersections (for validation tests):
//   colliderPenetrations: vertices with signed distance < 0 to any analytic collider
//   selfIntersections: non-adjacent edge-triangle crossings (exact Moller-Trumbore test)
struct PenetrationReport {
    uint32_t colliderPenetrations = 0;
    uint32_t selfIntersections = 0;
    float minColliderDistance = 1e9f;
    float minInterLayerDistance = 1e9f;
};

[[nodiscard]] PenetrationReport auditPenetrations(const DeformableTopology& topo,
                                                  std::span<const Vec3> x,
                                                  std::span<const AnalyticCollider> colliders);

} // namespace cyndo
