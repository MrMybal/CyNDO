// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cyndo/core/types.hpp"

#include <cstdint>

namespace cyndo {

enum class ColliderType : uint32_t {
    Plane = 0,
    Sphere = 1,
    Capsule = 2
};

// 64-byte POD collider layout mirrored identically in Slang (CyndoCollider)
struct AnalyticCollider {
    uint32_t type = 0;      // ColliderType
    float radius = 0.0f;    // Sphere/Capsule radius (Plane: offset along normal)
    float friction = 0.0f;  // Optional tangential friction coefficient
    uint32_t pad0 = 0;
    Vec3 p0{0.0f, 1.0f, 0.0f}; // Plane: unit normal; Sphere: center; Capsule: endpoint A
    float pad1 = 0.0f;
    Vec3 p1{0.0f, 0.0f, 0.0f}; // Capsule: endpoint B
    float pad2 = 0.0f;

    [[nodiscard]] static AnalyticCollider makePlane(const Vec3& normal, float offset, float friction = 0.0f) noexcept;
    [[nodiscard]] static AnalyticCollider makeSphere(const Vec3& center, float radius, float friction = 0.0f) noexcept;
    [[nodiscard]] static AnalyticCollider makeCapsule(const Vec3& a, const Vec3& b, float radius, float friction = 0.0f) noexcept;
};
static_assert(sizeof(AnalyticCollider) == 48, "AnalyticCollider must stay 48 bytes for Slang scalar layout");

struct ColliderQuery {
    float distance = 0.0f; // Signed distance (> 0 outside, <= 0 penetrating)
    Vec3 normal{0.0f, 1.0f, 0.0f}; // Unit outward normal (gradient of distance w.r.t. point)
};

[[nodiscard]] ColliderQuery evaluateCollider(const AnalyticCollider& c, const Vec3& x) noexcept;

// Closest point on triangle (a, b, c) to point p. Returns barycentric weights (w0, w1, w2) summing to 1.
struct TriangleClosestPoint {
    Vec3 closest{};
    float w0 = 0.0f;
    float w1 = 0.0f;
    float w2 = 0.0f;
    float distSq = 0.0f;
};

[[nodiscard]] TriangleClosestPoint closestPointOnTriangle(
    const Vec3& p, const Vec3& a, const Vec3& b, const Vec3& c) noexcept;

// Closest points on segments (a0, a1) and (b0, b1). Returns parameters s, t in [0, 1].
struct SegmentClosestPoints {
    Vec3 pA{};
    Vec3 pB{};
    float s = 0.0f;
    float t = 0.0f;
    float distSq = 0.0f;
};

[[nodiscard]] SegmentClosestPoints closestPointsBetweenSegments(
    const Vec3& a0, const Vec3& a1, const Vec3& b0, const Vec3& b1) noexcept;

} // namespace cyndo
