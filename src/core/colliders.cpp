// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#include "cyndo/core/colliders.hpp"

#include <algorithm>
#include <cmath>

namespace cyndo {

AnalyticCollider AnalyticCollider::makePlane(const Vec3& normal, float offset, float friction) noexcept {
    AnalyticCollider c;
    c.type = static_cast<uint32_t>(ColliderType::Plane);
    c.p0 = normalizeSafe(normal);
    c.radius = offset;
    c.friction = friction;
    return c;
}

AnalyticCollider AnalyticCollider::makeSphere(const Vec3& center, float radius, float friction) noexcept {
    AnalyticCollider c;
    c.type = static_cast<uint32_t>(ColliderType::Sphere);
    c.p0 = center;
    c.radius = radius;
    c.friction = friction;
    return c;
}

AnalyticCollider AnalyticCollider::makeCapsule(const Vec3& a, const Vec3& b, float radius, float friction) noexcept {
    AnalyticCollider c;
    c.type = static_cast<uint32_t>(ColliderType::Capsule);
    c.p0 = a;
    c.p1 = b;
    c.radius = radius;
    c.friction = friction;
    return c;
}

ColliderQuery evaluateCollider(const AnalyticCollider& c, const Vec3& x) noexcept {
    ColliderQuery q;
    const auto type = static_cast<ColliderType>(c.type);
    if (type == ColliderType::Plane) {
        q.normal = c.p0;
        q.distance = dot(c.p0, x) - c.radius;
        return q;
    }
    if (type == ColliderType::Sphere) {
        const Vec3 v = x - c.p0;
        const float len = length(v);
        q.normal = (len > 1e-12f) ? (v / len) : Vec3{0.0f, 1.0f, 0.0f};
        q.distance = len - c.radius;
        return q;
    }
    // Capsule
    const Vec3 ab = c.p1 - c.p0;
    const float abSq = lengthSq(ab);
    const float t = (abSq > 1e-12f) ? std::clamp(dot(x - c.p0, ab) / abSq, 0.0f, 1.0f) : 0.0f;
    const Vec3 closest = c.p0 + ab * t;
    const Vec3 v = x - closest;
    const float len = length(v);
    q.normal = (len > 1e-12f) ? (v / len) : Vec3{0.0f, 1.0f, 0.0f};
    q.distance = len - c.radius;
    return q;
}

TriangleClosestPoint closestPointOnTriangle(
    const Vec3& p, const Vec3& a, const Vec3& b, const Vec3& c) noexcept {
    // Standard Voronoi-region closest point on triangle (Ericson, Real-Time Collision Detection)
    const Vec3 ab = b - a;
    const Vec3 ac = c - a;
    const Vec3 ap = p - a;
    const float d1 = dot(ab, ap);
    const float d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) {
        return {a, 1.0f, 0.0f, 0.0f, lengthSq(p - a)};
    }

    const Vec3 bp = p - b;
    const float d3 = dot(ab, bp);
    const float d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) {
        return {b, 0.0f, 1.0f, 0.0f, lengthSq(p - b)};
    }

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const float v = d1 / (d1 - d3);
        const Vec3 q = a + ab * v;
        return {q, 1.0f - v, v, 0.0f, lengthSq(p - q)};
    }

    const Vec3 cp = p - c;
    const float d5 = dot(ab, cp);
    const float d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) {
        return {c, 0.0f, 0.0f, 1.0f, lengthSq(p - c)};
    }

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const float w = d2 / (d2 - d6);
        const Vec3 q = a + ac * w;
        return {q, 1.0f - w, 0.0f, w, lengthSq(p - q)};
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        const Vec3 q = b + (c - b) * w;
        return {q, 0.0f, 1.0f - w, w, lengthSq(p - q)};
    }

    const float denom = 1.0f / (va + vb + vc);
    const float v = vb * denom;
    const float w = vc * denom;
    const float u = 1.0f - v - w;
    const Vec3 q = a * u + b * v + c * w;
    return {q, u, v, w, lengthSq(p - q)};
}

SegmentClosestPoints closestPointsBetweenSegments(
    const Vec3& a0, const Vec3& a1, const Vec3& b0, const Vec3& b1) noexcept {
    const Vec3 d1 = a1 - a0;
    const Vec3 d2 = b1 - b0;
    const Vec3 r = a0 - b0;
    const float a = dot(d1, d1);
    const float e = dot(d2, d2);
    const float f = dot(d2, r);
    constexpr float kEps = 1e-12f;

    float s = 0.0f;
    float t = 0.0f;
    if (a <= kEps && e <= kEps) {
        s = t = 0.0f;
    } else if (a <= kEps) {
        s = 0.0f;
        t = std::clamp(f / e, 0.0f, 1.0f);
    } else {
        const float c = dot(d1, r);
        if (e <= kEps) {
            t = 0.0f;
            s = std::clamp(-c / a, 0.0f, 1.0f);
        } else {
            const float b = dot(d1, d2);
            const float denom = a * e - b * b;
            if (denom > kEps) {
                s = std::clamp((b * f - c * e) / denom, 0.0f, 1.0f);
            } else {
                s = 0.0f;
            }
            t = (b * s + f) / e;
            if (t < 0.0f) {
                t = 0.0f;
                s = std::clamp(-c / a, 0.0f, 1.0f);
            } else if (t > 1.0f) {
                t = 1.0f;
                s = std::clamp((b - c) / a, 0.0f, 1.0f);
            }
        }
    }

    const Vec3 pA = a0 + d1 * s;
    const Vec3 pB = b0 + d2 * t;
    return {pA, pB, s, t, lengthSq(pA - pB)};
}

} // namespace cyndo
