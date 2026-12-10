// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#include "cyndo/core/ccd.hpp"

#include <algorithm>
#include <cmath>

namespace cyndo {

namespace {

// Evaluates signed distance of x(t) = x0 + t * dx to analytic collider
float colliderDistAt(const AnalyticCollider& c, const Vec3& x0, const Vec3& dx, float t) noexcept {
    return evaluateCollider(c, x0 + dx * t).distance;
}

// Moller-Trumbore strict open-segment vs triangle intersection test for static penetration audit
bool segmentIntersectsTriangle(const Vec3& p0, const Vec3& p1,
                               const Vec3& a, const Vec3& b, const Vec3& c) noexcept {
    const Vec3 dir = p1 - p0;
    const Vec3 e1 = b - a;
    const Vec3 e2 = c - a;
    const Vec3 h = cross(dir, e2);
    const float det = dot(e1, h);
    if (std::abs(det) < 1e-10f) {
        return false;
    }
    const float invDet = 1.0f / det;
    const Vec3 s = p0 - a;
    const float u = invDet * dot(s, h);
    if (u <= 1e-5f || u >= 1.0f - 1e-5f) {
        return false;
    }
    const Vec3 q = cross(s, e1);
    const float v = invDet * dot(dir, q);
    if (v <= 1e-5f || u + v >= 1.0f - 1e-5f) {
        return false;
    }
    const float t = invDet * dot(e2, q);
    return t > 1e-5f && t < 1.0f - 1e-5f;
}

} // namespace

float ccdPointAnalyticCollider(const AnalyticCollider& c,
                               const Vec3& x0,
                               const Vec3& dx,
                               float minSeparation) noexcept {
    const float dxLen = length(dx);
    if (dxLen <= 1e-12f) {
        return 1.0f;
    }

    const auto type = static_cast<ColliderType>(c.type);
    if (type == ColliderType::Plane) {
        const float d0 = dot(c.p0, x0) - c.radius;
        const float vn = dot(c.p0, dx);
        if (vn >= 0.0f) {
            return 1.0f; // Moving away or parallel
        }
        if (d0 <= minSeparation) {
            return 0.0f;
        }
        const float toi = (d0 - minSeparation) / (-vn);
        return std::clamp(toi, 0.0f, 1.0f);
    }

    if (type == ColliderType::Sphere) {
        // Exact quadratic: ||(x0 - center) + t * dx||^2 = (radius + minSeparation)^2
        const float rEff = c.radius + minSeparation;
        const Vec3 m = x0 - c.p0;
        const float cTerm = dot(m, m) - rEff * rEff;
        if (cTerm <= 0.0f) {
            // Already inside margin: allow moving outward only
            return (dot(m, dx) > 0.0f) ? 1.0f : 0.0f;
        }
        const float bTerm = dot(m, dx);
        if (bTerm >= 0.0f) {
            return 1.0f; // Moving away from sphere
        }
        const float aTerm = dot(dx, dx);
        const float disc = bTerm * bTerm - aTerm * cTerm;
        if (disc < 0.0f) {
            return 1.0f; // Misses sphere
        }
        const float toi = (-bTerm - std::sqrt(disc)) / aTerm;
        if (toi < 0.0f) {
            return 1.0f;
        }
        return std::clamp(toi, 0.0f, 1.0f);
    }

    // Capsule: exact conservative advancement (1-Lipschitz distance field!)
    const float d0 = colliderDistAt(c, x0, dx, 0.0f);
    if (d0 <= minSeparation) {
        const ColliderQuery q0 = evaluateCollider(c, x0);
        return (dot(q0.normal, dx) > 0.0f) ? 1.0f : 0.0f;
    }
    float t = 0.0f;
    for (int iter = 0; iter < 24; ++iter) {
        const float d = colliderDistAt(c, x0, dx, t) - minSeparation;
        if (d <= 1e-6f) {
            return t;
        }
        const float dtStep = d / dxLen;
        if (t + dtStep >= 1.0f) {
            return 1.0f;
        }
        t += dtStep;
    }
    return std::clamp(t, 0.0f, 1.0f);
}

float ccdVertexTriangle(const Vec3& p0, const Vec3& dp,
                        const Vec3& a0, const Vec3& da,
                        const Vec3& b0, const Vec3& db,
                        const Vec3& c0, const Vec3& dc,
                        float minSeparation,
                        uint32_t maxIters) noexcept {
    // Conservative advancement (guaranteed lower bound on TOI because distance is L-Lipschitz!)
    const float maxRelSpeed = length(dp - da) + std::max({length(db - da), length(dc - da), 0.0f});
    // Tighter Lipschitz bound on ||p(t) - (w0*a(t) + w1*b(t) + w2*c(t))||:
    const float lip = std::max({length(dp - da), length(dp - db), length(dp - dc)});
    if (lip <= 1e-12f) {
        (void)maxRelSpeed;
        return 1.0f;
    }

    float t = 0.0f;
    for (uint32_t iter = 0; iter < maxIters; ++iter) {
        const Vec3 pt = p0 + dp * t;
        const Vec3 at = a0 + da * t;
        const Vec3 bt = b0 + db * t;
        const Vec3 ct = c0 + dc * t;
        const TriangleClosestPoint cp = closestPointOnTriangle(pt, at, bt, ct);
        const float dist = std::sqrt(std::max(0.0f, cp.distSq));
        const float gap = dist - minSeparation;
        if (gap <= 1e-6f) {
            if (iter == 0u) {
                // Check if separating
                const Vec3 relVel = dp - (da * cp.w0 + db * cp.w1 + dc * cp.w2);
                const Vec3 sepDir = pt - cp.closest;
                if (dot(sepDir, relVel) > 0.0f) {
                    return 1.0f;
                }
            }
            return t;
        }
        const float dtStep = gap / lip;
        if (t + dtStep >= 1.0f) {
            return 1.0f;
        }
        t += dtStep;
    }
    return std::clamp(t, 0.0f, 1.0f);
}

float ccdEdgeEdge(const Vec3& a0, const Vec3& da0,
                  const Vec3& a1, const Vec3& da1,
                  const Vec3& b0, const Vec3& db0,
                  const Vec3& b1, const Vec3& db1,
                  float minSeparation,
                  uint32_t maxIters) noexcept {
    const float lip = std::max({
        length(da0 - db0), length(da0 - db1),
        length(da1 - db0), length(da1 - db1)
    });
    if (lip <= 1e-12f) {
        return 1.0f;
    }

    float t = 0.0f;
    for (uint32_t iter = 0; iter < maxIters; ++iter) {
        const Vec3 pa0 = a0 + da0 * t;
        const Vec3 pa1 = a1 + da1 * t;
        const Vec3 pb0 = b0 + db0 * t;
        const Vec3 pb1 = b1 + db1 * t;
        const SegmentClosestPoints cp = closestPointsBetweenSegments(pa0, pa1, pb0, pb1);
        const float dist = std::sqrt(std::max(0.0f, cp.distSq));
        const float gap = dist - minSeparation;
        if (gap <= 1e-6f) {
            if (iter == 0u) {
                const Vec3 velA = da0 * (1.0f - cp.s) + da1 * cp.s;
                const Vec3 velB = db0 * (1.0f - cp.t) + db1 * cp.t;
                if (dot(cp.pA - cp.pB, velA - velB) > 0.0f) {
                    return 1.0f;
                }
            }
            return t;
        }
        const float dtStep = gap / lip;
        if (t + dtStep >= 1.0f) {
            return 1.0f;
        }
        t += dtStep;
    }
    return std::clamp(t, 0.0f, 1.0f);
}

CcdResult computeSafeCcdStep(const DeformableTopology& topo,
                             std::span<const Vec3> x0,
                             std::span<const Vec3> dx,
                             std::span<const AnalyticCollider> colliders,
                             const BroadphaseContacts* sweptContacts,
                             const CcdParams& params) {
    CcdResult res;
    res.maxSafeAlpha = 1.0f;
    const uint32_t V = topo.vertexCount;

    // 1. Analytic colliders
    if (!colliders.empty()) {
        for (uint32_t i = 0; i < V; ++i) {
            if (topo.pinnedMask[i]) {
                continue;
            }
            for (const auto& col : colliders) {
                const float toi = ccdPointAnalyticCollider(col, x0[i], dx[i], params.minSeparation);
                if (toi < 1.0f) {
                    ++res.colliderHits;
                    res.maxSafeAlpha = std::min(res.maxSafeAlpha, toi * params.safetyFactor);
                }
            }
        }
    }

    // 2. Self-contact VF & EE CCD
    if (params.checkSelfContacts && sweptContacts != nullptr) {
        for (const auto& pair : sweptContacts->vfPairs) {
            const auto& tri = topo.triangles[pair.triIndex];
            const float toi = ccdVertexTriangle(
                x0[pair.vertex], dx[pair.vertex],
                x0[tri.v[0]], dx[tri.v[0]],
                x0[tri.v[1]], dx[tri.v[1]],
                x0[tri.v[2]], dx[tri.v[2]],
                params.minSeparation, params.maxBisectIters);
            if (toi < 1.0f) {
                ++res.vfHits;
                res.maxSafeAlpha = std::min(res.maxSafeAlpha, toi * params.safetyFactor);
            }
        }

        for (const auto& pair : sweptContacts->eePairs) {
            const auto& eA = topo.edges[pair.edgeA];
            const auto& eB = topo.edges[pair.edgeB];
            const float toi = ccdEdgeEdge(
                x0[eA.v0], dx[eA.v0], x0[eA.v1], dx[eA.v1],
                x0[eB.v0], dx[eB.v0], x0[eB.v1], dx[eB.v1],
                params.minSeparation, params.maxBisectIters);
            if (toi < 1.0f) {
                ++res.eeHits;
                res.maxSafeAlpha = std::min(res.maxSafeAlpha, toi * params.safetyFactor);
            }
        }
    }

    res.maxSafeAlpha = std::clamp(res.maxSafeAlpha, 0.0f, 1.0f);
    return res;
}

PenetrationReport auditPenetrations(const DeformableTopology& topo,
                                    std::span<const Vec3> x,
                                    std::span<const AnalyticCollider> colliders) {
    PenetrationReport rep;
    const uint32_t V = topo.vertexCount;

    for (uint32_t i = 0; i < V; ++i) {
        for (const auto& col : colliders) {
            const ColliderQuery q = evaluateCollider(col, x[i]);
            rep.minColliderDistance = std::min(rep.minColliderDistance, q.distance);
            if (q.distance < -1e-5f) {
                ++rep.colliderPenetrations;
            }
        }
    }

    // Broadphase-accelerated exact edge-triangle self-intersection check + inter-layer distance
    if (!topo.triangles.empty() && !topo.edges.empty()) {
        SpatialHashBroadphase bp;
        BroadphaseContacts contacts;
        bp.buildAndQuery(topo, x, 0.05f, contacts, false);

        for (const auto& pair : contacts.vfPairs) {
            const auto& tri = topo.triangles[pair.triIndex];
            const uint32_t lV = topo.layerIds[pair.vertex];
            const uint32_t lT = topo.layerIds[tri.v[0]];
            if (lV != lT) {
                const auto cp = closestPointOnTriangle(x[pair.vertex], x[tri.v[0]], x[tri.v[1]], x[tri.v[2]]);
                rep.minInterLayerDistance = std::min(rep.minInterLayerDistance, std::sqrt(std::max(0.0f, cp.distSq)));
            }
        }

        // Check every edge against nearby triangles (using VF candidates' triangles + edge endpoints)
        const uint32_t E = static_cast<uint32_t>(topo.edges.size());
        const uint32_t T = static_cast<uint32_t>(topo.triangles.size());
        // Build quick triangle AABBs
        std::vector<Vec3> tMin(T), tMax(T);
        for (uint32_t t = 0; t < T; ++t) {
            const auto& tri = topo.triangles[t];
            const Vec3& a = x[tri.v[0]];
            const Vec3& b = x[tri.v[1]];
            const Vec3& c = x[tri.v[2]];
            tMin[t] = {std::min({a.x, b.x, c.x}), std::min({a.y, b.y, c.y}), std::min({a.z, b.z, c.z})};
            tMax[t] = {std::max({a.x, b.x, c.x}), std::max({a.y, b.y, c.y}), std::max({a.z, b.z, c.z})};
        }
        // Only run full O(E*T) AABB-filtered exact Moller-Trumbore on reasonable sizes (<= 8000 triangles)
        if (T <= 8000u) {
            for (uint32_t e = 0; e < E; ++e) {
                const auto& ed = topo.edges[e];
                const Vec3& p0 = x[ed.v0];
                const Vec3& p1 = x[ed.v1];
                const Vec3 eMin{std::min(p0.x, p1.x), std::min(p0.y, p1.y), std::min(p0.z, p1.z)};
                const Vec3 eMax{std::max(p0.x, p1.x), std::max(p0.y, p1.y), std::max(p0.z, p1.z)};
                for (uint32_t t = 0; t < T; ++t) {
                    if (eMax.x < tMin[t].x || eMin.x > tMax[t].x ||
                        eMax.y < tMin[t].y || eMin.y > tMax[t].y ||
                        eMax.z < tMin[t].z || eMin.z > tMax[t].z) {
                        continue;
                    }
                    const auto& tri = topo.triangles[t];
                    if (ed.v0 == tri.v[0] || ed.v0 == tri.v[1] || ed.v0 == tri.v[2] ||
                        ed.v1 == tri.v[0] || ed.v1 == tri.v[1] || ed.v1 == tri.v[2]) {
                        continue;
                    }
                    if (segmentIntersectsTriangle(p0, p1, x[tri.v[0]], x[tri.v[1]], x[tri.v[2]])) {
                        ++rep.selfIntersections;
                    }
                }
            }
        }
    }

    return rep;
}

} // namespace cyndo
