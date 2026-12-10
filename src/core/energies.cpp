// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#include "cyndo/core/energies.hpp"

#include <algorithm>
#include <cmath>

namespace cyndo {

double ipcBarrierEnergy(double d, double dHat, double kappa) noexcept {
    if (d >= dHat || dHat <= 0.0 || kappa <= 0.0) {
        return 0.0;
    }
    const double dSafe = std::max(d, 1e-12);
    const double diff = dSafe - dHat;
    return -kappa * diff * diff * std::log(dSafe / dHat);
}

double ipcBarrierDeriv(double d, double dHat, double kappa) noexcept {
    if (d >= dHat || dHat <= 0.0 || kappa <= 0.0) {
        return 0.0;
    }
    const double dSafe = std::max(d, 1e-12);
    const double diff = dSafe - dHat;
    return -kappa * (2.0 * diff * std::log(dSafe / dHat) + (diff * diff) / dSafe);
}

double ipcBarrierSecondDeriv(double d, double dHat, double kappa) noexcept {
    if (d >= dHat || dHat <= 0.0 || kappa <= 0.0) {
        return 0.0;
    }
    const double dSafe = std::max(d, 1e-12);
    const double diff = dSafe - dHat;
    // d/dd [ -kappa * (2(d-dHat) ln(d/dHat) + (d-dHat)^2 / d) ]
    // = -kappa * (2 ln(d/dHat) + 2(d-dHat)/d + 2(d-dHat)/d - (d-dHat)^2 / d^2)
    return -kappa * (2.0 * std::log(dSafe / dHat) + 4.0 * diff / dSafe - (diff * diff) / (dSafe * dSafe));
}

double ipcFrictionF0(double r, double epsV) noexcept {
    if (epsV <= 0.0) {
        return r;
    }
    if (r >= epsV) {
        return r;
    }
    const double u = r / epsV;
    return epsV * (-(u * u * u) / 3.0 + u * u + 1.0 / 3.0);
}

double ipcFrictionF1(double r, double epsV) noexcept {
    if (epsV <= 0.0) {
        return (r > 1e-12) ? (1.0 / r) : 0.0;
    }
    if (r >= epsV) {
        return 1.0 / r;
    }
    return (-r / (epsV * epsV)) + (2.0 / epsV);
}

EnergyBreakdown computeIncrementalPotentialAndGrad(
    const DeformableTopology& topo,
    const PhysicsMaterial& mat,
    float dt,
    std::span<const Vec3> x,
    std::span<const Vec3> xTilde,
    std::span<const Vec3> xPrev,
    std::span<const AnalyticCollider> colliders,
    const BroadphaseContacts* selfContacts,
    std::span<Vec3> outGrad,
    std::span<float> outContactMag,
    bool zeroPinnedGrad) {
    EnergyBreakdown eb{};
    const uint32_t V = topo.vertexCount;
    const bool wantGrad = !outGrad.empty();
    const bool wantContactMag = !outContactMag.empty();

    if (wantGrad) {
        std::fill(outGrad.begin(), outGrad.begin() + V, Vec3{0.0f, 0.0f, 0.0f});
    }
    if (wantContactMag) {
        std::fill(outContactMag.begin(), outContactMag.begin() + V, 0.0f);
    }

    const double invH2 = 1.0 / (static_cast<double>(dt) * static_cast<double>(dt));

    // 1. Inertial potential: (1 / 2h^2) sum_i m_i ||x_i - xTilde_i||^2
    for (uint32_t i = 0; i < V; ++i) {
        const Vec3 diff = x[i] - xTilde[i];
        const double coef = static_cast<double>(topo.masses[i]) * invH2;
        eb.inertia += 0.5 * coef * static_cast<double>(lengthSq(diff));
        if (wantGrad) {
            outGrad[i] += diff * static_cast<float>(coef);
        }
    }

    // 2. Cloth membrane energy (Baraff-Witkin / anisotropic StVK)
    if (!topo.triangles.empty() &&
        (mat.stretchU > 0.0f || mat.stretchV > 0.0f || mat.areaStiffness > 0.0f || mat.shearStiffness > 0.0f)) {
        for (const auto& tri : topo.triangles) {
            const Vec3& p0 = x[tri.v[0]];
            const Vec3& p1 = x[tri.v[1]];
            const Vec3& p2 = x[tri.v[2]];
            const Vec3 e1 = p1 - p0;
            const Vec3 e2 = p2 - p0;

            const Vec3 wu = e1 * tri.dmInv00 + e2 * tri.dmInv10;
            const Vec3 wv = e1 * tri.dmInv01 + e2 * tri.dmInv11;

            const double guu = 0.5 * (static_cast<double>(lengthSq(wu)) - 1.0);
            const double gvv = 0.5 * (static_cast<double>(lengthSq(wv)) - 1.0);
            const double guv = 0.5 * static_cast<double>(dot(wu, wv));

            const double ku = mat.stretchU;
            const double kv = mat.stretchV;
            const double ka = mat.areaStiffness;
            const double ks = mat.shearStiffness;

            const double psi = 0.5 * ku * guu * guu + 0.5 * kv * gvv * gvv + ka * guu * gvv + ks * guv * guv;
            eb.membrane += static_cast<double>(tri.restArea) * psi;

            if (wantGrad) {
                const float area = tri.restArea;
                const float dPsiDuu = static_cast<float>(ku * guu + ka * gvv);
                const float dPsiDvv = static_cast<float>(kv * gvv + ka * guu);
                const float dPsiDuv = static_cast<float>(2.0 * ks * guv);

                const Vec3 dEdWu = (wu * dPsiDuu + wv * (0.5f * dPsiDuv)) * area;
                const Vec3 dEdWv = (wv * dPsiDvv + wu * (0.5f * dPsiDuv)) * area;

                const Vec3 gE1 = dEdWu * tri.dmInv00 + dEdWv * tri.dmInv01;
                const Vec3 gE2 = dEdWu * tri.dmInv10 + dEdWv * tri.dmInv11;

                outGrad[tri.v[1]] += gE1;
                outGrad[tri.v[2]] += gE2;
                outGrad[tri.v[0]] -= (gE1 + gE2);
            }
        }
    }

    // 3. Cloth quadratic isometric bending energy
    if (!topo.hinges.empty() && mat.bendingStiffness > 0.0f) {
        const double kb = mat.bendingStiffness;
        for (const auto& h : topo.hinges) {
            const Vec3 q = x[h.v[0]] * h.coeff[0] +
                           x[h.v[1]] * h.coeff[1] +
                           x[h.v[2]] * h.coeff[2] +
                           x[h.v[3]] * h.coeff[3];
            const double kEff = kb * static_cast<double>(h.weight);
            eb.bending += 0.5 * kEff * static_cast<double>(lengthSq(q));
            if (wantGrad) {
                const Vec3 base = q * static_cast<float>(kEff);
                outGrad[h.v[0]] += base * h.coeff[0];
                outGrad[h.v[1]] += base * h.coeff[1];
                outGrad[h.v[2]] += base * h.coeff[2];
                outGrad[h.v[3]] += base * h.coeff[3];
            }
        }
    }

    // 4. Softbody Stable Neo-Hookean FEM (Smith et al. 2018)
    if (!topo.tetrahedra.empty() && (mat.neoHookeanMu > 0.0f || mat.neoHookeanLambda > 0.0f)) {
        const double mu = mat.neoHookeanMu;
        const double lam = std::max<double>(mat.neoHookeanLambda, 1e-6);
        const double alpha = 1.0 + mu / lam;
        const double restShift = (mu * mu) / (2.0 * lam);

        for (const auto& tet : topo.tetrahedra) {
            const Vec3& p0 = x[tet.v[0]];
            const Mat3 ds{x[tet.v[1]] - p0, x[tet.v[2]] - p0, x[tet.v[3]] - p0};
            const Mat3 F = ds * tet.dmInv;
            const double ic = static_cast<double>(F.frobeniusSq());
            const double J = static_cast<double>(F.det());
            const double jMinusA = J - alpha;

            const double psi = 0.5 * mu * (ic - 3.0) + 0.5 * lam * jMinusA * jMinusA - restShift;
            eb.neoHookean += static_cast<double>(tet.restVolume) * psi;

            if (wantGrad) {
                const Mat3 cofF = F.cofactor();
                const Mat3 P = F * static_cast<float>(mu) + cofF * static_cast<float>(lam * jMinusA);
                const Mat3 H = (P * tet.dmInv.transpose()) * tet.restVolume;
                const Vec3 g1 = H.col(0);
                const Vec3 g2 = H.col(1);
                const Vec3 g3 = H.col(2);
                outGrad[tet.v[1]] += g1;
                outGrad[tet.v[2]] += g2;
                outGrad[tet.v[3]] += g3;
                outGrad[tet.v[0]] -= (g1 + g2 + g3);
            }
        }
    }

    // 5. Analytic Collider IPC C2 Barrier (+ optional C1 tangential friction)
    const double dHat = mat.dHat;
    const double kappa = mat.ipcStiffness;
    if (!colliders.empty() && dHat > 0.0 && kappa > 0.0) {
        const bool doFriction = mat.enableFriction && !xPrev.empty();
        for (uint32_t i = 0; i < V; ++i) {
            for (const auto& col : colliders) {
                const ColliderQuery q = evaluateCollider(col, x[i]);
                if (q.distance < dHat) {
                    const double dVal = static_cast<double>(q.distance);
                    eb.ipcCollider += ipcBarrierEnergy(dVal, dHat, kappa);
                    const double bPrime = ipcBarrierDeriv(dVal, dHat, kappa);
                    if (wantGrad) {
                        const Vec3 gC = q.normal * static_cast<float>(bPrime);
                        outGrad[i] += gC;
                        if (wantContactMag) {
                            outContactMag[i] += length(gC);
                        }
                    }
                    if (doFriction) {
                        const float muF = (col.friction > 0.0f) ? col.friction : mat.frictionMu;
                        if (muF > 0.0f) {
                            // Lagged contact normal force from xPrev
                            const ColliderQuery qPrev = evaluateCollider(col, xPrev[i]);
                            const double lambdaN = std::max(0.0, -ipcBarrierDeriv(static_cast<double>(qPrev.distance), dHat, kappa));
                            if (lambdaN > 0.0) {
                                const Vec3 disp = x[i] - xPrev[i];
                                const Vec3 tang = disp - qPrev.normal * dot(disp, qPrev.normal);
                                const double r = static_cast<double>(length(tang));
                                eb.friction += static_cast<double>(muF) * lambdaN * ipcFrictionF0(r, mat.frictionEpsV);
                                if (wantGrad && r > 1e-12) {
                                    const float scale = static_cast<float>(static_cast<double>(muF) * lambdaN * ipcFrictionF1(r, mat.frictionEpsV));
                                    outGrad[i] += tang * scale;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 6. Mesh Self-Contact / Multi-Layer IPC C2 Barrier (VF and EE pairs from SpatialHashBroadphase)
    if (mat.enableSelfContact && selfContacts != nullptr && dHat > 0.0 && kappa > 0.0) {
        const float dHatSq = static_cast<float>(dHat * dHat);

        for (const auto& pair : selfContacts->vfPairs) {
            const auto& tri = topo.triangles[pair.triIndex];
            const Vec3& p = x[pair.vertex];
            const Vec3& a = x[tri.v[0]];
            const Vec3& b = x[tri.v[1]];
            const Vec3& c = x[tri.v[2]];

            const TriangleClosestPoint cp = closestPointOnTriangle(p, a, b, c);
            if (cp.distSq < dHatSq && cp.distSq > 1e-24f) {
                const double d = std::sqrt(static_cast<double>(cp.distSq));
                eb.ipcSelf += ipcBarrierEnergy(d, dHat, kappa);
                if (wantGrad) {
                    const double bPrime = ipcBarrierDeriv(d, dHat, kappa);
                    const Vec3 nHat = (p - cp.closest) / static_cast<float>(d);
                    const Vec3 gP = nHat * static_cast<float>(bPrime);
                    outGrad[pair.vertex] += gP;
                    outGrad[tri.v[0]] -= gP * cp.w0;
                    outGrad[tri.v[1]] -= gP * cp.w1;
                    outGrad[tri.v[2]] -= gP * cp.w2;
                    if (wantContactMag) {
                        const float gNorm = length(gP);
                        outContactMag[pair.vertex] += gNorm;
                        outContactMag[tri.v[0]] += gNorm * cp.w0;
                        outContactMag[tri.v[1]] += gNorm * cp.w1;
                        outContactMag[tri.v[2]] += gNorm * cp.w2;
                    }
                }
            }
        }

        if (mat.enableEdgeEdgeContact) {
            for (const auto& pair : selfContacts->eePairs) {
                const auto& eA = topo.edges[pair.edgeA];
                const auto& eB = topo.edges[pair.edgeB];
                const SegmentClosestPoints cp = closestPointsBetweenSegments(
                    x[eA.v0], x[eA.v1], x[eB.v0], x[eB.v1]);
                if (cp.distSq < dHatSq && cp.distSq > 1e-24f) {
                    const double d = std::sqrt(static_cast<double>(cp.distSq));
                    eb.ipcSelf += ipcBarrierEnergy(d, dHat, kappa);
                    if (wantGrad) {
                        const double bPrime = ipcBarrierDeriv(d, dHat, kappa);
                        const Vec3 nHat = (cp.pA - cp.pB) / static_cast<float>(d);
                        const Vec3 g = nHat * static_cast<float>(bPrime);
                        outGrad[eA.v0] += g * (1.0f - cp.s);
                        outGrad[eA.v1] += g * cp.s;
                        outGrad[eB.v0] -= g * (1.0f - cp.t);
                        outGrad[eB.v1] -= g * cp.t;
                        if (wantContactMag) {
                            const float gNorm = length(g);
                            outContactMag[eA.v0] += gNorm * (1.0f - cp.s);
                            outContactMag[eA.v1] += gNorm * cp.s;
                            outContactMag[eB.v0] += gNorm * (1.0f - cp.t);
                            outContactMag[eB.v1] += gNorm * cp.t;
                        }
                    }
                }
            }
        }
    }

    if (wantGrad && zeroPinnedGrad) {
        for (uint32_t i = 0; i < V; ++i) {
            if (topo.pinnedMask[i]) {
                outGrad[i] = Vec3{0.0f, 0.0f, 0.0f};
            }
        }
    }

    eb.total = eb.inertia + eb.membrane + eb.bending + eb.neoHookean + eb.ipcCollider + eb.ipcSelf + eb.friction;
    return eb;
}

} // namespace cyndo
