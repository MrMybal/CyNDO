// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#include "cyndo/core/baselines.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <vector>

namespace cyndo {

namespace {

using Clock = std::chrono::steady_clock;

double gradNormL2(std::span<const Vec3> g) noexcept {
    double s = 0.0;
    for (const auto& v : g) {
        s += static_cast<double>(lengthSq(v));
    }
    return std::sqrt(s);
}

// Compute simple diagonal preconditioner (mass / dt^2 + approximate local stiffness)
std::vector<float> computeDiagPrecond(const DeformableTopology& topo, const PhysicsMaterial& mat, float dt) {
    const uint32_t V = topo.vertexCount;
    const float invH2 = 1.0f / (dt * dt);
    std::vector<float> diag(V, 0.0f);
    for (uint32_t i = 0; i < V; ++i) {
        diag[i] = topo.masses[i] * invH2;
    }
    const float kMem = mat.stretchU + mat.stretchV + mat.shearStiffness;
    for (const auto& tri : topo.triangles) {
        const float w = kMem * tri.restArea * (tri.dmInv00 * tri.dmInv00 + tri.dmInv11 * tri.dmInv11);
        diag[tri.v[0]] += w;
        diag[tri.v[1]] += w;
        diag[tri.v[2]] += w;
    }
    for (const auto& h : topo.hinges) {
        const float kEff = mat.bendingStiffness * h.weight;
        for (int a = 0; a < 4; ++a) {
            diag[h.v[a]] += kEff * h.coeff[a] * h.coeff[a];
        }
    }
    const float kTet = mat.neoHookeanMu + mat.neoHookeanLambda;
    for (const auto& tet : topo.tetrahedra) {
        const float w = kTet * tet.restVolume * tet.dmInv.frobeniusSq();
        for (int a = 0; a < 4; ++a) {
            diag[tet.v[a]] += w;
        }
    }
    for (float& d : diag) {
        d = std::max(d, 1e-4f);
    }
    return diag;
}

} // namespace

BaselineSolveResult solvePreconditionedGD(const DeformableTopology& topo,
                                          const PhysicsMaterial& mat,
                                          float dt,
                                          std::span<Vec3> x,
                                          std::span<const Vec3> xTilde,
                                          std::span<const Vec3> xPrev,
                                          std::span<const AnalyticCollider> colliders,
                                          uint32_t iterations,
                                          bool enableCcd) {
    BaselineSolveResult res;
    const auto tStart = Clock::now();
    const uint32_t V = topo.vertexCount;
    const auto diag = computeDiagPrecond(topo, mat, dt);

    std::vector<Vec3> grad(V);
    std::vector<Vec3> dx(V);
    std::vector<Vec3> trial(V);
    SpatialHashBroadphase bp;
    BroadphaseContacts contacts;
    BroadphaseContacts swept;

    if (mat.enableSelfContact && !topo.triangles.empty()) {
        bp.buildAndQuery(topo, x, mat.dHat * 2.0f, contacts, mat.enableEdgeEdgeContact);
    }
    auto eb = computeIncrementalPotentialAndGrad(topo, mat, dt, x, xTilde, xPrev, colliders,
                                                 mat.enableSelfContact ? &contacts : nullptr, grad);
    res.initialEnergy = eb.total;
    double curEnergy = eb.total;

    for (uint32_t it = 0; it < iterations; ++it) {
        for (uint32_t i = 0; i < V; ++i) {
            dx[i] = topo.pinnedMask[i] ? Vec3{} : (grad[i] * (-1.0f / diag[i]));
        }

        float alpha = 1.0f;
        if (enableCcd) {
            for (uint32_t i = 0; i < V; ++i) {
                trial[i] = x[i] + dx[i];
            }
            if (mat.enableSelfContact && !topo.triangles.empty()) {
                bp.buildAndQuerySwept(topo, x, trial, mat.dHat, swept, mat.enableEdgeEdgeContact);
            }
            const auto ccd = computeSafeCcdStep(topo, x, dx, colliders,
                                                mat.enableSelfContact ? &swept : nullptr);
            alpha = ccd.maxSafeAlpha;
        }

        // Backtracking line search for guaranteed monotonic energy decrease
        double nextEnergy = curEnergy;
        for (int ls = 0; ls < 12; ++ls) {
            for (uint32_t i = 0; i < V; ++i) {
                trial[i] = x[i] + dx[i] * alpha;
            }
            if (mat.enableSelfContact && !topo.triangles.empty()) {
                bp.buildAndQuery(topo, trial, mat.dHat * 2.0f, contacts, mat.enableEdgeEdgeContact);
            }
            const auto trialEb = computeIncrementalPotentialAndGrad(
                topo, mat, dt, trial, xTilde, xPrev, colliders,
                mat.enableSelfContact ? &contacts : nullptr, {});
            if (std::isfinite(trialEb.total) && trialEb.total <= curEnergy) {
                nextEnergy = trialEb.total;
                break;
            }
            alpha *= 0.5f;
        }

        if (nextEnergy < curEnergy) {
            for (uint32_t i = 0; i < V; ++i) {
                x[i] = trial[i];
            }
            curEnergy = nextEnergy;
        }

        if (mat.enableSelfContact && !topo.triangles.empty()) {
            bp.buildAndQuery(topo, x, mat.dHat * 2.0f, contacts, mat.enableEdgeEdgeContact);
        }
        eb = computeIncrementalPotentialAndGrad(topo, mat, dt, x, xTilde, xPrev, colliders,
                                                mat.enableSelfContact ? &contacts : nullptr, grad);
        curEnergy = eb.total;
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - tStart).count();
        res.trace.push_back(BaselineIterationRecord{it, curEnergy, gradNormL2(grad), ms, alpha});
    }

    res.finalEnergy = curEnergy;
    res.totalMs = std::chrono::duration<double, std::milli>(Clock::now() - tStart).count();
    return res;
}

BaselineSolveResult solveLbfgs(const DeformableTopology& topo,
                               const PhysicsMaterial& mat,
                               float dt,
                               std::span<Vec3> x,
                               std::span<const Vec3> xTilde,
                               std::span<const Vec3> xPrev,
                               std::span<const AnalyticCollider> colliders,
                               uint32_t iterations,
                               uint32_t historyM,
                               bool enableCcd) {
    BaselineSolveResult res;
    const auto tStart = Clock::now();
    const uint32_t V = topo.vertexCount;
    const auto diag = computeDiagPrecond(topo, mat, dt);

    std::vector<Vec3> grad(V), prevGrad(V), xOld(V), dx(V), trial(V), q(V);
    struct Pair {
        std::vector<Vec3> s;
        std::vector<Vec3> y;
        double rho = 0.0;
    };
    std::deque<Pair> hist;
    SpatialHashBroadphase bp;
    BroadphaseContacts contacts, swept;

    if (mat.enableSelfContact && !topo.triangles.empty()) {
        bp.buildAndQuery(topo, x, mat.dHat * 2.0f, contacts, mat.enableEdgeEdgeContact);
    }
    auto eb = computeIncrementalPotentialAndGrad(topo, mat, dt, x, xTilde, xPrev, colliders,
                                                 mat.enableSelfContact ? &contacts : nullptr, grad);
    res.initialEnergy = eb.total;
    double curEnergy = eb.total;

    auto dotVec = [](std::span<const Vec3> a, std::span<const Vec3> b) -> double {
        double s = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            s += static_cast<double>(dot(a[i], b[i]));
        }
        return s;
    };

    for (uint32_t it = 0; it < iterations; ++it) {
        // Two-loop L-BFGS recursion
        q = grad;
        std::vector<double> alphas(hist.size(), 0.0);
        for (int k = static_cast<int>(hist.size()) - 1; k >= 0; --k) {
            alphas[static_cast<size_t>(k)] = hist[static_cast<size_t>(k)].rho * dotVec(hist[static_cast<size_t>(k)].s, q);
            const float aF = static_cast<float>(alphas[static_cast<size_t>(k)]);
            for (uint32_t i = 0; i < V; ++i) {
                q[i] -= hist[static_cast<size_t>(k)].y[i] * aF;
            }
        }

        double gamma = 1.0;
        if (!hist.empty()) {
            const auto& last = hist.back();
            const double sy = dotVec(last.s, last.y);
            const double yy = dotVec(last.y, last.y);
            if (yy > 1e-20 && sy > 0.0) {
                gamma = sy / yy;
            }
        }
        for (uint32_t i = 0; i < V; ++i) {
            dx[i] = hist.empty() ? (q[i] * (1.0f / diag[i])) : (q[i] * static_cast<float>(gamma));
        }

        for (size_t k = 0; k < hist.size(); ++k) {
            const double beta = hist[k].rho * dotVec(hist[k].y, dx);
            const float coeff = static_cast<float>(alphas[k] - beta);
            for (uint32_t i = 0; i < V; ++i) {
                dx[i] += hist[k].s[i] * coeff;
            }
        }
        for (uint32_t i = 0; i < V; ++i) {
            dx[i] = topo.pinnedMask[i] ? Vec3{} : -dx[i];
        }
        // Safeguard descent direction
        if (dotVec(dx, grad) >= 0.0) {
            hist.clear();
            for (uint32_t i = 0; i < V; ++i) {
                dx[i] = topo.pinnedMask[i] ? Vec3{} : (grad[i] * (-1.0f / diag[i]));
            }
        }

        float alpha = 1.0f;
        if (enableCcd) {
            for (uint32_t i = 0; i < V; ++i) {
                trial[i] = x[i] + dx[i];
            }
            if (mat.enableSelfContact && !topo.triangles.empty()) {
                bp.buildAndQuerySwept(topo, x, trial, mat.dHat, swept, mat.enableEdgeEdgeContact);
            }
            alpha = computeSafeCcdStep(topo, x, dx, colliders,
                                       mat.enableSelfContact ? &swept : nullptr).maxSafeAlpha;
        }

        double nextEnergy = curEnergy;
        for (int ls = 0; ls < 12; ++ls) {
            for (uint32_t i = 0; i < V; ++i) {
                trial[i] = x[i] + dx[i] * alpha;
            }
            if (mat.enableSelfContact && !topo.triangles.empty()) {
                bp.buildAndQuery(topo, trial, mat.dHat * 2.0f, contacts, mat.enableEdgeEdgeContact);
            }
            const auto trialEb = computeIncrementalPotentialAndGrad(
                topo, mat, dt, trial, xTilde, xPrev, colliders,
                mat.enableSelfContact ? &contacts : nullptr, {});
            if (std::isfinite(trialEb.total) && trialEb.total <= curEnergy) {
                nextEnergy = trialEb.total;
                break;
            }
            alpha *= 0.5f;
        }

        xOld.assign(x.begin(), x.end());
        prevGrad = grad;
        if (nextEnergy < curEnergy) {
            for (uint32_t i = 0; i < V; ++i) {
                x[i] = trial[i];
            }
            curEnergy = nextEnergy;
        }

        if (mat.enableSelfContact && !topo.triangles.empty()) {
            bp.buildAndQuery(topo, x, mat.dHat * 2.0f, contacts, mat.enableEdgeEdgeContact);
        }
        eb = computeIncrementalPotentialAndGrad(topo, mat, dt, x, xTilde, xPrev, colliders,
                                                mat.enableSelfContact ? &contacts : nullptr, grad);
        curEnergy = eb.total;

        Pair p;
        p.s.resize(V);
        p.y.resize(V);
        for (uint32_t i = 0; i < V; ++i) {
            p.s[i] = x[i] - xOld[i];
            p.y[i] = grad[i] - prevGrad[i];
        }
        const double sy = dotVec(p.s, p.y);
        if (sy > 1e-12) {
            p.rho = 1.0 / sy;
            if (hist.size() >= historyM) {
                hist.pop_front();
            }
            hist.push_back(std::move(p));
        }

        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - tStart).count();
        res.trace.push_back(BaselineIterationRecord{it, curEnergy, gradNormL2(grad), ms, alpha});
    }

    res.finalEnergy = curEnergy;
    res.totalMs = std::chrono::duration<double, std::milli>(Clock::now() - tStart).count();
    return res;
}

BaselineSolveResult solveVbd(const DeformableTopology& topo,
                             const PhysicsMaterial& mat,
                             float dt,
                             std::span<Vec3> x,
                             std::span<const Vec3> xTilde,
                             std::span<const Vec3> xPrev,
                             std::span<const AnalyticCollider> colliders,
                             uint32_t iterations,
                             bool enableCcd) {
    // Vertex Block Descent (Chen et al. 2024): Gauss-Seidel per-vertex 3x3 block Newton solve
    BaselineSolveResult res;
    const auto tStart = Clock::now();
    const uint32_t V = topo.vertexCount;
    const float invH2 = 1.0f / (dt * dt);

    // Precompute vertex -> incident triangles, hinges, tets
    std::vector<std::vector<std::pair<uint32_t, uint8_t>>> vTris(V);
    for (uint32_t t = 0; t < topo.triangles.size(); ++t) {
        for (uint8_t k = 0; k < 3; ++k) {
            vTris[topo.triangles[t].v[k]].push_back({t, k});
        }
    }
    std::vector<std::vector<std::pair<uint32_t, uint8_t>>> vHinges(V);
    for (uint32_t h = 0; h < topo.hinges.size(); ++h) {
        for (uint8_t k = 0; k < 4; ++k) {
            vHinges[topo.hinges[h].v[k]].push_back({h, k});
        }
    }
    std::vector<std::vector<std::pair<uint32_t, uint8_t>>> vTets(V);
    for (uint32_t t = 0; t < topo.tetrahedra.size(); ++t) {
        for (uint8_t k = 0; k < 4; ++k) {
            vTets[topo.tetrahedra[t].v[k]].push_back({t, k});
        }
    }

    SpatialHashBroadphase bp;
    BroadphaseContacts contacts;
    std::vector<Vec3> grad(V);

    if (mat.enableSelfContact && !topo.triangles.empty()) {
        bp.buildAndQuery(topo, x, mat.dHat * 2.0f, contacts, mat.enableEdgeEdgeContact);
    }
    auto eb = computeIncrementalPotentialAndGrad(topo, mat, dt, x, xTilde, xPrev, colliders,
                                                 mat.enableSelfContact ? &contacts : nullptr, grad);
    res.initialEnergy = eb.total;

    auto addOuter = [](Mat3& H, const Vec3& a, const Vec3& b, float s) noexcept {
        H.cols[0] += a * (b.x * s);
        H.cols[1] += a * (b.y * s);
        H.cols[2] += a * (b.z * s);
    };

    for (uint32_t it = 0; it < iterations; ++it) {
        // Build per-vertex incident VF contacts for this sweep
        std::vector<std::vector<uint32_t>> vSelfTris;
        if (mat.enableSelfContact && !topo.triangles.empty()) {
            bp.buildAndQuery(topo, x, mat.dHat * 1.5f, contacts, false);
            vSelfTris.resize(V);
            for (const auto& pair : contacts.vfPairs) {
                vSelfTris[pair.vertex].push_back(pair.triIndex);
            }
        }

        float minAlpha = 1.0f;
        for (uint32_t i = 0; i < V; ++i) {
            if (topo.pinnedMask[i]) {
                continue;
            }
            const float mTerm = topo.masses[i] * invH2;
            Vec3 g = (x[i] - xTilde[i]) * mTerm;
            Mat3 H = Mat3::identity() * mTerm;

            // Incident cloth triangles
            for (const auto& [ti, localIdx] : vTris[i]) {
                const auto& tri = topo.triangles[ti];
                const Vec3& p0 = x[tri.v[0]];
                const Vec3& p1 = x[tri.v[1]];
                const Vec3& p2 = x[tri.v[2]];
                const Vec3 e1 = p1 - p0;
                const Vec3 e2 = p2 - p0;
                const Vec3 wu = e1 * tri.dmInv00 + e2 * tri.dmInv10;
                const Vec3 wv = e1 * tri.dmInv01 + e2 * tri.dmInv11;

                const float guu = 0.5f * (lengthSq(wu) - 1.0f);
                const float gvv = 0.5f * (lengthSq(wv) - 1.0f);
                const float guv = 0.5f * dot(wu, wv);

                const float du = (localIdx == 1) ? tri.dmInv00 : ((localIdx == 2) ? tri.dmInv10 : -(tri.dmInv00 + tri.dmInv10));
                const float dv = (localIdx == 1) ? tri.dmInv01 : ((localIdx == 2) ? tri.dmInv11 : -(tri.dmInv01 + tri.dmInv11));
                const float area = tri.restArea;

                const float dPsiDuu = mat.stretchU * guu + mat.areaStiffness * gvv;
                const float dPsiDvv = mat.stretchV * gvv + mat.areaStiffness * guu;
                const float dPsiDuv = 2.0f * mat.shearStiffness * guv;

                const Vec3 dEdWu = (wu * dPsiDuu + wv * (0.5f * dPsiDuv)) * area;
                const Vec3 dEdWv = (wv * dPsiDvv + wu * (0.5f * dPsiDuv)) * area;
                g += dEdWu * du + dEdWv * dv;

                // SPD Gauss-Newton + geometric stiffness approximation for 3x3 diagonal block
                const float iso = area * (std::max(0.0f, dPsiDuu) * du * du + std::max(0.0f, dPsiDvv) * dv * dv);
                H = H + Mat3::identity() * iso;
                const Vec3 bu = wu * du;
                const Vec3 bv = wv * dv;
                addOuter(H, bu, bu, area * mat.stretchU);
                addOuter(H, bv, bv, area * mat.stretchV);
                const Vec3 bs = (wu * dv + wv * du) * 0.5f;
                addOuter(H, bs, bs, area * 2.0f * mat.shearStiffness);
            }

            // Incident bending hinges (exact Hessian!)
            for (const auto& [hi, localIdx] : vHinges[i]) {
                const auto& h = topo.hinges[hi];
                const Vec3 q = x[h.v[0]] * h.coeff[0] + x[h.v[1]] * h.coeff[1] +
                               x[h.v[2]] * h.coeff[2] + x[h.v[3]] * h.coeff[3];
                const float kEff = mat.bendingStiffness * h.weight;
                const float c = h.coeff[localIdx];
                g += q * (kEff * c);
                H = H + Mat3::identity() * (kEff * c * c);
            }

            // Incident tetrahedra (Stable Neo-Hookean)
            for (const auto& [ti, localIdx] : vTets[i]) {
                const auto& tet = topo.tetrahedra[ti];
                const Vec3& p0 = x[tet.v[0]];
                const Mat3 ds{x[tet.v[1]] - p0, x[tet.v[2]] - p0, x[tet.v[3]] - p0};
                const Mat3 F = ds * tet.dmInv;
                const float mu = mat.neoHookeanMu;
                const float lam = std::max(mat.neoHookeanLambda, 1e-6f);
                const float alpha = 1.0f + mu / lam;
                const float J = F.det();
                const Mat3 cofF = F.cofactor();
                const Mat3 P = F * mu + cofF * (lam * (J - alpha));
                const Mat3 gMat = (P * tet.dmInv.transpose()) * tet.restVolume;
                if (localIdx == 0) {
                    g -= (gMat.col(0) + gMat.col(1) + gMat.col(2));
                } else {
                    g += gMat.col(localIdx - 1u);
                }

                // Local 3x3 SPD Hessian block: V * (mu * ||b||^2 * I + lam * (cofF * b)(cofF * b)^T)
                Vec3 bVec{};
                if (localIdx == 0) {
                    bVec = -(Vec3{tet.dmInv(0, 0) + tet.dmInv(1, 0) + tet.dmInv(2, 0),
                                  tet.dmInv(0, 1) + tet.dmInv(1, 1) + tet.dmInv(2, 1),
                                  tet.dmInv(0, 2) + tet.dmInv(1, 2) + tet.dmInv(2, 2)});
                } else {
                    const uint32_t r = localIdx - 1u;
                    bVec = Vec3{tet.dmInv(r, 0), tet.dmInv(r, 1), tet.dmInv(r, 2)};
                }
                const float bSq = lengthSq(bVec);
                H = H + Mat3::identity() * (tet.restVolume * mu * bSq);
                const Vec3 jGrad = cofF * bVec;
                addOuter(H, jGrad, jGrad, tet.restVolume * lam);
            }

            // Analytic colliders IPC barrier
            for (const auto& col : colliders) {
                const ColliderQuery q = evaluateCollider(col, x[i]);
                if (q.distance < mat.dHat) {
                    const double dVal = static_cast<double>(q.distance);
                    const float b1 = static_cast<float>(ipcBarrierDeriv(dVal, mat.dHat, mat.ipcStiffness));
                    const float b2 = static_cast<float>(std::max(0.0, ipcBarrierSecondDeriv(dVal, mat.dHat, mat.ipcStiffness)));
                    g += q.normal * b1;
                    addOuter(H, q.normal, q.normal, b2);
                }
            }

            // Local VF self-contacts IPC barrier
            if (!vSelfTris.empty()) {
                for (uint32_t ti : vSelfTris[i]) {
                    const auto& tri = topo.triangles[ti];
                    const auto cp = closestPointOnTriangle(x[i], x[tri.v[0]], x[tri.v[1]], x[tri.v[2]]);
                    if (cp.distSq < mat.dHat * mat.dHat && cp.distSq > 1e-24f) {
                        const double dVal = std::sqrt(static_cast<double>(cp.distSq));
                        const Vec3 nHat = (x[i] - cp.closest) / static_cast<float>(dVal);
                        const float b1 = static_cast<float>(ipcBarrierDeriv(dVal, mat.dHat, mat.ipcStiffness));
                        const float b2 = static_cast<float>(std::max(0.0, ipcBarrierSecondDeriv(dVal, mat.dHat, mat.ipcStiffness)));
                        g += nHat * b1;
                        addOuter(H, nHat, nHat, b2);
                    }
                }
            }

            // Regularize & invert 3x3 block
            H = H + Mat3::identity() * 1e-6f;
            const float det = H.det();
            if (std::abs(det) <= 1e-18f) {
                continue;
            }
            Vec3 dxI = -(H.inverse() * g);

            // Local CCD safeguard against colliders + nearby VF triangles
            float alpha = 1.0f;
            if (enableCcd) {
                for (const auto& col : colliders) {
                    const float toi = ccdPointAnalyticCollider(col, x[i], dxI);
                    if (toi < 1.0f) {
                        alpha = std::min(alpha, toi * 0.8f);
                    }
                }
                if (!vSelfTris.empty()) {
                    for (uint32_t ti : vSelfTris[i]) {
                        const auto& tri = topo.triangles[ti];
                        const float toi = ccdVertexTriangle(
                            x[i], dxI, x[tri.v[0]], Vec3{}, x[tri.v[1]], Vec3{}, x[tri.v[2]], Vec3{});
                        if (toi < 1.0f) {
                            alpha = std::min(alpha, toi * 0.8f);
                        }
                    }
                }
            }
            minAlpha = std::min(minAlpha, alpha);
            x[i] += dxI * alpha;
        }

        if (mat.enableSelfContact && !topo.triangles.empty()) {
            bp.buildAndQuery(topo, x, mat.dHat * 2.0f, contacts, mat.enableEdgeEdgeContact);
        }
        eb = computeIncrementalPotentialAndGrad(topo, mat, dt, x, xTilde, xPrev, colliders,
                                                mat.enableSelfContact ? &contacts : nullptr, grad);
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - tStart).count();
        res.trace.push_back(BaselineIterationRecord{it, eb.total, gradNormL2(grad), ms, minAlpha});
    }

    res.finalEnergy = eb.total;
    res.totalMs = std::chrono::duration<double, std::milli>(Clock::now() - tStart).count();
    return res;
}

} // namespace cyndo
