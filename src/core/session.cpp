// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#include "cyndo/core/session.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace cyndo {

Result<CpuNdoSession> CpuNdoSession::create(DeformableTopology topology,
                                            PhysicsMaterial material,
                                            const CpuGnnModel* model) {
    if (topology.vertexCount == 0u) {
        return Status::error(StatusCode::InvalidArgument, "CpuNdoSession::create: empty topology");
    }

    CpuNdoSession s;
    s.topo_ = std::move(topology);
    s.material_ = material;
    s.model_ = model;

    const uint32_t V = s.topo_.vertexCount;
    s.x_ = s.topo_.restPositions;
    s.v_.assign(V, Vec3{});
    s.xPrev_ = s.x_;
    s.xTilde_ = s.x_;
    s.normals_.assign(V, Vec3{0.0f, 1.0f, 0.0f});
    s.grad_.assign(V, Vec3{});
    s.dx_.assign(V, Vec3{});
    s.trialX_.assign(V, Vec3{});
    s.contactMag_.assign(V, 0.0f);
    s.features_.resize(static_cast<size_t>(V) * kNodeInputDim, 0.0f);
    s.rawOut_.resize(static_cast<size_t>(V) * kNodeOutputDim, 0.0f);
    s.history_.reset(V);
    s.recomputeNormals();
    return s;
}

void CpuNdoSession::setPositions(std::span<const Vec3> pos) {
    if (pos.size() == topo_.vertexCount) {
        x_.assign(pos.begin(), pos.end());
    }
}

void CpuNdoSession::setVelocities(std::span<const Vec3> vel) {
    if (vel.size() == topo_.vertexCount) {
        v_.assign(vel.begin(), vel.end());
    }
}

void CpuNdoSession::setPinnedTarget(uint32_t vertex, const Vec3& pos) {
    if (vertex < topo_.vertexCount) {
        x_[vertex] = pos;
        v_[vertex] = Vec3{};
    }
}

void CpuNdoSession::resetToRest() {
    x_ = topo_.restPositions;
    v_.assign(topo_.vertexCount, Vec3{});
    xPrev_ = x_;
    history_.reset(topo_.vertexCount);
    recomputeNormals();
}

StepMetrics CpuNdoSession::step(std::span<const AnalyticCollider> colliders, const SolverOptions& opts) {
    const uint32_t V = topo_.vertexCount;
    const float h = opts.dt;

    xPrev_ = x_;
    for (uint32_t i = 0; i < V; ++i) {
        if (topo_.pinnedMask[i]) {
            xTilde_[i] = x_[i];
        } else {
            xTilde_[i] = x_[i] + v_[i] * h + opts.gravity * (h * h);
        }
    }

    // Penetration-free warm-start: per-vertex analytic collider Divide-and-Truncate + self-contact CCD
    if (opts.enableCcd) {
        for (uint32_t i = 0; i < V; ++i) {
            if (topo_.pinnedMask[i]) {
                dx_[i] = Vec3{};
                continue;
            }
            Vec3 d = xTilde_[i] - x_[i];
            float aCol = 1.0f;
            for (const auto& col : colliders) {
                const float toi = ccdPointAnalyticCollider(col, x_[i], d, opts.ccd.minSeparation);
                if (toi < 1.0f) {
                    aCol = std::min(aCol, toi * opts.ccd.safetyFactor);
                }
            }
            dx_[i] = d * aCol;
            trialX_[i] = x_[i] + dx_[i];
        }
        float selfAlpha = 1.0f;
        if (material_.enableSelfContact && !topo_.triangles.empty()) {
            BroadphaseContacts swept;
            broadphase_.buildAndQuerySwept(topo_, x_, trialX_, material_.dHat, swept, material_.enableEdgeEdgeContact);
            selfAlpha = computeSafeCcdStep(topo_, x_, dx_, {}, &swept, opts.ccd).maxSafeAlpha;
        }
        const float warmAlpha = selfAlpha * 0.5f;
        for (uint32_t i = 0; i < V; ++i) {
            if (!topo_.pinnedMask[i]) {
                x_[i] += dx_[i] * warmAlpha;
            }
        }
    } else {
        for (uint32_t i = 0; i < V; ++i) {
            if (!topo_.pinnedMask[i]) {
                x_[i] = xTilde_[i];
            }
        }
    }

    StepMetrics metrics = solveIncrementalPotential(xTilde_, xPrev_, colliders, opts);

    // Implicit Euler velocity update
    const float invH = 1.0f / h;
    for (uint32_t i = 0; i < V; ++i) {
        if (topo_.pinnedMask[i]) {
            v_[i] = Vec3{};
        } else {
            v_[i] = (x_[i] - xPrev_[i]) * (invH * opts.velocityDamping);
        }
    }

    recomputeNormals();
    return metrics;
}

StepMetrics CpuNdoSession::solveIncrementalPotential(std::span<const Vec3> xTilde,
                                                     std::span<const Vec3> xPrev,
                                                     std::span<const AnalyticCollider> colliders,
                                                     const SolverOptions& opts) {
    using Clock = std::chrono::steady_clock;
    const auto tStart = Clock::now();

    StepMetrics metrics;
    const uint32_t V = topo_.vertexCount;
    history_.reset(V);

    BroadphaseContacts contacts;
    BroadphaseContacts swept;

    if (material_.enableSelfContact && !topo_.triangles.empty()) {
        broadphase_.buildAndQuery(topo_, x_, material_.dHat * 2.0f, contacts, material_.enableEdgeEdgeContact);
    }

    auto eb = computeIncrementalPotentialAndGrad(
        topo_, material_, opts.dt, x_, xTilde, xPrev, colliders,
        material_.enableSelfContact ? &contacts : nullptr, grad_, contactMag_);
    metrics.initialEnergy = eb.total;
    double curEnergy = eb.total;

    const GnnConfig cfg = (model_ != nullptr) ? model_->config() : GnnConfig::fromPreset(ModelPreset::Balanced);

    for (uint32_t k = 0; k < opts.iterations; ++k) {
        // 1. Scale-invariant nodal features (zero Hessian, zero material constants)
        const FeatureScaleInfo scaleInfo = buildNodalFeatures(topo_, cfg, grad_, contactMag_, history_, features_);

        // Optional dynamic contact edges for GNN message passing
        ContactEdgeList contactEdges;
        const ContactEdgeList* edgePtr = nullptr;
        if (opts.useContactGraphEdges && material_.enableSelfContact && !contacts.vfPairs.empty()) {
            const float dHatSq = material_.dHat * material_.dHat;
            for (const auto& pair : contacts.vfPairs) {
                const auto& tri = topo_.triangles[pair.triIndex];
                const auto cp = closestPointOnTriangle(x_[pair.vertex], x_[tri.v[0]], x_[tri.v[1]], x_[tri.v[2]]);
                if (cp.distSq < dHatSq) {
                    contactEdges.src.push_back(pair.vertex);
                    contactEdges.dst.push_back(tri.v[0]);
                }
            }
            if (!contactEdges.src.empty()) {
                edgePtr = &contactEdges;
            }
        }

        // 2. GNN forward pass predicting scale-normalized nodal step
        if (model_ != nullptr) {
            model_->forwardInfer(topo_.graph, features_, rawOut_, opts.useEmaWeights, opts.precision, edgePtr);
        } else {
            std::fill(rawOut_.begin(), rawOut_.end(), 0.0f);
        }

        // 3. Combine GNN prediction with Hessian-free per-vertex Barzilai-Borwein secant scaling
        //    (uses ONLY gradient & displacement history — zero Hessian, zero mass/material constants!)
        const float stepMult = -cfg.stepScale * scaleInfo.charStep;
        double directionalDeriv = 0.0;
        const bool hasSecant = (k > 0u && history_.localCurv.size() == V);
        // Compute median/mean fallback curvature across vertices that already have a secant estimate
        double sumCurv = 0.0;
        uint32_t cntCurv = 0u;
        if (hasSecant) {
            for (uint32_t i = 0; i < V; ++i) {
                if (!topo_.pinnedMask[i] && history_.localCurv[i] > 0.0f) {
                    sumCurv += static_cast<double>(history_.localCurv[i]);
                    ++cntCurv;
                }
            }
        }
        const float fallbackCurv = (cntCurv > 0u) ? static_cast<float>(sumCurv / static_cast<double>(cntCurv)) : 0.0f;

        for (uint32_t i = 0; i < V; ++i) {
            if (topo_.pinnedMask[i]) {
                dx_[i] = Vec3{};
                continue;
            }
            const float* f = &features_[static_cast<size_t>(i) * kNodeInputDim];
            const float* o = &rawOut_[static_cast<size_t>(i) * kNodeOutputDim];
            if (hasSecant && fallbackCurv > 0.0f) {
                const float ci = (history_.localCurv[i] > 0.0f) ? history_.localCurv[i] : fallbackCurv;
                const float invC = 1.0f / std::max(ci, 1e-3f);
                // Local secant step -g_i / c_i modulated & smoothed by multi-hop GNN prediction o_i
                const Vec3 baseStep = grad_[i] * (-invC);
                const float localMag = std::min(length(baseStep) + scaleInfo.charStep * 0.02f, topo_.graph.meanEdgeLength * 0.5f);
                const Vec3 gnnCorr = Vec3{o[0], o[1], o[2]} * (-cfg.stepScale * localMag * 8.0f);
                dx_[i] = baseStep + gnnCorr;
            } else {
                const Vec3 pred{o[0] + 0.5f * f[0], o[1] + 0.5f * f[1], o[2] + 0.5f * f[2]};
                dx_[i] = pred * stepMult;
            }
            directionalDeriv += static_cast<double>(dot(dx_[i], grad_[i]));
        }

        // If GNN proposed a non-descent direction, project/fallback to Hessian-free secant / normalized descent
        bool usedFallback = false;
        if (opts.enableGdFallback && directionalDeriv >= 0.0) {
            usedFallback = true;
            ++metrics.fallbackCount;
            for (uint32_t i = 0; i < V; ++i) {
                if (topo_.pinnedMask[i]) {
                    dx_[i] = Vec3{};
                } else if (hasSecant && fallbackCurv > 0.0f) {
                    const float ci = (history_.localCurv[i] > 0.0f) ? history_.localCurv[i] : fallbackCurv;
                    dx_[i] = grad_[i] * (-1.0f / std::max(ci, 1e-3f));
                } else {
                    const float* f = &features_[static_cast<size_t>(i) * kNodeInputDim];
                    dx_[i] = Vec3{f[0], f[1], f[2]} * (stepMult * 0.5f);
                }
            }
        }

        // 4. Penetration-free CCD: per-vertex Divide-and-Truncate for analytic colliders
        //    (so 1 vertex touching a sphere never freezes the rest of the cloth!)
        //    + global coupled VF/EE CCD for self-contacts & multi-layer garments.
        float alpha = 1.0f;
        if (opts.enableCcd) {
            for (uint32_t i = 0; i < V; ++i) {
                if (topo_.pinnedMask[i]) {
                    trialX_[i] = x_[i];
                    continue;
                }
                float aCol = 1.0f;
                for (const auto& col : colliders) {
                    const float toi = ccdPointAnalyticCollider(col, x_[i], dx_[i], opts.ccd.minSeparation);
                    if (toi < 1.0f) {
                        aCol = std::min(aCol, toi * opts.ccd.safetyFactor);
                    }
                }
                dx_[i] *= aCol;
                trialX_[i] = x_[i] + dx_[i];
            }
            if (material_.enableSelfContact && !topo_.triangles.empty()) {
                broadphase_.buildAndQuerySwept(topo_, x_, trialX_, material_.dHat, swept, material_.enableEdgeEdgeContact);
                const auto ccd = computeSafeCcdStep(topo_, x_, dx_, {}, &swept, opts.ccd);
                alpha = ccd.maxSafeAlpha;
            }
        }

        // 5. Hessian-free 1D quadratic step sizing + Divide-and-Truncate IPC backtracking
        double nextEnergy = curEnergy;
        bool accepted = false;
        if (opts.enableLineSearch) {
            const double dirDeriv = [&]() {
                double s = 0.0;
                for (uint32_t i = 0; i < V; ++i) s += static_cast<double>(dot(dx_[i], grad_[i]));
                return s;
            }();

            auto evalTrial = [&](float a) -> double {
                for (uint32_t i = 0; i < V; ++i) {
                    trialX_[i] = x_[i] + dx_[i] * a;
                }
                if (material_.enableSelfContact && !topo_.triangles.empty()) {
                    broadphase_.buildAndQuery(topo_, trialX_, material_.dHat * 2.0f, contacts, material_.enableEdgeEdgeContact);
                }
                return computeIncrementalPotentialAndGrad(
                    topo_, material_, opts.dt, trialX_, xTilde, xPrev, colliders,
                    material_.enableSelfContact ? &contacts : nullptr, {}).total;
            };

            // Probe at alphaProbe <= alpha (CCD-safe), then jump to exact 1D quadratic minimizer alphaStar!
            const float alphaProbe = alpha;
            const double eProbe = evalTrial(alphaProbe);
            float tryAlpha = alphaProbe;
            if (std::isfinite(eProbe) && dirDeriv < -1e-18) {
                const double denom = 2.0 * (eProbe - curEnergy - dirDeriv * static_cast<double>(alphaProbe));
                if (denom > 1e-18) {
                    const double aStar = (-dirDeriv * static_cast<double>(alphaProbe) * static_cast<double>(alphaProbe)) / denom;
                    const float clampedStar = static_cast<float>(std::clamp(aStar, 1e-4 * alpha, 4.0 * alpha));
                    // Re-verify CCD if aStar grew beyond initial alpha (only possible if alpha == 1.0)
                    float ccdCap = alpha;
                    if (clampedStar > alpha && opts.enableCcd) {
                        std::vector<Vec3> scaledDx(V);
                        for (uint32_t i = 0; i < V; ++i) {
                            scaledDx[i] = dx_[i] * clampedStar;
                            trialX_[i] = x_[i] + scaledDx[i];
                        }
                        if (material_.enableSelfContact && !topo_.triangles.empty()) {
                            broadphase_.buildAndQuerySwept(topo_, x_, trialX_, material_.dHat, swept, material_.enableEdgeEdgeContact);
                        }
                        const float ccdStar = computeSafeCcdStep(
                            topo_, x_, scaledDx, colliders,
                            material_.enableSelfContact ? &swept : nullptr, opts.ccd).maxSafeAlpha;
                        ccdCap = clampedStar * ccdStar;
                    } else {
                        ccdCap = std::min(clampedStar, alpha);
                    }
                    const double eStar = evalTrial(ccdCap);
                    if (std::isfinite(eStar) && eStar <= curEnergy && (!std::isfinite(eProbe) || eStar <= eProbe)) {
                        alpha = ccdCap;
                        nextEnergy = eStar;
                        accepted = true;
                    } else if (std::isfinite(eProbe) && eProbe <= curEnergy) {
                        (void)evalTrial(alphaProbe);
                        alpha = alphaProbe;
                        nextEnergy = eProbe;
                        accepted = true;
                    } else {
                        tryAlpha = std::min(ccdCap, alphaProbe * 0.5f);
                    }
                } else if (eProbe <= curEnergy) {
                    alpha = alphaProbe;
                    nextEnergy = eProbe;
                    accepted = true;
                }
            }

            if (!accepted) {
                for (int ls = 0; ls < 12; ++ls) {
                    const double eTry = evalTrial(tryAlpha);
                    if (std::isfinite(eTry) && eTry <= curEnergy) {
                        alpha = tryAlpha;
                        nextEnergy = eTry;
                        accepted = true;
                        break;
                    }
                    tryAlpha *= 0.5f;
                }
            }
            // Last-resort GD fallback if GNN step couldn't decrease energy
            if (!accepted && opts.enableGdFallback && !usedFallback) {
                ++metrics.fallbackCount;
                for (uint32_t i = 0; i < V; ++i) {
                    if (topo_.pinnedMask[i]) {
                        dx_[i] = Vec3{};
                    } else {
                        const float* f = &features_[static_cast<size_t>(i) * kNodeInputDim];
                        dx_[i] = Vec3{f[0], f[1], f[2]} * (stepMult * 0.5f);
                    }
                }
                float fbAlpha = 1.0f;
                if (opts.enableCcd) {
                    for (uint32_t i = 0; i < V; ++i) {
                        trialX_[i] = x_[i] + dx_[i];
                    }
                    if (material_.enableSelfContact && !topo_.triangles.empty()) {
                        broadphase_.buildAndQuerySwept(topo_, x_, trialX_, material_.dHat, swept, material_.enableEdgeEdgeContact);
                    }
                    fbAlpha = computeSafeCcdStep(topo_, x_, dx_, colliders,
                                                 material_.enableSelfContact ? &swept : nullptr, opts.ccd).maxSafeAlpha;
                }
                for (int ls = 0; ls < 12; ++ls) {
                    const double eTry = evalTrial(fbAlpha);
                    if (std::isfinite(eTry) && eTry <= curEnergy) {
                        alpha = fbAlpha;
                        nextEnergy = eTry;
                        accepted = true;
                        break;
                    }
                    fbAlpha *= 0.5f;
                }
            }
        } else {
            for (uint32_t i = 0; i < V; ++i) {
                trialX_[i] = x_[i] + dx_[i] * alpha;
            }
            accepted = true;
        }

        // 6. Commit accepted step & push optimizer history
        if (accepted) {
            for (uint32_t i = 0; i < V; ++i) {
                dx_[i] = trialX_[i] - x_[i];
                x_[i] = trialX_[i];
            }
            metrics.minAlpha = std::min(metrics.minAlpha, alpha);
        } else {
            std::fill(dx_.begin(), dx_.end(), Vec3{});
        }
        history_.push(grad_, dx_);

        if (material_.enableSelfContact && !topo_.triangles.empty()) {
            broadphase_.buildAndQuery(topo_, x_, material_.dHat * 2.0f, contacts, material_.enableEdgeEdgeContact);
        }
        eb = computeIncrementalPotentialAndGrad(
            topo_, material_, opts.dt, x_, xTilde, xPrev, colliders,
            material_.enableSelfContact ? &contacts : nullptr, grad_, contactMag_);
        curEnergy = eb.total;
        history_.updateSecant(grad_);

        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - tStart).count();
        metrics.energyPerIter.push_back(curEnergy);
        metrics.msPerIter.push_back(ms);
    }

    metrics.finalEnergy = curEnergy;
    metrics.totalMs = std::chrono::duration<double, std::milli>(Clock::now() - tStart).count();
    return metrics;
}

void CpuNdoSession::recomputeNormals() {
    const uint32_t V = topo_.vertexCount;
    normals_.assign(V, Vec3{});
    for (const auto& tri : topo_.triangles) {
        const Vec3 e1 = x_[tri.v[1]] - x_[tri.v[0]];
        const Vec3 e2 = x_[tri.v[2]] - x_[tri.v[0]];
        const Vec3 n = cross(e1, e2);
        normals_[tri.v[0]] += n;
        normals_[tri.v[1]] += n;
        normals_[tri.v[2]] += n;
    }
    for (uint32_t i = 0; i < V; ++i) {
        const float l = length(normals_[i]);
        normals_[i] = (l > 1e-12f) ? (normals_[i] / l) : Vec3{0.0f, 1.0f, 0.0f};
    }
}

} // namespace cyndo
