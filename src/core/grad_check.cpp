// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#include "cyndo/core/grad_check.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <vector>

namespace cyndo {

GradCheckReport checkEnergyGradients(const DeformableTopology& topo,
                                     const PhysicsMaterial& mat,
                                     float dt,
                                     std::span<const Vec3> x,
                                     std::span<const Vec3> xTilde,
                                     std::span<const Vec3> xPrev,
                                     std::span<const AnalyticCollider> colliders,
                                     const BroadphaseContacts* selfContacts,
                                     double eps,
                                     double relTol) {
    GradCheckReport rep;
    const uint32_t V = topo.vertexCount;
    std::vector<Vec3> analyticGrad(V);
    computeIncrementalPotentialAndGrad(topo, mat, dt, x, xTilde, xPrev, colliders, selfContacts, analyticGrad, {}, false);

    std::vector<Vec3> xPert(x.begin(), x.end());
    for (uint32_t i = 0; i < V; ++i) {
        for (uint32_t c = 0; c < 3; ++c) {
            const float orig = xPert[i][c];
            xPert[i][c] = static_cast<float>(static_cast<double>(orig) + eps);
            const double ePlus = computeIncrementalPotentialAndGrad(
                topo, mat, dt, xPert, xTilde, xPrev, colliders, selfContacts, {}).total;
            xPert[i][c] = static_cast<float>(static_cast<double>(orig) - eps);
            const double eMinus = computeIncrementalPotentialAndGrad(
                topo, mat, dt, xPert, xTilde, xPrev, colliders, selfContacts, {}).total;
            xPert[i][c] = orig;

            const double fd = (ePlus - eMinus) / (2.0 * eps);
            const double ag = static_cast<double>(analyticGrad[i][c]);
            const double absErr = std::abs(fd - ag);
            const double denom = std::max({1.0, std::abs(fd), std::abs(ag)});
            const double relErr = absErr / denom;
            rep.maxAbsError = std::max(rep.maxAbsError, absErr);
            rep.maxRelError = std::max(rep.maxRelError, relErr);
            ++rep.checkedDofs;
        }
    }

    rep.passed = std::isfinite(rep.maxRelError) && rep.maxRelError <= relTol;
    std::ostringstream oss;
    oss << "EnergyGradCheck: checked=" << rep.checkedDofs
        << " maxAbsErr=" << rep.maxAbsError
        << " maxRelErr=" << rep.maxRelError
        << " tol=" << relTol << (rep.passed ? " [PASS]" : " [FAIL]");
    rep.summary = oss.str();
    return rep;
}

GradCheckReport checkGraphAggregateBackward(const CsrGraph& graph,
                                            uint32_t nodeDim,
                                            double eps,
                                            double relTol) {
    GradCheckReport rep;
    const uint32_t V = graph.vertexCount;
    const uint32_t concatDim = nodeDim * 2u;
    cynnl::Rng rng(12345ull);

    std::vector<float> h(static_cast<size_t>(V) * nodeDim);
    std::vector<float> dConcat(static_cast<size_t>(V) * concatDim);
    for (float& v : h) {
        v = rng.nextUniform(-1.5f, 1.5f);
    }
    for (float& v : dConcat) {
        v = rng.nextUniform(-1.0f, 1.0f);
    }

    std::vector<float> concatOut(static_cast<size_t>(V) * concatDim);
    std::vector<uint32_t> argMax(static_cast<size_t>(V) * (nodeDim / 2u));
    graphNeighborAggregateForward(graph, h, nodeDim, concatOut, argMax);

    std::vector<float> analyticDH(static_cast<size_t>(V) * nodeDim, 0.0f);
    graphNeighborAggregateBackward(graph, dConcat, nodeDim, argMax, analyticDH);

    auto evalLoss = [&](const std::vector<float>& hTest) -> double {
        std::vector<float> tmp(static_cast<size_t>(V) * concatDim);
        graphNeighborAggregateForward(graph, hTest, nodeDim, tmp);
        double loss = 0.0;
        for (size_t i = 0; i < tmp.size(); ++i) {
            loss += static_cast<double>(tmp[i]) * static_cast<double>(dConcat[i]);
        }
        return loss;
    };

    std::vector<float> hPert = h;
    for (size_t idx = 0; idx < h.size(); ++idx) {
        const float orig = hPert[idx];
        hPert[idx] = static_cast<float>(static_cast<double>(orig) + eps);
        const double lPlus = evalLoss(hPert);
        hPert[idx] = static_cast<float>(static_cast<double>(orig) - eps);
        const double lMinus = evalLoss(hPert);
        hPert[idx] = orig;

        const double fd = (lPlus - lMinus) / (2.0 * eps);
        const double ag = static_cast<double>(analyticDH[idx]);
        const double absErr = std::abs(fd - ag);
        const double relErr = absErr / std::max({1.0, std::abs(fd), std::abs(ag)});
        rep.maxAbsError = std::max(rep.maxAbsError, absErr);
        rep.maxRelError = std::max(rep.maxRelError, relErr);
        ++rep.checkedDofs;
    }

    rep.passed = std::isfinite(rep.maxRelError) && rep.maxRelError <= relTol;
    std::ostringstream oss;
    oss << "GraphAggGradCheck: checked=" << rep.checkedDofs
        << " maxAbsErr=" << rep.maxAbsError
        << " maxRelErr=" << rep.maxRelError
        << " tol=" << relTol << (rep.passed ? " [PASS]" : " [FAIL]");
    rep.summary = oss.str();
    return rep;
}

GradCheckReport checkGnnModelBackward(const CsrGraph& graph,
                                      const CpuGnnModel& model,
                                      double eps,
                                      double relTol) {
    GradCheckReport rep;
    const uint32_t V = graph.vertexCount;
    cynnl::Rng rng(98765ull);

    std::vector<float> features(static_cast<size_t>(V) * kNodeInputDim);
    std::vector<float> dOut(static_cast<size_t>(V) * kNodeOutputDim);
    for (float& v : features) {
        v = rng.nextUniform(-1.0f, 1.0f);
    }
    for (float& v : dOut) {
        v = rng.nextUniform(-1.0f, 1.0f);
    }

    std::vector<float> out(static_cast<size_t>(V) * kNodeOutputDim);
    CpuGnnTrainCache cache;
    CpuGnnGradAccum accum;
    accum.zero(model.config(), model);
    std::vector<float> analyticDFeat(features.size(), 0.0f);

    model.forwardTrain(graph, features, out, cache);
    model.backwardAccumulate(graph, features, dOut, cache, accum, analyticDFeat);

    auto evalLoss = [&](const std::vector<float>& fTest) -> double {
        std::vector<float> y(static_cast<size_t>(V) * kNodeOutputDim);
        model.forwardInfer(graph, fTest, y, /*useEma=*/false, cynnl::CpuPrecisionMode::Fp32);
        double loss = 0.0;
        for (size_t i = 0; i < y.size(); ++i) {
            loss += static_cast<double>(y[i]) * static_cast<double>(dOut[i]);
        }
        return loss;
    };

    // Check sampled input feature gradients (end-to-end through Decoder -> L*(Upd+CSR) -> Encoder!)
    std::vector<float> fPert = features;
    const size_t step = std::max<size_t>(1u, features.size() / 64u);
    for (size_t idx = 0; idx < features.size(); idx += step) {
        const float orig = fPert[idx];
        fPert[idx] = static_cast<float>(static_cast<double>(orig) + eps);
        const double lPlus = evalLoss(fPert);
        fPert[idx] = static_cast<float>(static_cast<double>(orig) - eps);
        const double lMinus = evalLoss(fPert);
        fPert[idx] = orig;

        const double fd = (lPlus - lMinus) / (2.0 * eps);
        const double ag = static_cast<double>(analyticDFeat[idx]);
        const double absErr = std::abs(fd - ag);
        const double relErr = absErr / std::max({1.0, std::abs(fd), std::abs(ag)});
        rep.maxAbsError = std::max(rep.maxAbsError, absErr);
        rep.maxRelError = std::max(rep.maxRelError, relErr);
        ++rep.checkedDofs;
    }

    rep.passed = std::isfinite(rep.maxRelError) && rep.maxRelError <= relTol;
    std::ostringstream oss;
    oss << "GnnModelGradCheck: checked=" << rep.checkedDofs
        << " maxAbsErr=" << rep.maxAbsError
        << " maxRelErr=" << rep.maxRelError
        << " tol=" << relTol << (rep.passed ? " [PASS]" : " [FAIL]");
    rep.summary = oss.str();
    return rep;
}

} // namespace cyndo
