// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT
//
// Fused inline GNN message-passing stage using CyNNL 0.4.0 inline evaluators
// (CynnlInlineAddresses BDA) for both FP16 (all Vulkan 1.3 GPUs) and
// VK_NV_cooperative_vector (CoopVec Tensor Cores, HidN=32 and HidN=64).

import cyndo;
import cynnl;
#if defined(CYNDO_COOPVEC)
import cynnl_inline_eval_coopvec;
#endif

struct InlineStageParams {
    CynnlInlineEvalDesc desc;      // 128 bytes
    CynnlInlineAddresses net;      // 88 bytes
    uint vertexCount;
    uint nodeDim;
};

[[vk::binding(0, 0)]] StructuredBuffer<InlineStageParams> gInlineParams;
[[vk::binding(1, 0)]] StructuredBuffer<uint> gInCsrRowOffsets;
[[vk::binding(2, 0)]] StructuredBuffer<uint> gInCsrNeighbors;
[[vk::binding(3, 0)]] StructuredBuffer<float> gInCsrWeights;
[[vk::binding(4, 0)]] StructuredBuffer<float> gInHCurr;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> gInHNext;

void loadAggregatedInput(uint i, uint D, out float inVec[CYNNL_MAX_HIDDEN]) {
    uint halfD = D >> 1u;
    uint hBase = i * D;
    for (uint k = 0u; k < CYNNL_MAX_HIDDEN; ++k) {
        inVec[k] = 0.0;
    }
    for (uint d = 0u; d < D; ++d) {
        inVec[d] = gInHCurr[hBase + d];
    }
    uint r0 = gInCsrRowOffsets[i];
    uint r1 = gInCsrRowOffsets[i + 1u];
    if (r0 < r1) {
        float aggMean[16];
        float aggMax[16];
        for (uint d = 0u; d < halfD; ++d) {
            aggMean[d] = 0.0;
            aggMax[d] = -3.402823e38;
        }
        for (uint e = r0; e < r1; ++e) {
            uint j = gInCsrNeighbors[e];
            float w = gInCsrWeights[e];
            uint jBase = j * D;
            for (uint d = 0u; d < halfD; ++d) {
                aggMean[d] += w * gInHCurr[jBase + d];
                aggMax[d] = max(aggMax[d], gInHCurr[jBase + halfD + d]);
            }
        }
        for (uint d = 0u; d < halfD; ++d) {
            inVec[D + d] = aggMean[d];
            inVec[D + halfD + d] = aggMax[d];
        }
    }
}

#if defined(CYNDO_COOPVEC)
void evalCoopVecUpdate<int HidN>(CynnlInlineEvalDesc desc, CynnlInlineAddresses net,
                                 float inVec[CYNNL_MAX_HIDDEN], out float outVec[32]) {
    CynnlArrayAt<CynnlCoopLayerMeta> gCoopLayers = CynnlArrayAt<CynnlCoopLayerMeta>(net.coopLayers);
    CynnlBytesAt gW = CynnlBytesAt(net.coopWeights);
    CynnlBytesAt gB = CynnlBytesAt(net.coopBiases);
    CynnlActivationParams ap = cynnlInlineActivationParams(desc);
    bool opt = (desc.coopVecOptimalLayout != 0u);

    CoopVec<half, 64> x;
    [ForceUnroll]
    for (int k = 0; k < 64; ++k) {
        x[k] = half(inVec[k]);
    }
    CoopVec<half, HidN> h = cynnlCoopVecLayer<64, HidN>(x, gCoopLayers[0], 0u, 0u, 0u, opt, gW, gB, ap);
    for (uint l = 1u; l + 1u < desc.numLayers; ++l) {
        h = cynnlCoopVecLayer<HidN, HidN>(h, gCoopLayers[l], 0u, 0u, 0u, opt, gW, gB, ap);
    }
    CoopVec<half, 32> y = cynnlCoopVecLayer<HidN, 32>(h, gCoopLayers[desc.numLayers - 1u], 0u, 0u, 0u, opt, gW, gB, ap);
    [ForceUnroll]
    for (int o = 0; o < 32; ++o) {
        outVec[o] = float(y[o]);
    }
}
#endif

[shader("compute")]
[numthreads(128, 1, 1)]
void gnnFusedUpdateStageInline(uint3 tid : SV_DispatchThreadID) {
    InlineStageParams p = gInlineParams[0];
    uint i = tid.x;
    if (i >= p.vertexCount) return;

    uint D = p.nodeDim;
    float inVec[CYNNL_MAX_HIDDEN];
    loadAggregatedInput(i, D, inVec);

    float outVec[32];
#if defined(CYNDO_COOPVEC)
    #if CYNDO_COOPVEC_WIDTH == 32
        evalCoopVecUpdate<32>(p.desc, p.net, inVec, outVec);
    #else
        evalCoopVecUpdate<64>(p.desc, p.net, inVec, outVec);
    #endif
#else
    // Direct FP16 MLP inline evaluation via CynnlInlineAddresses BDA (Identity encoding)
    float buf[CYNNL_MAX_HIDDEN];
    for (uint k = 0u; k < 64u; ++k) buf[k] = inVec[k];
    for (uint k = 64u; k < CYNNL_MAX_HIDDEN; ++k) buf[k] = 0.0;
    cynnlMlpEvalFp16Auto(p.desc.hiddenWidth, p.desc.numLayers, 0u,
                         CynnlArrayAt<CynnlLayerDesc>(p.net.mlpLayers),
                         CynnlBytesAt(p.net.mlpFp16),
                         cynnlInlineActivationParams(p.desc), buf);
    for (uint o = 0u; o < 32u; ++o) outVec[o] = buf[o];
#endif

    uint hBase = i * D;
    for (uint d = 0u; d < D; ++d) {
        gInHNext[hBase + d] = inVec[d] + outVec[d];
    }
}
