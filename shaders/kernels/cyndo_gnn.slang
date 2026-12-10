// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT
//
// GNN kernels: FeatureBuild, GraphNeighborAggregate Fwd/Bwd, ResidualAdd,
// Exact MLP Input Gradient (for CyNNL 0.4.0 Split Backward), and Fused Inline
// CoopVec / FP16 Message-Passing Stage via cynnlEvalInline (CynnlInlineAddresses BDA).

import cyndo;
import cynnl_common;
import cynnl_mlp_inline;

// ===========================================================================
// 1. Scale-Invariant Nodal Feature Builder (20 floats/vertex, matches CPU)
// ===========================================================================
struct FeatBuildPush {
    uint vertexCount;
    float meanEdgeLength;
    float gradLogScale;
};

[[vk::binding(0, 0)]] StructuredBuffer<float> gFbGrad;
[[vk::binding(1, 0)]] StructuredBuffer<float> gFbPrevGrad1;
[[vk::binding(2, 0)]] StructuredBuffer<float> gFbPrevGrad2;
[[vk::binding(3, 0)]] StructuredBuffer<float> gFbPrevDx1;
[[vk::binding(4, 0)]] StructuredBuffer<float> gFbPrevDx2;
[[vk::binding(5, 0)]] StructuredBuffer<uint> gFbContactBits;
[[vk::binding(6, 0)]] StructuredBuffer<uint> gFbPinned;
[[vk::binding(7, 0)]] StructuredBuffer<float> gFbInvDegree;
[[vk::binding(8, 0)]] StructuredBuffer<uint> gFbStats;
[[vk::binding(9, 0)]] RWStructuredBuffer<float> gFbFeaturesOut;
[[vk::push_constant]] ConstantBuffer<FeatBuildPush> gFbPc;

[shader("compute")]
[numthreads(256, 1, 1)]
void buildNodalFeatures(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= gFbPc.vertexCount) return;

    float gradRms = asfloat(gFbStats[CYNDO_STAT_GRAD_RMS_BITS]);
    float dxRms = asfloat(gFbStats[CYNDO_STAT_DX_RMS_BITS]);
    float gScale = max(gradRms * gFbPc.gradLogScale, 1e-6);
    float dxScale = max(dxRms, gFbPc.meanEdgeLength * 1e-3);
    float logGlobalRms = min(2.0, log(1.0 + gradRms) * 0.1);

    float3 g0 = cyndoLoadVec3(gFbGrad, i);
    float3 g1 = cyndoLoadVec3(gFbPrevGrad1, i);
    float3 g2 = cyndoLoadVec3(gFbPrevGrad2, i);
    float3 d1 = cyndoLoadVec3(gFbPrevDx1, i);
    float3 d2 = cyndoLoadVec3(gFbPrevDx2, i);

    uint base = i * CYNDO_NODE_INPUT_DIM;
    gFbFeaturesOut[base + 0u]  = cyndoSignedLog1p(g0.x, gScale);
    gFbFeaturesOut[base + 1u]  = cyndoSignedLog1p(g0.y, gScale);
    gFbFeaturesOut[base + 2u]  = cyndoSignedLog1p(g0.z, gScale);
    gFbFeaturesOut[base + 3u]  = cyndoSignedLog1p(g1.x, gScale);
    gFbFeaturesOut[base + 4u]  = cyndoSignedLog1p(g1.y, gScale);
    gFbFeaturesOut[base + 5u]  = cyndoSignedLog1p(g1.z, gScale);
    gFbFeaturesOut[base + 6u]  = cyndoSignedLog1p(g2.x, gScale);
    gFbFeaturesOut[base + 7u]  = cyndoSignedLog1p(g2.y, gScale);
    gFbFeaturesOut[base + 8u]  = cyndoSignedLog1p(g2.z, gScale);
    gFbFeaturesOut[base + 9u]  = cyndoSignedLog1p(d1.x, dxScale);
    gFbFeaturesOut[base + 10u] = cyndoSignedLog1p(d1.y, dxScale);
    gFbFeaturesOut[base + 11u] = cyndoSignedLog1p(d1.z, dxScale);
    gFbFeaturesOut[base + 12u] = cyndoSignedLog1p(d2.x, dxScale);
    gFbFeaturesOut[base + 13u] = cyndoSignedLog1p(d2.y, dxScale);
    gFbFeaturesOut[base + 14u] = cyndoSignedLog1p(d2.z, dxScale);
    gFbFeaturesOut[base + 15u] = log(1.0 + length(g0) / gScale);
    gFbFeaturesOut[base + 16u] = logGlobalRms;
    gFbFeaturesOut[base + 17u] = (gFbPinned[i] != 0u) ? 1.0 : 0.0;
    float cMag = asfloat(gFbContactBits[i]);
    gFbFeaturesOut[base + 18u] = min(2.0, log(1.0 + cMag / gScale));
    gFbFeaturesOut[base + 19u] = gFbInvDegree[i];
}

// ===========================================================================
// 2. GraphNeighborAggregate Forward (1-ring CSR: weighted mean[0..15] + max[16..31])
// ===========================================================================
struct GraphAggPush {
    uint vertexCount;
    uint nodeDim;
    uint writeArgMax;
};

[[vk::binding(0, 0)]] StructuredBuffer<uint> gCsrRowOffsets;
[[vk::binding(1, 0)]] StructuredBuffer<uint> gCsrNeighbors;
[[vk::binding(2, 0)]] StructuredBuffer<float> gCsrWeights;
[[vk::binding(3, 0)]] StructuredBuffer<float> gHIn;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gConcatOut;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> gArgMaxOut;
[[vk::push_constant]] ConstantBuffer<GraphAggPush> gAggPc;

[shader("compute")]
[numthreads(256, 1, 1)]
void graphNeighborAggregateFwd(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= gAggPc.vertexCount) return;

    uint D = gAggPc.nodeDim;
    uint halfD = D >> 1u;
    uint concatD = D * 2u;
    uint hBase = i * D;
    uint cBase = i * concatD;

    for (uint d = 0u; d < D; ++d) {
        gConcatOut[cBase + d] = gHIn[hBase + d];
    }

    uint r0 = gCsrRowOffsets[i];
    uint r1 = gCsrRowOffsets[i + 1u];
    uint amBase = i * halfD;

    if (r0 == r1) {
        for (uint d = 0u; d < D; ++d) {
            gConcatOut[cBase + D + d] = 0.0;
        }
        if (gAggPc.writeArgMax != 0u) {
            for (uint d = 0u; d < halfD; ++d) {
                gArgMaxOut[amBase + d] = 0xffffffffu;
            }
        }
        return;
    }

    float aggMean[16];
    float aggMax[16];
    uint argIdx[16];
    for (uint d = 0u; d < halfD; ++d) {
        aggMean[d] = 0.0;
        aggMax[d] = -3.402823e38;
        argIdx[d] = 0xffffffffu;
    }

    for (uint e = r0; e < r1; ++e) {
        uint j = gCsrNeighbors[e];
        float w = gCsrWeights[e];
        uint jBase = j * D;
        for (uint d = 0u; d < halfD; ++d) {
            aggMean[d] += w * gHIn[jBase + d];
            float v = gHIn[jBase + halfD + d];
            if (v > aggMax[d]) {
                aggMax[d] = v;
                argIdx[d] = j;
            }
        }
    }

    for (uint d = 0u; d < halfD; ++d) {
        gConcatOut[cBase + D + d] = aggMean[d];
        gConcatOut[cBase + D + halfD + d] = aggMax[d];
        if (gAggPc.writeArgMax != 0u) {
            gArgMaxOut[amBase + d] = argIdx[d];
        }
    }
}

// ===========================================================================
// 3. GraphNeighborAggregate Backward (exact adjoint -> atomic-scatters to dH)
// ===========================================================================
[[vk::binding(0, 0)]] StructuredBuffer<uint> gBwdRowOffsets;
[[vk::binding(1, 0)]] StructuredBuffer<uint> gBwdNeighbors;
[[vk::binding(2, 0)]] StructuredBuffer<float> gBwdWeights;
[[vk::binding(3, 0)]] StructuredBuffer<float> gBwdDConcat;
[[vk::binding(4, 0)]] StructuredBuffer<uint> gBwdArgMax;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> gBwdDHBits;
[[vk::push_constant]] ConstantBuffer<GraphAggPush> gBwdAggPc;

[shader("compute")]
[numthreads(256, 1, 1)]
void graphNeighborAggregateBwdZero(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= gBwdAggPc.vertexCount) return;
    uint D = gBwdAggPc.nodeDim;
    uint concatD = D * 2u;
    uint hBase = i * D;
    uint cBase = i * concatD;
    // Initialize with self-gradient slice dConcat[i, 0..D)
    for (uint d = 0u; d < D; ++d) {
        gBwdDHBits[hBase + d] = asuint(gBwdDConcat[cBase + d]);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void graphNeighborAggregateBwdScatter(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= gBwdAggPc.vertexCount) return;

    uint D = gBwdAggPc.nodeDim;
    uint halfD = D >> 1u;
    uint concatD = D * 2u;
    uint cBase = i * concatD + D;
    uint amBase = i * halfD;

    uint r0 = gBwdRowOffsets[i];
    uint r1 = gBwdRowOffsets[i + 1u];

    for (uint e = r0; e < r1; ++e) {
        uint j = gBwdNeighbors[e];
        float w = gBwdWeights[e];
        uint jBase = j * D;
        for (uint d = 0u; d < halfD; ++d) {
            float gMean = gBwdDConcat[cBase + d];
            if (gMean != 0.0) {
                cyndoAtomicAddFloat(gBwdDHBits, jBase + d, w * gMean);
            }
        }
    }

    for (uint d = 0u; d < halfD; ++d) {
        uint j = gBwdArgMax[amBase + d];
        if (j < gBwdAggPc.vertexCount) {
            float gMax = gBwdDConcat[cBase + halfD + d];
            if (gMax != 0.0) {
                cyndoAtomicAddFloat(gBwdDHBits, j * D + halfD + d, gMax);
            }
        }
    }
}

// ===========================================================================
// 4. Residual Add & Backward Accumulate helpers
// ===========================================================================
struct VecAddPush {
    uint count;
};

[[vk::binding(0, 0)]] StructuredBuffer<float> gAddA;
[[vk::binding(1, 0)]] StructuredBuffer<float> gAddB;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gAddOut;
[[vk::push_constant]] ConstantBuffer<VecAddPush> gAddPc;

[shader("compute")]
[numthreads(256, 1, 1)]
void addFloatBuffers(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < gAddPc.count) {
        gAddOut[i] = gAddA[i] + gAddB[i];
    }
}

[[vk::binding(0, 0)]] RWStructuredBuffer<float> gAccDst;
[[vk::binding(1, 0)]] StructuredBuffer<uint> gAccSrcBits;
[[vk::push_constant]] ConstantBuffer<VecAddPush> gAccPc;

[shader("compute")]
[numthreads(256, 1, 1)]
void addBitsToFloatBuffer(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < gAccPc.count) {
        gAccDst[i] += asfloat(gAccSrcBits[i]);
    }
}

// ===========================================================================
// 5. Exact MLP Input Gradient (dL/dInput = J_mlp^T * dL/dOutput) in FP32
//    Reads VkNetwork::mlpLayerDescsBuffer() and mlpFloatParamsBuffer(false).
// ===========================================================================
struct MlpInGradPush {
    uint sampleCount;
    uint numLayers;
    uint inputDim;
    uint outputDim;
    float leakyAlpha;
    float softplusBeta;
    float safeExpMaxLog;
};

[[vk::binding(0, 0)]] StructuredBuffer<CynnlLayerDesc> gMgLayers;
[[vk::binding(1, 0)]] StructuredBuffer<float> gMgWeights;
[[vk::binding(2, 0)]] StructuredBuffer<float> gMgInput;
[[vk::binding(3, 0)]] StructuredBuffer<float> gMgDOutput;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gMgDInput;
[[vk::push_constant]] ConstantBuffer<MlpInGradPush> gMgPc;

[shader("compute")]
[numthreads(128, 1, 1)]
void computeMlpInputGrad(uint3 tid : SV_DispatchThreadID) {
    uint s = tid.x;
    if (s >= gMgPc.sampleCount) return;

    CynnlActivationParams ap;
    ap.leakyAlpha = gMgPc.leakyAlpha;
    ap.softplusBeta = gMgPc.softplusBeta;
    ap.safeExpMaxLog = gMgPc.safeExpMaxLog;

    // Cache pre-activations for up to 5 layers of width <= 64 (sufficient for Tiny/Balanced/Ultra)
    float preActs[5][64];
    float cur[64];
    float nxt[64];

    uint inBase = s * gMgPc.inputDim;
    for (uint i = 0u; i < gMgPc.inputDim; ++i) {
        cur[i] = gMgInput[inBase + i];
    }

    // Forward pass in registers
    for (uint l = 0u; l < gMgPc.numLayers; ++l) {
        CynnlLayerDesc lay = gMgLayers[l];
        for (uint o = 0u; o < lay.outDim; ++o) {
            float acc = (lay.useBias != 0u) ? gMgWeights[lay.biasOffset + o] : 0.0;
            uint rowBase = lay.weightOffset + o * lay.inDim;
            for (uint i = 0u; i < lay.inDim; ++i) {
                acc += gMgWeights[rowBase + i] * cur[i];
            }
            preActs[l][o] = acc;
            nxt[o] = cynnlActivateForward(lay.activation, acc, ap);
        }
        for (uint o = 0u; o < lay.outDim; ++o) {
            cur[o] = nxt[o];
        }
    }

    // Backward pass in registers: start from dL/dOutput
    uint outBase = s * gMgPc.outputDim;
    for (uint o = 0u; o < gMgPc.outputDim; ++o) {
        cur[o] = gMgDOutput[outBase + o];
    }

    for (int li = int(gMgPc.numLayers) - 1; li >= 0; --li) {
        uint l = uint(li);
        CynnlLayerDesc lay = gMgLayers[l];
        // Backprop through activation
        float dPre[64];
        for (uint o = 0u; o < lay.outDim; ++o) {
            dPre[o] = cynnlActivateBackward(lay.activation, preActs[l][o], cur[o], ap);
        }
        // dIn[i] = sum_o W[o, i] * dPre[o]
        for (uint i = 0u; i < lay.inDim; ++i) {
            float sum = 0.0;
            for (uint o = 0u; o < lay.outDim; ++o) {
                sum += gMgWeights[lay.weightOffset + o * lay.inDim + i] * dPre[o];
            }
            nxt[i] = sum;
        }
        for (uint i = 0u; i < lay.inDim; ++i) {
            cur[i] = nxt[i];
        }
    }

    for (uint i = 0u; i < gMgPc.inputDim; ++i) {
        gMgDInput[inBase + i] = cur[i];
    }
}
