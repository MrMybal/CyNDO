// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT
//
// Time integration, GNN step combination, CCD line search, history update,
// surface normals, and self-supervised GPU loss gradient accumulation.

import cyndo;

// ===========================================================================
// 1. Inertial Prediction: xPrev = x; xTilde = x + h*v + h^2*g; warm-start dx
// ===========================================================================
struct PredictPush {
    uint vertexCount;
    float dt;
    float gx;
    float gy;
    float gz;
};

[[vk::binding(0, 0)]] StructuredBuffer<float> gPredX;
[[vk::binding(1, 0)]] StructuredBuffer<float> gPredV;
[[vk::binding(2, 0)]] StructuredBuffer<uint> gPredPinned;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gPredXPrev;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gPredXTilde;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> gPredDx;
[[vk::push_constant]] ConstantBuffer<PredictPush> gPredPc;

[shader("compute")]
[numthreads(256, 1, 1)]
void predictInertial(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= gPredPc.vertexCount) return;

    float3 x = cyndoLoadVec3(gPredX, i);
    float3 v = cyndoLoadVec3(gPredV, i);
    cyndoStoreVec3(gPredXPrev, i, x);

    if (gPredPinned[i] != 0u) {
        cyndoStoreVec3(gPredXTilde, i, x);
        cyndoStoreVec3(gPredDx, i, float3(0.0, 0.0, 0.0));
    } else {
        float3 g = float3(gPredPc.gx, gPredPc.gy, gPredPc.gz);
        float3 xt = x + v * gPredPc.dt + g * (gPredPc.dt * gPredPc.dt);
        cyndoStoreVec3(gPredXTilde, i, xt);
        cyndoStoreVec3(gPredDx, i, xt - x);
    }
}

// ===========================================================================
// 2. Combine GNN Raw Output + Normalized Gradient Residual Shortcut -> dx
// ===========================================================================
struct CombineStepPush {
    uint vertexCount;
    float stepScale;
    uint useFallbackGd;
};

[[vk::binding(0, 0)]] StructuredBuffer<float> gCsRawOut;
[[vk::binding(1, 0)]] StructuredBuffer<float> gCsFeatures;
[[vk::binding(2, 0)]] StructuredBuffer<float> gCsGrad;
[[vk::binding(3, 0)]] StructuredBuffer<uint> gCsPinned;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> gCsStats;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> gCsDxOut;
[[vk::push_constant]] ConstantBuffer<CombineStepPush> gCsPc;

groupshared float sStepSum[256];

[shader("compute")]
[numthreads(256, 1, 1)]
void combineGnnStep(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID) {
    uint i = tid.x;
    if (i == 0u) {
        gCsStats[CYNDO_STAT_ALPHA_FIXED] = 1000000u;
        gCsStats[CYNDO_STAT_DIR_DERIV_BITS] = 0u;
    }
    float dd = 0.0;
    if (i < gCsPc.vertexCount) {
        if (gCsPinned[i] != 0u) {
            cyndoStoreVec3(gCsDxOut, i, float3(0.0, 0.0, 0.0));
        } else {
            float charStep = asfloat(gCsStats[CYNDO_STAT_CHAR_STEP_BITS]);
            float stepMult = -gCsPc.stepScale * charStep;
            uint fBase = i * CYNDO_NODE_INPUT_DIM;
            float3 gHat = float3(gCsFeatures[fBase + 0u], gCsFeatures[fBase + 1u], gCsFeatures[fBase + 2u]);

            float3 dx;
            if (gCsPc.useFallbackGd != 0u) {
                dx = gHat * (stepMult * 0.5);
            } else {
                float3 o = cyndoLoadVec3(gCsRawOut, i);
                dx = (o + 0.5 * gHat) * stepMult;
            }
            cyndoStoreVec3(gCsDxOut, i, dx);
            float3 grad = cyndoLoadVec3(gCsGrad, i);
            dd = dot(dx, grad);
        }
    }
    sStepSum[gtid.x] = isfinite(dd) ? dd : 0.0;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (gtid.x < s) sStepSum[gtid.x] += sStepSum[gtid.x + s];
        GroupMemoryBarrierWithGroupSync();
    }
    if (gtid.x == 0u && sStepSum[0] != 0.0) {
        cyndoAtomicAddFloat(gCsStats, CYNDO_STAT_DIR_DERIV_BITS, sStepSum[0]);
    }
}

// ===========================================================================
// 3. GPU CCD Line Search (Analytic Colliders + Active VF Self-Contacts)
// ===========================================================================
struct CcdPush {
    uint vertexCount;
    uint colliderCount;
    uint maxContacts;
    float safetyFactor;
    float minSeparation;
};

[[vk::binding(0, 0)]] StructuredBuffer<float> gCcdX;
[[vk::binding(1, 0)]] StructuredBuffer<float> gCcdDx;
[[vk::binding(2, 0)]] StructuredBuffer<uint> gCcdPinned;
[[vk::binding(3, 0)]] StructuredBuffer<CyndoCollider> gCcdColliders;
[[vk::binding(4, 0)]] StructuredBuffer<CyndoTriangleRest> gCcdTris;
[[vk::binding(5, 0)]] StructuredBuffer<CyndoContactVF> gCcdContacts;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> gCcdStats;
[[vk::push_constant]] ConstantBuffer<CcdPush> gCcdPc;

[shader("compute")]
[numthreads(1, 1, 1)]
void ccdResetAlpha(uint3 tid : SV_DispatchThreadID) {
    if (tid.x == 0u) {
        gCcdStats[CYNDO_STAT_ALPHA_FIXED] = 1000000u;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ccdAnalyticPass(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= gCcdPc.vertexCount) return;
    if (gCcdPinned[i] != 0u) return;

    float3 x0 = cyndoLoadVec3(gCcdX, i);
    float3 dx = cyndoLoadVec3(gCcdDx, i);
    float safeAlpha = 1.0;
    for (uint c = 0u; c < gCcdPc.colliderCount; ++c) {
        float toi = cyndoCcdPointCollider(gCcdColliders[c], x0, dx, gCcdPc.minSeparation);
        if (toi < 1.0) {
            safeAlpha = min(safeAlpha, toi * gCcdPc.safetyFactor);
        }
    }
    if (safeAlpha < 1.0) {
        uint fixedA = uint(clamp(safeAlpha, 0.0, 1.0) * 1000000.0);
        uint dummy;
        InterlockedMin(gCcdStats[CYNDO_STAT_ALPHA_FIXED], fixedA, dummy);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ccdSelfContactVfPass(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    uint count = min(gCcdStats[CYNDO_STAT_CONTACT_COUNT], gCcdPc.maxContacts);
    if (idx >= count) return;

    CyndoContactVF pair = gCcdContacts[idx];
    CyndoTriangleRest tri = gCcdTris[pair.triIndex];
    float toi = cyndoCcdVertexTriangle(
        cyndoLoadVec3(gCcdX, pair.vertex), cyndoLoadVec3(gCcdDx, pair.vertex),
        cyndoLoadVec3(gCcdX, tri.v0), cyndoLoadVec3(gCcdDx, tri.v0),
        cyndoLoadVec3(gCcdX, tri.v1), cyndoLoadVec3(gCcdDx, tri.v1),
        cyndoLoadVec3(gCcdX, tri.v2), cyndoLoadVec3(gCcdDx, tri.v2),
        gCcdPc.minSeparation);
    if (toi < 1.0) {
        uint fixedA = uint(clamp(toi * gCcdPc.safetyFactor, 0.0, 1.0) * 1000000.0);
        uint dummy;
        InterlockedMin(gCcdStats[CYNDO_STAT_ALPHA_FIXED], fixedA, dummy);
    }
}

// ===========================================================================
// 4. Apply Trial / Commit Step & Update Optimizer History
// ===========================================================================
struct ApplyStepPush {
    uint vertexCount;
    float alphaScale; // Multiplier on stats[ALPHA_FIXED]/1e6 (e.g. 1.0, 0.5, 0.25...)
    uint commitIfLowerEnergy;
};

[[vk::binding(0, 0)]] RWStructuredBuffer<float> gStX;
[[vk::binding(1, 0)]] StructuredBuffer<float> gStDx;
[[vk::binding(2, 0)]] StructuredBuffer<uint> gStPinned;
[[vk::binding(3, 0)]] StructuredBuffer<uint> gStStats;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gStTrialX;
[[vk::push_constant]] ConstantBuffer<ApplyStepPush> gStPc;

[shader("compute")]
[numthreads(256, 1, 1)]
void applyTrialStep(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= gStPc.vertexCount) return;
    float3 x = cyndoLoadVec3RW(gStX, i);
    if (gStPinned[i] != 0u) {
        cyndoStoreVec3(gStTrialX, i, x);
        return;
    }
    float alpha = (float(gStStats[CYNDO_STAT_ALPHA_FIXED]) * 1e-6) * gStPc.alphaScale;
    float3 dx = cyndoLoadVec3(gStDx, i);
    cyndoStoreVec3(gStTrialX, i, x + dx * alpha);
}

[[vk::binding(0, 0)]] RWStructuredBuffer<float> gCmX;
[[vk::binding(1, 0)]] StructuredBuffer<float> gCmTrialX;
[[vk::binding(2, 0)]] StructuredBuffer<float> gCmGrad;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gCmPrevGrad1;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gCmPrevGrad2;
[[vk::binding(5, 0)]] RWStructuredBuffer<float> gCmPrevDx1;
[[vk::binding(6, 0)]] RWStructuredBuffer<float> gCmPrevDx2;
[[vk::binding(7, 0)]] StructuredBuffer<uint> gCmStats;
[[vk::push_constant]] ConstantBuffer<ApplyStepPush> gCmPc;

[shader("compute")]
[numthreads(256, 1, 1)]
void commitStepAndHistory(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= gCmPc.vertexCount) return;

    float eCurr = asfloat(gCmStats[CYNDO_STAT_ENERGY_BITS]);
    float eTrial = asfloat(gCmStats[CYNDO_STAT_TRIAL_ENERGY]);
    bool accept = (gCmPc.commitIfLowerEnergy == 0u) || (isfinite(eTrial) && eTrial <= eCurr);

    float3 xOld = cyndoLoadVec3RW(gCmX, i);
    float3 xNew = accept ? cyndoLoadVec3(gCmTrialX, i) : xOld;
    float3 appliedDx = xNew - xOld;

    cyndoStoreVec3(gCmX, i, xNew);
    cyndoStoreVec3(gCmPrevGrad2, i, cyndoLoadVec3RW(gCmPrevGrad1, i));
    cyndoStoreVec3(gCmPrevGrad1, i, cyndoLoadVec3(gCmGrad, i));
    cyndoStoreVec3(gCmPrevDx2, i, cyndoLoadVec3RW(gCmPrevDx1, i));
    cyndoStoreVec3(gCmPrevDx1, i, appliedDx);
}

// ===========================================================================
// 5. Update Velocity & Surface Normals
// ===========================================================================
struct VelPush {
    uint vertexCount;
    float invDtDamped;
};

[[vk::binding(0, 0)]] StructuredBuffer<float> gVelX;
[[vk::binding(1, 0)]] StructuredBuffer<float> gVelXPrev;
[[vk::binding(2, 0)]] StructuredBuffer<uint> gVelPinned;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gVelOut;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> gNormBits;
[[vk::push_constant]] ConstantBuffer<VelPush> gVelPc;

[shader("compute")]
[numthreads(256, 1, 1)]
void updateVelocityAndZeroNormals(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= gVelPc.vertexCount) return;

    if (gVelPinned[i] != 0u) {
        cyndoStoreVec3(gVelOut, i, float3(0.0, 0.0, 0.0));
    } else {
        float3 v = (cyndoLoadVec3(gVelX, i) - cyndoLoadVec3(gVelXPrev, i)) * gVelPc.invDtDamped;
        cyndoStoreVec3(gVelOut, i, v);
    }
    gNormBits[i * 3u + 0u] = 0u;
    gNormBits[i * 3u + 1u] = 0u;
    gNormBits[i * 3u + 2u] = 0u;
}

struct NormTriPush {
    uint count;
};

[[vk::binding(0, 0)]] StructuredBuffer<float> gNtPos;
[[vk::binding(1, 0)]] StructuredBuffer<CyndoTriangleRest> gNtTris;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> gNtNormBits;
[[vk::push_constant]] ConstantBuffer<NormTriPush> gNtPc;

[shader("compute")]
[numthreads(256, 1, 1)]
void accumulateTriangleNormals(uint3 tid : SV_DispatchThreadID) {
    uint t = tid.x;
    if (t >= gNtPc.count) return;
    CyndoTriangleRest tri = gNtTris[t];
    float3 e1 = cyndoLoadVec3(gNtPos, tri.v1) - cyndoLoadVec3(gNtPos, tri.v0);
    float3 e2 = cyndoLoadVec3(gNtPos, tri.v2) - cyndoLoadVec3(gNtPos, tri.v0);
    float3 n = cross(e1, e2);
    cyndoAtomicAddVec3(gNtNormBits, tri.v0, n);
    cyndoAtomicAddVec3(gNtNormBits, tri.v1, n);
    cyndoAtomicAddVec3(gNtNormBits, tri.v2, n);
}

[[vk::binding(0, 0)]] RWStructuredBuffer<uint> gNnNormBits;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> gNnNormOut;
[[vk::push_constant]] ConstantBuffer<NormTriPush> gNnPc;

[shader("compute")]
[numthreads(256, 1, 1)]
void normalizeNormals(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= gNnPc.count) return;
    float3 n = cyndoLoadVec3Bits(gNnNormBits, i);
    float l = length(n);
    cyndoStoreVec3(gNnNormOut, i, (l > 1e-12) ? (n / l) : float3(0.0, 1.0, 0.0));
}

// ===========================================================================
// 6. Self-Supervised GPU Loss Gradient Accumulation (dL/dRawOut)
// ===========================================================================
struct LossGradPush {
    uint vertexCount;
    float wOverNorm;
    float chainScale; // -alpha * stepScale * charStep
    uint resetAccum;
};

[[vk::binding(0, 0)]] StructuredBuffer<float> gLgPhysGrad;
[[vk::binding(1, 0)]] StructuredBuffer<uint> gLgPinned;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gLgDLdX;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gLgDRawOut;
[[vk::push_constant]] ConstantBuffer<LossGradPush> gLgPc;

[shader("compute")]
[numthreads(256, 1, 1)]
void accumulatePhysicsLossGrad(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= gLgPc.vertexCount) return;

    float3 prev = (gLgPc.resetAccum != 0u) ? float3(0.0, 0.0, 0.0) : cyndoLoadVec3RW(gLgDLdX, i);
    float3 g = cyndoLoadVec3(gLgPhysGrad, i);
    float3 acc = prev + g * gLgPc.wOverNorm;
    cyndoStoreVec3(gLgDLdX, i, acc);

    if (gLgPinned[i] != 0u) {
        cyndoStoreVec3(gLgDRawOut, i, float3(0.0, 0.0, 0.0));
    } else {
        // Clip per-vertex gradient lightly to keep FP16/CoopMat backward rock-solid
        float3 dOut = acc * gLgPc.chainScale;
        float mag = length(dOut);
        if (mag > 10.0) {
            dOut *= (10.0 / mag);
        }
        cyndoStoreVec3(gLgDRawOut, i, dOut);
    }
}
