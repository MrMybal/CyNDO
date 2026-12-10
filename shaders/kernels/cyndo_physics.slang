// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT
//
// Physics energy & exact analytic gradient compute kernels + GPU spatial hash IPC contacts.

import cyndo;

// ===========================================================================
// 1. Zero per-vertex gradient & scalar stats accumulators
// ===========================================================================
struct ZeroPush {
    uint vertexCount;
    uint statEnergySlot;
};

[[vk::binding(0, 0)]] RWStructuredBuffer<uint> gGradBits;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> gContactMagBits;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> gStats;

[[vk::push_constant]] ConstantBuffer<ZeroPush> gZeroPc;

[shader("compute")]
[numthreads(256, 1, 1)]
void zeroVertexAccum(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < gZeroPc.vertexCount) {
        gGradBits[i * 3u + 0u] = 0u;
        gGradBits[i * 3u + 1u] = 0u;
        gGradBits[i * 3u + 2u] = 0u;
        gContactMagBits[i] = 0u;
    }
    if (i == 0u) {
        gStats[gZeroPc.statEnergySlot] = 0u;
        gStats[CYNDO_STAT_GRAD_SQ_BITS] = 0u;
        gStats[CYNDO_STAT_DX_SQ_BITS] = 0u;
        gStats[CYNDO_STAT_FREE_COUNT] = 0u;
    }
}

// ===========================================================================
// 2. Inertia + Analytic Colliders IPC Barrier (1 thread / vertex)
// ===========================================================================
struct InertiaColliderPush {
    uint vertexCount;
    uint colliderCount;
    float invH2;
    float dHat;
    float ipcStiffness;
    uint writeGrad;
    uint statEnergySlot;
};

[[vk::binding(0, 0)]] StructuredBuffer<float> gPosIn;
[[vk::binding(1, 0)]] StructuredBuffer<float> gXTildeIn;
[[vk::binding(2, 0)]] StructuredBuffer<float> gMassIn;
[[vk::binding(3, 0)]] StructuredBuffer<CyndoCollider> gCollidersIn;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> gIcGradBits;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> gIcContactBits;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> gIcStats;

[[vk::push_constant]] ConstantBuffer<InertiaColliderPush> gIcPc;

groupshared float sWgSumA[256];
groupshared float sWgSumB[256];

void wgReduceAdd1(uint ltid, float val, RWStructuredBuffer<uint> dst, uint slot) {
    sWgSumA[ltid] = isfinite(val) ? val : 0.0;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (ltid < s) sWgSumA[ltid] += sWgSumA[ltid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    if (ltid == 0u && sWgSumA[0] != 0.0) {
        cyndoAtomicAddFloat(dst, slot, sWgSumA[0]);
    }
}

void wgReduceAdd2(uint ltid, float valA, float valB, RWStructuredBuffer<uint> dst, uint slotA, uint slotB) {
    sWgSumA[ltid] = isfinite(valA) ? valA : 0.0;
    sWgSumB[ltid] = isfinite(valB) ? valB : 0.0;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (ltid < s) {
            sWgSumA[ltid] += sWgSumA[ltid + s];
            sWgSumB[ltid] += sWgSumB[ltid + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (ltid == 0u) {
        if (sWgSumA[0] != 0.0) cyndoAtomicAddFloat(dst, slotA, sWgSumA[0]);
        if (sWgSumB[0] != 0.0) cyndoAtomicAddFloat(dst, slotB, sWgSumB[0]);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void computeInertiaAndColliders(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID) {
    uint i = tid.x;
    float eLocal = 0.0;
    if (i < gIcPc.vertexCount) {
        float3 x = cyndoLoadVec3(gPosIn, i);
        float3 xt = cyndoLoadVec3(gXTildeIn, i);
        float coef = gMassIn[i] * gIcPc.invH2;
        float3 diff = x - xt;

        eLocal = 0.5 * coef * dot(diff, diff);
        float3 gLocal = diff * coef;
        float cMag = 0.0;

        if (gIcPc.dHat > 0.0 && gIcPc.ipcStiffness > 0.0) {
            for (uint c = 0u; c < gIcPc.colliderCount; ++c) {
                CyndoColliderQuery q = cyndoEvalCollider(gCollidersIn[c], x);
                if (q.distance < gIcPc.dHat) {
                    eLocal += cyndoIpcBarrierEnergy(q.distance, gIcPc.dHat, gIcPc.ipcStiffness);
                    if (gIcPc.writeGrad != 0u) {
                        float bp = cyndoIpcBarrierDeriv(q.distance, gIcPc.dHat, gIcPc.ipcStiffness);
                        float3 gC = q.normal * bp;
                        gLocal += gC;
                        cMag += length(gC);
                    }
                }
            }
        }

        if (gIcPc.writeGrad != 0u) {
            cyndoAtomicAddVec3(gIcGradBits, i, gLocal);
            if (cMag > 0.0) {
                cyndoAtomicAddFloat(gIcContactBits, i, cMag);
            }
        }
    }
    wgReduceAdd1(gtid.x, eLocal, gIcStats, gIcPc.statEnergySlot);
}

// ===========================================================================
// 3. Cloth Membrane Energy & Gradient (Baraff-Witkin / Anisotropic StVK)
// ===========================================================================
struct MembranePush {
    uint triCount;
    float stretchU;
    float stretchV;
    float areaStiffness;
    float shearStiffness;
    uint writeGrad;
    uint statEnergySlot;
};

[[vk::binding(0, 0)]] StructuredBuffer<float> gMemPos;
[[vk::binding(1, 0)]] StructuredBuffer<CyndoTriangleRest> gMemTris;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> gMemGradBits;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> gMemStats;

[[vk::push_constant]] ConstantBuffer<MembranePush> gMemPc;

[shader("compute")]
[numthreads(256, 1, 1)]
void computeClothMembrane(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID) {
    uint t = tid.x;
    float eTri = 0.0;
    if (t < gMemPc.triCount) {
        CyndoTriangleRest tri = gMemTris[t];
        float3 p0 = cyndoLoadVec3(gMemPos, tri.v0);
        float3 p1 = cyndoLoadVec3(gMemPos, tri.v1);
        float3 p2 = cyndoLoadVec3(gMemPos, tri.v2);
        float3 e1 = p1 - p0;
        float3 e2 = p2 - p0;

        float3 wu = e1 * tri.dmInv00 + e2 * tri.dmInv10;
        float3 wv = e1 * tri.dmInv01 + e2 * tri.dmInv11;

        float guu = 0.5 * (dot(wu, wu) - 1.0);
        float gvv = 0.5 * (dot(wv, wv) - 1.0);
        float guv = 0.5 * dot(wu, wv);

        float psi = 0.5 * gMemPc.stretchU * guu * guu
                  + 0.5 * gMemPc.stretchV * gvv * gvv
                  + gMemPc.areaStiffness * guu * gvv
                  + gMemPc.shearStiffness * guv * guv;
        eTri = tri.restArea * psi;

        if (gMemPc.writeGrad != 0u) {
            float dPsiDuu = gMemPc.stretchU * guu + gMemPc.areaStiffness * gvv;
            float dPsiDvv = gMemPc.stretchV * gvv + gMemPc.areaStiffness * guu;
            float dPsiDuv = 2.0 * gMemPc.shearStiffness * guv;

            float3 dEdWu = (wu * dPsiDuu + wv * (0.5 * dPsiDuv)) * tri.restArea;
            float3 dEdWv = (wv * dPsiDvv + wu * (0.5 * dPsiDuv)) * tri.restArea;

            float3 gE1 = dEdWu * tri.dmInv00 + dEdWv * tri.dmInv01;
            float3 gE2 = dEdWu * tri.dmInv10 + dEdWv * tri.dmInv11;

            cyndoAtomicAddVec3(gMemGradBits, tri.v1, gE1);
            cyndoAtomicAddVec3(gMemGradBits, tri.v2, gE2);
            cyndoAtomicAddVec3(gMemGradBits, tri.v0, -(gE1 + gE2));
        }
    }
    wgReduceAdd1(gtid.x, eTri, gMemStats, gMemPc.statEnergySlot);
}

// ===========================================================================
// 4. Cloth Quadratic Isometric Bending (1 thread / hinge)
// ===========================================================================
struct BendingPush {
    uint hingeCount;
    float bendingStiffness;
    uint writeGrad;
    uint statEnergySlot;
};

[[vk::binding(0, 0)]] StructuredBuffer<float> gBendPos;
[[vk::binding(1, 0)]] StructuredBuffer<CyndoHinge> gHinges;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> gBendGradBits;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> gBendStats;

[[vk::push_constant]] ConstantBuffer<BendingPush> gBendPc;

[shader("compute")]
[numthreads(256, 1, 1)]
void computeClothBending(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID) {
    uint idx = tid.x;
    float eHinge = 0.0;
    if (idx < gBendPc.hingeCount) {
        CyndoHinge h = gHinges[idx];
        float3 q = cyndoLoadVec3(gBendPos, h.v0) * h.c0
                 + cyndoLoadVec3(gBendPos, h.v1) * h.c1
                 + cyndoLoadVec3(gBendPos, h.v2) * h.c2
                 + cyndoLoadVec3(gBendPos, h.v3) * h.c3;
        float kEff = gBendPc.bendingStiffness * h.weight;
        eHinge = 0.5 * kEff * dot(q, q);

        if (gBendPc.writeGrad != 0u) {
            float3 base = q * kEff;
            cyndoAtomicAddVec3(gBendGradBits, h.v0, base * h.c0);
            cyndoAtomicAddVec3(gBendGradBits, h.v1, base * h.c1);
            cyndoAtomicAddVec3(gBendGradBits, h.v2, base * h.c2);
            cyndoAtomicAddVec3(gBendGradBits, h.v3, base * h.c3);
        }
    }
    wgReduceAdd1(gtid.x, eHinge, gBendStats, gBendPc.statEnergySlot);
}

// ===========================================================================
// 5. Softbody Stable Neo-Hookean FEM (Smith et al. 2018, 1 thread / tet)
// ===========================================================================
struct TetPush {
    uint tetCount;
    float mu;
    float lambda;
    uint writeGrad;
    uint statEnergySlot;
};

[[vk::binding(0, 0)]] StructuredBuffer<float> gTetPos;
[[vk::binding(1, 0)]] StructuredBuffer<CyndoTetRest> gTets;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> gTetGradBits;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> gTetStats;

[[vk::push_constant]] ConstantBuffer<TetPush> gTetPc;

[shader("compute")]
[numthreads(256, 1, 1)]
void computeSoftBodyNeoHookean(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID) {
    uint idx = tid.x;
    float eTet = 0.0;
    if (idx < gTetPc.tetCount) {
        CyndoTetRest tet = gTets[idx];
        float3 p0 = cyndoLoadVec3(gTetPos, tet.v0);
        float3 ds0 = cyndoLoadVec3(gTetPos, tet.v1) - p0;
        float3 ds1 = cyndoLoadVec3(gTetPos, tet.v2) - p0;
        float3 ds2 = cyndoLoadVec3(gTetPos, tet.v3) - p0;

        float3 f0 = ds0 * tet.dmInvC0.x + ds1 * tet.dmInvC0.y + ds2 * tet.dmInvC0.z;
        float3 f1 = ds0 * tet.dmInvC1.x + ds1 * tet.dmInvC1.y + ds2 * tet.dmInvC1.z;
        float3 f2 = ds0 * tet.dmInvC2.x + ds1 * tet.dmInvC2.y + ds2 * tet.dmInvC2.z;

        float ic = dot(f0, f0) + dot(f1, f1) + dot(f2, f2);
        float J = dot(f0, cross(f1, f2));
        float lam = max(gTetPc.lambda, 1e-6);
        float alpha = 1.0 + gTetPc.mu / lam;
        float restShift = (gTetPc.mu * gTetPc.mu) / (2.0 * lam);
        float jMinusA = J - alpha;

        float psi = 0.5 * gTetPc.mu * (ic - 3.0) + 0.5 * lam * jMinusA * jMinusA - restShift;
        eTet = tet.restVolume * psi;

        if (gTetPc.writeGrad != 0u) {
            float3 cof0 = cross(f1, f2);
            float3 cof1 = cross(f2, f0);
            float3 cof2 = cross(f0, f1);

            float sLam = lam * jMinusA;
            float3 P0 = f0 * gTetPc.mu + cof0 * sLam;
            float3 P1 = f1 * gTetPc.mu + cof1 * sLam;
            float3 P2 = f2 * gTetPc.mu + cof2 * sLam;

            float3 g1 = (P0 * tet.dmInvC0.x + P1 * tet.dmInvC1.x + P2 * tet.dmInvC2.x) * tet.restVolume;
            float3 g2 = (P0 * tet.dmInvC0.y + P1 * tet.dmInvC1.y + P2 * tet.dmInvC2.y) * tet.restVolume;
            float3 g3 = (P0 * tet.dmInvC0.z + P1 * tet.dmInvC1.z + P2 * tet.dmInvC2.z) * tet.restVolume;

            cyndoAtomicAddVec3(gTetGradBits, tet.v1, g1);
            cyndoAtomicAddVec3(gTetGradBits, tet.v2, g2);
            cyndoAtomicAddVec3(gTetGradBits, tet.v3, g3);
            cyndoAtomicAddVec3(gTetGradBits, tet.v0, -(g1 + g2 + g3));
        }
    }
    wgReduceAdd1(gtid.x, eTet, gTetStats, gTetPc.statEnergySlot);
}

// ===========================================================================
// 6. GPU Spatial Hash Broadphase + Self-Contact VF IPC Barrier
// ===========================================================================
static const uint CYNDO_HASH_BUCKETS = 32768u; // power of 2
static const uint CYNDO_HASH_MASK    = 32767u;

uint hashCell3D(int3 c) {
    uint hx = asuint(c.x) * 73856093u;
    uint hy = asuint(c.y) * 19349663u;
    uint hz = asuint(c.z) * 83492791u;
    return (hx ^ hy ^ hz) & CYNDO_HASH_MASK;
}

struct HashClearPush {
    uint bucketCount;
};

[[vk::binding(0, 0)]] RWStructuredBuffer<uint> gHashHead;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> gHashStats;
[[vk::push_constant]] ConstantBuffer<HashClearPush> gHcPc;

[shader("compute")]
[numthreads(256, 1, 1)]
void spatialHashClear(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < gHcPc.bucketCount) {
        gHashHead[i] = 0xffffffffu;
    }
    if (i == 0u) {
        gHashStats[CYNDO_STAT_CONTACT_COUNT] = 0u;
    }
}

struct HashInsertPush {
    uint vertexCount;
    float invCellSize;
};

[[vk::binding(0, 0)]] StructuredBuffer<float> gHiPos;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> gHiHead;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> gHiNext;
[[vk::push_constant]] ConstantBuffer<HashInsertPush> gHiPc;

[shader("compute")]
[numthreads(256, 1, 1)]
void spatialHashInsertVertices(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= gHiPc.vertexCount) return;
    float3 p = cyndoLoadVec3(gHiPos, i);
    int3 cell = int3(floor(p * gHiPc.invCellSize));
    uint h = hashCell3D(cell);
    uint prev = 0xffffffffu;
    InterlockedExchange(gHiHead[h], i, prev);
    gHiNext[i] = prev;
}

struct HashQueryPush {
    uint triCount;
    uint maxContacts;
    float invCellSize;
    float queryRadius;
    float dHat;
    float ipcStiffness;
    uint writeGrad;
    uint statEnergySlot;
};

[[vk::binding(0, 0)]] StructuredBuffer<float> gHqPos;
[[vk::binding(1, 0)]] StructuredBuffer<CyndoTriangleRest> gHqTris;
[[vk::binding(2, 0)]] StructuredBuffer<uint> gHqHead;
[[vk::binding(3, 0)]] StructuredBuffer<uint> gHqNext;
[[vk::binding(4, 0)]] RWStructuredBuffer<CyndoContactVF> gHqContacts;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> gHqGradBits;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> gHqContactMagBits;
[[vk::binding(7, 0)]] RWStructuredBuffer<uint> gHqStats;
[[vk::push_constant]] ConstantBuffer<HashQueryPush> gHqPc;

[shader("compute")]
[numthreads(256, 1, 1)]
void spatialHashQueryAndIpcVF(uint3 tid : SV_DispatchThreadID) {
    uint t = tid.x;
    if (t >= gHqPc.triCount) return;

    CyndoTriangleRest tri = gHqTris[t];
    float3 a = cyndoLoadVec3(gHqPos, tri.v0);
    float3 b = cyndoLoadVec3(gHqPos, tri.v1);
    float3 c = cyndoLoadVec3(gHqPos, tri.v2);

    float3 bMin = min(a, min(b, c)) - float3(gHqPc.queryRadius);
    float3 bMax = max(a, max(b, c)) + float3(gHqPc.queryRadius);
    int3 c0 = int3(floor(bMin * gHqPc.invCellSize));
    int3 c1 = min(int3(floor(bMax * gHqPc.invCellSize)), c0 + int3(2, 2, 2));

    float qRadSq = gHqPc.queryRadius * gHqPc.queryRadius;
    float dHatSq = gHqPc.dHat * gHqPc.dHat;

    for (int ix = c0.x; ix <= c1.x; ++ix) {
        for (int iy = c0.y; iy <= c1.y; ++iy) {
            for (int iz = c0.z; iz <= c1.z; ++iz) {
                uint h = hashCell3D(int3(ix, iy, iz));
                uint v = gHqHead[h];
                int guard = 0;
                while (v != 0xffffffffu && guard < 64) {
                    ++guard;
                    if (v != tri.v0 && v != tri.v1 && v != tri.v2) {
                        float3 p = cyndoLoadVec3(gHqPos, v);
                        if (all(p >= bMin) && all(p <= bMax)) {
                            CyndoTriClosest cp = cyndoClosestPointOnTriangle(p, a, b, c);
                            if (cp.distSq < qRadSq && cp.distSq > 1e-20) {
                                // Emit contact pair for CCD
                                uint slot = 0u;
                                InterlockedAdd(gHqStats[CYNDO_STAT_CONTACT_COUNT], 1u, slot);
                                if (slot < gHqPc.maxContacts) {
                                    CyndoContactVF pair;
                                    pair.vertex = v;
                                    pair.triIndex = t;
                                    gHqContacts[slot] = pair;
                                }
                                // Evaluate IPC C2 barrier if within dHat
                                if (cp.distSq < dHatSq && gHqPc.ipcStiffness > 0.0) {
                                    float d = sqrt(cp.distSq);
                                    float eC = cyndoIpcBarrierEnergy(d, gHqPc.dHat, gHqPc.ipcStiffness);
                                    cyndoAtomicAddFloat(gHqStats, gHqPc.statEnergySlot, eC);
                                    if (gHqPc.writeGrad != 0u) {
                                        float bp = cyndoIpcBarrierDeriv(d, gHqPc.dHat, gHqPc.ipcStiffness);
                                        float3 nHat = (p - cp.closest) / d;
                                        float3 gP = nHat * bp;
                                        cyndoAtomicAddVec3(gHqGradBits, v, gP);
                                        cyndoAtomicAddVec3(gHqGradBits, tri.v0, -gP * cp.bary.x);
                                        cyndoAtomicAddVec3(gHqGradBits, tri.v1, -gP * cp.bary.y);
                                        cyndoAtomicAddVec3(gHqGradBits, tri.v2, -gP * cp.bary.z);
                                        float gNorm = length(gP);
                                        cyndoAtomicAddFloat(gHqContactMagBits, v, gNorm);
                                        cyndoAtomicAddFloat(gHqContactMagBits, tri.v0, gNorm * cp.bary.x);
                                        cyndoAtomicAddFloat(gHqContactMagBits, tri.v1, gNorm * cp.bary.y);
                                        cyndoAtomicAddFloat(gHqContactMagBits, tri.v2, gNorm * cp.bary.z);
                                    }
                                }
                            }
                        }
                    }
                    v = gHqNext[v];
                }
            }
        }
    }
}

// ===========================================================================
// 7. Finalize gradient (zero pinned, copy bits->float, reduce RMS stats)
// ===========================================================================
struct FinalizePush {
    uint vertexCount;
    uint zeroPinned;
    float meanEdgeLength;
    float gradLogScale;
};

[[vk::binding(0, 0)]] RWStructuredBuffer<uint> gFinGradBits;
[[vk::binding(1, 0)]] StructuredBuffer<uint> gFinPinned;
[[vk::binding(2, 0)]] StructuredBuffer<float> gFinPrevDx1;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gFinGradOut;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> gFinStats;
[[vk::push_constant]] ConstantBuffer<FinalizePush> gFinPc;

groupshared uint sWgCount[256];

[shader("compute")]
[numthreads(256, 1, 1)]
void finalizeGradAndStats(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID) {
    uint i = tid.x;
    float gSq = 0.0;
    float dSq = 0.0;
    uint isFree = 0u;
    if (i < gFinPc.vertexCount) {
        uint pinned = gFinPinned[i];
        float3 g = cyndoLoadVec3Bits(gFinGradBits, i);
        if (gFinPc.zeroPinned != 0u && pinned != 0u) {
            g = float3(0.0, 0.0, 0.0);
        }
        cyndoStoreVec3(gFinGradOut, i, g);

        if (pinned == 0u) {
            gSq = dot(g, g);
            float3 d1 = cyndoLoadVec3(gFinPrevDx1, i);
            dSq = dot(d1, d1);
            isFree = 1u;
        }
    }
    wgReduceAdd2(gtid.x, gSq, dSq, gFinStats, CYNDO_STAT_GRAD_SQ_BITS, CYNDO_STAT_DX_SQ_BITS);
    sWgCount[gtid.x] = isFree;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (gtid.x < s) sWgCount[gtid.x] += sWgCount[gtid.x + s];
        GroupMemoryBarrierWithGroupSync();
    }
    if (gtid.x == 0u && sWgCount[0] > 0u) {
        uint dummy;
        InterlockedAdd(gFinStats[CYNDO_STAT_FREE_COUNT], sWgCount[0], dummy);
    }
}

[shader("compute")]
[numthreads(1, 1, 1)]
void computeFeatureScales(uint3 tid : SV_DispatchThreadID) {
    if (tid.x != 0u) return;
    float freeCnt = float(max(1u, gFinStats[CYNDO_STAT_FREE_COUNT]));
    float gradRms = sqrt(max(0.0, asfloat(gFinStats[CYNDO_STAT_GRAD_SQ_BITS])) / freeCnt);
    float dxRms = sqrt(max(0.0, asfloat(gFinStats[CYNDO_STAT_DX_SQ_BITS])) / freeCnt);
    float gate = gradRms / (gradRms + 1e-4);
    float charStep = min(gFinPc.meanEdgeLength, 0.06) * gate;
    gFinStats[CYNDO_STAT_GRAD_RMS_BITS] = asuint(gradRms);
    gFinStats[CYNDO_STAT_DX_RMS_BITS] = asuint(dxRms);
    gFinStats[CYNDO_STAT_CHAR_STEP_BITS] = asuint(charStep);
}
