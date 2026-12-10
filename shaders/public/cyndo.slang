// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT
//
// Public Slang module for CyNDO (Cy Neural Deformable Optimizer).
// Compiled with: -profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name

module cyndo;

public static const uint CYNDO_NODE_INPUT_DIM  = 20u;
public static const uint CYNDO_NODE_LATENT_DIM = 32u;
public static const uint CYNDO_NODE_CONCAT_DIM = 64u;
public static const uint CYNDO_NODE_OUTPUT_DIM = 3u;

public static const uint CYNDO_COLLIDER_PLANE   = 0u;
public static const uint CYNDO_COLLIDER_SPHERE  = 1u;
public static const uint CYNDO_COLLIDER_CAPSULE = 2u;

// 48-byte POD matching cyndo::AnalyticCollider
public struct CyndoCollider {
    public uint type;
    public float radius;
    public float friction;
    public uint pad0;
    public float3 p0;
    public float pad1;
    public float3 p1;
    public float pad2;
};

// Matches TriangleRestData
public struct CyndoTriangleRest {
    public uint v0;
    public uint v1;
    public uint v2;
    public float dmInv00;
    public float dmInv01;
    public float dmInv10;
    public float dmInv11;
    public float restArea;
};

// Matches BendingHinge
public struct CyndoHinge {
    public uint v0;
    public uint v1;
    public uint v2;
    public uint v3;
    public float c0;
    public float c1;
    public float c2;
    public float c3;
    public float weight;
};

// Matches TetRestData (column-major dmInv: c0, c1, c2)
public struct CyndoTetRest {
    public uint v0;
    public uint v1;
    public uint v2;
    public uint v3;
    public float3 dmInvC0;
    public float3 dmInvC1;
    public float3 dmInvC2;
    public float restVolume;
};

// Active vertex-triangle self-contact pair emitted by GPU spatial hash
public struct CyndoContactVF {
    public uint vertex;
    public uint triIndex;
};

// Shared scalar reduction / stats buffer (16 uint32 slots)
public static const uint CYNDO_STAT_ENERGY_BITS     = 0u; // float bits: total energy E(X)
public static const uint CYNDO_STAT_GRAD_SQ_BITS    = 1u; // float bits: sum ||g_i||^2
public static const uint CYNDO_STAT_DX_SQ_BITS      = 2u; // float bits: sum ||dx_i||^2
public static const uint CYNDO_STAT_FREE_COUNT      = 3u; // uint: free vertex count
public static const uint CYNDO_STAT_ALPHA_FIXED     = 4u; // uint: CCD alpha * 1e6 (atomicMin)
public static const uint CYNDO_STAT_DIR_DERIV_BITS  = 5u; // float bits: dot(dx, grad)
public static const uint CYNDO_STAT_CONTACT_COUNT   = 6u; // uint: active VF pairs count
public static const uint CYNDO_STAT_TRIAL_ENERGY    = 7u; // float bits: trial E(X + alpha dX)
public static const uint CYNDO_STAT_GRAD_RMS_BITS   = 8u; // float bits: gradRms
public static const uint CYNDO_STAT_DX_RMS_BITS     = 9u; // float bits: dxRms
public static const uint CYNDO_STAT_CHAR_STEP_BITS  = 10u; // float bits: charStep
public static const uint CYNDO_STAT_E0_BITS         = 11u; // float bits: saved E0
public static const uint CYNDO_STAT_G0_NORM_BITS    = 12u; // float bits: saved ||g0|| + eps
public static const uint CYNDO_STAT_WORDS           = 16u;

// Portable IEEE-754 float atomicAdd via CAS on RWStructuredBuffer<uint> (works on all Vulkan 1.3 GPUs)
public void cyndoAtomicAddFloat(RWStructuredBuffer<uint> buf, uint index, float val) {
    if (!isfinite(val) || val == 0.0) return;
    uint expected = buf[index];
    [allow_uav_condition]
    while (true) {
        uint desired = asuint(asfloat(expected) + val);
        uint original = 0u;
        InterlockedCompareExchange(buf[index], expected, desired, original);
        if (original == expected) break;
        expected = original;
    }
}

public void cyndoAtomicAddVec3(RWStructuredBuffer<uint> buf, uint vertexIndex, float3 v) {
    uint baseIdx = vertexIndex * 3u;
    cyndoAtomicAddFloat(buf, baseIdx + 0u, v.x);
    cyndoAtomicAddFloat(buf, baseIdx + 1u, v.y);
    cyndoAtomicAddFloat(buf, baseIdx + 2u, v.z);
}

public float3 cyndoLoadVec3(StructuredBuffer<float> buf, uint idx) {
    uint b = idx * 3u;
    return float3(buf[b + 0u], buf[b + 1u], buf[b + 2u]);
}

public float3 cyndoLoadVec3RW(RWStructuredBuffer<float> buf, uint idx) {
    uint b = idx * 3u;
    return float3(buf[b + 0u], buf[b + 1u], buf[b + 2u]);
}

public float3 cyndoLoadVec3Bits(RWStructuredBuffer<uint> buf, uint idx) {
    uint b = idx * 3u;
    return float3(asfloat(buf[b + 0u]), asfloat(buf[b + 1u]), asfloat(buf[b + 2u]));
}

public void cyndoStoreVec3(RWStructuredBuffer<float> buf, uint idx, float3 v) {
    uint b = idx * 3u;
    buf[b + 0u] = v.x;
    buf[b + 1u] = v.y;
    buf[b + 2u] = v.z;
}

public float cyndoSignedLog1p(float x, float scale) {
    float s = max(scale, 1e-8);
    float mag = log(1.0 + abs(x) / s);
    return (x < 0.0) ? -mag : mag;
}

// IPC C2 Barrier: b(d) = -kappa * (d - dHat)^2 * ln(d / dHat) for 0 < d < dHat
public float cyndoIpcBarrierEnergy(float d, float dHat, float kappa) {
    if (d >= dHat || dHat <= 0.0 || kappa <= 0.0) return 0.0;
    float dSafe = max(d, 1e-7);
    float diff = dSafe - dHat;
    return -kappa * diff * diff * log(dSafe / dHat);
}

public float cyndoIpcBarrierDeriv(float d, float dHat, float kappa) {
    if (d >= dHat || dHat <= 0.0 || kappa <= 0.0) return 0.0;
    float dSafe = max(d, 1e-7);
    float diff = dSafe - dHat;
    return -kappa * (2.0 * diff * log(dSafe / dHat) + (diff * diff) / dSafe);
}

public struct CyndoColliderQuery {
    public float distance;
    public float3 normal;
};

public CyndoColliderQuery cyndoEvalCollider(CyndoCollider c, float3 x) {
    CyndoColliderQuery q;
    if (c.type == CYNDO_COLLIDER_PLANE) {
        q.normal = c.p0;
        q.distance = dot(c.p0, x) - c.radius;
        return q;
    }
    if (c.type == CYNDO_COLLIDER_SPHERE) {
        float3 v = x - c.p0;
        float l = length(v);
        q.normal = (l > 1e-12) ? (v / l) : float3(0.0, 1.0, 0.0);
        q.distance = l - c.radius;
        return q;
    }
    float3 ab = c.p1 - c.p0;
    float abSq = dot(ab, ab);
    float t = (abSq > 1e-12) ? clamp(dot(x - c.p0, ab) / abSq, 0.0, 1.0) : 0.0;
    float3 closest = c.p0 + ab * t;
    float3 v = x - closest;
    float l = length(v);
    q.normal = (l > 1e-12) ? (v / l) : float3(0.0, 1.0, 0.0);
    q.distance = l - c.radius;
    return q;
}

public struct CyndoTriClosest {
    public float3 closest;
    public float3 bary;
    public float distSq;
};

public CyndoTriClosest cyndoClosestPointOnTriangle(float3 p, float3 a, float3 b, float3 c) {
    CyndoTriClosest res;
    float3 ab = b - a;
    float3 ac = c - a;
    float3 ap = p - a;
    float d1 = dot(ab, ap);
    float d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) {
        res.closest = a; res.bary = float3(1.0, 0.0, 0.0); res.distSq = dot(p - a, p - a); return res;
    }
    float3 bp = p - b;
    float d3 = dot(ab, bp);
    float d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) {
        res.closest = b; res.bary = float3(0.0, 1.0, 0.0); res.distSq = dot(p - b, p - b); return res;
    }
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        float v = d1 / (d1 - d3);
        float3 q = a + ab * v;
        res.closest = q; res.bary = float3(1.0 - v, v, 0.0); res.distSq = dot(p - q, p - q); return res;
    }
    float3 cp = p - c;
    float d5 = dot(ab, cp);
    float d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) {
        res.closest = c; res.bary = float3(0.0, 0.0, 1.0); res.distSq = dot(p - c, p - c); return res;
    }
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        float w = d2 / (d2 - d6);
        float3 q = a + ac * w;
        res.closest = q; res.bary = float3(1.0 - w, 0.0, w); res.distSq = dot(p - q, p - q); return res;
    }
    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        float3 q = b + (c - b) * w;
        res.closest = q; res.bary = float3(0.0, 1.0 - w, w); res.distSq = dot(p - q, p - q); return res;
    }
    float denom = 1.0 / (va + vb + vc);
    float v = vb * denom;
    float w = vc * denom;
    float u = 1.0 - v - w;
    float3 q = a * u + b * v + c * w;
    res.closest = q; res.bary = float3(u, v, w); res.distSq = dot(p - q, p - q);
    return res;
}

public float cyndoCcdPointCollider(CyndoCollider c, float3 x0, float3 dx, float minSep) {
    float dxLen = length(dx);
    if (dxLen <= 1e-12) return 1.0;
    if (c.type == CYNDO_COLLIDER_PLANE) {
        float d0 = dot(c.p0, x0) - c.radius;
        float vn = dot(c.p0, dx);
        if (vn >= 0.0) return 1.0;
        if (d0 <= minSep) return 0.0;
        return clamp((d0 - minSep) / (-vn), 0.0, 1.0);
    }
    if (c.type == CYNDO_COLLIDER_SPHERE) {
        float rEff = c.radius + minSep;
        float3 m = x0 - c.p0;
        float cTerm = dot(m, m) - rEff * rEff;
        if (cTerm <= 0.0) return (dot(m, dx) > 0.0) ? 1.0 : 0.0;
        float bTerm = dot(m, dx);
        if (bTerm >= 0.0) return 1.0;
        float aTerm = dot(dx, dx);
        float disc = bTerm * bTerm - aTerm * cTerm;
        if (disc < 0.0) return 1.0;
        float toi = (-bTerm - sqrt(disc)) / aTerm;
        return (toi < 0.0) ? 1.0 : clamp(toi, 0.0, 1.0);
    }
    // Capsule conservative advancement
    CyndoColliderQuery q0 = cyndoEvalCollider(c, x0);
    if (q0.distance <= minSep) return (dot(q0.normal, dx) > 0.0) ? 1.0 : 0.0;
    float t = 0.0;
    for (int iter = 0; iter < 16; ++iter) {
        float d = cyndoEvalCollider(c, x0 + dx * t).distance - minSep;
        if (d <= 1e-6) return t;
        float dtStep = d / dxLen;
        if (t + dtStep >= 1.0) return 1.0;
        t += dtStep;
    }
    return clamp(t, 0.0, 1.0);
}

public float cyndoCcdVertexTriangle(float3 p0, float3 dp,
                                    float3 a0, float3 da,
                                    float3 b0, float3 db,
                                    float3 c0, float3 dc,
                                    float minSep) {
    float lip = max(length(dp - da), max(length(dp - db), length(dp - dc)));
    if (lip <= 1e-12) return 1.0;
    float t = 0.0;
    for (int iter = 0; iter < 16; ++iter) {
        float3 pt = p0 + dp * t;
        float3 at = a0 + da * t;
        float3 bt = b0 + db * t;
        float3 ct = c0 + dc * t;
        CyndoTriClosest cp = cyndoClosestPointOnTriangle(pt, at, bt, ct);
        float gap = sqrt(max(0.0, cp.distSq)) - minSep;
        if (gap <= 1e-6) {
            if (iter == 0) {
                float3 relVel = dp - (da * cp.bary.x + db * cp.bary.y + dc * cp.bary.z);
                if (dot(pt - cp.closest, relVel) > 0.0) return 1.0;
            }
            return t;
        }
        float dtStep = gap / lip;
        if (t + dtStep >= 1.0) return 1.0;
        t += dtStep;
    }
    return clamp(t, 0.0, 1.0);
}
