// Copyright (c) 2026 CyNDO Contributors
// SPDX-License-Identifier: MIT

#include "cyndo/vk/session.hpp"

#include "cynnl/vk/compute_kernel.hpp"
#include "cynnl/vk/inline_eval.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

namespace cyndo::vk {

namespace {

constexpr uint32_t kHashBuckets = 32768u;
constexpr uint32_t kMaxTrainUnrollSlots = 12u;

// Push constant structs matching Slang shaders (scalar layout)
struct ZeroPush { uint32_t vertexCount; uint32_t statEnergySlot; };
struct InertiaColliderPush {
    uint32_t vertexCount; uint32_t colliderCount; float invH2;
    float dHat; float ipcStiffness; uint32_t writeGrad; uint32_t statEnergySlot;
};
struct MembranePush {
    uint32_t triCount; float stretchU; float stretchV; float areaStiffness;
    float shearStiffness; uint32_t writeGrad; uint32_t statEnergySlot;
};
struct BendingPush { uint32_t hingeCount; float bendingStiffness; uint32_t writeGrad; uint32_t statEnergySlot; };
struct TetPush { uint32_t tetCount; float mu; float lambda; uint32_t writeGrad; uint32_t statEnergySlot; };
struct HashClearPush { uint32_t bucketCount; };
struct HashInsertPush { uint32_t vertexCount; float invCellSize; };
struct HashQueryPush {
    uint32_t triCount; uint32_t maxContacts; float invCellSize; float queryRadius;
    float dHat; float ipcStiffness; uint32_t writeGrad; uint32_t statEnergySlot;
};
struct FinalizePush { uint32_t vertexCount; uint32_t zeroPinned; float meanEdgeLength; float gradLogScale; };
struct FeatBuildPush { uint32_t vertexCount; float meanEdgeLength; float gradLogScale; };
struct GraphAggPush { uint32_t vertexCount; uint32_t nodeDim; uint32_t writeArgMax; };
struct VecAddPush { uint32_t count; };
struct MlpInGradPush {
    uint32_t sampleCount; uint32_t numLayers; uint32_t inputDim; uint32_t outputDim;
    float leakyAlpha; float softplusBeta; float safeExpMaxLog;
};
struct PredictPush { uint32_t vertexCount; float dt; float gx; float gy; float gz; };
struct CombineStepPush { uint32_t vertexCount; float stepScale; uint32_t useFallbackGd; };
struct CcdPush {
    uint32_t vertexCount; uint32_t colliderCount; uint32_t maxContacts;
    float safetyFactor; float minSeparation;
};
struct ApplyStepPush { uint32_t vertexCount; float alphaScale; uint32_t commitIfLowerEnergy; };
struct VelPush { uint32_t vertexCount; float invDtDamped; };
struct NormTriPush { uint32_t count; };
struct LossGradPush { uint32_t vertexCount; float wOverNorm; float chainScale; uint32_t resetAccum; };

struct InlineStageParams {
    cynnl::vk::InlineEvalDesc desc;
    cynnl::vk::InlineInferAddresses net;
    uint32_t vertexCount = 0;
    uint32_t nodeDim = 0;
};
static_assert(sizeof(InlineStageParams) == 128 + 88 + 8, "InlineStageParams layout mismatch");

// GPU-side triangle/hinge/tet structs matching cyndo.slang scalar layout
struct GpuTriangleRest {
    uint32_t v0, v1, v2;
    float dmInv00, dmInv01, dmInv10, dmInv11, restArea;
};
struct GpuHinge {
    uint32_t v0, v1, v2, v3;
    float c0, c1, c2, c3, weight;
};
struct GpuTetRest {
    uint32_t v0, v1, v2, v3;
    Vec3 dmInvC0, dmInvC1, dmInvC2;
    float restVolume;
};
struct GpuContactVF {
    uint32_t vertex;
    uint32_t triIndex;
};

uint32_t divUp(uint32_t n, uint32_t g) noexcept { return (n + g - 1u) / g; }

cynnl::NetworkConfig makeSubNetConfig(uint32_t inDim, uint32_t outDim, const GnnConfig& cfg,
                                      uint64_t seedOffset, float outInitScale) {
    cynnl::NetworkConfig nc{};
    nc.encoding = cynnl::EncodingConfig::makeIdentity(inDim);
    nc.mlp.hiddenWidth = cfg.hiddenWidth;
    nc.mlp.hiddenLayers = cfg.hiddenLayers;
    nc.mlp.outputDim = outDim;
    nc.mlp.hiddenActivation = cfg.hiddenActivation;
    nc.mlp.outputActivation = cynnl::Activation::None;
    nc.mlp.useBias = true;
    nc.mlp.outputLayerInitScale = outInitScale;
    nc.loss = cynnl::LossType::External;
    nc.optimizer.type = cynnl::OptimizerType::Adam;
    nc.optimizer.learningRate = cfg.learningRate;
    nc.optimizer.encodingLearningRate = cfg.learningRate;
    nc.optimizer.beta1 = 0.9f;
    nc.optimizer.beta2 = 0.999f;
    nc.optimizer.epsilon = 1e-8f;
    nc.optimizer.weightDecay = cfg.weightDecay;
    nc.optimizer.lossScale = 1.0f;
    nc.optimizer.dynamicLossScale = false;
    nc.ema.enabled = true;
    nc.ema.decay = 0.99f;
    nc.ema.biasCorrectedWarmup = true;
    nc.networkCount = 1u;
    nc.seed = cfg.seed + seedOffset;
    return nc;
}

} // namespace

struct VkNdoSession::Impl {
    cynnl::vk::VkContext ctx;
    DeformableTopology topo;
    PhysicsMaterial mat;
    GnnConfig gnnCfg;
    VkInferMode inferMode = VkInferMode::Auto;
    uint32_t maxColliders = 16u;
    uint32_t maxSelfContacts = 131072u;
    bool trainingEnabled = false;
    bool bdaEnabled = false;
    bool inlineCoopVecReady = false;
    bool inlineFp16Ready = false;
    uint64_t ownDeviceBytes = 0u;

    cynnl::vk::DescriptorArena arena;

    // CyNNL 0.4.0 sub-networks
    cynnl::vk::VkNetwork encoder;
    std::vector<cynnl::vk::VkNetwork> updates;
    cynnl::vk::VkNetwork decoder;

    // Inline BDA parameter buffers (one per update stage, for EMA and Master)
    std::vector<cynnl::vk::GpuBuffer> inlineStageParamsEma;
    std::vector<cynnl::vk::GpuBuffer> inlineStageParamsMaster;

    // Compute kernels
    cynnl::vk::ComputeKernel kZeroAccum;
    cynnl::vk::ComputeKernel kInertiaColliders;
    cynnl::vk::ComputeKernel kClothMembrane;
    cynnl::vk::ComputeKernel kClothBending;
    cynnl::vk::ComputeKernel kSoftBodyTet;
    cynnl::vk::ComputeKernel kHashClear;
    cynnl::vk::ComputeKernel kHashInsert;
    cynnl::vk::ComputeKernel kHashQueryIpc;
    cynnl::vk::ComputeKernel kFinalizeGrad;
    cynnl::vk::ComputeKernel kComputeScales;
    cynnl::vk::ComputeKernel kBuildFeatures;
    cynnl::vk::ComputeKernel kGraphAggFwd;
    cynnl::vk::ComputeKernel kGraphAggBwdZero;
    cynnl::vk::ComputeKernel kGraphAggBwdScatter;
    cynnl::vk::ComputeKernel kAddFloat;
    cynnl::vk::ComputeKernel kAddBitsToFloat;
    cynnl::vk::ComputeKernel kMlpInputGrad;
    cynnl::vk::ComputeKernel kInlineUpdateFp16;
    cynnl::vk::ComputeKernel kInlineUpdateCoopVec;
    cynnl::vk::ComputeKernel kPredictInertial;
    cynnl::vk::ComputeKernel kCombineStep;
    cynnl::vk::ComputeKernel kCcdResetAlpha;
    cynnl::vk::ComputeKernel kCcdAnalytic;
    cynnl::vk::ComputeKernel kCcdSelfVf;
    cynnl::vk::ComputeKernel kApplyTrial;
    cynnl::vk::ComputeKernel kCommitStep;
    cynnl::vk::ComputeKernel kUpdateVelZeroNorm;
    cynnl::vk::ComputeKernel kAccumTriNorm;
    cynnl::vk::ComputeKernel kNormalizeNorm;
    cynnl::vk::ComputeKernel kAccumLossGrad;

    // Static topology GPU buffers
    cynnl::vk::GpuBuffer massesBuf;
    cynnl::vk::GpuBuffer pinnedBuf;
    cynnl::vk::GpuBuffer invDegBuf;
    cynnl::vk::GpuBuffer triBuf;
    cynnl::vk::GpuBuffer hingeBuf;
    cynnl::vk::GpuBuffer tetBuf;
    cynnl::vk::GpuBuffer csrRowOffsetsBuf;
    cynnl::vk::GpuBuffer csrNeighborsBuf;
    cynnl::vk::GpuBuffer csrWeightsBuf;

    // Dynamic simulation state GPU buffers
    cynnl::vk::GpuBuffer posBuf;
    cynnl::vk::GpuBuffer velBuf;
    cynnl::vk::GpuBuffer xPrevBuf;
    cynnl::vk::GpuBuffer xTildeBuf;
    cynnl::vk::GpuBuffer trialXBuf;
    cynnl::vk::GpuBuffer dxBuf;
    cynnl::vk::GpuBuffer normBitsBuf;
    cynnl::vk::GpuBuffer normalsBuf;
    cynnl::vk::GpuBuffer collidersBuf;

    // Gradient, energy, spatial hash, and history GPU buffers
    cynnl::vk::GpuBuffer gradBitsBuf;
    cynnl::vk::GpuBuffer gradBuf;
    cynnl::vk::GpuBuffer contactMagBitsBuf;
    cynnl::vk::GpuBuffer statsBuf;
    cynnl::vk::GpuBuffer prevGrad1Buf;
    cynnl::vk::GpuBuffer prevGrad2Buf;
    cynnl::vk::GpuBuffer prevDx1Buf;
    cynnl::vk::GpuBuffer prevDx2Buf;
    cynnl::vk::GpuBuffer hashHeadBuf;
    cynnl::vk::GpuBuffer hashNextBuf;
    cynnl::vk::GpuBuffer contactsVfBuf;

    // GNN activation scratch GPU buffers
    cynnl::vk::GpuBuffer featuresBuf;
    cynnl::vk::GpuBuffer hPingBuf;
    cynnl::vk::GpuBuffer hPongBuf;
    cynnl::vk::GpuBuffer concatBuf;
    cynnl::vk::GpuBuffer argMaxBuf;
    cynnl::vk::GpuBuffer updDeltaBuf;
    cynnl::vk::GpuBuffer rawOutBuf;

    // Training unroll cache & backward buffers (allocated only when trainingEnabled == true)
    std::vector<cynnl::vk::GpuBuffer> trainFeatSlots;
    std::vector<cynnl::vk::GpuBuffer> trainGradSlots; // phys grad at X^{(k+1)}
    std::vector<std::vector<cynnl::vk::GpuBuffer>> trainHStageSlots; // [slot][L+1]: h0, h1, ..., hL
    std::vector<std::vector<cynnl::vk::GpuBuffer>> trainConcatSlots; // [slot][L]
    std::vector<std::vector<cynnl::vk::GpuBuffer>> trainArgMaxSlots; // [slot][L]
    cynnl::vk::GpuBuffer trainDLdXBuf;
    cynnl::vk::GpuBuffer trainDRawOutBuf;
    cynnl::vk::GpuBuffer trainDHBuf;
    cynnl::vk::GpuBuffer trainDConcatBuf;
    cynnl::vk::GpuBuffer trainDHBitsBuf;

    // Staging helper buffer for synchronous small transfers
    cynnl::vk::GpuBuffer stagingBuf;

    Result<cynnl::vk::GpuBuffer> allocDeviceBuffer(VkDeviceSize bytes, VkBufferUsageFlags extraUsage = 0) {
        const VkDeviceSize sz = std::max<VkDeviceSize>(bytes, 16u);
        auto res = cynnl::vk::GpuBuffer::create(
            ctx, sz,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT | extraUsage,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (res.ok()) {
            ownDeviceBytes += sz;
        }
        return res;
    }

    Result<cynnl::vk::GpuBuffer> allocHostBuffer(VkDeviceSize bytes, VkBufferUsageFlags usage) {
        const VkDeviceSize sz = std::max<VkDeviceSize>(bytes, 16u);
        return cynnl::vk::GpuBuffer::create(
            ctx, sz, usage,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }

    Status uploadDeviceSync(VkQueue queue, VkCommandPool pool, const void* src, VkDeviceSize bytes,
                            const cynnl::vk::GpuBuffer& dst) {
        if (bytes == 0u) return Status::success();
        auto stgRes = allocHostBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        if (!stgRes.ok()) return stgRes.status();
        if (auto st = stgRes.value().uploadHost(src, bytes); !st.ok()) return st;
        return cynnl::vk::submitOneShot(ctx, queue, pool, [&](VkCommandBuffer cmd) {
            VkBufferCopy region{0, 0, bytes};
            ctx.table().vkCmdCopyBuffer(cmd, stgRes.value().handle(), dst.handle(), 1u, &region);
            ctx.barrierTransferToCompute(cmd);
        });
    }

    Status downloadDeviceSync(VkQueue queue, VkCommandPool pool, const cynnl::vk::GpuBuffer& src,
                              void* dst, VkDeviceSize bytes) const {
        if (bytes == 0u) return Status::success();
        auto stgRes = cynnl::vk::GpuBuffer::create(
            ctx, std::max<VkDeviceSize>(bytes, 16u), VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!stgRes.ok()) return stgRes.status();
        auto st = cynnl::vk::submitOneShot(ctx, queue, pool, [&](VkCommandBuffer cmd) {
            VkBufferCopy region{0, 0, bytes};
            ctx.table().vkCmdCopyBuffer(cmd, src.handle(), stgRes.value().handle(), 1u, &region);
            ctx.barrierToHost(cmd);
        });
        if (!st.ok()) return st;
        return stgRes.value().downloadHost(dst, bytes);
    }

    Status refreshInlineDescriptors() {
        if (!bdaEnabled) return Status::success();
        const uint32_t L = gnnCfg.messagePassingSteps;
        inlineStageParamsEma.resize(L);
        inlineStageParamsMaster.resize(L);

        bool allCoopVec = true;
        for (uint32_t l = 0; l < L; ++l) {
            for (int mode = 0; mode < 2; ++mode) {
                const bool useEma = (mode == 0);
                auto descRes = cynnl::vk::makeInlineEvalDesc(updates[l], useEma);
                if (!descRes.ok()) return descRes.status();
                auto addrRes = cynnl::vk::inlineInferAddresses(updates[l], useEma);
                if (!addrRes.ok()) return addrRes.status();

                if ((descRes.value().flags & cynnl::vk::kInlineFlagCoopVecReady) == 0u) {
                    allCoopVec = false;
                }

                InlineStageParams p{};
                p.desc = descRes.value();
                p.net = addrRes.value();
                p.vertexCount = topo.vertexCount;
                p.nodeDim = gnnCfg.nodeDim;

                auto& buf = useEma ? inlineStageParamsEma[l] : inlineStageParamsMaster[l];
                if (!buf.valid()) {
                    auto bRes = allocHostBuffer(sizeof(InlineStageParams), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                    if (!bRes.ok()) return bRes.status();
                    buf = std::move(bRes.value());
                }
                if (auto st = buf.uploadHost(&p, sizeof(InlineStageParams)); !st.ok()) return st;
            }
        }
        // Keep CoopVec inline active on GPUs that support VK_NV_cooperative_vector when cv32/cv64 built cleanly
        inlineFp16Ready = kInlineUpdateFp16.valid();
        inlineCoopVecReady = kInlineUpdateCoopVec.valid() && allCoopVec;
        return Status::success();
    }

    bool shouldUseFusedInline() const noexcept {
        if (!bdaEnabled) return false;
        if (inferMode == VkInferMode::BatchedCynnl) return false;
        if (inferMode == VkInferMode::FusedInline) return inlineCoopVecReady || inlineFp16Ready;
        // Auto: use fused inline when CoopVec is ready (RTX 3090 Tensor Cores!), else batched CyNNL (CoopMat/FP16)
        return inlineCoopVecReady;
    }
};

VkNdoSession::VkNdoSession() = default;
VkNdoSession::~VkNdoSession() = default;
VkNdoSession::VkNdoSession(VkNdoSession&&) noexcept = default;
VkNdoSession& VkNdoSession::operator=(VkNdoSession&&) noexcept = default;

Result<VkNdoSession> VkNdoSession::create(const cynnl::vk::VkContext& ctx,
                                          const VkNdoSessionCreateInfo& info) {
    if (!ctx.valid()) {
        return Status::error(StatusCode::InvalidArgument, "VkNdoSession::create: invalid VkContext");
    }
    if (info.topology.vertexCount == 0u) {
        return Status::error(StatusCode::InvalidArgument, "VkNdoSession::create: empty topology");
    }
    if (auto st = validateGnnConfig(info.gnnConfig); !st.ok()) {
        return st;
    }

    VkNdoSession sess;
    sess.impl_ = std::make_unique<Impl>();
    auto& d = *sess.impl_;
    d.ctx = ctx;
    d.topo = info.topology;
    d.mat = info.material;
    d.gnnCfg = info.gnnConfig;
    d.inferMode = info.inferMode;
    d.maxColliders = std::max(1u, info.maxColliders);
    d.maxSelfContacts = std::max(1024u, info.maxSelfContacts);
    d.trainingEnabled = info.enableTraining;

    const auto& caps = ctx.capabilities();
    d.bdaEnabled = caps.supportsBufferDeviceAddress && caps.supportsInt64;

    cynnl::vk::DescriptorArenaDesc arenaDesc{};
    arenaDesc.frameSlots = std::max(3u, info.maxFramesInFlight);
    arenaDesc.setsPerPool = 512u;
    arenaDesc.maxBuffersPerSet = 16u;
    auto arenaRes = cynnl::vk::DescriptorArena::create(ctx, arenaDesc);
    if (!arenaRes.ok()) return arenaRes.status();
    d.arena = std::move(arenaRes.value());

    // Helper to resolve SPIR-V (host shaderSource first, then embedded) and create ComputeKernel
    auto loadKernel = [&](const char* name, uint32_t buffers, uint32_t pcBytes,
                          cynnl::vk::ComputeKernel& outKernel, bool optional = false) -> Status {
        std::span<const uint32_t> words;
        if (info.shaderSource != nullptr) {
            words = info.shaderSource->spirv(name);
        }
        if (words.empty()) {
            words = embeddedSpirv(name);
        }
        if (words.empty()) {
            if (optional) return Status::success();
            return Status::error(StatusCode::InvalidFormat,
                                 std::string("VkNdoSession: missing SPIR-V for ") + name);
        }
        const auto* prog = findSpirvProgram(name);
        cynnl::vk::ComputeKernelDesc kd{};
        kd.spirv = words;
        kd.entryPoint = prog ? prog->entryPoint : "main";
        kd.storageBufferCount = buffers;
        kd.pushConstantBytes = pcBytes;
        auto kr = cynnl::vk::ComputeKernel::create(ctx, kd);
        if (!kr.ok()) {
            if (optional) {
                std::fprintf(stderr, "[CyNDO] Optional kernel '%s' skipped: %s\n", name, kr.status().message.c_str());
                return Status::success();
            }
            return kr.status();
        }
        outKernel = std::move(kr.value());
        return Status::success();
    };

    if (auto st = loadKernel("zero_vertex_accum", 3, sizeof(ZeroPush), d.kZeroAccum); !st.ok()) return st;
    if (auto st = loadKernel("compute_inertia_colliders", 7, sizeof(InertiaColliderPush), d.kInertiaColliders); !st.ok()) return st;
    if (auto st = loadKernel("compute_cloth_membrane", 4, sizeof(MembranePush), d.kClothMembrane); !st.ok()) return st;
    if (auto st = loadKernel("compute_cloth_bending", 4, sizeof(BendingPush), d.kClothBending); !st.ok()) return st;
    if (auto st = loadKernel("compute_softbody_neohookean", 4, sizeof(TetPush), d.kSoftBodyTet); !st.ok()) return st;
    if (auto st = loadKernel("spatial_hash_clear", 2, sizeof(HashClearPush), d.kHashClear); !st.ok()) return st;
    if (auto st = loadKernel("spatial_hash_insert", 3, sizeof(HashInsertPush), d.kHashInsert); !st.ok()) return st;
    if (auto st = loadKernel("spatial_hash_query_ipc_vf", 8, sizeof(HashQueryPush), d.kHashQueryIpc); !st.ok()) return st;
    if (auto st = loadKernel("finalize_grad_and_stats", 5, sizeof(FinalizePush), d.kFinalizeGrad); !st.ok()) return st;
    if (auto st = loadKernel("compute_feature_scales", 5, sizeof(FinalizePush), d.kComputeScales); !st.ok()) return st;

    if (auto st = loadKernel("build_nodal_features", 10, sizeof(FeatBuildPush), d.kBuildFeatures); !st.ok()) return st;
    if (auto st = loadKernel("graph_agg_fwd", 6, sizeof(GraphAggPush), d.kGraphAggFwd); !st.ok()) return st;
    if (auto st = loadKernel("graph_agg_bwd_zero", 6, sizeof(GraphAggPush), d.kGraphAggBwdZero); !st.ok()) return st;
    if (auto st = loadKernel("graph_agg_bwd_scatter", 6, sizeof(GraphAggPush), d.kGraphAggBwdScatter); !st.ok()) return st;
    if (auto st = loadKernel("add_float_buffers", 3, sizeof(VecAddPush), d.kAddFloat); !st.ok()) return st;
    if (auto st = loadKernel("add_bits_to_float", 2, sizeof(VecAddPush), d.kAddBitsToFloat); !st.ok()) return st;
    if (auto st = loadKernel("compute_mlp_input_grad", 5, sizeof(MlpInGradPush), d.kMlpInputGrad); !st.ok()) return st;

    if (d.bdaEnabled) {
        if (info.inferMode == VkInferMode::FusedInline) {
            (void)loadKernel("gnn_fused_update_inline_fp16", 6, 0, d.kInlineUpdateFp16, /*optional=*/true);
        }
        if (caps.supportsCoopVec && info.inferMode != VkInferMode::BatchedCynnl) {
            if (d.gnnCfg.hiddenWidth == 32u) {
                (void)loadKernel("gnn_fused_update_inline_cv32", 6, 0, d.kInlineUpdateCoopVec, /*optional=*/true);
            } else if (d.gnnCfg.hiddenWidth == 64u) {
                (void)loadKernel("gnn_fused_update_inline_cv64", 6, 0, d.kInlineUpdateCoopVec, /*optional=*/true);
            }
        }
    }

    if (auto st = loadKernel("predict_inertial", 6, sizeof(PredictPush), d.kPredictInertial); !st.ok()) return st;
    if (auto st = loadKernel("combine_gnn_step", 6, sizeof(CombineStepPush), d.kCombineStep); !st.ok()) return st;
    if (auto st = loadKernel("ccd_reset_alpha", 7, sizeof(CcdPush), d.kCcdResetAlpha); !st.ok()) return st;
    if (auto st = loadKernel("ccd_analytic_pass", 7, sizeof(CcdPush), d.kCcdAnalytic); !st.ok()) return st;
    if (auto st = loadKernel("ccd_self_contact_vf_pass", 7, sizeof(CcdPush), d.kCcdSelfVf); !st.ok()) return st;
    if (auto st = loadKernel("apply_trial_step", 5, sizeof(ApplyStepPush), d.kApplyTrial); !st.ok()) return st;
    if (auto st = loadKernel("commit_step_and_history", 8, sizeof(ApplyStepPush), d.kCommitStep); !st.ok()) return st;
    if (auto st = loadKernel("update_velocity_zero_normals", 5, sizeof(VelPush), d.kUpdateVelZeroNorm); !st.ok()) return st;
    if (auto st = loadKernel("accumulate_triangle_normals", 3, sizeof(NormTriPush), d.kAccumTriNorm); !st.ok()) return st;
    if (auto st = loadKernel("normalize_normals", 2, sizeof(NormTriPush), d.kNormalizeNorm); !st.ok()) return st;
    if (auto st = loadKernel("accumulate_physics_loss_grad", 4, sizeof(LossGradPush), d.kAccumLossGrad); !st.ok()) return st;

    // Create CyNNL 0.4.0 VkNetworks (NodeEncoder, NodeUpdate[0..L-1], NodeDecoder)
    const uint32_t V = d.topo.vertexCount;
    const uint32_t batchCap = std::max(256u, cynnl::alignUp16(V));

    auto createSubNet = [&](uint32_t inDim, uint32_t outDim, uint64_t seedOff, float outScale)
        -> Result<cynnl::vk::VkNetwork> {
        cynnl::vk::VkNetworkCreateInfo ni{};
        ni.config = makeSubNetConfig(inDim, outDim, d.gnnCfg, seedOff, outScale);
        ni.maxBatchSize = batchCap;
        ni.inferBackend = info.inferBackend;
        ni.trainBackend = info.trainBackend;
        ni.enableTraining = info.enableTraining;
        ni.enableFusedInference = true;
        ni.maxFramesInFlight = info.maxFramesInFlight;
        ni.deviceAddressBuffers = d.bdaEnabled;
        return cynnl::vk::VkNetwork::create(ctx, ni);
    };

    auto encRes = createSubNet(d.gnnCfg.nodeInputDim, d.gnnCfg.nodeDim, 11ull, 1.0f);
    if (!encRes.ok()) return encRes.status();
    d.encoder = std::move(encRes.value());

    d.updates.reserve(d.gnnCfg.messagePassingSteps);
    for (uint32_t l = 0; l < d.gnnCfg.messagePassingSteps; ++l) {
        auto updRes = createSubNet(d.gnnCfg.nodeDim * 2u, d.gnnCfg.nodeDim, 101ull + l * 37ull, 0.2f);
        if (!updRes.ok()) return updRes.status();
        d.updates.push_back(std::move(updRes.value()));
    }

    auto decRes = createSubNet(d.gnnCfg.nodeDim, kNodeOutputDim, 997ull, 0.1f);
    if (!decRes.ok()) return decRes.status();
    d.decoder = std::move(decRes.value());

    // Allocate static & dynamic GPU buffers
    const VkDeviceSize v3Bytes = static_cast<VkDeviceSize>(V) * 3u * sizeof(float);
    const VkDeviceSize v1Bytes = static_cast<VkDeviceSize>(V) * sizeof(float);
    const VkDeviceSize vU32Bytes = static_cast<VkDeviceSize>(V) * sizeof(uint32_t);
    const uint32_t D = d.gnnCfg.nodeDim;

    auto allocTo = [&](cynnl::vk::GpuBuffer& dst, VkDeviceSize bytes) -> Status {
        auto r = d.allocDeviceBuffer(bytes);
        if (!r.ok()) return r.status();
        dst = std::move(r.value());
        return Status::success();
    };

    if (auto st = allocTo(d.massesBuf, v1Bytes); !st.ok()) return st;
    if (auto st = allocTo(d.pinnedBuf, vU32Bytes); !st.ok()) return st;
    if (auto st = allocTo(d.invDegBuf, v1Bytes); !st.ok()) return st;
    if (auto st = allocTo(d.triBuf, std::max<size_t>(1u, d.topo.triangles.size()) * sizeof(GpuTriangleRest)); !st.ok()) return st;
    if (auto st = allocTo(d.hingeBuf, std::max<size_t>(1u, d.topo.hinges.size()) * sizeof(GpuHinge)); !st.ok()) return st;
    if (auto st = allocTo(d.tetBuf, std::max<size_t>(1u, d.topo.tetrahedra.size()) * sizeof(GpuTetRest)); !st.ok()) return st;
    if (auto st = allocTo(d.csrRowOffsetsBuf, (static_cast<size_t>(V) + 1u) * sizeof(uint32_t)); !st.ok()) return st;
    if (auto st = allocTo(d.csrNeighborsBuf, std::max<size_t>(1u, d.topo.graph.neighbors.size()) * sizeof(uint32_t)); !st.ok()) return st;
    if (auto st = allocTo(d.csrWeightsBuf, std::max<size_t>(1u, d.topo.graph.weights.size()) * sizeof(float)); !st.ok()) return st;

    if (auto st = allocTo(d.posBuf, v3Bytes); !st.ok()) return st;
    if (auto st = allocTo(d.velBuf, v3Bytes); !st.ok()) return st;
    if (auto st = allocTo(d.xPrevBuf, v3Bytes); !st.ok()) return st;
    if (auto st = allocTo(d.xTildeBuf, v3Bytes); !st.ok()) return st;
    if (auto st = allocTo(d.trialXBuf, v3Bytes); !st.ok()) return st;
    if (auto st = allocTo(d.dxBuf, v3Bytes); !st.ok()) return st;
    if (auto st = allocTo(d.normBitsBuf, v3Bytes); !st.ok()) return st;
    if (auto st = allocTo(d.normalsBuf, v3Bytes); !st.ok()) return st;
    if (auto st = allocTo(d.collidersBuf, static_cast<VkDeviceSize>(d.maxColliders) * sizeof(AnalyticCollider)); !st.ok()) return st;

    if (auto st = allocTo(d.gradBitsBuf, v3Bytes); !st.ok()) return st;
    if (auto st = allocTo(d.gradBuf, v3Bytes); !st.ok()) return st;
    if (auto st = allocTo(d.contactMagBitsBuf, vU32Bytes); !st.ok()) return st;
    if (auto st = allocTo(d.statsBuf, 16u * sizeof(uint32_t)); !st.ok()) return st;
    if (auto st = allocTo(d.prevGrad1Buf, v3Bytes); !st.ok()) return st;
    if (auto st = allocTo(d.prevGrad2Buf, v3Bytes); !st.ok()) return st;
    if (auto st = allocTo(d.prevDx1Buf, v3Bytes); !st.ok()) return st;
    if (auto st = allocTo(d.prevDx2Buf, v3Bytes); !st.ok()) return st;
    if (auto st = allocTo(d.hashHeadBuf, kHashBuckets * sizeof(uint32_t)); !st.ok()) return st;
    if (auto st = allocTo(d.hashNextBuf, vU32Bytes); !st.ok()) return st;
    if (auto st = allocTo(d.contactsVfBuf, static_cast<VkDeviceSize>(d.maxSelfContacts) * sizeof(GpuContactVF)); !st.ok()) return st;

    const VkDeviceSize featBytes = static_cast<VkDeviceSize>(V) * kNodeInputDim * sizeof(float);
    const VkDeviceSize hBytes = static_cast<VkDeviceSize>(V) * D * sizeof(float);
    const VkDeviceSize concatBytes = static_cast<VkDeviceSize>(V) * D * 2u * sizeof(float);
    const VkDeviceSize argMaxBytes = static_cast<VkDeviceSize>(V) * (D / 2u) * sizeof(uint32_t);
    if (auto st = allocTo(d.featuresBuf, featBytes); !st.ok()) return st;
    if (auto st = allocTo(d.hPingBuf, hBytes); !st.ok()) return st;
    if (auto st = allocTo(d.hPongBuf, hBytes); !st.ok()) return st;
    if (auto st = allocTo(d.concatBuf, concatBytes); !st.ok()) return st;
    if (auto st = allocTo(d.argMaxBuf, argMaxBytes); !st.ok()) return st;
    if (auto st = allocTo(d.updDeltaBuf, hBytes); !st.ok()) return st;
    if (auto st = allocTo(d.rawOutBuf, v3Bytes); !st.ok()) return st;

    if (d.trainingEnabled) {
        const uint32_t L = d.gnnCfg.messagePassingSteps;
        d.trainFeatSlots.resize(kMaxTrainUnrollSlots);
        d.trainGradSlots.resize(kMaxTrainUnrollSlots);
        d.trainHStageSlots.resize(kMaxTrainUnrollSlots);
        d.trainConcatSlots.resize(kMaxTrainUnrollSlots);
        d.trainArgMaxSlots.resize(kMaxTrainUnrollSlots);
        for (uint32_t s = 0; s < kMaxTrainUnrollSlots; ++s) {
            if (auto st = allocTo(d.trainFeatSlots[s], featBytes); !st.ok()) return st;
            if (auto st = allocTo(d.trainGradSlots[s], v3Bytes); !st.ok()) return st;
            d.trainHStageSlots[s].resize(L + 1u);
            d.trainConcatSlots[s].resize(L);
            d.trainArgMaxSlots[s].resize(L);
            for (uint32_t l = 0; l <= L; ++l) {
                if (auto st = allocTo(d.trainHStageSlots[s][l], hBytes); !st.ok()) return st;
            }
            for (uint32_t l = 0; l < L; ++l) {
                if (auto st = allocTo(d.trainConcatSlots[s][l], concatBytes); !st.ok()) return st;
                if (auto st = allocTo(d.trainArgMaxSlots[s][l], argMaxBytes); !st.ok()) return st;
            }
        }
        if (auto st = allocTo(d.trainDLdXBuf, v3Bytes); !st.ok()) return st;
        if (auto st = allocTo(d.trainDRawOutBuf, v3Bytes); !st.ok()) return st;
        if (auto st = allocTo(d.trainDHBuf, hBytes); !st.ok()) return st;
        if (auto st = allocTo(d.trainDConcatBuf, concatBytes); !st.ok()) return st;
        if (auto st = allocTo(d.trainDHBitsBuf, hBytes); !st.ok()) return st;
    }

    // Upload static topology buffers using a transient command pool on computeQueueFamilyIndex
    VkCommandPoolCreateInfo poolCi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    poolCi.queueFamilyIndex = ctx.computeQueueFamilyIndex();
    poolCi.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    VkCommandPool tmpPool = VK_NULL_HANDLE;
    if (VkResult r = ctx.table().vkCreateCommandPool(ctx.device(), &poolCi, ctx.allocationCallbacks(), &tmpPool);
        r != VK_SUCCESS) {
        return Status::deviceError(static_cast<int32_t>(r), "VkNdoSession: vkCreateCommandPool failed");
    }
    VkQueue queue = VK_NULL_HANDLE;
    ctx.table().vkGetDeviceQueue(ctx.device(), ctx.computeQueueFamilyIndex(), 0u, &queue);

    std::vector<uint32_t> pinnedU32(V, 0u);
    for (uint32_t i = 0; i < V; ++i) pinnedU32[i] = d.topo.pinnedMask[i] ? 1u : 0u;

    std::vector<GpuTriangleRest> gpuTris(d.topo.triangles.size());
    for (size_t i = 0; i < d.topo.triangles.size(); ++i) {
        const auto& t = d.topo.triangles[i];
        gpuTris[i] = {t.v[0], t.v[1], t.v[2], t.dmInv00, t.dmInv01, t.dmInv10, t.dmInv11, t.restArea};
    }
    std::vector<GpuHinge> gpuHinges(d.topo.hinges.size());
    for (size_t i = 0; i < d.topo.hinges.size(); ++i) {
        const auto& h = d.topo.hinges[i];
        gpuHinges[i] = {h.v[0], h.v[1], h.v[2], h.v[3], h.coeff[0], h.coeff[1], h.coeff[2], h.coeff[3], h.weight};
    }
    std::vector<GpuTetRest> gpuTets(d.topo.tetrahedra.size());
    for (size_t i = 0; i < d.topo.tetrahedra.size(); ++i) {
        const auto& t = d.topo.tetrahedra[i];
        gpuTets[i] = {t.v[0], t.v[1], t.v[2], t.v[3], t.dmInv.col(0), t.dmInv.col(1), t.dmInv.col(2), t.restVolume};
    }

    auto uploadAllStatic = [&]() -> Status {
        if (auto st = d.uploadDeviceSync(queue, tmpPool, d.topo.masses.data(), v1Bytes, d.massesBuf); !st.ok()) return st;
        if (auto st = d.uploadDeviceSync(queue, tmpPool, pinnedU32.data(), vU32Bytes, d.pinnedBuf); !st.ok()) return st;
        if (auto st = d.uploadDeviceSync(queue, tmpPool, d.topo.graph.invDegree.data(), v1Bytes, d.invDegBuf); !st.ok()) return st;
        if (auto st = d.uploadDeviceSync(queue, tmpPool, d.topo.graph.rowOffsets.data(),
                                         d.topo.graph.rowOffsets.size() * sizeof(uint32_t), d.csrRowOffsetsBuf); !st.ok()) return st;
        if (!d.topo.graph.neighbors.empty()) {
            if (auto st = d.uploadDeviceSync(queue, tmpPool, d.topo.graph.neighbors.data(),
                                             d.topo.graph.neighbors.size() * sizeof(uint32_t), d.csrNeighborsBuf); !st.ok()) return st;
            if (auto st = d.uploadDeviceSync(queue, tmpPool, d.topo.graph.weights.data(),
                                             d.topo.graph.weights.size() * sizeof(float), d.csrWeightsBuf); !st.ok()) return st;
        }
        if (!gpuTris.empty()) {
            if (auto st = d.uploadDeviceSync(queue, tmpPool, gpuTris.data(), gpuTris.size() * sizeof(GpuTriangleRest), d.triBuf); !st.ok()) return st;
        }
        if (!gpuHinges.empty()) {
            if (auto st = d.uploadDeviceSync(queue, tmpPool, gpuHinges.data(), gpuHinges.size() * sizeof(GpuHinge), d.hingeBuf); !st.ok()) return st;
        }
        if (!gpuTets.empty()) {
            if (auto st = d.uploadDeviceSync(queue, tmpPool, gpuTets.data(), gpuTets.size() * sizeof(GpuTetRest), d.tetBuf); !st.ok()) return st;
        }
        // Initialize posBuf to restPositions, velocities & history to zero
        std::vector<Vec3> zeros(V, Vec3{});
        if (auto st = d.uploadDeviceSync(queue, tmpPool, d.topo.restPositions.data(), v3Bytes, d.posBuf); !st.ok()) return st;
        if (auto st = d.uploadDeviceSync(queue, tmpPool, d.topo.restPositions.data(), v3Bytes, d.xPrevBuf); !st.ok()) return st;
        if (auto st = d.uploadDeviceSync(queue, tmpPool, d.topo.restPositions.data(), v3Bytes, d.xTildeBuf); !st.ok()) return st;
        if (auto st = d.uploadDeviceSync(queue, tmpPool, zeros.data(), v3Bytes, d.velBuf); !st.ok()) return st;
        if (auto st = d.uploadDeviceSync(queue, tmpPool, zeros.data(), v3Bytes, d.prevGrad1Buf); !st.ok()) return st;
        if (auto st = d.uploadDeviceSync(queue, tmpPool, zeros.data(), v3Bytes, d.prevGrad2Buf); !st.ok()) return st;
        if (auto st = d.uploadDeviceSync(queue, tmpPool, zeros.data(), v3Bytes, d.prevDx1Buf); !st.ok()) return st;
        if (auto st = d.uploadDeviceSync(queue, tmpPool, zeros.data(), v3Bytes, d.prevDx2Buf); !st.ok()) return st;
        return Status::success();
    };
    const Status upSt = uploadAllStatic();
    ctx.table().vkDestroyCommandPool(ctx.device(), tmpPool, ctx.allocationCallbacks());
    if (!upSt.ok()) return upSt;

    if (auto st = d.refreshInlineDescriptors(); !st.ok()) return st;
    return sess;
}

void VkNdoSession::beginFrame(uint32_t frameSlot) noexcept {
    impl_->arena.beginFrame(frameSlot);
    impl_->encoder.beginFrame(frameSlot);
    for (auto& u : impl_->updates) u.beginFrame(frameSlot);
    impl_->decoder.beginFrame(frameSlot);
}

void VkNdoSession::setMaterial(const PhysicsMaterial& mat) noexcept {
    impl_->mat = mat;
}

void VkNdoSession::setInferMode(VkInferMode mode) noexcept {
    impl_->inferMode = mode;
}

Status VkNdoSession::uploadModelFromCpu(VkQueue queue, VkCommandPool cmdPool, const CpuGnnModel& model) {
    if (model.config().messagePassingSteps != impl_->gnnCfg.messagePassingSteps) {
        return Status::error(StatusCode::InvalidArgument, "uploadModelFromCpu: messagePassingSteps mismatch");
    }
    if (auto st = impl_->encoder.uploadFromCpu(queue, cmdPool, model.encoder()); !st.ok()) return st;
    for (uint32_t l = 0; l < impl_->gnnCfg.messagePassingSteps; ++l) {
        if (auto st = impl_->updates[l].uploadFromCpu(queue, cmdPool, model.update(l)); !st.ok()) return st;
    }
    if (auto st = impl_->decoder.uploadFromCpu(queue, cmdPool, model.decoder()); !st.ok()) return st;
    return impl_->refreshInlineDescriptors();
}

Status VkNdoSession::downloadModelToCpu(VkQueue queue, VkCommandPool cmdPool, CpuGnnModel& model) const {
    if (model.config().messagePassingSteps != impl_->gnnCfg.messagePassingSteps) {
        return Status::error(StatusCode::InvalidArgument, "downloadModelToCpu: messagePassingSteps mismatch");
    }
    if (auto st = impl_->encoder.downloadToCpu(queue, cmdPool, model.encoder()); !st.ok()) return st;
    for (uint32_t l = 0; l < impl_->gnnCfg.messagePassingSteps; ++l) {
        if (auto st = impl_->updates[l].downloadToCpu(queue, cmdPool, model.update(l)); !st.ok()) return st;
    }
    if (auto st = impl_->decoder.downloadToCpu(queue, cmdPool, model.decoder()); !st.ok()) return st;
    model.syncDerivedWeights();
    return Status::success();
}

Status VkNdoSession::uploadPositionsAndVelocities(VkQueue queue, VkCommandPool cmdPool,
                                                  std::span<const Vec3> x, std::span<const Vec3> v) {
    const uint32_t V = impl_->topo.vertexCount;
    if (x.size() != V || v.size() != V) {
        return Status::error(StatusCode::InvalidArgument, "uploadPositionsAndVelocities: size mismatch");
    }
    const VkDeviceSize bytes = static_cast<VkDeviceSize>(V) * sizeof(Vec3);
    if (auto st = impl_->uploadDeviceSync(queue, cmdPool, x.data(), bytes, impl_->posBuf); !st.ok()) return st;
    if (auto st = impl_->uploadDeviceSync(queue, cmdPool, x.data(), bytes, impl_->xPrevBuf); !st.ok()) return st;
    if (auto st = impl_->uploadDeviceSync(queue, cmdPool, x.data(), bytes, impl_->xTildeBuf); !st.ok()) return st;
    return impl_->uploadDeviceSync(queue, cmdPool, v.data(), bytes, impl_->velBuf);
}

Status VkNdoSession::uploadColliders(VkQueue queue, VkCommandPool cmdPool, std::span<const AnalyticCollider> colliders) {
    if (colliders.size() > impl_->maxColliders) {
        return Status::error(StatusCode::OutOfRange, "uploadColliders: exceeds maxColliders");
    }
    if (colliders.empty()) return Status::success();
    return impl_->uploadDeviceSync(queue, cmdPool, colliders.data(),
                                   colliders.size() * sizeof(AnalyticCollider), impl_->collidersBuf);
}

Status VkNdoSession::downloadPositions(VkQueue queue, VkCommandPool cmdPool, std::span<Vec3> outX) const {
    const uint32_t V = impl_->topo.vertexCount;
    if (outX.size() != V) return Status::error(StatusCode::InvalidArgument, "downloadPositions: size mismatch");
    return impl_->downloadDeviceSync(queue, cmdPool, impl_->posBuf, outX.data(), V * sizeof(Vec3));
}

Status VkNdoSession::downloadVelocities(VkQueue queue, VkCommandPool cmdPool, std::span<Vec3> outV) const {
    const uint32_t V = impl_->topo.vertexCount;
    if (outV.size() != V) return Status::error(StatusCode::InvalidArgument, "downloadVelocities: size mismatch");
    return impl_->downloadDeviceSync(queue, cmdPool, impl_->velBuf, outV.data(), V * sizeof(Vec3));
}

Status VkNdoSession::downloadNormals(VkQueue queue, VkCommandPool cmdPool, std::span<Vec3> outNormals) const {
    const uint32_t V = impl_->topo.vertexCount;
    if (outNormals.size() != V) return Status::error(StatusCode::InvalidArgument, "downloadNormals: size mismatch");
    return impl_->downloadDeviceSync(queue, cmdPool, impl_->normalsBuf, outNormals.data(), V * sizeof(Vec3));
}

Status VkNdoSession::downloadGradient(VkQueue queue, VkCommandPool cmdPool, std::span<Vec3> outGrad) const {
    const uint32_t V = impl_->topo.vertexCount;
    if (outGrad.size() != V) return Status::error(StatusCode::InvalidArgument, "downloadGradient: size mismatch");
    return impl_->downloadDeviceSync(queue, cmdPool, impl_->gradBuf, outGrad.data(), V * sizeof(Vec3));
}

Result<VkGpuStatsSnapshot> VkNdoSession::readStats(VkQueue queue, VkCommandPool cmdPool) const {
    std::array<uint32_t, 16> raw{};
    if (auto st = impl_->downloadDeviceSync(queue, cmdPool, impl_->statsBuf, raw.data(), sizeof(raw)); !st.ok()) {
        return st;
    }
    auto bitsToFloat = [](uint32_t u) noexcept -> float {
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(float));
        return f;
    };
    VkGpuStatsSnapshot snap;
    snap.energy = bitsToFloat(raw[0]);
    snap.trialEnergy = bitsToFloat(raw[7]);
    snap.gradRms = bitsToFloat(raw[8]);
    snap.dxRms = bitsToFloat(raw[9]);
    snap.charStep = bitsToFloat(raw[10]);
    snap.ccdAlpha = static_cast<float>(raw[4]) * 1e-6f;
    snap.dirDeriv = bitsToFloat(raw[5]);
    snap.activeContacts = raw[6];
    return snap;
}

uint64_t VkNdoSession::positionsByteSize() const noexcept {
    return static_cast<uint64_t>(impl_->topo.vertexCount) * sizeof(Vec3);
}

Status VkNdoSession::recordUploadPositions(VkCommandBuffer cmd, std::span<const Vec3> x,
                                           const cynnl::vk::StagingRange& staging) {
    const uint64_t bytes = positionsByteSize();
    if (x.size() != impl_->topo.vertexCount || !staging.buffer.valid() || staging.buffer.size < bytes || !staging.mapped) {
        return Status::error(StatusCode::InvalidArgument, "recordUploadPositions: invalid span or staging range");
    }
    std::memcpy(staging.mapped, x.data(), static_cast<size_t>(bytes));
    VkBufferCopy region{staging.buffer.offset, 0u, bytes};
    impl_->ctx.table().vkCmdCopyBuffer(cmd, staging.buffer.buffer, impl_->posBuf.handle(), 1u, &region);
    impl_->ctx.barrierTransferToCompute(cmd);
    return Status::success();
}

Status VkNdoSession::recordDownloadPositions(VkCommandBuffer cmd, cynnl::vk::BufferSlice stagingDst) const {
    const uint64_t bytes = positionsByteSize();
    if (!stagingDst.valid() || stagingDst.size < bytes) {
        return Status::error(StatusCode::InvalidArgument, "recordDownloadPositions: invalid stagingDst");
    }
    impl_->ctx.barrierComputeToTransfer(cmd);
    VkBufferCopy region{0u, stagingDst.offset, bytes};
    impl_->ctx.table().vkCmdCopyBuffer(cmd, impl_->posBuf.handle(), stagingDst.buffer, 1u, &region);
    impl_->ctx.barrierToHost(cmd);
    return Status::success();
}

Status VkNdoSession::recordResetHistory(VkCommandBuffer cmd) {
    const VkDeviceSize bytes = static_cast<VkDeviceSize>(impl_->topo.vertexCount) * sizeof(Vec3);
    impl_->ctx.table().vkCmdFillBuffer(cmd, impl_->prevGrad1Buf.handle(), 0, bytes, 0u);
    impl_->ctx.table().vkCmdFillBuffer(cmd, impl_->prevGrad2Buf.handle(), 0, bytes, 0u);
    impl_->ctx.table().vkCmdFillBuffer(cmd, impl_->prevDx1Buf.handle(), 0, bytes, 0u);
    impl_->ctx.table().vkCmdFillBuffer(cmd, impl_->prevDx2Buf.handle(), 0, bytes, 0u);
    impl_->ctx.barrierTransferToCompute(cmd);
    return Status::success();
}

Status VkNdoSession::recordComputeEnergyAndGrad(VkCommandBuffer cmd,
                                                cynnl::vk::BufferSlice posBuf,
                                                cynnl::vk::BufferSlice xTildeBuf,
                                                float dt,
                                                uint32_t colliderCount,
                                                bool writeGrad,
                                                uint32_t statEnergySlot) {
    auto& d = *impl_;
    const uint32_t V = d.topo.vertexCount;
    const uint32_t vGroups = divUp(V, 256u);

    // 1. Zero accumulators
    {
        ZeroPush pc{V, statEnergySlot};
        std::array<cynnl::vk::BufferSlice, 3> bufs = {
            d.gradBitsBuf.slice(), d.contactMagBitsBuf.slice(), d.statsBuf.slice()
        };
        if (auto st = d.kZeroAccum.bind(cmd, bufs, &pc, sizeof(pc), &d.arena); !st.ok()) return st;
        d.kZeroAccum.dispatch(cmd, vGroups);
        d.ctx.barrierComputeToCompute(cmd);
    }

    // 2. Inertia + Analytic Colliders IPC Barrier
    {
        InertiaColliderPush pc{
            V, std::min(colliderCount, d.maxColliders), 1.0f / (dt * dt),
            d.mat.dHat, d.mat.ipcStiffness, writeGrad ? 1u : 0u, statEnergySlot
        };
        std::array<cynnl::vk::BufferSlice, 7> bufs = {
            posBuf, xTildeBuf, d.massesBuf.slice(), d.collidersBuf.slice(),
            d.gradBitsBuf.slice(), d.contactMagBitsBuf.slice(), d.statsBuf.slice()
        };
        if (auto st = d.kInertiaColliders.bind(cmd, bufs, &pc, sizeof(pc), &d.arena); !st.ok()) return st;
        d.kInertiaColliders.dispatch(cmd, vGroups);
    }

    // 3. Cloth Membrane (StVK / Baraff-Witkin)
    if (!d.topo.triangles.empty() &&
        (d.mat.stretchU > 0.0f || d.mat.stretchV > 0.0f || d.mat.areaStiffness > 0.0f || d.mat.shearStiffness > 0.0f)) {
        const uint32_t T = static_cast<uint32_t>(d.topo.triangles.size());
        MembranePush pc{
            T, d.mat.stretchU, d.mat.stretchV, d.mat.areaStiffness, d.mat.shearStiffness,
            writeGrad ? 1u : 0u, statEnergySlot
        };
        std::array<cynnl::vk::BufferSlice, 4> bufs = {
            posBuf, d.triBuf.slice(), d.gradBitsBuf.slice(), d.statsBuf.slice()
        };
        if (auto st = d.kClothMembrane.bind(cmd, bufs, &pc, sizeof(pc), &d.arena); !st.ok()) return st;
        d.kClothMembrane.dispatch(cmd, divUp(T, 256u));
    }

    // 4. Cloth Bending
    if (!d.topo.hinges.empty() && d.mat.bendingStiffness > 0.0f) {
        const uint32_t H = static_cast<uint32_t>(d.topo.hinges.size());
        BendingPush pc{H, d.mat.bendingStiffness, writeGrad ? 1u : 0u, statEnergySlot};
        std::array<cynnl::vk::BufferSlice, 4> bufs = {
            posBuf, d.hingeBuf.slice(), d.gradBitsBuf.slice(), d.statsBuf.slice()
        };
        if (auto st = d.kClothBending.bind(cmd, bufs, &pc, sizeof(pc), &d.arena); !st.ok()) return st;
        d.kClothBending.dispatch(cmd, divUp(H, 256u));
    }

    // 5. Softbody Stable Neo-Hookean FEM
    if (!d.topo.tetrahedra.empty() && (d.mat.neoHookeanMu > 0.0f || d.mat.neoHookeanLambda > 0.0f)) {
        const uint32_t N = static_cast<uint32_t>(d.topo.tetrahedra.size());
        TetPush pc{N, d.mat.neoHookeanMu, d.mat.neoHookeanLambda, writeGrad ? 1u : 0u, statEnergySlot};
        std::array<cynnl::vk::BufferSlice, 4> bufs = {
            posBuf, d.tetBuf.slice(), d.gradBitsBuf.slice(), d.statsBuf.slice()
        };
        if (auto st = d.kSoftBodyTet.bind(cmd, bufs, &pc, sizeof(pc), &d.arena); !st.ok()) return st;
        d.kSoftBodyTet.dispatch(cmd, divUp(N, 256u));
    }

    // 6. GPU Spatial Hash Broadphase + Self-Contact VF IPC Barrier
    if (d.mat.enableSelfContact && !d.topo.triangles.empty() && d.mat.dHat > 0.0f) {
        const float cellSize = std::max({d.mat.dHat * 2.5f, d.topo.graph.meanEdgeLength * 1.5f, 1e-3f});
        const float invCell = 1.0f / cellSize;

        HashClearPush hcPc{kHashBuckets};
        std::array<cynnl::vk::BufferSlice, 2> hcBufs = {d.hashHeadBuf.slice(), d.statsBuf.slice()};
        if (auto st = d.kHashClear.bind(cmd, hcBufs, &hcPc, sizeof(hcPc), &d.arena); !st.ok()) return st;
        d.kHashClear.dispatch(cmd, divUp(kHashBuckets, 256u));
        d.ctx.barrierComputeToCompute(cmd);

        HashInsertPush hiPc{V, invCell};
        std::array<cynnl::vk::BufferSlice, 3> hiBufs = {posBuf, d.hashHeadBuf.slice(), d.hashNextBuf.slice()};
        if (auto st = d.kHashInsert.bind(cmd, hiBufs, &hiPc, sizeof(hiPc), &d.arena); !st.ok()) return st;
        d.kHashInsert.dispatch(cmd, vGroups);
        d.ctx.barrierComputeToCompute(cmd);

        const uint32_t T = static_cast<uint32_t>(d.topo.triangles.size());
        HashQueryPush hqPc{
            T, d.maxSelfContacts, invCell, d.mat.dHat * 2.0f,
            d.mat.dHat, d.mat.ipcStiffness, writeGrad ? 1u : 0u, statEnergySlot
        };
        std::array<cynnl::vk::BufferSlice, 8> hqBufs = {
            posBuf, d.triBuf.slice(), d.hashHeadBuf.slice(), d.hashNextBuf.slice(),
            d.contactsVfBuf.slice(), d.gradBitsBuf.slice(), d.contactMagBitsBuf.slice(), d.statsBuf.slice()
        };
        if (auto st = d.kHashQueryIpc.bind(cmd, hqBufs, &hqPc, sizeof(hqPc), &d.arena); !st.ok()) return st;
        d.kHashQueryIpc.dispatch(cmd, divUp(T, 256u));
    }

    d.ctx.barrierComputeToCompute(cmd);

    // 7. Finalize gradient (zero pinned, reduce RMS stats) & compute feature scales
    if (writeGrad) {
        FinalizePush finPc{V, 1u, d.topo.graph.meanEdgeLength, d.gnnCfg.gradLogScale};
        std::array<cynnl::vk::BufferSlice, 5> finBufs = {
            d.gradBitsBuf.slice(), d.pinnedBuf.slice(), d.prevDx1Buf.slice(),
            d.gradBuf.slice(), d.statsBuf.slice()
        };
        if (auto st = d.kFinalizeGrad.bind(cmd, finBufs, &finPc, sizeof(finPc), &d.arena); !st.ok()) return st;
        d.kFinalizeGrad.dispatch(cmd, vGroups);
        d.ctx.barrierComputeToCompute(cmd);

        if (auto st = d.kComputeScales.bind(cmd, finBufs, &finPc, sizeof(finPc), &d.arena); !st.ok()) return st;
        d.kComputeScales.dispatch(cmd, 1u);
        d.ctx.barrierComputeToCompute(cmd);
    }

    return Status::success();
}

Status VkNdoSession::recordGnnForwardInfer(VkCommandBuffer cmd,
                                           cynnl::vk::BufferSlice rawOutBuf,
                                           bool useEmaWeights) {
    auto& d = *impl_;
    const uint32_t V = d.topo.vertexCount;
    const uint32_t D = d.gnnCfg.nodeDim;
    const uint32_t L = d.gnnCfg.messagePassingSteps;
    const uint32_t vGroups = divUp(V, 256u);

    // 1. Build 20-dim scale-invariant nodal features
    {
        FeatBuildPush pc{V, d.topo.graph.meanEdgeLength, d.gnnCfg.gradLogScale};
        std::array<cynnl::vk::BufferSlice, 10> bufs = {
            d.gradBuf.slice(), d.prevGrad1Buf.slice(), d.prevGrad2Buf.slice(),
            d.prevDx1Buf.slice(), d.prevDx2Buf.slice(), d.contactMagBitsBuf.slice(),
            d.pinnedBuf.slice(), d.invDegBuf.slice(), d.statsBuf.slice(), d.featuresBuf.slice()
        };
        if (auto st = d.kBuildFeatures.bind(cmd, bufs, &pc, sizeof(pc), &d.arena); !st.ok()) return st;
        d.kBuildFeatures.dispatch(cmd, vGroups);
        d.ctx.barrierComputeToCompute(cmd);
    }

    // 2. NodeEncoder MLP (CyNNL 0.4.0)
    if (auto st = d.encoder.recordInfer(cmd, d.featuresBuf.slice(), d.hPingBuf.slice(), V, useEmaWeights, 0u); !st.ok()) {
        return st;
    }
    d.ctx.barrierComputeToCompute(cmd);

    // 3. L Message Passing Stages (Fused Inline CoopVec/FP16 BDA OR Batched CyNNL CoopMat/FP16)
    const bool useFused = d.shouldUseFusedInline();
    cynnl::vk::BufferSlice hCurr = d.hPingBuf.slice();
    cynnl::vk::BufferSlice hNext = d.hPongBuf.slice();

    for (uint32_t l = 0; l < L; ++l) {
        if (useFused) {
            auto& kernel = d.inlineCoopVecReady ? d.kInlineUpdateCoopVec : d.kInlineUpdateFp16;
            const auto& paramBuf = useEmaWeights ? d.inlineStageParamsEma[l] : d.inlineStageParamsMaster[l];
            std::array<cynnl::vk::BufferSlice, 6> bufs = {
                paramBuf.slice(), d.csrRowOffsetsBuf.slice(), d.csrNeighborsBuf.slice(),
                d.csrWeightsBuf.slice(), hCurr, hNext
            };
            if (auto st = kernel.bind(cmd, bufs, nullptr, 0u, &d.arena); !st.ok()) return st;
            kernel.dispatch(cmd, divUp(V, 128u));
            d.ctx.barrierComputeToCompute(cmd);
            std::swap(hCurr, hNext);
        } else {
            GraphAggPush aggPc{V, D, 0u};
            std::array<cynnl::vk::BufferSlice, 6> aggBufs = {
                d.csrRowOffsetsBuf.slice(), d.csrNeighborsBuf.slice(), d.csrWeightsBuf.slice(),
                hCurr, d.concatBuf.slice(), d.argMaxBuf.slice()
            };
            if (auto st = d.kGraphAggFwd.bind(cmd, aggBufs, &aggPc, sizeof(aggPc), &d.arena); !st.ok()) return st;
            d.kGraphAggFwd.dispatch(cmd, vGroups);
            d.ctx.barrierComputeToCompute(cmd);

            if (auto st = d.updates[l].recordInfer(cmd, d.concatBuf.slice(), d.updDeltaBuf.slice(), V, useEmaWeights, 0u);
                !st.ok()) {
                return st;
            }
            d.ctx.barrierComputeToCompute(cmd);

            VecAddPush addPc{V * D};
            std::array<cynnl::vk::BufferSlice, 3> addBufs = {hCurr, d.updDeltaBuf.slice(), hNext};
            if (auto st = d.kAddFloat.bind(cmd, addBufs, &addPc, sizeof(addPc), &d.arena); !st.ok()) return st;
            d.kAddFloat.dispatch(cmd, divUp(V * D, 256u));
            d.ctx.barrierComputeToCompute(cmd);
            std::swap(hCurr, hNext);
        }
    }

    // 4. NodeDecoder MLP (CyNNL 0.4.0)
    if (auto st = d.decoder.recordInfer(cmd, hCurr, rawOutBuf, V, useEmaWeights, 0u); !st.ok()) {
        return st;
    }
    d.ctx.barrierComputeToCompute(cmd);
    return Status::success();
}

Status VkNdoSession::recordSolveIterations(VkCommandBuffer cmd,
                                           uint32_t iterations,
                                           float dt,
                                           uint32_t colliderCount,
                                           bool enableCcd,
                                           bool useEmaWeights) {
    auto& d = *impl_;
    const uint32_t V = d.topo.vertexCount;
    const uint32_t vGroups = divUp(V, 256u);

    if (auto st = recordResetHistory(cmd); !st.ok()) return st;
    if (auto st = recordComputeEnergyAndGrad(cmd, d.posBuf.slice(), d.xTildeBuf.slice(),
                                             dt, colliderCount, true, 0u); !st.ok()) {
        return st;
    }

    for (uint32_t k = 0; k < iterations; ++k) {
        if (auto st = recordGnnForwardInfer(cmd, d.rawOutBuf.slice(), useEmaWeights); !st.ok()) return st;

        // Combine GNN output + normalized gradient shortcut -> dx
        {
            CombineStepPush pc{V, d.gnnCfg.stepScale, 0u};
            std::array<cynnl::vk::BufferSlice, 6> bufs = {
                d.rawOutBuf.slice(), d.featuresBuf.slice(), d.gradBuf.slice(),
                d.pinnedBuf.slice(), d.statsBuf.slice(), d.dxBuf.slice()
            };
            if (auto st = d.kCombineStep.bind(cmd, bufs, &pc, sizeof(pc), &d.arena); !st.ok()) return st;
            d.kCombineStep.dispatch(cmd, vGroups);
            d.ctx.barrierComputeToCompute(cmd);
        }

        // Exact GPU CCD (analytic colliders + active VF contacts)
        if (enableCcd) {
            CcdPush ccdPc{V, std::min(colliderCount, d.maxColliders), d.maxSelfContacts, 0.8f, 1e-4f};
            std::array<cynnl::vk::BufferSlice, 7> ccdBufs = {
                d.posBuf.slice(), d.dxBuf.slice(), d.pinnedBuf.slice(), d.collidersBuf.slice(),
                d.triBuf.slice(), d.contactsVfBuf.slice(), d.statsBuf.slice()
            };
            if (auto st = d.kCcdResetAlpha.bind(cmd, ccdBufs, &ccdPc, sizeof(ccdPc), &d.arena); !st.ok()) return st;
            d.kCcdResetAlpha.dispatch(cmd, 1u);
            d.ctx.barrierComputeToCompute(cmd);

            if (colliderCount > 0u) {
                if (auto st = d.kCcdAnalytic.bind(cmd, ccdBufs, &ccdPc, sizeof(ccdPc), &d.arena); !st.ok()) return st;
                d.kCcdAnalytic.dispatch(cmd, vGroups);
            }
            if (d.mat.enableSelfContact && !d.topo.triangles.empty()) {
                if (auto st = d.kCcdSelfVf.bind(cmd, ccdBufs, &ccdPc, sizeof(ccdPc), &d.arena); !st.ok()) return st;
                d.kCcdSelfVf.dispatch(cmd, divUp(std::min(d.maxSelfContacts, V * 8u), 256u));
            }
            d.ctx.barrierComputeToCompute(cmd);
        }

        // Apply trial step X_trial = X + alpha * dx
        {
            ApplyStepPush pc{V, 1.0f, 1u};
            std::array<cynnl::vk::BufferSlice, 5> bufs = {
                d.posBuf.slice(), d.dxBuf.slice(), d.pinnedBuf.slice(),
                d.statsBuf.slice(), d.trialXBuf.slice()
            };
            if (auto st = d.kApplyTrial.bind(cmd, bufs, &pc, sizeof(pc), &d.arena); !st.ok()) return st;
            d.kApplyTrial.dispatch(cmd, vGroups);
            d.ctx.barrierComputeToCompute(cmd);
        }

        // Evaluate trial energy into CYNDO_STAT_TRIAL_ENERGY (slot 7) to guard against any energy spike
        if (auto st = recordComputeEnergyAndGrad(cmd, d.trialXBuf.slice(), d.xTildeBuf.slice(),
                                                 dt, colliderCount, false, 7u); !st.ok()) {
            return st;
        }

        // Commit accepted step & update optimizer history
        {
            ApplyStepPush pc{V, 1.0f, 1u};
            std::array<cynnl::vk::BufferSlice, 8> bufs = {
                d.posBuf.slice(), d.trialXBuf.slice(), d.gradBuf.slice(),
                d.prevGrad1Buf.slice(), d.prevGrad2Buf.slice(),
                d.prevDx1Buf.slice(), d.prevDx2Buf.slice(), d.statsBuf.slice()
            };
            if (auto st = d.kCommitStep.bind(cmd, bufs, &pc, sizeof(pc), &d.arena); !st.ok()) return st;
            d.kCommitStep.dispatch(cmd, vGroups);
            d.ctx.barrierComputeToCompute(cmd);
        }

        // Recompute energy + grad at committed X for next iteration
        if (auto st = recordComputeEnergyAndGrad(cmd, d.posBuf.slice(), d.xTildeBuf.slice(),
                                                 dt, colliderCount, true, 0u); !st.ok()) {
            return st;
        }
    }

    return Status::success();
}

Status VkNdoSession::recordStep(VkCommandBuffer cmd, uint32_t colliderCount, const SolverOptions& opts) {
    auto& d = *impl_;
    const uint32_t V = d.topo.vertexCount;
    const uint32_t vGroups = divUp(V, 256u);

    // 1. Inertial prediction xTilde & save xPrev
    {
        PredictPush pc{V, opts.dt, opts.gravity.x, opts.gravity.y, opts.gravity.z};
        std::array<cynnl::vk::BufferSlice, 6> bufs = {
            d.posBuf.slice(), d.velBuf.slice(), d.pinnedBuf.slice(),
            d.xPrevBuf.slice(), d.xTildeBuf.slice(), d.dxBuf.slice()
        };
        if (auto st = d.kPredictInertial.bind(cmd, bufs, &pc, sizeof(pc), &d.arena); !st.ok()) return st;
        d.kPredictInertial.dispatch(cmd, vGroups);
        d.ctx.barrierComputeToCompute(cmd);
    }

    // 2. Penetration-free CCD warm start (0.5 * alpha_ccd toward xTilde)
    if (opts.enableCcd) {
        if (d.mat.enableSelfContact && !d.topo.triangles.empty()) {
            // Refresh spatial hash contacts for warm-start CCD
            if (auto st = recordComputeEnergyAndGrad(cmd, d.posBuf.slice(), d.xTildeBuf.slice(),
                                                     opts.dt, colliderCount, false, 0u); !st.ok()) {
                return st;
            }
        }
        CcdPush ccdPc{V, std::min(colliderCount, d.maxColliders), d.maxSelfContacts, 0.8f, 1e-4f};
        std::array<cynnl::vk::BufferSlice, 7> ccdBufs = {
            d.posBuf.slice(), d.dxBuf.slice(), d.pinnedBuf.slice(), d.collidersBuf.slice(),
            d.triBuf.slice(), d.contactsVfBuf.slice(), d.statsBuf.slice()
        };
        if (auto st = d.kCcdResetAlpha.bind(cmd, ccdBufs, &ccdPc, sizeof(ccdPc), &d.arena); !st.ok()) return st;
        d.kCcdResetAlpha.dispatch(cmd, 1u);
        d.ctx.barrierComputeToCompute(cmd);
        if (colliderCount > 0u) {
            if (auto st = d.kCcdAnalytic.bind(cmd, ccdBufs, &ccdPc, sizeof(ccdPc), &d.arena); !st.ok()) return st;
            d.kCcdAnalytic.dispatch(cmd, vGroups);
        }
        if (d.mat.enableSelfContact && !d.topo.triangles.empty()) {
            if (auto st = d.kCcdSelfVf.bind(cmd, ccdBufs, &ccdPc, sizeof(ccdPc), &d.arena); !st.ok()) return st;
            d.kCcdSelfVf.dispatch(cmd, divUp(std::min(d.maxSelfContacts, V * 8u), 256u));
        }
        d.ctx.barrierComputeToCompute(cmd);

        ApplyStepPush appPc{V, 0.5f, 0u};
        std::array<cynnl::vk::BufferSlice, 5> appBufs = {
            d.posBuf.slice(), d.dxBuf.slice(), d.pinnedBuf.slice(), d.statsBuf.slice(), d.trialXBuf.slice()
        };
        if (auto st = d.kApplyTrial.bind(cmd, appBufs, &appPc, sizeof(appPc), &d.arena); !st.ok()) return st;
        d.kApplyTrial.dispatch(cmd, vGroups);
        d.ctx.barrierComputeToCompute(cmd);

        // Copy trialX -> posBuf
        VkBufferCopy cp{0u, 0u, static_cast<VkDeviceSize>(V) * sizeof(Vec3)};
        d.ctx.barrierComputeToTransfer(cmd);
        d.ctx.table().vkCmdCopyBuffer(cmd, d.trialXBuf.handle(), d.posBuf.handle(), 1u, &cp);
        d.ctx.barrierTransferToCompute(cmd);
    }

    // 3. K CyNDO iterations
    if (auto st = recordSolveIterations(cmd, opts.iterations, opts.dt, colliderCount,
                                        opts.enableCcd, opts.useEmaWeights); !st.ok()) {
        return st;
    }

    // 4. Implicit Euler velocity update & smooth vertex normals
    {
        VelPush vp{V, (1.0f / opts.dt) * opts.velocityDamping};
        std::array<cynnl::vk::BufferSlice, 5> bufs = {
            d.posBuf.slice(), d.xPrevBuf.slice(), d.pinnedBuf.slice(),
            d.velBuf.slice(), d.normBitsBuf.slice()
        };
        if (auto st = d.kUpdateVelZeroNorm.bind(cmd, bufs, &vp, sizeof(vp), &d.arena); !st.ok()) return st;
        d.kUpdateVelZeroNorm.dispatch(cmd, vGroups);
        d.ctx.barrierComputeToCompute(cmd);

        if (!d.topo.triangles.empty()) {
            const uint32_t T = static_cast<uint32_t>(d.topo.triangles.size());
            NormTriPush np{T};
            std::array<cynnl::vk::BufferSlice, 3> nBufs = {
                d.posBuf.slice(), d.triBuf.slice(), d.normBitsBuf.slice()
            };
            if (auto st = d.kAccumTriNorm.bind(cmd, nBufs, &np, sizeof(np), &d.arena); !st.ok()) return st;
            d.kAccumTriNorm.dispatch(cmd, divUp(T, 256u));
            d.ctx.barrierComputeToCompute(cmd);
        }

        NormTriPush npV{V};
        std::array<cynnl::vk::BufferSlice, 2> nnBufs = {d.normBitsBuf.slice(), d.normalsBuf.slice()};
        if (auto st = d.kNormalizeNorm.bind(cmd, nnBufs, &npV, sizeof(npV), &d.arena); !st.ok()) return st;
        d.kNormalizeNorm.dispatch(cmd, vGroups);
        d.ctx.barrierComputeToCompute(cmd);
    }

    return Status::success();
}

Status VkNdoSession::recordTrainUnrollIteration(VkCommandBuffer cmd,
                                                uint32_t iterSlot,
                                                float dt,
                                                uint32_t colliderCount,
                                                bool enableCcd) {
    auto& d = *impl_;
    if (!d.trainingEnabled || iterSlot >= kMaxTrainUnrollSlots) {
        return Status::error(StatusCode::InvalidArgument, "recordTrainUnrollIteration: training disabled or slot out of range");
    }
    const uint32_t V = d.topo.vertexCount;
    const uint32_t D = d.gnnCfg.nodeDim;
    const uint32_t L = d.gnnCfg.messagePassingSteps;
    const uint32_t vGroups = divUp(V, 256u);

    // 1. Build nodal features into trainFeatSlots[iterSlot]
    {
        FeatBuildPush pc{V, d.topo.graph.meanEdgeLength, d.gnnCfg.gradLogScale};
        std::array<cynnl::vk::BufferSlice, 10> bufs = {
            d.gradBuf.slice(), d.prevGrad1Buf.slice(), d.prevGrad2Buf.slice(),
            d.prevDx1Buf.slice(), d.prevDx2Buf.slice(), d.contactMagBitsBuf.slice(),
            d.pinnedBuf.slice(), d.invDegBuf.slice(), d.statsBuf.slice(), d.trainFeatSlots[iterSlot].slice()
        };
        if (auto st = d.kBuildFeatures.bind(cmd, bufs, &pc, sizeof(pc), &d.arena); !st.ok()) return st;
        d.kBuildFeatures.dispatch(cmd, vGroups);
        d.ctx.barrierComputeToCompute(cmd);
    }

    // 2. Forward GNN (using master weights via recordTrainForward) and cache stage activations/argMax
    if (auto st = d.encoder.recordTrainForward(cmd, d.trainFeatSlots[iterSlot].slice(),
                                               d.trainHStageSlots[iterSlot][0].slice(), V, 0u); !st.ok()) {
        return st;
    }
    d.ctx.barrierComputeToCompute(cmd);

    for (uint32_t l = 0; l < L; ++l) {
        GraphAggPush aggPc{V, D, 1u};
        std::array<cynnl::vk::BufferSlice, 6> aggBufs = {
            d.csrRowOffsetsBuf.slice(), d.csrNeighborsBuf.slice(), d.csrWeightsBuf.slice(),
            d.trainHStageSlots[iterSlot][l].slice(),
            d.trainConcatSlots[iterSlot][l].slice(),
            d.trainArgMaxSlots[iterSlot][l].slice()
        };
        if (auto st = d.kGraphAggFwd.bind(cmd, aggBufs, &aggPc, sizeof(aggPc), &d.arena); !st.ok()) return st;
        d.kGraphAggFwd.dispatch(cmd, vGroups);
        d.ctx.barrierComputeToCompute(cmd);

        if (auto st = d.updates[l].recordTrainForward(cmd, d.trainConcatSlots[iterSlot][l].slice(),
                                                      d.updDeltaBuf.slice(), V, 0u); !st.ok()) {
            return st;
        }
        d.ctx.barrierComputeToCompute(cmd);

        VecAddPush addPc{V * D};
        std::array<cynnl::vk::BufferSlice, 3> addBufs = {
            d.trainHStageSlots[iterSlot][l].slice(), d.updDeltaBuf.slice(),
            d.trainHStageSlots[iterSlot][l + 1u].slice()
        };
        if (auto st = d.kAddFloat.bind(cmd, addBufs, &addPc, sizeof(addPc), &d.arena); !st.ok()) return st;
        d.kAddFloat.dispatch(cmd, divUp(V * D, 256u));
        d.ctx.barrierComputeToCompute(cmd);
    }

    if (auto st = d.decoder.recordTrainForward(cmd, d.trainHStageSlots[iterSlot][L].slice(),
                                               d.rawOutBuf.slice(), V, 0u); !st.ok()) {
        return st;
    }
    d.ctx.barrierComputeToCompute(cmd);

    // 3. Combine GNN step + CCD + commit X^{(k+1)}
    {
        CombineStepPush pc{V, d.gnnCfg.stepScale, 0u};
        std::array<cynnl::vk::BufferSlice, 6> bufs = {
            d.rawOutBuf.slice(), d.trainFeatSlots[iterSlot].slice(), d.gradBuf.slice(),
            d.pinnedBuf.slice(), d.statsBuf.slice(), d.dxBuf.slice()
        };
        if (auto st = d.kCombineStep.bind(cmd, bufs, &pc, sizeof(pc), &d.arena); !st.ok()) return st;
        d.kCombineStep.dispatch(cmd, vGroups);
        d.ctx.barrierComputeToCompute(cmd);
    }

    if (enableCcd) {
        CcdPush ccdPc{V, std::min(colliderCount, d.maxColliders), d.maxSelfContacts, 0.8f, 1e-4f};
        std::array<cynnl::vk::BufferSlice, 7> ccdBufs = {
            d.posBuf.slice(), d.dxBuf.slice(), d.pinnedBuf.slice(), d.collidersBuf.slice(),
            d.triBuf.slice(), d.contactsVfBuf.slice(), d.statsBuf.slice()
        };
        if (auto st = d.kCcdResetAlpha.bind(cmd, ccdBufs, &ccdPc, sizeof(ccdPc), &d.arena); !st.ok()) return st;
        d.kCcdResetAlpha.dispatch(cmd, 1u);
        d.ctx.barrierComputeToCompute(cmd);
        if (colliderCount > 0u) {
            if (auto st = d.kCcdAnalytic.bind(cmd, ccdBufs, &ccdPc, sizeof(ccdPc), &d.arena); !st.ok()) return st;
            d.kCcdAnalytic.dispatch(cmd, vGroups);
        }
        if (d.mat.enableSelfContact && !d.topo.triangles.empty()) {
            if (auto st = d.kCcdSelfVf.bind(cmd, ccdBufs, &ccdPc, sizeof(ccdPc), &d.arena); !st.ok()) return st;
            d.kCcdSelfVf.dispatch(cmd, divUp(std::min(d.maxSelfContacts, V * 8u), 256u));
        }
        d.ctx.barrierComputeToCompute(cmd);
    }

    {
        ApplyStepPush pc{V, 1.0f, 0u};
        std::array<cynnl::vk::BufferSlice, 5> bufs = {
            d.posBuf.slice(), d.dxBuf.slice(), d.pinnedBuf.slice(), d.statsBuf.slice(), d.trialXBuf.slice()
        };
        if (auto st = d.kApplyTrial.bind(cmd, bufs, &pc, sizeof(pc), &d.arena); !st.ok()) return st;
        d.kApplyTrial.dispatch(cmd, vGroups);
        d.ctx.barrierComputeToCompute(cmd);

        std::array<cynnl::vk::BufferSlice, 8> cmBufs = {
            d.posBuf.slice(), d.trialXBuf.slice(), d.gradBuf.slice(),
            d.prevGrad1Buf.slice(), d.prevGrad2Buf.slice(),
            d.prevDx1Buf.slice(), d.prevDx2Buf.slice(), d.statsBuf.slice()
        };
        if (auto st = d.kCommitStep.bind(cmd, cmBufs, &pc, sizeof(pc), &d.arena); !st.ok()) return st;
        d.kCommitStep.dispatch(cmd, vGroups);
        d.ctx.barrierComputeToCompute(cmd);
    }

    // 4. Evaluate physics energy & gradient at X^{(k+1)} and save grad to trainGradSlots[iterSlot]
    if (auto st = recordComputeEnergyAndGrad(cmd, d.posBuf.slice(), d.xTildeBuf.slice(),
                                             dt, colliderCount, true, 0u); !st.ok()) {
        return st;
    }
    VkBufferCopy cp{0u, 0u, static_cast<VkDeviceSize>(V) * sizeof(Vec3)};
    d.ctx.barrierComputeToTransfer(cmd);
    d.ctx.table().vkCmdCopyBuffer(cmd, d.gradBuf.handle(), d.trainGradSlots[iterSlot].handle(), 1u, &cp);
    d.ctx.barrierTransferToCompute(cmd);
    return Status::success();
}

Status VkNdoSession::recordTrainBackwardIteration(VkCommandBuffer cmd,
                                                  uint32_t iterSlot,
                                                  float wOverNorm,
                                                  float chainScale,
                                                  float gradScale,
                                                  bool resetAccum) {
    auto& d = *impl_;
    if (!d.trainingEnabled || iterSlot >= kMaxTrainUnrollSlots) {
        return Status::error(StatusCode::InvalidArgument, "recordTrainBackwardIteration: invalid slot or training disabled");
    }
    const uint32_t V = d.topo.vertexCount;
    const uint32_t D = d.gnnCfg.nodeDim;
    const uint32_t L = d.gnnCfg.messagePassingSteps;
    const uint32_t numMlpLayers = d.gnnCfg.hiddenLayers + 1u;

    // 1. Accumulate self-supervised physics loss gradient -> dRawOut
    {
        LossGradPush pc{V, wOverNorm, chainScale, resetAccum ? 1u : 0u};
        std::array<cynnl::vk::BufferSlice, 4> bufs = {
            d.trainGradSlots[iterSlot].slice(), d.pinnedBuf.slice(),
            d.trainDLdXBuf.slice(), d.trainDRawOutBuf.slice()
        };
        if (auto st = d.kAccumLossGrad.bind(cmd, bufs, &pc, sizeof(pc), &d.arena); !st.ok()) return st;
        d.kAccumLossGrad.dispatch(cmd, divUp(V, 256u));
        d.ctx.barrierComputeToCompute(cmd);
    }

    // 2. NodeDecoder: exact dL/dH via computeMlpInputGrad (pre-update weights) + CyNNL Split Forward/Backward
    {
        MlpInGradPush pc{V, numMlpLayers, D, kNodeOutputDim, 0.01f, 1.0f, 10.0f};
        std::array<cynnl::vk::BufferSlice, 5> bufs = {
            d.decoder.mlpLayerDescsBuffer(),
            d.decoder.mlpFloatParamsBuffer(/*useEma=*/false),
            d.trainHStageSlots[iterSlot][L].slice(),
            d.trainDRawOutBuf.slice(),
            d.trainDHBuf.slice()
        };
        if (auto st = d.kMlpInputGrad.bind(cmd, bufs, &pc, sizeof(pc), &d.arena); !st.ok()) return st;
        d.kMlpInputGrad.dispatch(cmd, divUp(V, 128u));
        d.ctx.barrierComputeToCompute(cmd);

        // Refresh CyNNL forward cache for this iterSlot, then run CyNNL Split Backward!
        if (auto st = d.decoder.recordTrainForward(cmd, d.trainHStageSlots[iterSlot][L].slice(),
                                                   d.rawOutBuf.slice(), V, 0u); !st.ok()) return st;
        if (auto st = d.decoder.recordTrainBackward(cmd, d.trainHStageSlots[iterSlot][L].slice(),
                                                    d.trainDRawOutBuf.slice(), V, 0u, gradScale); !st.ok()) return st;
        d.ctx.barrierComputeToCompute(cmd);
    }

    // 3. Message Passing Stages backward (l = L-1 .. 0)
    for (int l = static_cast<int>(L) - 1; l >= 0; --l) {
        const uint32_t ul = static_cast<uint32_t>(l);
        // 3a. Exact dL/dConcat through NodeUpdate[ul]
        {
            MlpInGradPush pc{V, numMlpLayers, D * 2u, D, 0.01f, 1.0f, 10.0f};
            std::array<cynnl::vk::BufferSlice, 5> bufs = {
                d.updates[ul].mlpLayerDescsBuffer(),
                d.updates[ul].mlpFloatParamsBuffer(/*useEma=*/false),
                d.trainConcatSlots[iterSlot][ul].slice(),
                d.trainDHBuf.slice(),
                d.trainDConcatBuf.slice()
            };
            if (auto st = d.kMlpInputGrad.bind(cmd, bufs, &pc, sizeof(pc), &d.arena); !st.ok()) return st;
            d.kMlpInputGrad.dispatch(cmd, divUp(V, 128u));
            d.ctx.barrierComputeToCompute(cmd);
        }

        // 3b. CyNNL 0.4.0 Split Forward + Backward on NodeUpdate[ul]
        if (auto st = d.updates[ul].recordTrainForward(cmd, d.trainConcatSlots[iterSlot][ul].slice(),
                                                       d.updDeltaBuf.slice(), V, 0u); !st.ok()) return st;
        if (auto st = d.updates[ul].recordTrainBackward(cmd, d.trainConcatSlots[iterSlot][ul].slice(),
                                                        d.trainDHBuf.slice(), V, 0u, gradScale); !st.ok()) return st;
        d.ctx.barrierComputeToCompute(cmd);

        // 3c. GraphNeighborAggregate Backward (exact adjoint -> atomic scatter into trainDHBitsBuf)
        {
            GraphAggPush aggPc{V, D, 0u};
            std::array<cynnl::vk::BufferSlice, 6> aggBufs = {
                d.csrRowOffsetsBuf.slice(), d.csrNeighborsBuf.slice(), d.csrWeightsBuf.slice(),
                d.trainDConcatBuf.slice(), d.trainArgMaxSlots[iterSlot][ul].slice(), d.trainDHBitsBuf.slice()
            };
            if (auto st = d.kGraphAggBwdZero.bind(cmd, aggBufs, &aggPc, sizeof(aggPc), &d.arena); !st.ok()) return st;
            d.kGraphAggBwdZero.dispatch(cmd, divUp(V, 256u));
            d.ctx.barrierComputeToCompute(cmd);

            if (auto st = d.kGraphAggBwdScatter.bind(cmd, aggBufs, &aggPc, sizeof(aggPc), &d.arena); !st.ok()) return st;
            d.kGraphAggBwdScatter.dispatch(cmd, divUp(V, 256u));
            d.ctx.barrierComputeToCompute(cmd);
        }

        // 3d. Residual add: dH += dH_from_agg
        {
            VecAddPush addPc{V * D};
            std::array<cynnl::vk::BufferSlice, 2> addBufs = {d.trainDHBuf.slice(), d.trainDHBitsBuf.slice()};
            if (auto st = d.kAddBitsToFloat.bind(cmd, addBufs, &addPc, sizeof(addPc), &d.arena); !st.ok()) return st;
            d.kAddBitsToFloat.dispatch(cmd, divUp(V * D, 256u));
            d.ctx.barrierComputeToCompute(cmd);
        }
    }

    // 4. NodeEncoder: CyNNL 0.4.0 Split Forward + Backward
    if (auto st = d.encoder.recordTrainForward(cmd, d.trainFeatSlots[iterSlot].slice(),
                                               d.trainHStageSlots[iterSlot][0].slice(), V, 0u); !st.ok()) return st;
    if (auto st = d.encoder.recordTrainBackward(cmd, d.trainFeatSlots[iterSlot].slice(),
                                                d.trainDHBuf.slice(), V, 0u, gradScale); !st.ok()) return st;
    d.ctx.barrierComputeToCompute(cmd);
    return Status::success();
}

cynnl::vk::BufferSlice VkNdoSession::positionsBuffer() const noexcept { return impl_->posBuf.slice(); }
cynnl::vk::BufferSlice VkNdoSession::velocitiesBuffer() const noexcept { return impl_->velBuf.slice(); }
cynnl::vk::BufferSlice VkNdoSession::normalsBuffer() const noexcept { return impl_->normalsBuf.slice(); }
cynnl::vk::BufferSlice VkNdoSession::xTildeBuffer() const noexcept { return impl_->xTildeBuf.slice(); }
cynnl::vk::BufferSlice VkNdoSession::gradBuffer() const noexcept { return impl_->gradBuf.slice(); }
cynnl::vk::BufferSlice VkNdoSession::featuresBuffer() const noexcept { return impl_->featuresBuf.slice(); }
cynnl::vk::BufferSlice VkNdoSession::rawOutBuffer() const noexcept { return impl_->rawOutBuf.slice(); }
cynnl::vk::BufferSlice VkNdoSession::statsBuffer() const noexcept { return impl_->statsBuf.slice(); }

const DeformableTopology& VkNdoSession::topology() const noexcept { return impl_->topo; }
const PhysicsMaterial& VkNdoSession::material() const noexcept { return impl_->mat; }
const GnnConfig& VkNdoSession::gnnConfig() const noexcept { return impl_->gnnCfg; }
cynnl::ExecutionBackend VkNdoSession::activeInferBackend() const noexcept { return impl_->encoder.activeInferBackend(); }
cynnl::ExecutionBackend VkNdoSession::activeTrainBackend() const noexcept { return impl_->encoder.activeTrainBackend(); }
bool VkNdoSession::isInlineCoopVecActive() const noexcept { return impl_->inlineCoopVecReady; }
bool VkNdoSession::isInlineFp16Active() const noexcept { return impl_->inlineFp16Ready; }

uint64_t VkNdoSession::allocatedDeviceMemoryBytes() const noexcept {
    uint64_t total = impl_->ownDeviceBytes + impl_->encoder.allocatedDeviceMemoryBytes() +
                     impl_->decoder.allocatedDeviceMemoryBytes();
    for (const auto& u : impl_->updates) {
        total += u.allocatedDeviceMemoryBytes();
    }
    return total;
}

} // namespace cyndo::vk
