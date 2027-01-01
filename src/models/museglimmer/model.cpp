// src/models/museglimmer/model.cpp - loads the pack's matrices as stored and widens BF16 norms to fp32.
// Session storage and optional device staging use the budget from load_plan.cpp.
#include "models/museglimmer/model.hpp"

#include "models/museglimmer/drafter.hpp"
#include "models/museglimmer/exl3_placement.hpp"
#include "models/museglimmer/places.hpp"
#include "models/museglimmer/prompt.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace basalt::models::museglimmer {
namespace {

constexpr int kTypeQ2_0 = 42;
}  // namespace

void pool_cells(const Geometry& g, KvType kv, std::vector<uint64_t>& full, std::vector<uint64_t>& ring, int64_t& ring_cap, int l0, int l1) {
    full.clear();
    ring.clear();
    ring_cap = ring_cells(g);
    for (int l = l0; l < (l1 < 0 ? g.n_layers : l1); ++l) {
        std::vector<uint64_t>& to = g.swa[(size_t) l] ? ring : full;
        to.push_back(cell_bytes(g, kv, g.swa[(size_t) l]));
        to.push_back(cell_bytes(g, kv, g.swa[(size_t) l]));
    }
}

namespace {
uint64_t logits_bytes(const Geometry& g, int rows) { return (uint64_t) rows * g.n_vocab * 4 + 1024; }
uint64_t ring_stride(const DraftGeometry& d) { return ((uint64_t) draft_ring_cells(d) * d.n_kv * d.hd * 2 + 255) & ~(uint64_t) 255; }
}  // namespace

uint64_t pool_fixed_bytes(const Geometry& g, bool drafter, int rows) {
    return logits_bytes(g, rows) + (drafter && g.draft.layers > 0 ? 2 * (uint64_t) g.draft.layers * ring_stride(g.draft) : 0);
}

void pool_draft_rings(const Geometry& g, int rows, uint8_t* at, std::vector<uint16_t*>& dk, std::vector<uint16_t*>& dv) {
    const uint64_t st = ring_stride(g.draft);
    uint8_t* p = at + logits_bytes(g, rows);
    dk.assign((size_t) g.draft.layers, nullptr);
    dv.assign((size_t) g.draft.layers, nullptr);
    for (int l = 0; l < g.draft.layers; ++l) {
        dk[(size_t) l] = (uint16_t*) (p + 2 * (uint64_t) l * st);
        dv[(size_t) l] = (uint16_t*) (p + (2 * (uint64_t) l + 1) * st);
    }
}

void window_workspace(const Geometry& g, size_t& partial, size_t& tickets, bool mx8) {
    namespace wg = basalt::kernels::wgemm;
    partial = tickets = 0;
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;
    if (g.native) {
        const int64_t widest = std::max({E, qd, (int64_t) g.n_ff, (int64_t) g.draft.n_ff});
        // The EXL3 decode path also supports wider prompt-lookup windows.
        // lay_shared adjusts this per-row requirement for the active window.
        partial = g.exl3 ? exl3_work_floats(g, kRows) : size_t(kRows) * 4 * widest;
        if (g.draft.layers == 0) return;
    }
    wg::Call c[6];
    for (wg::Call& x : c) x.fmt = wg::Format::Nvfp4;
    c[0].K = E, c[0].m[0].rows = 2 * qd + 2 * kd;                               // the stacked attention projections
    c[1].K = qd, c[1].m[0].rows = E;                                            // the output projection
    c[2].K = E, c[2].m[0].rows = c[2].m[1].rows = g.n_ff, c[2].n = 2, c[2].epi = wg::Epilogue::SwiGLU;   // gate and up
    c[3].K = g.n_ff, c[3].m[0].rows = E;                                        // down
    c[4].K = E, c[4].m[0].rows = g.vocab_rows();                                // the head
    if (g.adapter_rank > 0) c[5].K = E, c[5].m[0].rows = g.n_ff;                // gate or up alone, before an adapter's step
    size_t p = 0, t = 0;
    if (!mx8 && !g.exl3) {   // the text products that use window_gemm
        for (const wg::Call& x : c) {
            if (x.K == 0) continue;
            wg::workspace_need(x, p, t);
            partial = std::max(partial, p);
            tickets = std::max(tickets, t);
        }
    }
    const DraftGeometry& d = g.draft;
    if (d.layers == 0) return;
    // the drafter's products (drafter.cpp): a tap's block of fc, q k v, o, gate and up, down, k v of the context, the
    // convolutions' kernel projections and the selector's (BF16)
    const int64_t dq = (int64_t) d.n_head * d.hd, dk = (int64_t) d.n_kv * d.hd;
    wg::Call dc[7];
    for (wg::Call& x : dc) x.fmt = wg::Format::Nvfp4;
    dc[0].K = E, dc[0].m[0].rows = E;
    dc[1].K = E, dc[1].m[0].rows = dq, dc[1].m[1].rows = dc[1].m[2].rows = dk, dc[1].n = 3;
    dc[2].K = dq, dc[2].m[0].rows = E;
    dc[3].K = E, dc[3].m[0].rows = dc[3].m[1].rows = d.n_ff, dc[3].n = 2, dc[3].epi = wg::Epilogue::SwiGLU;
    dc[4].K = d.n_ff, dc[4].m[0].rows = E;
    dc[5].fmt = wg::Format::Bf16, dc[5].K = E, dc[5].m[0].rows = 4 * E / d.conv_group;
    dc[6].fmt = wg::Format::Bf16, dc[6].K = E, dc[6].m[0].rows = d.rank;
    for (const wg::Call& x : dc) {
        if (g.exl3 && x.fmt != wg::Format::Bf16) continue;
        wg::workspace_need(x, p, t);
        partial = std::max(partial, p);
        tickets = std::max(tickets, t);
    }
}

MuseGlimmerModel::MuseGlimmerModel() = default;

MuseGlimmerModel::~MuseGlimmerModel() {
    for (auto& stage : token_stages_) {
        if (stage.copied) cudaEventDestroy(stage.copied);
    }
    if (weight_stream_) cudaStreamDestroy(weight_stream_);
    for (auto event : weight_ready_) if (event) cudaEventDestroy(event);
    for (auto event : weight_free_) if (event) cudaEventDestroy(event);
    for (cudaStream_t s : clear_streams_)
        if (s) cudaStreamDestroy(s);
    release_dev_from(0);
    for (void* p : host_bufs_) cudaFreeHost(p);
    if (fd_ >= 0) platform::close_fd(fd_);
}

void MuseGlimmerModel::release_dev_from(size_t mark) {
    for (size_t i = dev_.size(); i > mark; --i) {
        const auto& [d, p] = dev_[i - 1];
        const core::OnDevice on(d);
        cudaFree(p);
    }
    if (mark < dev_.size()) dev_.resize(mark);
    load_dev_ = device_;
}

void* MuseGlimmerModel::device_buf(uint64_t bytes) {
    const core::OnDevice on(load_dev_);
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
    dev_.push_back({load_dev_, p});
    return p;
}

// A norm's BF16 weights as the fp32 factors the kernels read: 1 + w for a layer's centered norms, w for the final one.
float* MuseGlimmerModel::norm(const std::string& name, bool centered, std::string& err) {
    const int64_t E = pack_.geo.n_embd;
    const TensorRef* t = pack_.find(name);
    if (pack_.geo.native) {
        if (!t || t->type != kTypeF32 || t->bytes != (uint64_t) E * 4) {
            err = name + " must contain folded F32 norm factors";
            return nullptr;
        }
        std::vector<float> factors((size_t) E);
        float* p = (float*) device_buf(t->bytes);
        if (!p || !platform::pread_all(fd_, factors.data(), t->bytes, t->offset) ||
            core::device_copy(p, factors.data(), t->bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "cannot load " + name;
            return nullptr;
        }
        return p;
    }
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) E * 2) {
        err = name + (t ? " is not BF16 [n_embd]" : " is missing");
        return nullptr;
    }
    std::vector<uint16_t> raw((size_t) E);
    if (!platform::pread_all(fd_, raw.data(), t->bytes, t->offset)) {
        err = "cannot read " + name;
        return nullptr;
    }
    std::vector<float> f((size_t) E);
    for (int64_t i = 0; i < E; ++i) {
        uint32_t u = (uint32_t) raw[(size_t) i] << 16;
        float w;
        std::memcpy(&w, &u, 4);
        f[(size_t) i] = centered ? 1.0f + w : w;
    }
    float* p = (float*) device_buf((uint64_t) E * 4);
    if (!p || core::device_copy(p, f.data(), f.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    return p;
}

float* MuseGlimmerModel::small_f32(const std::string& name, core::LoadPlan& reads, int file, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeF32 || t->bytes != 4) {
        err = name + (t ? " is not one F32" : " is missing");
        return nullptr;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = load_dev_;
    reads.add(it);
    return static_cast<float*>(p);
}

// The loader writes the host address of a mapped table. The row kernel reads its device alias.
const uint8_t* MuseGlimmerModel::matrix_data(const TensorRef& t, core::LoadPlan& reads, int file, bool host, std::string& err) {
    core::LoadItem it;
    it.file = file;
    it.off = t.offset;
    it.bytes = t.bytes;
    void* dp = nullptr;
    if (host) {
        void* hp = nullptr;
        if (cudaHostAlloc(&hp, t.bytes, cudaHostAllocMapped) != cudaSuccess || !hp) {
            err = "out of pinned host memory loading " + t.name;
            return nullptr;
        }
        if (cudaHostGetDevicePointer(&dp, hp, 0) != cudaSuccess || !dp) {
            cudaFreeHost(hp);
            err = "cannot map pinned host memory for " + t.name;
            return nullptr;
        }
        host_bufs_.push_back(hp);
        it.host = static_cast<uint8_t*>(hp);
        if (t.name == "token_embd.weight") host_embedding_bytes_ += t.bytes;
        else host_weight_bytes_ += t.bytes;
    } else {
        if (pack_.geo.exl3 && in_projection_slab(t)) {
            const uint64_t aligned = projection_bytes(t);
            if (!projection_slab_ || aligned > slab_remaining_) {
                err = "invalid EXL3 slab extent for " + t.name;
                return nullptr;
            }
            dp = projection_slab_;
            projection_slab_ += aligned;
            slab_remaining_ -= aligned;
        } else dp = device_buf(t.bytes);
        if (!dp) {
            err = "out of device memory loading " + t.name;
            return nullptr;
        }
        it.dev = dp;
        it.device = load_dev_;
        weight_bytes_ += t.bytes;
    }
    reads.add(it);
    return static_cast<const uint8_t*>(dp);
}

bool MuseGlimmerModel::mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m,
                           std::string& err, bool host) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    const TensorRef* t = pack_.find(name + ".weight");
    // A GGUF base can carry the release drafter's NVFP4 planes and per-tensor scales.
    const bool draft = name.starts_with("dflash.");
    if (pack_.geo.exl3) {
        if (!t || !exl3_type(t->type) || K % 128 || (rows % 128 && name != "output") ||
            t->bytes != exl3_bytes(t->type, (int) K, (int) rows) ||
            t->shape.size() != 2 || t->shape[0] != (uint64_t) K || t->shape[1] != (uint64_t) rows) {
            err = "invalid dense EXL3 matrix " + name;
            return false;
        }
    } else if (pack_.geo.native && !(draft && t && t->type == kTypeNvfp4Planes)) {
        namespace bk = basalt::kernels;
        const int ty = t ? t->type : -1;
        const bool embed = name == "token_embd";
        if (ty == 40) {
            const auto* s = pack_.find(name + ".scale");
            if (embed || !s || s->type != kTypeF32 || s->bytes != sizeof(float) ||
                !platform::pread_all(fd_, &m.gguf_scale, sizeof(float), s->offset) ||
                !std::isfinite(m.gguf_scale) || m.gguf_scale <= 0) {
                err = "unsupported NVFP4 embedding or invalid scale for " + name;
                return false;
            }
        }
        const bool ok = draft ? (ty == 2 || ty == 8 || ty == 12 || ty == 13 || ty == 14 || ty == kTypeBF16)
                              : ((ty >= 6 && ty <= 8) || (ty >= 10 && ty <= 14) || (ty >= 16 && ty <= 23) ||
                                 ty == 29 || ty == kTypeBF16 || ty == 40 || ty == kTypeQ2_0);
        const uint64_t rb = ty == 2 ? bk::native_mmvq_weight_bytes(ty, (int) K, 1) : bk::iq_row_bytes(ty, K);
        if (!ok || K <= 0 || K % 256 || rows <= 0 || !rb || t->bytes != rb * rows || t->shape.size() != 2 ||
            t->shape[0] != (uint64_t) K || t->shape[1] != (uint64_t) rows ||
            (!draft && !embed && name != "output" && ty != kTypeBF16 && !prefill::mmq::fits(ty, rows))) {
            err = "missing, invalid or unsupported GGUF matrix " + name;
            return false;
        }
    } else if (!t || t->type != kTypeNvfp4Planes || t->bytes != (uint64_t) nvfp4p::bytes(rows, K) || t->shape.size() != 2 ||
        (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows || !nvfp4p::fits(rows, K)) {
        err = name + ".weight" + (t ? " is not NVFP4_PLANES [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    host = host || mapped_.count(t->name);
    m.w = matrix_data(*t, reads, file, host, err);
    if (!m.w) return false;
    m.rows = rows;
    m.K = K;
    m.type = t->type;
    if (host && pack_.geo.native) mapped_copies_.push_back({&m, host_bufs_.back(), t->bytes});
    if (m.exl3())
        reorder_.push_back({m.w, host ? host_bufs_.back() : nullptr, t->type, (int) K, (int) rows});
    if (m.native()) return true;
    m.scale = small_f32(name + ".scale", reads, file, err);
    return m.scale != nullptr;
}

// An 8-bit pack's matrix: its MXFP8 blocks as stored, one read; no tensor scale.
bool MuseGlimmerModel::mx8_mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m,
                               std::string& err, bool host) {
    const TensorRef* t = pack_.find(name + ".weight");
    if (!t || t->type != kTypeMxfp8 || K % 128 || rows % 16 || t->bytes != mx8_bytes(rows, K) || t->shape.size() != 2 ||
        (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows) {
        err = name + ".weight" + (t ? " is not MXFP8 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    m.w = matrix_data(*t, reads, file, host, err);
    if (!m.w) return false;
    m.scale = nullptr;
    m.rows = rows;
    m.K = K;
    return true;
}

bool MuseGlimmerModel::proj_mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file,
                                Mat& nv, StqMat& stq, std::string& err) {
    const TensorRef* t = pack_.find(name + ".weight");
    int rate_n = 0;
    if (t && stq_pair_type(t->type, rate_n)) {
        if (t->section != "stq" || t->shape.size() != 2 || (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows ||
            t->bytes != stq_pair_blob_bytes(rows, K, rate_n)) {
            err = name + ".weight: malformed STQ_PAIR1 tensor";
            return false;
        }
        void* p = device_buf(t->bytes);
        if (!p) {
            err = "out of device memory loading " + name;
            return false;
        }
        return proj_mat_into_dev(name, rows, K, reads, file, p, t->bytes, nv, stq, err);
    }
    return mat(name, rows, K, reads, file, nv, err);
}

uint64_t shared_bytes(const Geometry& g, int64_t context, KvType kv, int sessions, bool drafter, bool has_stq, bool mx8,
                      int rows, bool kv_host_vmm, int kv_stage_slots, bool text_split, bool split) {
    Pack p;
    p.geo = g;
    p.has_stq = has_stq;
    p.mx8 = mx8;
    // Beside them: kernel modules, cuBLAS, stream resources, and with several slots what the others hold before their first
    // cells (logits, rings, window graphs), which no plan counts. A lone session on one card used under 64 MiB of it at 256K
    // tokens with a 4096-token picture.
    const uint64_t uncounted = (sessions > 1 || split ? 256 : 96) * kMiB;
    return attach_bytes(p, context, kv, sessions, drafter, rows, kv_host_vmm, kv_stage_slots, text_split, split) + uncounted;
}

bool MuseGlimmerModel::mat_into_dev(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, void* dev_dst,
                                    Mat& m, std::string& err) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    const TensorRef* t = pack_.find(name + ".weight");
    if (!t || t->type != kTypeNvfp4Planes || t->bytes != (uint64_t) nvfp4p::bytes(rows, K) || t->shape.size() != 2 ||
        (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows || !nvfp4p::fits(rows, K)) {
        err = name + ".weight" + (t ? " is not NVFP4_PLANES [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = dev_dst;
    it.device = load_dev_;
    reads.add(it);
    m.w = static_cast<const uint8_t*>(dev_dst);
    m.rows = rows;
    m.K = K;
    weight_bytes_ += t->bytes;
    m.scale = small_f32(name + ".scale", reads, file, err);
    return m.scale != nullptr;
}

bool MuseGlimmerModel::proj_mat_into_dev(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file,
                                         void* dev_dst, uint64_t dst_cap, Mat& nv, StqMat& stq, std::string& err) {
    const TensorRef* t = pack_.find(name + ".weight");
    int rate_n = 0;
    if (t && stq_pair_type(t->type, rate_n)) {
        if (t->section != "stq" || t->shape.size() != 2 || (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows ||
            t->bytes != stq_pair_blob_bytes(rows, K, rate_n) || t->bytes > dst_cap) {
            err = name + ".weight: malformed STQ_PAIR1 tensor";
            return false;
        }
        core::LoadItem it;
        it.file = file, it.off = t->offset, it.bytes = t->bytes, it.dev = dev_dst, it.device = load_dev_;
        reads.add(it);
        stq.blob = static_cast<const uint8_t*>(dev_dst);
        stq.rows = rows, stq.K = K, stq.rate_n = rate_n;
        stq.window = basalt::kernels::cpu::stq_pair_window(t->type), stq.bytes = t->bytes;
        weight_bytes_ += t->bytes;
        return true;
    }
    if (!t || t->bytes > dst_cap) { err = name + ".weight: slab capacity mismatch"; return false; }
    return mat_into_dev(name, rows, K, reads, file, dev_dst, nv, err);
}

// On a tight card, replace a few large transfers with small regular
// copies. Plan against the actual free memory after the session is ready.
model::Result MuseGlimmerModel::stage_prefixes(uint64_t keep, bool& pressure) {
    const uint64_t room = pool_room();
    if (room <= keep) {
        pressure = true;
        return {};
    }
    std::vector<Exl3Transfer> pieces;
    for (const auto& c : mapped_copies_) {
        const auto down = [&](const LayerWeights& layer) { return &layer.down == c.mat; };
        const Mat& m = *c.mat;
        if (!m.exl3() || m.K <= 0 || m.rows <= 0 || m.rows % 32 ||
            !std::any_of(layers_.begin(), layers_.end(), down)) return {};
        pieces.push_back({c.bytes, uint64_t(2) * m.K * (m.type - 160), uint64_t(m.rows / 32)});
    }
    const Exl3Layout plan = exl3_layout(pieces, room - keep);
    if (!plan.slot) return {};
    const size_t mark = dev_.size();
    auto* buf = static_cast<uint8_t*>(device_buf(plan.bytes));
    if (!buf) {
        (void) cudaGetLastError();
        pressure = true;
        return {};
    }
    if (pool_room() < keep) {
        pressure = true;
        release_dev_from(mark);
        return {};
    }
    // Keep ownership of the optional slab private until the last upload
    // and host allocation have finished. The driver may revise its budget
    // during the copies. A compacted host tensor can still be restored
    // from its original prefix and the exact device suffix.
    auto* const slots = buf;
    buf += plan.slot * Exl3Layout::slots;
    std::vector<uint8_t> compact(pieces.size());
    const auto resize = [&](size_t i, bool restore) -> model::Result {
        auto& c = mapped_copies_[i];
        const uint64_t prefix = pieces[i].prefix(plan.slot);
        const uint64_t retained = c.bytes - prefix;
        auto slot = std::find(host_bufs_.begin(), host_bufs_.end(), c.host);
        if (slot == host_bufs_.end()) return {model::Status::Error, "museglimmer: missing EXL3 host projection"};
        void *next = nullptr, *alias = nullptr;
        if (cudaHostAlloc(&next, restore ? c.bytes : prefix, cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer(&alias, next, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            if (next) cudaFreeHost(next);
            // Keeping a full prefix allocation is harmless. Recovery needs the entire tensor.
            if (!restore) return {};
            return {model::Status::Error, "museglimmer: cannot restore a mapped EXL3 projection"};
        }
        std::memcpy(next, c.host, prefix);
        if (restore && core::device_copy(static_cast<uint8_t*>(next) + prefix, c.mat->resident.data, retained,
                                         cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaFreeHost(next);
            return {model::Status::Error, "museglimmer: cannot recover an EXL3 suffix"};
        }
        if (cudaFreeHost(*slot) != cudaSuccess) {
            cudaFreeHost(next);
            return {model::Status::Error, "museglimmer: cannot release an EXL3 host projection"};
        }
        *slot = next;
        c.host = next;
        c.mat->w = static_cast<const uint8_t*>(alias);
        compact[i] = !restore;
        if (restore) host_weight_bytes_ += retained;
        else host_weight_bytes_ -= retained;
        return {};
    };

    for (size_t i = 0; i < pieces.size(); ++i) {
        auto& c = mapped_copies_[i];
        const uint64_t prefix = pieces[i].prefix(plan.slot);
        const uint64_t retained = c.bytes - prefix;
        const auto* src = static_cast<const uint8_t*>(c.host) + prefix;
        if (core::device_copy(buf, src, retained, cudaMemcpyHostToDevice) != cudaSuccess)
            return {model::Status::Error, "museglimmer: cannot cache an EXL3 suffix"};
        c.mat->resident = {buf, int(prefix / pieces[i].pair * 32)};
        buf += retained;

        if (const auto result = resize(i, false); !result.ok()) return result;
    }
    if (pool_room() < keep) {
        for (size_t i = 0; i < pieces.size(); ++i) {
            if (compact[i]) {
                if (const auto result = resize(i, true); !result.ok()) return result;
            }
            mapped_copies_[i].mat->resident = {};
        }
        pressure = true;
        release_dev_from(mark);
        basalt::log::warn("basalt museglimmer", "released optional EXL3 suffixes to preserve KV room");
        return {};
    }
    static_assert(sizeof(transfer_slots_) / sizeof(transfer_slots_[0]) == Exl3Layout::slots);
    for (int i = 0; i < Exl3Layout::slots; ++i) transfer_slots_[i] = slots + i * plan.slot;
    upload_slots_ = Exl3Layout::slots;
    return {};
}

model::Result MuseGlimmerModel::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    const int cards = cut_.cards();
    if (!reorder_.empty()) {
        const auto size = [](const Exl3Reorder& r) {
            return uint64_t(r.k) * exl3_padded(r.rows) * (r.type - 160) / 16;
        };
        uint64_t bytes = 0;
        for (const auto& r : reorder_) {
            const uint64_t stripe = uint64_t(r.k / 16) * (exl3_padded(r.rows) / 32) * 8;
            bytes = std::max(bytes, std::max(stripe, std::min<uint64_t>(size(r), 32 * kMiB)));
        }
        const size_t mark = dev_.size();
        void* block = device_buf(bytes);
        if (!block) return {model::Status::Error, "museglimmer: cannot allocate EXL3 tile scratch"};
        for (const auto& r : reorder_) {
            if (size(r) > bytes) {
                exl3_reorder_bounded(r.type, const_cast<uint8_t*>(r.src), r.k, r.rows, block, bytes, nullptr);
                if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(nullptr) != cudaSuccess)
                    return {model::Status::Error, "museglimmer: EXL3 stripe transpose failed"};
                continue;
            }
            exl3_pair_tiles(r.type, r.src, block, r.k, r.rows, nullptr);
            void* dst = r.host ? r.host : const_cast<uint8_t*>(r.src);
            if (cudaGetLastError() != cudaSuccess ||
                cudaMemcpy(dst, block, size(r), r.host ? cudaMemcpyDeviceToHost : cudaMemcpyDeviceToDevice) != cudaSuccess)
                return {model::Status::Error, "museglimmer: EXL3 tile transpose failed"};
        }
        release_dev_from(mark);
        reorder_.clear();
    }
    const bool cache = cards == 1 && geo().native && req.sessions <= 1 && !mapped_copies_.empty();
    if (cache && mapped_copies_.front().mat == &embd_)
        std::rotate(mapped_copies_.begin(), mapped_copies_.begin() + 1, mapped_copies_.end());
    clear_streams_.assign((size_t) cards, nullptr);
    for (int c = 0; c < cards; ++c) {
        const core::OnDevice on(device_of(c));
        int lo = 0, hi = 0;
        cudaDeviceGetStreamPriorityRange(&lo, &hi);
        if (cudaStreamCreateWithPriority(&clear_streams_[(size_t) c], cudaStreamNonBlocking, hi) != cudaSuccess)
            return {model::Status::Error, "museglimmer: cannot create a stream"};
    }
    // what one conversation of the whole context maps on card c, its window graphs counted
    const auto one_conv = [&](int c) { return floor_shapes_[(size_t) c].plan.conv(ctx_) + kSessionGraphs; };
    for (int i = 0; i < std::max(req.sessions, 1); ++i) {
        // a slot costs only its own small buffers idle: slots past the first are made while every card's pool keeps one
        // conversation of the whole context
        bool short_of = false;
        for (int c = 0; c < cards && i > 0; ++c) {
            const core::OnDevice on(device_of(c));
            short_of |= pool_room(c) < one_conv(c) + (c == 0 ? kSessionOwn : 0) + floor_extras_[(size_t) c];
        }
        if (short_of) {
            basalt::log::info("basalt museglimmer", "%d slots of %d: the next would leave the KV pool short of one conversation of the "
                              "whole context", i, req.sessions);
            break;
        }
        std::string err;
        auto s = make_session(*this, err);
        if (!s) return {model::Status::Error, "museglimmer: " + err};
        sessions.push_back(std::move(s));
    }
    for (auto& s : sessions)
        if (model::Result r = s->prepare(); !r.ok()) return r;
    if (cache) {
        // beside a drafter, what plan() leaves for the allocations nobody counts (shared_bytes) stays free too
        const uint64_t uncounted = has_drafter() && !geo().exl3 ? 256 * kMiB : 0;
        const uint64_t keep = one_conv(0) + floor_extras_[0] + uncounted;
        void* transfer = nullptr;
        // A budget change during optional staging can be transient. Do not
        // immediately spend the returned memory promoting whole matrices.
        bool pressure = false;
        if (geo().exl3 && mapped_copies_.size() >= 6) {
            if (const auto r = stage_prefixes(keep, pressure); !r.ok()) return r;
            transfer = transfer_slots_[0];
        }
        const bool partial = transfer != nullptr;
        if (geo().exl3 && !partial) {
            // Promote the most closely spaced copies first, keeping the
            // remaining staged projections well separated even when the
            // available cache varies. Also prefer a resident first layer.
            const auto index_of = [&](const VisionCopy& c) {
                for (int i = 0; i < (int) layers_.size(); ++i)
                    if (&layers_[i].down == c.mat) return i;
                return -1;
            };
            std::vector<int> active;
            for (const auto& c : mapped_copies_) active.push_back(index_of(c));
            for (size_t h = 0; h < active.size(); ++h) {
                int best = 0;
                size_t at = h;
                for (size_t i = h; i < active.size(); ++i) {
                    const int layer = active[i];
                    int left = -1, right = (int) layers_.size() + 1;
                    for (size_t j = h; j < active.size(); ++j) {
                        if (active[j] < layer) left = std::max(left, active[j]);
                        if (active[j] > layer) right = std::min(right, active[j]);
                    }
                    const int cost = layer < 0 ? -1 : (layer - left) * (right - layer);
                    if (i == h || cost < best) best = cost, at = i;
                }
                std::swap(active[h], active[at]);
                std::swap(mapped_copies_[h], mapped_copies_[at]);
            }
            uint64_t bytes = 0;
            for (const auto& c : mapped_copies_) bytes = std::max(bytes, c.bytes);
            const size_t first_slot = dev_.size();
            const auto need = core::cuda_malloc_bytes(bytes);
            for (auto& slot : transfer_slots_) {
                if (!bytes || pool_room() <= keep + need + (pressure ? need : 0)) break;
                slot = device_buf(bytes);
                if (!slot) { (void) cudaGetLastError(); pressure = true; break; }
                ++upload_slots_;
            }
            if (upload_slots_ && pool_room() < keep) {
                release_dev_from(first_slot);
                for (auto& slot : transfer_slots_) slot = nullptr;
                upload_slots_ = 0;
                pressure = true;
            }
            transfer = transfer_slots_[0];
        }
        uint64_t room = pool_room(), remaining = 0, cached = 0;
        size_t count = 0;
        struct ExtraCached {
            Mat* mat;
            const uint8_t* device_alias;
            void* dst;
            uint64_t bytes;
        };
        std::vector<ExtraCached> extra_cached;
        for (const auto& c : mapped_copies_) {
            if (c.mat->resident.data) {
                const uint64_t prefix = c.mat->resident.prefix_bytes(c.mat->type, c.mat->K);
                cached += c.bytes - prefix;
                remaining += prefix;
                ++count;
                continue;
            }
            if (!pressure && room >= keep && core::cuda_malloc_bytes(c.bytes) <= room - keep) {
                auto* dst = static_cast<uint8_t*>(device_buf(c.bytes));
                if (dst) {
                    room = pool_room();
                    if (room >= keep) {
                        if (core::device_copy(dst, c.host, c.bytes, cudaMemcpyHostToDevice) != cudaSuccess)
                            return {model::Status::Error, "museglimmer: cannot cache a mapped weight"};
                        extra_cached.push_back({c.mat, c.mat->w, dst, c.bytes});
                        c.mat->w = dst;
                        cached += c.bytes;
                        room = pool_room();
                        continue;
                    }
                    cudaFree(dst);
                    dev_.pop_back();
                } else {
                    cudaGetLastError();
                }
                room = pool_room();
            }
            remaining += c.bytes;
            ++count;
        }
        // Roll back optional cached matrices if allocator rounding or driver allocation drift
        // left pool_room() below what one full-context conversation needs.
        size_t evicted = 0;
        while (!extra_cached.empty() && pool_room(0) < keep && !dev_.empty() && dev_.back().second == extra_cached.back().dst) {
            const ExtraCached back = extra_cached.back();
            extra_cached.pop_back();
            back.mat->w = back.device_alias;
            cudaFree(back.dst);
            dev_.pop_back();
            cached -= back.bytes;
            remaining += back.bytes;
            ++count;
            ++evicted;
        }
        if (transfer) {
            if (cudaStreamCreateWithFlags(&weight_stream_, cudaStreamNonBlocking) != cudaSuccess)
                return {model::Status::Error, "museglimmer: cannot initialize the projection transfer stream"};
            for (int i = 0; i < upload_slots_; ++i)
                if (cudaEventCreateWithFlags(&weight_free_[i], cudaEventDisableTiming) != cudaSuccess ||
                    cudaEventCreateWithFlags(&weight_ready_[i], cudaEventDisableTiming) != cudaSuccess)
                    return {model::Status::Error, "museglimmer: cannot initialize the projection transfer events"};
            for (const auto& c : mapped_copies_) {
                const bool on_device = std::any_of(extra_cached.begin(), extra_cached.end(),
                    [&](const ExtraCached& item) { return item.mat == c.mat; });
                if (!on_device) {
                    c.mat->transfer = transfer;
                    c.mat->host_source = c.host;
                }
            }
        }
        // A staged source and its device alias share a lifetime.
        if (geo().exl3) {
            for (const auto& c : mapped_copies_) {
                const auto hit = std::find_if(extra_cached.begin(), extra_cached.end(),
                    [&](const ExtraCached& item) { return item.mat == c.mat; });
                if (hit == extra_cached.end()) continue;
                auto host = std::find(host_bufs_.begin(), host_bufs_.end(), c.host);
                if (host == host_bufs_.end() || cudaFreeHost(*host) != cudaSuccess)
                    return {model::Status::Error, "museglimmer: cannot release promoted projection"};
                host_bufs_.erase(host);
            }
            mapped_copies_.clear();
            weight_bytes_ += cached;
            if (!partial) host_weight_bytes_ -= cached;
        }
        if (evicted)
            basalt::log::info("basalt museglimmer", "GGUF: released %zu cached %s back to mapped RAM to preserve KV room",
                              evicted, evicted == 1 ? "matrix" : "matrices");
        // The asynchronous path only borrows a buffer across resident projections.
        for (const auto& w : layers_)
            if (w.q.transfer || w.attn_gate.transfer || w.k.transfer || w.v.transfer ||
                w.o.transfer || w.gate.transfer || w.up.transfer) upload_slots_ = 0;
        basalt::log::info("basalt museglimmer", "%s text: %.2f GiB on device including %llu MiB cached, %llu MiB (%zu %s) over PCIe", geo().exl3 ? "EXL3" : "GGUF",
                          (double) (weight_bytes_ + (geo().exl3 ? 0 : cached)) / (double) kGiB, (unsigned long long) (cached >> 20),
                          (unsigned long long) (remaining >> 20), count, count == 1 ? "matrix" : "matrices");
    }
    std::vector<core::KvFloorCheck> floors;
    uint64_t all = 0;
    const uint64_t active_slots = std::max<uint64_t>((uint64_t) sessions.size(), 1);
    for (int c = 0; c < cards; ++c) {
        const core::OnDevice on(device_of(c));
        const uint64_t per_slot = one_conv(c);
        const uint64_t max_need = per_slot > 0 && active_slots > UINT64_MAX / per_slot ? UINT64_MAX : active_slots * per_slot;
        const uint64_t budget = cap_kv_pool_budget(pool_room(c), max_need);
        const core::KvFloorPlan one{1, ctx_, [&, c](int64_t p) { return floor_shapes_[(size_t) c].plan.conv(p) + kSessionGraphs; }};
        if (std::string e = core::kv_pool_context_refusal(cards > 1 ? floor_shapes_[(size_t) c].label : "", one, budget); !e.empty())
            return {model::Status::Error, e};
        kv_pool(c).pool.set_budget(budget);
        all += budget;
        if (kv_floor_ != 0) {
            core::KvFloorShape held = floor_shapes_[(size_t) c];
            std::string e;
            if (!core::hold_kv_floor(kv_pool(c), kv_floor_, held, budget, e, true)) return {model::Status::Error, e};
            floors.push_back({&kv_pool(c), active_slots * kSessionGraphs});
        }
    }
    if (std::string e; !floors.empty() && !core::check_kv_floors(floors, e)) return {model::Status::Error, e};
    if (kv_host_vmm_) {
        const uint64_t hpb = host_position_bytes();
        const int globals = global_layers(pack_.geo), spilled = host_vmm_layers();
        basalt::log::info("basalt museglimmer",
                          "KV pool: %.2f GiB%s for the running slots' logits (%.0f MiB each at least)%s; "
                          "%d of %d global layers in host NUMA VMM (up to %lld positions/slot, %.1f KiB each, %.2f GiB at full)",
                          (double) all / (double) kGiB, cards > 1 ? " over the cards" : "",
                          (double) least_ / (double) kMiB, spilled < globals ? ", window rings and the other global layers" : " and window rings",
                          spilled, globals, (long long) ctx_, (double) hpb / 1024.0,
                          (double) (hpb * (uint64_t) ctx_) / (double) kGiB);
    } else {
        int64_t positions = INT64_MAX;   // the card that fills first
        for (int c = 0; c < cards; ++c)
            if (const uint64_t pb = position_bytes(c)) positions = std::min(positions, (int64_t) (kv_pool(c).pool.budget() / pb));
        const int64_t capped_positions = cap_kv_pool_positions(positions == INT64_MAX ? 0 : positions, (int64_t) sessions.size(), ctx_);
        basalt::log::info("basalt museglimmer", "KV pool: %.2f GiB%s for the running slots' logits (%.0f MiB each at least), rings and cells, "
                          "%lld positions in all (%.1f KiB each)", (double) all / (double) kGiB, cards > 1 ? " over the cards" : "",
                          (double) least_ / (double) kMiB, (long long) capped_positions, (double) position_bytes() / 1024.0);
    }
    return {};
}

int MuseGlimmerModel::host_vmm_layers() const {
    if (!kv_host_vmm_) return 0;
    int n = 0;
    for (uint8_t h : host_vmm_layer_) n += h ? 1 : 0;
    return n;
}

uint64_t MuseGlimmerModel::position_bytes(int card) const {
    const Geometry& g = pack_.geo;
    uint64_t n = 0;
    for (int l = 0; l < g.n_layers; ++l)
        if (!g.swa[(size_t) l] && !layer_host_vmm(l) && (card < 0 || card_of(l) == card))
            n += 2 * cell_bytes(g, kv_, false);
    return n;
}

uint64_t MuseGlimmerModel::host_position_bytes(int card) const {
    const Geometry& g = pack_.geo;
    uint64_t n = 0;
    for (int l = 0; l < g.n_layers; ++l)
        if (!g.swa[(size_t) l] && (!kv_host_vmm_ || layer_host_vmm(l)) && (card < 0 || card_of(l) == card))
            n += 2 * cell_bytes(g, kv_, false);
    return n;
}

uint64_t MuseGlimmerModel::pool_room(int card) const {
    size_t free_b = 0, total_b = 0;
    const core::OnDevice on(device_of(card));
    if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    const uint64_t spare = pool_spares_[(size_t) card];
    return free_b > spare ? free_b - spare : 0;
}

}  // namespace basalt::models::museglimmer
