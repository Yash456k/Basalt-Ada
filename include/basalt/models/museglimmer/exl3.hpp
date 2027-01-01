#pragma once
#include <cstdint>

namespace basalt::models::museglimmer {
constexpr bool exl3_type(int t) { return t >= 163 && t <= 168; }
constexpr int exl3_padded(int rows) { return (rows + 127) / 128 * 128; }
constexpr uint64_t exl3_bytes(int t, int k, int rows) {
    return uint64_t(k) * exl3_padded(rows) * (t - 160) / 16 + 2ull * (uint64_t(k) + exl3_padded(rows));
}

// Rearrange the packed input tiles once. Each of four warps owns a contiguous
// range of tile pairs. Both scale vectors retain their original ordering.
void exl3_pair_tiles(int type, const void* src, void* dst, int k, int rows, void* stream);

// Permute a wide trellis in place. The temporary need only hold one
// 8-byte lane of every input-tile / output-pair combination.
void exl3_reorder_bounded(int type, void* data, int k, int rows, void* scratch, uint64_t scratch_bytes, void* stream);

struct Exl3Projection {
    int type;
    const void* weight;
};

// Grouped projections take 1 to 16 BF16 tokens. All widths are multiples of 128.
// Each matrix has its own rate and transform. Align weights to 16 bytes and scratch to 8.
// QGKV needs 4 * tokens * k halves of scratch and writes consecutive Q, gate, K and V float matrices.
void exl3_qgkv(Exl3Projection q, Exl3Projection gate, Exl3Projection key, Exl3Projection value,
               const void* input, float* output, int tokens, int k, int qd, int kd, void* scratch, void* stream);

// SwiGLU needs 2 * tokens * width floats followed by 2 * tokens * k halves in scratch.
// The output holds tokens * width BF16 values.
void exl3_swiglu(Exl3Projection gate, Exl3Projection up, const void* input, void* output, int tokens,
                 int k, int width, void* scratch, void* stream);

// An output-pair boundary in a reordered trellis. A staged prefix
// supplies the first rows and the resident suffix includes both scales.
struct Exl3Tail {
    const void* data = nullptr;
    int first_row = 0;
    uint64_t prefix_bytes(int type, int k) const { return uint64_t(first_row) * k * (type - 160) / 16; }
};

// DFlash only. The optional second matrix fuses SwiGLU and writes
// BF16 activations. Allocate rows * tokens floats per matrix for the
// output and tokens * (k + sizeof(float)) bytes per matrix for scratch.
void exl3_draft_product(int type, const void* weight, const void* input, float* output, int tokens,
                        int k, int rows, void* scratch, void* stream,
                        const void* up = nullptr, void* activated = nullptr);

// Contiguous BF16 or FP32 input, strided FP32 output (ld >= rows). Types 163 through 168 require k divisible by 128.
// Align weights to 16 bytes and scratch to 8. Scratch holds tokens * k halves followed by
// tokens * (exl3_padded(rows) - rows) floats.
// prompt_int8 requires exactly 256 FP32 tokens with 8-byte aligned input, k in {4096, 6656, 19968},
// rows divisible by 128 and zero softcap. Codes and scales fit in the same scratch.
// Invalid INT8 requests throw std::invalid_argument before launch.
void exl3_dense(int type, const void* weight, const void* input, bool bf16, float* output, int ld, int tokens,
                int k, int rows, void* scratch, void* stream, float multiplier = 1.f, float softcap = 0.f,
                Exl3Tail resident = {}, bool prompt_int8 = false);
}  // namespace basalt::models::museglimmer
