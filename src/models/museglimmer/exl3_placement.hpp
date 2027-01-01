// Device layout for overlapping EXL3 down projections. A pair of adjacent
// output tiles is contiguous after the load-time permutation. The two
// transfer slots are reused while each matrix retains its own suffix.
#pragma once

#include "basalt/core/alloc_granule.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::models::museglimmer {

struct Exl3Transfer {
    uint64_t bytes;     // trellis and both scales
    uint64_t pair;      // one pair of output tiles, 32 rows
    uint64_t pairs;

    uint64_t prefix(uint64_t slot) const { return std::min(pairs, slot / pair) * pair; }
};

struct Exl3Layout {
    static constexpr int slots = 2;
    uint64_t slot = 0;
    uint64_t bytes = 0;
};

// Only a whole pair can move to the host. Sweep the breakpoints instead
// of binary-searching the total, since a larger slot also takes space.
inline Exl3Layout exl3_layout(const std::vector<Exl3Transfer>& pieces, uint64_t budget) {
    if (pieces.size() <= Exl3Layout::slots || !budget) return {};
    std::vector<uint64_t> limits;
    uint64_t all = 0;
    for (const auto& m : pieces) {
        if (!m.pair || !m.pairs || m.bytes % 256 || m.pair % 256 || m.pairs > m.bytes / m.pair ||
            m.bytes > UINT64_MAX - all)
            return {};
        all += m.bytes;
        for (uint64_t i = 1; i <= m.pairs; ++i) limits.push_back(i * m.pair);
    }
    if (core::cuda_malloc_bytes(all) <= budget) return {};
    std::sort(limits.begin(), limits.end());
    limits.erase(std::unique(limits.begin(), limits.end()), limits.end());
    for (const auto size : limits) {
        if (size > budget / Exl3Layout::slots) break;
        uint64_t need = size * Exl3Layout::slots;
        bool fits = true;
        for (const auto& m : pieces) {
            const uint64_t prefix = m.prefix(size);
            if (!prefix || m.bytes - prefix > budget - need) { fits = false; break; }
            need += m.bytes - prefix;
        }
        if (fits && core::cuda_malloc_bytes(need) <= budget) return {size, need};
    }
    return {};
}

}  // namespace basalt::models::museglimmer
