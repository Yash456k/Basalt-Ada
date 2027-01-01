// tests/models/museglimmer/places_test.cpp - the places an adapter may change in a Muse Glimmer model: each at the index the
// engine looks it up by, under the names files use; and what a start without one takes. No device.
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/places.hpp"
#include "models/museglimmer/exl3_placement.hpp"
#include "models/museglimmer/prompt.hpp"

#include <cstdio>
#include <set>
#include <string>
#include <vector>

using namespace basalt::models::museglimmer;

int main() {
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
        failures += ok ? 0 : 1;
    };
    {
        std::vector<Exl3Transfer> tiles(6, Exl3Transfer{3072, 256, 10});
        const auto boundary = exl3_layout(tiles, 10240);
        check(boundary.slot == 2048 && boundary.bytes == 10240, "two reusable slots and one suffix per matrix");
        check(exl3_layout(tiles, 10239).slot == 2304, "a partial output pair stays whole");
        check(!exl3_layout(tiles, 8191).slot && !exl3_layout(tiles, 6 * 3072).slot,
              "fall back when too small or already resident");
        tiles[0].pair = 0;
        check(!exl3_layout(tiles, 10240).slot, "invalid projection has no plan");

        tiles.clear();
        for (int i = 0; i < 25; ++i) {
            const uint64_t pair = 2ull * 19968 * (3 + i % 4);
            tiles.push_back({pair * 208 + 2 * (19968 + 6656), pair, 208});
        }
        const uint64_t budget = 480ull << 20;
        const auto plan = exl3_layout(tiles, budget);
        uint64_t total = Exl3Layout::slots * plan.slot;
        bool whole = true;
        for (const auto& m : tiles) {
            const auto part = m.prefix(plan.slot);
            whole &= part > 0 && part <= plan.slot && part % m.pair == 0 && part < m.bytes;
            total += m.bytes - part;
        }
        check(whole && total == plan.bytes && basalt::core::cuda_malloc_bytes(total) <= budget,
              "mixed bit widths fit with all scale vectors retained");
    }
    Pack pack;
    Geometry& g = pack.geo;
    g.n_layers = 3, g.n_embd = 6656, g.n_vocab = 202048, g.n_ff = 19968, g.n_head = 32, g.n_kv = 2, g.hd = 128, g.window = 2048;
    g.swa = std::vector<bool>(3, true);
    {
        Pack exl;
        exl.geo = g;
        exl.geo.native = exl.geo.exl3 = true;
        basalt::model::LoadRequest request;
        const auto weights = packed_card_weight_bytes(exl, request, 4096);
        auto& table = exl.tensors["token_embd.weight"];
        table.name = "token_embd.weight";
        table.type = kTypeBF16;
        table.bytes = 2ull * g.n_vocab * g.n_embd;
        check(packed_card_weight_bytes(exl, request, 4096) == weights, "mapped BF16 table consumes no device weights");
        check(use_prompt_int8(exl.geo, true, true, 256) && !use_prompt_int8(exl.geo, true, false, 256) &&
              !use_prompt_int8(exl.geo, true, true, 255) && !use_prompt_int8(exl.geo, false, true, 256) &&
              !use_prompt_int8(exl.geo, true, false, 1) && !use_prompt_int8(exl.geo, true, true, 257) &&
              !use_prompt_int8(g, true, true, kChunk), "only opted-in full non-final EXL3 chunks use INT8");

        alignas(16) float buf[16]{};
        Mat mat;
        mat.type = 163;
        mat.K = 6656;
        mat.rows = 256;
        const auto eligible = [&] { return mat.prompt_int8_compatible(buf, buf + 4, buf + 8, 8704, buf + 12); };
        check(eligible() && !mat.prompt_int8_compatible(buf, buf + 1, buf + 8, 8704, buf + 12),
              "INT8 prompt input must be eight-byte aligned");
        mat.resident = {buf + 2, 32};
        check(!eligible(), "INT8 rejects a misaligned resident suffix");
        mat.resident = {buf, 16};
        check(!eligible(), "INT8 requires a whole tile pair before the suffix");
        mat.resident = {buf, 32};
        mat.type = 168;
        check(eligible(), "the highest EXL3 rate accepts an aligned suffix");
        mat.type = 169;
        check(!eligible(), "INT8 rejects unsupported rates");
        mat.type = 164;
        mat.K = 256;
        check(!eligible(), "a draft-only input width cannot enter prompt INT8");
        mat.K = 4096;
        mat.rows = 192;
        check(!eligible(), "INT8 prompt output needs whole 128-row tiles");

        exl.geo.swa[1] = false;
        constexpr uint64_t staging = 3ull * 256 * 6656 * 2;
        constexpr uint64_t cells = 2ull * 144 * 4096;   // one global layer, NVFP4 keys and values
        constexpr uint64_t required = staging + cells;
        const auto budget = [&](uint64_t pins) {
            return native_mapping_budget(exl.geo, request, 4096, KvType::N4I8, true, 8 * kGiB, pins);
        };
        check(!budget(required - 1) && budget(required) == 0 && budget(required + 1) == 1,
              "host KV and three token buffers must fit before any weight can be mapped");

        auto& down = exl.tensors["blk.1.ffn_down.weight"];
        down.name = "blk.1.ffn_down.weight";
        down.type = 164;
        down.shape = {19968, 6656};
        down.bytes = exl3_bytes(down.type, 19968, 6656);
        basalt::model::MemoryAsk ask;
        ask.context = 4096;
        ask.kv = "nvfp4-int8";
        ask.host_available = 8 * kGiB;
        ask.cards.resize(1);
        ask.cards[0].total = 8 * kGiB;
        ask.reads->get<PackRead>([&](PackRead& r) { r.pack = exl; r.ok = true; });
        const auto plan = [&](uint64_t free, uint64_t pins) {
            ask.cards[0].free = free;
            ask.host_pinnable = pins;
            basalt::model::MemoryPlan p;
            plan_memory(ask, p);
            return p;
        };
        const auto full = plan(8 * kGiB, staging);
        check(full.why.empty() && full.host.pinned == staging && !plan(8 * kGiB, staging - 1).why.empty(),
              "device KV still needs pinned token staging when all weights fit");
        const auto placed = plan_single_card_placement(exl, request, 4096, KvType::N4I8, 8 * kGiB, true, staging);
        const uint64_t tight = placed.workspace + placed.reserve + placed.conv + placed.gpu_weights - 1;
        const auto mapped = plan(tight, staging + down.bytes);
        check(mapped.why.empty() && mapped.host.pinned == staging + down.bytes &&
              !plan(tight, staging + down.bytes - 1).why.empty(),
              "the dry run can map a down projection only if its full pin budget remains");
    }
    const basalt::adapter::Places p = adapter_places(g);
    check((int) p.list.size() == g.n_layers * (int) At::kCount + 1, "every layer has its places, the embedding stands after them");
    std::set<std::string> names;
    size_t named = 0;
    for (const auto& q : p.list)
        for (const auto* from : {&q.gguf, &q.peft})
            for (const auto& s : *from) names.insert(s.name), ++named;
    check(names.size() == named, "no name stands for two places");
    const auto& gate = p.list[(size_t) place_of(1, At::Gate)];
    const auto& down = p.list[(size_t) place_of(2, At::Down)];
    check(gate.layer == 1 && gate.in == 6656 && gate.out == 4096 && gate.gguf[0].name == "blk.1.attn_gate.weight" &&
              gate.peft[0].name == "layers.1.self_attn.gate_proj", "the attention's gate");
    check(down.layer == 2 && down.in == 19968 && down.out == 6656 && down.peft[0].name == "layers.2.mlp.down_proj", "the MLP's down");
    const auto& stream = p.list[(size_t) place_of(0, At::Stream)];
    const auto& embed = p.list[(size_t) embed_place(g)];
    check(stream.kind == basalt::adapter::Place::Kind::Residual && stream.in == stream.out && embed.layer == -1 && embed.in == g.n_vocab,
          "the residual stream and the embedding");
    const uint64_t without = PromptPath::bytes(g, false, false, 0);
    g.adapter_rank = 16;
    check(PromptPath::bytes(g, false, false, 0) > without, "only an adapter adds to the scratch");
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
