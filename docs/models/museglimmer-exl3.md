# Muse Glimmer 1.5 EXL3

An EXL3 pack runs one text session on one card. For an 8 GB memory budget, start with a compact pack,
a short context and a single slot. The pack's size on disk includes the input embedding table, which
stays file-backed. The remaining weights, scratch buffers and KV cache must fit the available memory.

## Pack layout

Use a Muse Glimmer EXL3 pack with separate attention projections and, optionally, a matching five-layer
DFlash-2 assistant. The pack stores the original vocabulary size, BF16 input embeddings, folded norm
factors and the EXL3 output head. Each projection retains its own packed codes and two scale vectors.
Projections can use different rates from 1.5 to 4 bits per weight.

The loader maps the BF16 table read-only and copies just the selected rows through pinned buffers.
Keep the pack available for the lifetime of the session. A cold read can fault pages in from disk.

## Memory and context

The planner accounts for the session and its context before placing optional weights. When all the
projections fit, they stay on the card. Otherwise the loader can keep the end of each down projection
and both scales on the card, and transfer the leading tiles over PCIe. Two staging buffers let one
transfer overlap computation on another layer. If available memory drops during loading, the loader
can restore whole matrices in host memory and release the optional device storage.

The experimental setting `--kv nvfp4-int8 --kv-resident host` keeps global attention history in
host memory and the short sliding windows on the card. Global layers use NVFP4, and window layers
use scaled INT8. Plain `--kv nvfp4` keeps FP16 windows. The cache formats have separate checkpoint
identities. Host placement needs host virtual memory support. If it is unavailable, the engine warns
and uses device memory for the global cache.

Global attention reads long histories in slices when a complete copy would exceed the available
staging space. Reducing the context or disabling the assistant can free additional space.

## Drafting and prompt precision

Use `--spec 16` to enable the bundled DFlash-2 assistant. The assistant proposes a tree of tokens.
Branch probabilities guide how much of the tree to verify. The target checks the proposals using
the same token selection rules as plain decode. Use `--spec 0` for plain decode.

`--prompt-int8` is off by default. It uses signed INT8 products for eligible projections in complete
256-token chunks before the final chunk. The CLI reserves the last token for decode. An uninterrupted
257-token prompt starting at position zero leaves a single, final prefill chunk. At 258 tokens,
the first 256 are eligible. Partial chunks, the final chunk and target decode retain their usual
arithmetic. Answers can still change because earlier tokens changed the cached context. Checkpoint
boundaries can affect which chunks qualify. Disk caches are separate for the two settings.

See [Muse Glimmer precision](../precision/museglimmer.md#exl3-packs) for the distinction between
target and assistant arithmetic.
