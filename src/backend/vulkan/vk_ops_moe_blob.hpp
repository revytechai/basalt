// src/backend/vulkan/vk_ops_moe_blob.hpp - what the plain expert ops (vk_ops_moe.cpp) and the coded ones (vk_ops_moe_coded.cpp) share: an expert blob's geometry and the push block of the grouped shaders.
#pragma once

#include "vk_ops_common.hpp"

namespace basalt::backend::vulkan_detail::ops_detail {

constexpr uint64_t kNvfp4Block = 36, kNvfp4BlockValues = 64;     // ggml's block_nvfp4: 4 scales + 32 code bytes for 64 values
constexpr uint64_t kMxfp8Block = 132, kMxfp8BlockValues = 128;   // block_mxfp8: 4 scales + 128 code bytes for 128 values
constexpr uint64_t kNvfp4TailBytes = 16;                         // {gate, up, down, 0} as f32 after the down rows
constexpr int kGroupRowsMax = 16;                                // fp4_group.glsl's kGroupRows

struct RowsPush {
    uint32_t blob_base, blob_bytes, n_blobs, ids_offset, act_offset, out_offset, n_in, n_rows, act_div, row_bytes, up_off, tail_off;
    float limit;
};
struct BankedPush {
    RowsPush rows;
    uint32_t bank, bank_bytes, n_banks;
};
struct GroupedPush {   // the banked push, where the groups table starts (elements of its binding), the groups, and the rows the activation and the output hold (the guards of the indices)
    BankedPush banked;
    uint32_t groups_offset, n_groups, act_rows, out_rows;
};

/// The geometry of one expert blob [gate rows | up rows | down rows | tail] of the format, or the reason it cannot be one.
struct BlobGeometry { uint64_t gu_row = 0, d_row = 0, up_off = 0, down_off = 0, tail_off = 0, bytes = 0; };
inline Outcome blob_geometry(const char* op, ExpertFormat fmt, int n_embd, int n_ff, BlobGeometry& g) {
    if (fmt == ExpertFormat::Stq) return {false, std::string(op) + ": the STQ-Trellis experts are read by the stq ops (stq_prep, stq_rows, stq_finish, stq_swiglu), not by this one"};
    const uint64_t block = fmt == ExpertFormat::Nvfp4 ? kNvfp4Block : kMxfp8Block;
    const uint64_t values = fmt == ExpertFormat::Nvfp4 ? kNvfp4BlockValues : kMxfp8BlockValues;
    if (n_embd <= 0 || n_ff <= 0 || (uint64_t) n_embd % values != 0 || (uint64_t) n_ff % values != 0)
        return {false, std::string(op) + ": n_embd and n_ff must be positive multiples of " + std::to_string(values) + " for " +
                           (fmt == ExpertFormat::Nvfp4 ? "NVFP4" : "MXFP8")};
    g.gu_row = (uint64_t) n_embd / values * block;
    g.d_row = (uint64_t) n_ff / values * block;
    g.up_off = g.gu_row * (uint64_t) n_ff;
    g.down_off = 2 * g.up_off;
    g.tail_off = g.down_off + g.d_row * (uint64_t) n_embd;
    g.bytes = g.tail_off + (fmt == ExpertFormat::Nvfp4 ? kNvfp4TailBytes : 0);
    return {};
}

/// Every bank of blobs as a binding.
inline Outcome bind_banks(VulkanDevice& dev, const char* op, const ExpertBanks& eb, std::vector<Binding>& out) {
    out.resize(eb.banks.size());
    for (size_t b = 0; b < eb.banks.size(); ++b)
        if (Outcome o = check_bytes(dev, op, ("bank " + std::to_string(b)).c_str(), eb.banks[b], eb.banks[b].count, out[b]); !o.ok) return o;
    return {};
}

/// The push block's words that say which bank a dispatch reads.
inline void push_bank(BankedPush& p, const ExpertBanks& eb, size_t bank) {
    p.rows.blob_base = (uint32_t) eb.banks[bank].offset;
    p.bank = (uint32_t) bank;
    p.n_banks = (uint32_t) eb.banks.size();
    p.bank_bytes = (uint32_t) eb.banks[bank].count;
}

}  // namespace basalt::backend::vulkan_detail::ops_detail
