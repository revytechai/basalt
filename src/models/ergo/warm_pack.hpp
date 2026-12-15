// src/models/ergo/warm_pack.hpp - Amazon Ergo (2823): the warm copy pass.  It writes every routed expert of an ergo
// pack in a warm-tier format of src/moe/warm_format.hpp (any model's format, chosen per pack) into one file beside
// the pack, the warm tier's source on disk: a 4 KiB text header, then for each MoE layer in order, each expert in
// order, one 4 KiB-aligned slot holding the expert's warm rows (up rows, then down rows; each row
// moe::warm_row_bytes(format, cols) bytes).  A separate pass: it only reads the pack.  It replaces the retired E8M0
// Q2 copy (q2_pack, removed): no writer produces that format any more.
#pragma once

#include "models/ergo/pack.hpp"
#include "models/ergo/ref_ops.hpp"
#include "moe/warm_format.hpp"

#include <cstdint>
#include <string>

namespace basalt::models::ergo {

inline constexpr uint64_t kWarmCopyHeaderBytes = 4096;
/// Every slot starts on this boundary (the page size, so a slot reads aligned); the header records it.
inline constexpr uint64_t kWarmSlotAlign = 4096;
/// warm_copy_offset's answer for a layer that is not an MoE layer of the pack, an expert out of range or no layout.
inline constexpr uint64_t kWarmNoSlot = UINT64_MAX;

/// One expert in the copy: its MXFP4 bytes in the pack (unpadded), its warm bytes, its slot (warm bytes rounded up
/// to kWarmSlotAlign) and the bytes of one up row (hidden columns) and one down row (expert_ff columns).  All 0 for
/// moe::WarmFormat::None, when the hyperparameters give no expert, when a row is not whole 32-value groups, or when
/// the MXFP4 size rounded up to kExpertAlign disagrees with HParams::expert_blob_bytes (the pack's own stride).
struct WarmCopyLayout {
    uint64_t source_bytes = 0, warm_bytes = 0, slot_bytes = 0, up_row_bytes = 0, down_row_bytes = 0;
};

WarmCopyLayout warm_copy_layout(const HParams& hp, moe::WarmFormat f);

/// The file offset of expert e of MoE layer l in a copy of format f; kWarmNoSlot when l is not an MoE layer of p,
/// e is not one of its experts, or there is no layout.
uint64_t warm_copy_offset(const Pack& p, moe::WarmFormat f, int64_t l, int64_t e);

/// The header text the copy starts with (zero-padded to kWarmCopyHeaderBytes): magic, format name, MoE layers,
/// experts and the layout's sizes.  Empty when there is no layout.
std::string warm_copy_header(const Pack& p, moe::WarmFormat f);

/// True when every expert row (hidden and expert_ff wide) is whole 32-value groups, as the warm formats need.
bool rows_whole_groups(const HParams& hp);

/// The format to write or serve for p: the pack's moe.warm_format when it states one (requested must then be absent
/// or the same), else requested; a pack without the key and no request gives None (no warm tier).  False with err
/// when the request names no format or disagrees with the pack's key.
bool resolve_warm_format(const Pack& p, const char* requested, moe::WarmFormat& out, std::string& err);

/// Writes the copy of every routed expert of p in format f to out_path, through out_path + ".tmp", synced and renamed
/// into place only when every expert is written, so a failed run leaves no partial copy and a previous good copy
/// stays.  False with err naming the step (format, open, read, convert, write, rename) when one fails: f is None or
/// disagrees with the pack's moe.warm_format, out_path or its .tmp is the pack itself, or a row cannot be held in f
/// (non-finite MXFP4 values, or a range the format refuses), naming the layer, expert and row.
bool write_warm_copy(const Pack& p, const std::string& out_path, moe::WarmFormat f, std::string& err);

/// One routed expert straight from its warm rows (the slot's first warm_bytes), the same math as
/// ref::expert_forward_any (the same code as the MXFP4 forward): y = relu^2(bf16(up @ x)), z = bf16(down @ y), out = bf16(rms_norm(z, out_norm)), dot
/// products in double.  False (out untouched) when a row is refused by moe::warm_dequant_row (a damaged slot).
inline bool warm_expert_forward(const uint8_t* warm, int hidden, int ff, moe::WarmFormat f, const float* x,
                                const float* out_norm, double eps, float* out) {
    const size_t ur = moe::warm_row_bytes(f, hidden), dr = moe::warm_row_bytes(f, ff);
    if (ur == 0 || dr == 0) return false;
    return ref::expert_forward_any(
        {warm, hidden, ff, ur, dr}, [f](const uint8_t* r, int cols, float* o) { return moe::warm_dequant_row(f, r, cols, o); },
        x, out_norm, eps, out);
}

}  // namespace basalt::models::ergo
