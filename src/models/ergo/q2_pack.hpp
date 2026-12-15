// src/models/ergo/q2_pack.hpp - Amazon Ergo (2823): the 2-bit copy pass.  It writes every routed expert of an ergo
// pack as its Q2 copy (q2.hpp) into one file beside the pack, the warm tier's source on disk: a 4 KiB text header,
// then for each MoE layer in order, each expert in order, one 4 KiB-aligned slot holding the expert's Q2 blob (up
// rows then down rows, 9 bytes per 32 values).  A separate pass: it only reads the pack.
#pragma once

#include "models/ergo/pack.hpp"
#include "models/ergo/q2.hpp"

#include <cstdint>
#include <string>

namespace basalt::models::ergo {

inline constexpr uint64_t kQ2CopyHeaderBytes = 4096;
/// Every slot starts on this boundary (the page size, so a slot and each cache block in it reads aligned); the
/// header records it.  A separate constant from the header size, which happens to be equal.
inline constexpr uint64_t kQ2SlotAlign = 4096;
/// q2_copy_offset's answer for a layer that is not an MoE layer of the pack or an expert out of range.
inline constexpr uint64_t kQ2NoSlot = UINT64_MAX;

/// One expert in the copy: its MXFP4 bytes in the pack (unpadded), its Q2 bytes, and its slot (Q2 bytes rounded up
/// to kQ2SlotAlign).  All 0 when the hyperparameters give no expert, when hidden x expert_ff is not whole 32-value
/// blocks, or when that size rounded up to kExpertAlign disagrees with HParams::expert_blob_bytes (the pack's own stride).
struct Q2CopyLayout {
    uint64_t source_bytes = 0, q2_bytes = 0, slot_bytes = 0;
};

Q2CopyLayout q2_copy_layout(const HParams& hp);

/// The file offset of expert e of MoE layer l in the copy; kQ2NoSlot when l is not an MoE layer of p or e is not
/// one of its experts.
uint64_t q2_copy_offset(const Pack& p, int64_t l, int64_t e);

/// The header text the copy starts with (zero-padded to kQ2CopyHeaderBytes): format, MoE layers, experts, the
/// layout's sizes and the cache block size the copy was cut for.
std::string q2_copy_header(const Pack& p);

/// Writes the copy of every routed expert of p to out_path, through out_path + ".tmp", synced and renamed into place
/// (platform::rename_replace) only when every expert is written, so a failed or interrupted run leaves no partial copy and a previous good copy stays.
/// False with err naming the step (open, read, convert, write, rename) when one fails, and when out_path or its .tmp is
/// the pack itself.
bool write_q2_copy(const Pack& p, const std::string& out_path, std::string& err);

}  // namespace basalt::models::ergo
