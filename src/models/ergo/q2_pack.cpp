// src/models/ergo/q2_pack.cpp - Amazon Ergo (2823): the 2-bit copy pass (q2_pack.hpp).
#include "models/ergo/q2_pack.hpp"

#include "basalt/platform/file.hpp"

#include <filesystem>
#include <system_error>
#include <vector>

namespace basalt::models::ergo {

namespace {

uint64_t round_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

/// MoE layers before layer l.  O(l), called once per expert by the writer: negligible beside the expert's read.
int64_t moe_index(const Pack& p, int64_t l) {
    int64_t n = 0;
    for (int64_t i = 0; i < l; ++i) n += p.experts[(size_t) i].present ? 1 : 0;
    return n;
}

/// True when path names the pack file (the same file by device and inode, so links and spellings count).
bool is_the_pack(const Pack& p, const std::string& path) {
    std::error_code ec;
    return std::filesystem::equivalent(p.file.path(), path, ec) && !ec;
}

/// Every expert's Q2 copy into the open descriptor out; false with err on the first failing step.
bool write_slots(const Pack& p, const Q2CopyLayout& c, int in, int out, std::string& err) {
    std::vector<uint8_t> blob((size_t) c.source_bytes), slot((size_t) c.slot_bytes, 0);
    for (int64_t l = 0; l < (int64_t) p.experts.size(); ++l) {
        if (!p.experts[(size_t) l].present) continue;
        for (int64_t e = 0; e < p.hp.n_expert; ++e) {
            const std::string where = " layer " + std::to_string(l) + " expert " + std::to_string(e);
            if (!platform::pread_all(in, blob.data(), c.source_bytes, p.expert_offset(l, e))) {
                err = "q2 copy: read" + where;
                return false;
            }
            if (!mxfp4_to_q2(blob.data(), (size_t) (c.source_bytes / kMxfp4BlockBytes), slot.data())) {
                err = "q2 copy: convert" + where + " (a scale past E8M0)";
                return false;
            }
            if (!platform::pwrite_all(out, slot.data(), c.slot_bytes, q2_copy_offset(p, l, e))) {
                err = "q2 copy: write" + where;
                return false;
            }
        }
    }
    return true;
}

}  // namespace

Q2CopyLayout q2_copy_layout(const HParams& hp) {
    Q2CopyLayout c;
    const uint64_t values = 2 * (uint64_t) hp.hidden * (uint64_t) hp.expert_ff;   // up then down
    if (hp.expert_blob_bytes() == 0 || values % kMxfp4Block != 0) return c;
    const uint64_t blocks = values / kMxfp4Block;
    // expert_blob_bytes is the pack's stride: the unpadded blob rounded up to kExpertAlign.  Both formulas agree or
    // there is no layout.
    if (round_up(blocks * kMxfp4BlockBytes, kExpertAlign) != hp.expert_blob_bytes()) return c;
    c.source_bytes = blocks * kMxfp4BlockBytes;
    c.q2_bytes = blocks * (uint64_t) kQ2BlockBytes;
    c.slot_bytes = round_up(c.q2_bytes, kQ2SlotAlign);
    return c;
}

uint64_t q2_copy_offset(const Pack& p, int64_t l, int64_t e) {
    if (l < 0 || l >= (int64_t) p.experts.size() || !p.experts[(size_t) l].present || e < 0 || e >= p.hp.n_expert)
        return kQ2NoSlot;
    const uint64_t slot = q2_copy_layout(p.hp).slot_bytes;
    if (slot == 0) return kQ2NoSlot;
    return kQ2CopyHeaderBytes + ((uint64_t) moe_index(p, l) * (uint64_t) p.hp.n_expert + (uint64_t) e) * slot;
}

std::string q2_copy_header(const Pack& p) {
    const Q2CopyLayout c = q2_copy_layout(p.hp);
    std::string h = "basalt-ergo-q2 v1\nmoe_layers " + std::to_string(moe_index(p, (int64_t) p.experts.size())) +
                    "\nexperts " + std::to_string(p.hp.n_expert) + "\nsource_bytes " + std::to_string(c.source_bytes) +
                    "\nq2_bytes " + std::to_string(c.q2_bytes) + "\nslot_bytes " + std::to_string(c.slot_bytes) +
                    "\nslot_align " + std::to_string(kQ2SlotAlign) + "\ncache_block_q2_bytes " +
                    std::to_string(kCacheBlockQ2Bytes) + "\n";
    if (h.size() > kQ2CopyHeaderBytes) return {};   // never truncated silently; write_q2_copy refuses an empty one
    h.resize(kQ2CopyHeaderBytes, '\0');
    return h;
}

bool write_q2_copy(const Pack& p, const std::string& out_path, std::string& err) {
    const Q2CopyLayout c = q2_copy_layout(p.hp);
    if (c.slot_bytes == 0) {
        err = "q2 copy: the hyperparameters give no expert";
        return false;
    }
    const std::string tmp = out_path + ".tmp";
    if (is_the_pack(p, out_path) || is_the_pack(p, tmp)) {
        err = "q2 copy: " + out_path + " or its .tmp is the pack itself";
        return false;
    }
    const int in = platform::open_fd_utf8(p.file.path());
    if (in < 0) {
        err = "q2 copy: open " + p.file.path();
        return false;
    }
    const int out = platform::open_write_utf8(tmp);
    if (out < 0) {
        platform::close_fd(in);
        err = "q2 copy: open " + tmp + " for writing";
        return false;
    }
    const std::string header = q2_copy_header(p);
    bool ok = !header.empty() && platform::pwrite_all(out, header.data(), header.size(), 0);
    if (!ok) err = "q2 copy: write the header";
    ok = ok && write_slots(p, c, in, out, err);
    if (ok && !platform::sync_fd(out)) {   // the slots are on disk before the rename can replace a good copy
        err = "q2 copy: sync " + tmp;
        ok = false;
    }
    platform::close_fd(in);
    platform::close_fd(out);
    if (ok && !platform::rename_replace(tmp, out_path)) {
        err = "q2 copy: rename " + tmp + " to " + out_path;
        ok = false;
    }
    std::error_code ec;
    if (!ok) std::filesystem::remove(tmp, ec);
    return ok;
}

}  // namespace basalt::models::ergo
