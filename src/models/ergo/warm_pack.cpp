// src/models/ergo/warm_pack.cpp - Amazon Ergo (2823): the warm copy pass (warm_pack.hpp).
#include "models/ergo/warm_pack.hpp"

#include "basalt/platform/file.hpp"
#include "moe/pack_identity_file.hpp"

#include <algorithm>
#include <cmath>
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

/// One matrix of an expert to convert: rows MXFP4 rows of cols values at src, into warm rows of warm_row bytes at dst.
struct RowJob {
    const uint8_t* src;
    int rows, cols;
    uint64_t warm_row;
    uint8_t* dst;
    const char* part;   // "up" or "down", for the refusal message
    bool keyed;         // the pack's moe.warm_format fixes the format (the advice is then about the key)
};

/// What to do when f cannot hold the row of cols values: the other formats that do hold it (probed), or that none does.
std::string range_advice(moe::WarmFormat f, const float* row, int cols, bool keyed) {
    std::vector<uint8_t> scratch;
    std::string fits;
    for (moe::WarmFormat g : moe::kAllWarmFormats) {
        if (g == moe::WarmFormat::None || g == f) continue;
        scratch.assign((size_t) moe::warm_row_bytes(g, cols), 0);
        if (scratch.empty() || !moe::warm_quantize_row(g, row, cols, scratch.data())) continue;
        fits += (fits.empty() ? "'" : " or '") + std::string(moe::warm_format_name(g)) + "'";
    }
    if (fits.empty())
        return std::string("no warm format can hold this row; ") +
               (keyed ? std::string("remove the pack's ") + moe::kWarmFormatKey + " for no warm tier, or re-convert the pack"
                      : "leave this pack without a warm tier, or re-convert it");
    return "this row alone would fit " + fits + " (other rows were not checked); " +
           (keyed ? std::string("the pack's ") + moe::kWarmFormatKey + " fixes the format, so edit the key to one of those"
                  : "request one of those, or leave this pack without a warm tier");
}

/// The job's rows in format f; false naming the first refused row in where and the reason, with what to do, in why.
bool convert_rows(moe::WarmFormat f, const RowJob& j, std::vector<float>& tmp, std::string& where, std::string& why) {
    const size_t mx_row = ref::mxfp4_row_bytes(j.cols);
    for (int r = 0; r < j.rows; ++r) {
        ref::mxfp4_dequant_row(j.src + (size_t) r * mx_row, j.cols, tmp.data());
        const bool finite = std::all_of(tmp.begin(), tmp.begin() + j.cols, [](float v) { return std::isfinite(v); });
        if (!finite || !moe::warm_quantize_row(f, tmp.data(), j.cols, j.dst + (size_t) r * j.warm_row)) {
            where += std::string(" ") + j.part + " row " + std::to_string(r);
            why = finite ? std::string("a range ") + moe::warm_format_name(f) + " cannot hold; " +
                               range_advice(f, tmp.data(), j.cols, j.keyed)
                         : "the pack has non-finite weights here; it is damaged, re-convert it from the source model";
            return false;
        }
    }
    return true;
}

/// Every expert's warm copy into the open descriptor out; false with err on the first failing step.
bool write_slots(const Pack& p, moe::WarmFormat f, const WarmCopyLayout& c, int in, int out, std::string& err) {
    const int H = (int) p.hp.hidden, F = (int) p.hp.expert_ff;
    std::vector<uint8_t> blob((size_t) c.source_bytes), slot((size_t) c.slot_bytes, 0);
    std::vector<float> tmp((size_t) (H > F ? H : F));
    const size_t up_mx = (size_t) F * ref::mxfp4_row_bytes(H);
    const bool keyed = p.warm_format.has_value();
    for (int64_t l = 0; l < (int64_t) p.experts.size(); ++l) {
        if (!p.experts[(size_t) l].present) continue;
        for (int64_t e = 0; e < p.hp.n_expert; ++e) {
            std::string where = " layer " + std::to_string(l) + " expert " + std::to_string(e);
            if (!platform::pread_all(in, blob.data(), c.source_bytes, p.expert_offset(l, e))) {
                err = "warm copy: read" + where;
                return false;
            }
            std::fill(slot.begin(), slot.end(), 0);
            const RowJob up{blob.data(), F, H, c.up_row_bytes, slot.data(), "up", keyed};
            const RowJob down{blob.data() + up_mx, H, F, c.down_row_bytes, slot.data() + (size_t) F * c.up_row_bytes, "down", keyed};
            std::string why;
            if (!convert_rows(f, up, tmp, where, why) || !convert_rows(f, down, tmp, where, why)) {
                err = "warm copy: convert" + where + ": " + why;
                return false;
            }
            if (!platform::pwrite_all(out, slot.data(), c.slot_bytes, warm_copy_offset(p, f, l, e))) {
                err = "warm copy: write" + where;
                return false;
            }
        }
    }
    return true;
}

}  // namespace

namespace {
/// The refusal for a pack whose moe.warm_format is none, the same from resolve_warm_format and write_warm_copy.
std::string key_none_refusal() {
    return std::string("the pack's ") + moe::kWarmFormatKey +
           " is none (no warm tier); for a warm tier, set the key to a format (" + moe::warm_format_choices(false) +
           ") or remove it and ask for a format";
}
}  // namespace

bool rows_whole_groups(const HParams& hp) {
    return hp.hidden > 0 && hp.expert_ff > 0 && hp.hidden % ref::kBlock == 0 && hp.expert_ff % ref::kBlock == 0;
}

WarmCopyLayout warm_copy_layout(const HParams& hp, moe::WarmFormat f) {
    WarmCopyLayout c;
    const uint64_t values = 2 * (uint64_t) hp.hidden * (uint64_t) hp.expert_ff;   // up then down
    if (f == moe::WarmFormat::None || hp.expert_blob_bytes() == 0 || !rows_whole_groups(hp))
        return c;   // every row must be whole 32-value groups, checked here and not left to warm_row_bytes
    const uint64_t blocks = values / ref::kBlock;
    if (round_up(blocks * ref::kBlockBytes, kExpertAlign) != hp.expert_blob_bytes()) return c;
    const uint64_t ur = moe::warm_row_bytes(f, (int) hp.hidden), dr = moe::warm_row_bytes(f, (int) hp.expert_ff);
    if (ur == 0 || dr == 0) return c;
    c.source_bytes = blocks * ref::kBlockBytes;
    c.up_row_bytes = ur;
    c.down_row_bytes = dr;
    c.warm_bytes = (uint64_t) hp.expert_ff * ur + (uint64_t) hp.hidden * dr;
    c.slot_bytes = round_up(c.warm_bytes, kWarmSlotAlign);
    return c;
}

uint64_t warm_copy_offset(const Pack& p, moe::WarmFormat f, int64_t l, int64_t e) {
    if (l < 0 || l >= (int64_t) p.experts.size() || !p.experts[(size_t) l].present || e < 0 || e >= p.hp.n_expert)
        return kWarmNoSlot;
    const uint64_t slot = warm_copy_layout(p.hp, f).slot_bytes;
    if (slot == 0) return kWarmNoSlot;
    return kWarmCopyHeaderBytes + ((uint64_t) moe_index(p, l) * (uint64_t) p.hp.n_expert + (uint64_t) e) * slot;
}

bool source_identity(const Pack& p, moe::WarmFormat f, moe::PackIdentity& out, std::string& err) {
    return moe::pack_identity_of(p.file, kCacheBlockBytes, moe::warm_format_name(f), out, err);
}

std::string warm_copy_header(const Pack& p, moe::WarmFormat f, const moe::PackIdentity& id) {
    const WarmCopyLayout c = warm_copy_layout(p.hp, f);
    if (c.slot_bytes == 0 || moe::is_unset(id)) return {};
    std::string h = std::string(kWarmMagicPrefix) + std::to_string(kWarmVersion) + "\nformat " + std::string(moe::warm_format_name(f)) + "\nsource_identity " +
                    moe::identity_hex(id) + "\nmoe_layers " +
                    std::to_string(moe_index(p, (int64_t) p.experts.size())) + "\nexperts " +
                    std::to_string(p.hp.n_expert) + "\nsource_bytes " + std::to_string(c.source_bytes) +
                    "\nwarm_bytes " + std::to_string(c.warm_bytes) + "\nup_row_bytes " + std::to_string(c.up_row_bytes) +
                    "\ndown_row_bytes " + std::to_string(c.down_row_bytes) + "\nslot_bytes " +
                    std::to_string(c.slot_bytes) + "\nslot_align " + std::to_string(kWarmSlotAlign) + "\n";
    if (h.size() > kWarmCopyHeaderBytes) return {};   // never truncated silently; write_warm_copy refuses an empty one
    h.resize(kWarmCopyHeaderBytes, '\0');
    return h;
}

namespace {
/// The one key-versus-request policy: the format for p given requested (null = nothing asked), or false with the bare
/// reason in why.  can_leave_unset says whether the caller can omit the request (the advice differs).
bool check_against_key(const Pack& p, const char* requested, bool can_leave_unset, moe::WarmFormat& out, std::string& why) {
    moe::WarmFormat req = moe::WarmFormat::None;
    if (requested && !moe::parse_warm_format(requested, req)) {
        why = moe::warm_format_refusal(requested);
        return false;
    }
    if (p.warm_format == moe::WarmFormat::None && requested && req != moe::WarmFormat::None) {
        why = key_none_refusal();
        return false;
    }
    if (p.warm_format) {
        if (requested && req != *p.warm_format) {
            why = std::string("the pack fixes the format at ") + moe::warm_format_name(*p.warm_format) + " (" +
                  moe::kWarmFormatKey + "), not " + requested + "; request " + moe::warm_format_name(*p.warm_format) +
                  (can_leave_unset ? " or no format" : "");
            return false;
        }
        out = *p.warm_format;
        return true;
    }
    out = req;   // no key: the request, or None (no warm tier) when nothing was asked for
    return true;
}
}  // namespace

bool resolve_warm_format(const Pack& p, const char* requested, moe::WarmFormat& out, std::string& err) {
    std::string why;
    if (check_against_key(p, requested, true, out, why)) return true;
    err = "warm format: " + why;
    return false;
}

bool write_warm_copy(const Pack& p, const std::string& out_path, moe::WarmFormat f, std::string& err) {
    if (f == moe::WarmFormat::None) {
        err = p.warm_format == moe::WarmFormat::None
                  ? "warm copy: " + key_none_refusal()
                  : "warm copy: format none has no warm copy; name a format (" + moe::warm_format_choices(false) + ")";
        return false;
    }
    moe::WarmFormat resolved{};   // the same key policy as resolve_warm_format; f is always set here
    std::string why;
    if (!check_against_key(p, moe::warm_format_name(f), false, resolved, why)) {
        err = "warm copy: " + why;
        return false;
    }
    const WarmCopyLayout c = warm_copy_layout(p.hp, f);
    if (c.slot_bytes == 0) {
        if (!rows_whole_groups(p.hp))
            err = "warm copy: hidden " + std::to_string(p.hp.hidden) + " and expert_ff " + std::to_string(p.hp.expert_ff) +
                  " must both be multiples of 32 for a warm copy, so this model cannot have a warm tier: " +
                  (p.warm_format ? "remove the pack's " + std::string(moe::kWarmFormatKey) + " and do not run the copy pass"
                                 : std::string("do not run the copy pass for it"));
        else
            err = "warm copy: the pack's expert size " + std::to_string(p.hp.expert_blob_bytes()) +
                  " bytes does not match hidden " + std::to_string(p.hp.hidden) + " and expert_ff " +
                  std::to_string(p.hp.expert_ff) + " in MXFP4 (4 KiB aligned); the pack is damaged or from a " +
                  "converter that pads experts differently, re-convert it with this build's converter";
        return false;
    }
    moe::PackIdentity id{};
    if (!source_identity(p, f, id, why)) {
        err = "warm copy: " + why + "; a warm copy is only written for a pack whose identity is known";
        return false;
    }
    const std::string header = warm_copy_header(p, f, id);
    if (header.empty()) {   // defensive: a magic line and ten short fields cannot reach 4 KiB today
        err = "warm copy: the header does not fit in " + std::to_string(kWarmCopyHeaderBytes) + " bytes";
        return false;
    }
    const std::string tmp = out_path + ".tmp";
    if (is_the_pack(p, out_path) || is_the_pack(p, tmp)) {
        err = "warm copy: " + out_path + " or its .tmp is the pack itself";
        return false;
    }
    const int in = platform::open_fd_utf8(p.file.path());
    if (in < 0) {
        err = "warm copy: open " + p.file.path();
        return false;
    }
    const int out = platform::open_write_utf8(tmp);
    if (out < 0) {
        platform::close_fd(in);
        err = "warm copy: open " + tmp + " for writing";
        return false;
    }
    bool ok = platform::pwrite_all(out, header.data(), header.size(), 0);
    if (!ok) err = "warm copy: write the header";
    ok = ok && write_slots(p, f, c, in, out, err);
    if (ok && !platform::sync_fd(out)) {   // the slots are on disk before the rename can replace a good copy
        err = "warm copy: sync " + tmp;
        ok = false;
    }
    platform::close_fd(in);
    platform::close_fd(out);
    if (ok && !platform::rename_replace(tmp, out_path)) {
        err = "warm copy: rename " + tmp + " to " + out_path;
        ok = false;
    }
    std::error_code ec;
    if (!ok) std::filesystem::remove(tmp, ec);
    return ok;
}

namespace {
/// The value of "key value" line key in header text, or empty.
std::string header_value(const std::string& text, const std::string& key) {
    const std::string k = "\n" + key + " ";
    const size_t at = text.find(k);
    if (at == std::string::npos) return {};
    const size_t from = at + k.size(), to = text.find('\n', from);
    return text.substr(from, to == std::string::npos ? std::string::npos : to - from);
}

/// The first kWarmCopyHeaderBytes of the file at path into got, and the size of that same open file (not a lookup of
/// path again, which a replaced file could answer); false when it cannot be read.
bool read_warm_header(const std::string& path, std::string& got, uint64_t& size) {
    const int fd = platform::open_fd_utf8(path);
    if (fd < 0) return false;
    got.assign(kWarmCopyHeaderBytes, '\0');
    const bool ok = platform::pread_all(fd, got.data(), got.size(), 0) && platform::fd_size(fd, size);
    platform::close_fd(fd);
    return ok;
}

/// The version on got's first line ("basalt-warm v<decimal>\n") into v; false when that line is not a warm copy magic.
bool warm_version(const std::string& got, unsigned& v) {
    constexpr size_t kMaxWarmVersionDigits = 6;   // keeps v far from unsigned overflow; a longer number is not a warm copy
    const size_t n = sizeof kWarmMagicPrefix - 1;
    if (got.compare(0, n, kWarmMagicPrefix) != 0) return false;
    size_t i = n;
    v = 0;
    while (i < got.size() && i < n + kMaxWarmVersionDigits && got[i] >= '0' && got[i] <= '9') v = v * 10 + (unsigned) (got[i++] - '0');
    return i > n && i < got.size() && got[i] == '\n';
}

/// Why the header got (of a file of size bytes) is not want, or empty when it is; checked in the order a user can
/// act on: not a warm copy, another version, an incomplete header, another format, other model files, another
/// layout, the size.
std::string header_mismatch(const std::string& got, const std::string& want, moe::WarmFormat f, uint64_t size,
                            uint64_t want_size, bool& newer) {
    unsigned v = 0;   // parsed once: the reason and the advice (newer: do not rebuild from this build) agree
    if (!warm_version(got, v)) return "not a basalt warm copy";
    newer = v > kWarmVersion;
    if (newer) return "written by a newer build (warm copy version " + std::to_string(v) + ")";
    if (v < kWarmVersion) return "an older copy without a source identity";
    const std::string have_fmt = header_value(got, "format"), have_id = header_value(got, "source_identity");
    if (have_fmt.empty() || have_id.empty()) return "a basalt warm copy with an incomplete header (damaged)";
    if (have_fmt != moe::warm_format_name(f))
        return "written in format " + have_fmt + ", not this pack's " + moe::warm_format_name(f);
    const std::string want_id = header_value(want, "source_identity");
    if (have_id != want_id)
        return "built from other model files (source identity " + have_id.substr(0, 16) + "..., this pack " +
               want_id.substr(0, 16) + "...)";
    if (got != want) return "another layout than this pack's";
    if (size != want_size)
        return std::to_string(size) + " bytes, not " + std::to_string(want_size) + " (truncated or damaged)";
    return {};
}
}  // namespace

bool warm_copy_matches(const Pack& p, const std::string& path, moe::WarmFormat f, std::string& why) {
    why.clear();
    const std::string rebuild = "; running with no warm tier; rebuild the warm copy from this pack (see WARM COPY in "
                                "basalt(5))";
    moe::PackIdentity id{};
    std::string err;
    if (!source_identity(p, f, id, err)) {
        why = "warm copy " + path + ": " + err + "; running with no warm tier; re-convert the pack, then build the warm copy";
        return false;
    }
    const std::string want = warm_copy_header(p, f, id);
    if (want.empty()) {
        why = "warm copy " + path + ": this pack has no warm layout; running with no warm tier";
        return false;
    }
    std::string got;
    uint64_t size = 0;
    if (!read_warm_header(path, got, size)) {
        std::error_code ec;
        why = "warm copy " + path + ": " +
              (std::filesystem::exists(path, ec) ? "unreadable or shorter than its header (damaged)" : "missing") + rebuild;
        return false;
    }
    const uint64_t slots = (uint64_t) moe_index(p, (int64_t) p.experts.size()) * (uint64_t) p.hp.n_expert;
    bool newer = false;   // a newer build's copy: rebuilding it from this older build would overwrite it
    const std::string bad =
        header_mismatch(got, want, f, size, kWarmCopyHeaderBytes + slots * warm_copy_layout(p.hp, f).slot_bytes, newer);
    if (!bad.empty()) {
        why = "warm copy " + path + ": " + bad +
              (newer ? "; running with no warm tier; run the newer build, or remove the copy and rebuild it" : rebuild);
        return false;
    }
    return true;
}

moe::WarmFormat open_warm_tier(const Pack& p, const std::string& path, const char* requested, std::string& log) {
    log.clear();
    moe::WarmFormat f = moe::WarmFormat::None;
    std::string err;
    if (!resolve_warm_format(p, requested, f, err)) {
        log = err + "; running with no warm tier";
        return moe::WarmFormat::None;
    }
    if (f == moe::WarmFormat::None) return f;
    if (!warm_copy_matches(p, path, f, log)) return moe::WarmFormat::None;
    return f;
}

}  // namespace basalt::models::ergo
