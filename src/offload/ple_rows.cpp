// src/offload/ple_rows.cpp - the n-gram embedding's host side (see ple_rows.hpp).
#include "basalt/offload/ple_rows.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/ngram/ple_reader.hpp"
#include "basalt/offload/pack_reader.hpp"
#include "basalt/platform/file.hpp"

#include <cmath>
#include <cstring>

namespace basalt::offload {

namespace {
std::string num(uint64_t v) { return std::to_string(v); }

constexpr int8_t kCodebook[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

float half_to_float(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    float v;
    if (e == 31) v = m ? std::nanf("") : HUGE_VALF;
    else if (e == 0) v = std::ldexp((float) m, -24);
    else v = std::ldexp(1.0f + (float) m / 1024.0f, e - 15);
    return (h & 0x8000) ? -v : v;
}
}  // namespace

uint64_t ple_mixed(const int64_t* ctx, const uint64_t* mult, int n) {
    uint64_t mixed = (uint64_t) ctx[0] * mult[0];
    for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * mult[j];
    return mixed;
}

void ple_rows(const int32_t* tokens, const int32_t* prev, int n, const PleConsts& c, uint32_t* out) {
    constexpr int n_prev = kPleNgram - 1;
    for (int i = 0; i < n; ++i) {
        int64_t ctx[kPleNgram];
        ctx[0] = tokens[i];
        bool cut = false;
        for (int s = 1; s < kPleNgram; ++s) {
            // `prev` is oldest first: the predecessor s positions back is entry n_prev - s (s = 1 reads the newest). A cut is decided
            // before the value is stored, so the position after an end id is an end id too, and the token's own end id cuts nothing.
            const int32_t t = cut ? kPleNullToken : prev[i * n_prev + (n_prev - s)];
            cut = cut || t < 0 || t == c.eos;
            ctx[s] = cut ? c.eos : t;
        }
        for (int g = 2; g <= kPleNgram; ++g) {
            const uint64_t mixed = ple_mixed(ctx, c.mult, g);
            const int base = (g - 2) * kPleHeadsPerNgram;
            for (int k = 0; k < kPleHeadsPerNgram; ++k) {
                const int h = base + k;
                out[i * kPleHeads + h] = (uint32_t) (mixed % c.vocab[h] + c.offset[h]);
            }
        }
    }
}

void ple_rows_of_sequence(const int32_t* seq, int n, const PleConsts& c, uint32_t* out) {
    std::vector<int32_t> prev((size_t) n * 2);
    for (int i = 0; i < n; ++i) {
        prev[(size_t) i * 2] = i >= 2 ? seq[i - 2] : kPleNullToken;
        prev[(size_t) i * 2 + 1] = i >= 1 ? seq[i - 1] : kPleNullToken;
    }
    ple_rows(seq, prev.data(), n, c, out);
}

bool ple_decode_row(uint32_t type_id, const uint8_t* raw, int dim, float* out) {
    if (dim <= 0) return false;
    if (type_id == kTypeIq4Nl || type_id == kTypeQ8) {
        if (dim % 32 != 0) return false;
        const int block_bytes = type_id == kTypeIq4Nl ? 18 : 34;
        for (int b = 0; b < dim / 32; ++b) {
            const uint8_t* blk = raw + (size_t) b * block_bytes;
            const float d = half_to_float((uint16_t) (blk[0] | (blk[1] << 8)));
            if (type_id == kTypeIq4Nl) {
                for (int j = 0; j < 16; ++j) {   // split halves: byte j holds value j (low nibble) and j + 16 (high nibble)
                    out[b * 32 + j] = d * (float) kCodebook[blk[2 + j] & 15];
                    out[b * 32 + j + 16] = d * (float) kCodebook[blk[2 + j] >> 4];
                }
            } else {
                for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * (float) (int8_t) blk[2 + j];
            }
        }
        return true;
    }
    if (type_id == kTypeBf16) {
        for (int i = 0; i < dim; ++i) {
            const uint32_t u = (uint32_t) (raw[2 * i] | (raw[2 * i + 1] << 8)) << 16;
            std::memcpy(&out[i], &u, 4);
        }
        return true;
    }
    return false;
}

struct PleRows::Impl {
    ngram::PleReader reader;
    std::vector<uint8_t> ram;
    PleTable table;
    PleIo mode = PleIo::Ram;
    std::string note;
    bool open = false;
};

PleRows::PleRows() : impl_(new Impl) {}
PleRows::~PleRows() { close(); }

void PleRows::close() {
    if (!impl_) return;
    impl_->reader.close();
    impl_->ram.clear();
    impl_->ram.shrink_to_fit();
    impl_->open = false;
    impl_->note.clear();
}
bool PleRows::is_open() const { return impl_->open; }
PleIo PleRows::mode() const { return impl_->mode; }
const std::string& PleRows::note() const { return impl_->note; }
uint64_t PleRows::rows() const { return impl_->open ? impl_->table.rows : 0; }
uint32_t PleRows::row_bytes() const { return impl_->open ? (uint32_t) impl_->table.row_bytes : 0; }
int PleRows::dim() const { return impl_->open ? (int) impl_->table.dim : 0; }
uint32_t PleRows::type_id() const { return impl_->open ? impl_->table.type_id : 0; }

bool PleRows::open(const Pack& pack, const PleRowsOptions& opt, std::string& err) {
    close();
    if (!pack.has_ple) {
        err = "the pack has no n-gram table";
        return false;
    }
    const PleTable& t = pack.ple;
    if (t.row_bytes == 0 || t.row_bytes > ngram::PAGE || t.rows == 0 || t.rows > 0xffffffffull) {
        err = "the n-gram table has rows of " + num(t.row_bytes) + " B and " + num(t.rows) + " rows: this reader takes rows of at most one page and up to 2^32 rows";
        return false;
    }
    uint64_t have = 0;
    const uint64_t need = t.span.offset + t.span.bytes;
    if (!platform::file_size(t.span.path, have) || have < need) {
        err = "the n-gram table is truncated: its range ends at " + num(need) + " B of " + t.span.path + ", the file holds " + num(have);
        return false;
    }
    Impl& m = *impl_;
    m.table = t;
    bool direct_failed = false;
    if (opt.mode != PleIo::Ram) {
        std::string why;
        bool ok = !opt.deny_direct;
        if (!ok) why = "direct reads are denied";
        else ok = m.reader.open(t.span.path, t.span.offset, t.rows, opt.max_inflight, opt.cache_rows, why, (uint32_t) t.row_bytes);
        if (ok) {
            m.mode = PleIo::Direct;
            m.open = true;
            return true;
        }
        if (opt.mode == PleIo::Direct) {
            err = "direct reads of the n-gram table: " + why;
            return false;
        }
        m.note = "direct reads of the n-gram table are not available (" + why + "): the table is read into memory";
        direct_failed = true;
    }
    (void) direct_failed;
    core::FileRange r(t.span.path, t.span.offset, t.span.bytes);
    if (!core::read_range(r, m.ram, err)) {
        m.ram.clear();
        return false;
    }
    if (!m.reader.open_ram(m.ram.data(), t.rows, err, (uint32_t) t.row_bytes)) {
        m.ram.clear();
        return false;
    }
    m.mode = PleIo::Ram;
    m.open = true;
    return true;
}

bool PleRows::read(const uint32_t* ids, size_t n, uint8_t* out, std::string& err) {
    if (!impl_->open) {
        err = "the n-gram table is not open";
        return false;
    }
    for (size_t i = 0; i < n; ++i)
        if (ids[i] >= impl_->table.rows) {
            err = "row " + num(ids[i]) + " is past the n-gram table's " + num(impl_->table.rows) + " rows";
            return false;
        }
    if (n == 0) return true;
    const ngram::PleReader::Ticket t = impl_->reader.issue(ids, n, out);
    return impl_->reader.collect(t, err);
}

bool PleRows::embed(const int32_t* tokens, const int32_t* prev, int n, const PleConsts& c, float* out, std::string& err) {
    if (n < 0) {
        err = "a negative token count";
        return false;
    }
    std::vector<uint32_t> ids((size_t) n * kPleHeads);
    ple_rows(tokens, prev, n, c, ids.data());
    std::vector<uint8_t> raw(ids.size() * impl_->table.row_bytes);
    if (!read(ids.data(), ids.size(), raw.data(), err)) return false;
    const int dim = (int) impl_->table.dim;
    for (size_t i = 0; i < ids.size(); ++i)
        if (!ple_decode_row(impl_->table.type_id, raw.data() + i * impl_->table.row_bytes, dim, out + i * (size_t) dim)) {
            err = "n-gram rows of type " + num(impl_->table.type_id) + " have no decode here";
            return false;
        }
    return true;
}

}  // namespace basalt::offload
