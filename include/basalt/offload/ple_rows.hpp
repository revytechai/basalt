// include/basalt/offload/ple_rows.hpp - the per-layer n-gram embedding of the first model, host side: the hash that picks sixteen
// rows of the table for a token, the reads of those rows from the pack's range, and their decode to f32. The device half (the block
// that mixes the rows into the residual stack) is the `ple_block` op of the backend interface.
//
// The hash is the engine's n-gram hash (its host half, ngram.cpp:74-109 under the model's kernels folder, whose five traps its ngram.hpp:12-22
// lists); it is restated here, not linked, because that file also holds the engine's table reader and pulls in its
// CPU kernels. The tests hold it to independent golden values.
//
// The rows come from the pack's n-gram table range (Pack::ple), read as the engine reads them: 4 KiB O_DIRECT reads through
// ngram::PleReader (`--ple-io direct`), or the whole range held in memory (`--ple-io ram`). `Auto` tries direct reads and falls back to
// the memory path when the file system or the platform refuses them, and says which it took.
#pragma once

#include "basalt/offload/pack_reader.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::offload {

/// `(ctx[0]*m[0]) ^ (ctx[1]*m[1]) ^ ...` in uint64, the first term assigned and the rest XORed in.
uint64_t ple_mixed(const int64_t* ctx, const uint64_t* mult, int n);

/// The sixteen row indices of each of `n` tokens. `prev` is [n][2] oldest first, kPleNullToken where there is none.
void ple_rows(const int32_t* tokens, const int32_t* prev, int n, const PleConsts& c, uint32_t* out);
/// The same for the positions of one sequence: each token's predecessors are the two before it in `seq` (none before the start).
void ple_rows_of_sequence(const int32_t* seq, int n, const PleConsts& c, uint32_t* out);

/// Decodes one row of `dim` values: type 20 (IQ4_NL: fp16 scale then 16 bytes, value j in the low nibble and j + 16 in the high one,
/// d * codebook), 8 (Q8_0) or 30 (BF16). False for another type.
bool ple_decode_row(uint32_t type_id, const uint8_t* raw, int dim, float* out);

enum class PleIo { Direct, Ram, Auto };

struct PleRowsOptions {
    PleIo mode = PleIo::Auto;
    uint32_t max_inflight = 64;        ///< direct reads outstanding
    uint64_t cache_rows = 0;           ///< the direct reader's row cache (0: none)
    bool deny_direct = false;          ///< tests: pretend the platform refuses direct reads
};

class PleRows {
public:
    PleRows();
    ~PleRows();
    PleRows(const PleRows&) = delete;
    PleRows& operator=(const PleRows&) = delete;

    /// Opens the pack's table range. The range must lie inside its file (a file cut after the pack was read is refused with both
    /// sizes). With Auto, direct reads that fail to open fall back to memory and `note()` says why; with Direct the failure is the result.
    bool open(const Pack& pack, const PleRowsOptions& opt, std::string& err);
    void close();
    bool is_open() const;
    PleIo mode() const;                ///< Direct or Ram: the path in use
    const std::string& note() const;   ///< why Auto fell back, else empty
    uint64_t rows() const;
    uint32_t row_bytes() const;
    int dim() const;
    uint32_t type_id() const;

    /// The raw bytes of `n` rows (row i at out + i * row_bytes()); an id past the table is an error.
    bool read(const uint32_t* row_ids, size_t n, uint8_t* out, std::string& err);
    /// The decoded rows of `n` tokens: 16 rows of dim() values each, `out` n * 16 * dim() floats (a token's sixteen rows are one
    /// hidden-wide vector when dim * 16 is the hidden size).
    bool embed(const int32_t* tokens, const int32_t* prev, int n, const PleConsts& c, float* out, std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::offload
