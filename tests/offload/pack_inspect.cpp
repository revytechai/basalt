// tests/offload/pack_inspect.cpp - opens a pack with the offload layer's reader and prints what it found: the section table, the
// expert layout, the int8 and FP8 sections, the source tensors by type and the n-gram table's range. Reads the container header
// and the small sections (the metadata and the layout text); it never reads a weight and never touches a device.
//   pack_inspect PACK [--profile qwen4-35b-a3b] [--ple-io direct|ram|auto --ple-token T [--ple-prev OLDEST NEWEST]]
// With --ple-token it also reads the sixteen n-gram rows of that token through the chosen I/O path and prints the row ids, the time of the
// first (cold) read and a checksum of the decoded values.
// Exit 0 when the reader accepts the pack and every section the model's page lists is there; 1 otherwise, with the reason.
#include "basalt/offload/pack_profile.hpp"
#include "basalt/models/qwen4a3b/offload_profile.hpp"
#include "basalt/offload/pack_reader.hpp"
#include "basalt/offload/ple_rows.hpp"
#include "basalt/platform/clock.hpp"
#include "values_checksum.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace basalt::offload;

// the synthetic model of pack_reader_test (BASALT_TEST_KEEP_PACK), so the success path of this tool is run by a test too
constexpr PackProfile kTiny = {"Tiny", "qwen4exp", 2, 2, 8, 2, 512, 4, 256, 2, 8, 4, 128, 128, 4, 2048, 4,
                               128, 4, 64, 64, 256, 1, 32, 16, 1, "tiny.prof"};

// the command line: the pack, the profile, and the n-gram rows to read (token and the two before it) through one I/O path
struct Args {
    const PackProfile* profile = &kQwen4A3b;
    PleIo io = PleIo::Auto;
    bool want_rows = false;
    int32_t token = 0, prev[2] = {kPleNullToken, kPleNullToken};
};

static bool parse_io(const char* v, PleIo& io) {
    if (std::strcmp(v, "direct") == 0) io = PleIo::Direct;
    else if (std::strcmp(v, "ram") == 0) io = PleIo::Ram;
    else if (std::strcmp(v, "auto") == 0) io = PleIo::Auto;
    else { std::fprintf(stderr, "pack_inspect: --ple-io is direct, ram or auto\n"); return false; }
    return true;
}

static bool parse_profile(const char* v, Args& a) {
    if (std::strcmp(v, "tiny") == 0) a.profile = &kTiny;
    else if (std::strcmp(v, "qwen4-35b-a3b") != 0) {
        std::fprintf(stderr, "pack_inspect: unknown profile '%s' (known: qwen4-35b-a3b, tiny)\n", v);
        return false;
    }
    return true;
}

// false (after the message) when an argument is unknown or malformed
static bool parse_args(int argc, char** argv, Args& a) {
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--ple-io") == 0 && i + 1 < argc) {
            if (!parse_io(argv[++i], a.io)) return false;
        } else if (std::strcmp(argv[i], "--ple-token") == 0 && i + 1 < argc) {
            a.token = std::atoi(argv[++i]);
            a.want_rows = true;
        } else if (std::strcmp(argv[i], "--ple-prev") == 0 && i + 2 < argc) {
            a.prev[0] = std::atoi(argv[++i]);
            a.prev[1] = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--profile") == 0 && i + 1 < argc) {
            if (!parse_profile(argv[++i], a)) return false;
        } else {
            std::fprintf(stderr, "pack_inspect: unknown argument '%s'\n", argv[i]);
            return false;
        }
    }
    return true;
}

static void print_experts(const Pack& pack) {
    const ExpertTable& x = pack.experts;
    std::map<int, uint64_t> by_type;
    uint64_t per_expert_layers = 0;
    for (int64_t l = 0; l < x.n_layers; ++l) {
        if (x.per_expert(l)) ++per_expert_layers;
        for (int64_t e = 0; e < x.n_expert; ++e) by_type[x.blob_gu_type(l, e)]++;
    }
    std::printf("experts: layout v%d, %lld x %lld, %llu bytes accounted (%.3f GiB), %llu layer(s) with per-expert sizes\n", x.version,
                (long long) x.n_layers, (long long) x.n_expert, (unsigned long long) x.total, (double) x.total / (1ull << 30),
                (unsigned long long) per_expert_layers);
    for (const auto& [type, n] : by_type) std::printf("  gate/up type %d: %llu blobs\n", type, (unsigned long long) n);
}

static void print_dense_and_head(const Pack& pack) {
    uint64_t di = 0;
    for (const DenseI8Tensor& t : pack.dense_i8) di += t.in * t.out + 4 * t.out;
    std::printf("dense_i8: %zu tensors, %llu bytes of codes and scales\n", pack.dense_i8.size(), (unsigned long long) di);
    std::printf("hc_fp8: %zu matrices\n", pack.hc_fp8.size());
    if (pack.has_head_i8)
        std::printf("head_i8: %llu rows of %llu, scales at %llu\n", (unsigned long long) pack.head_i8.out, (unsigned long long) pack.head_i8.in,
                    (unsigned long long) pack.head_i8.scales);
}

static void print_tensors_and_ple(const Pack& pack) {
    std::map<uint32_t, uint64_t> tensors;
    for (const SourceTensor& t : pack.tensors) tensors[t.type_id]++;
    std::printf("source tensors: %zu", pack.tensors.size());
    for (const auto& [type, n] : tensors) std::printf(", type %u x %llu", type, (unsigned long long) n);
    std::printf("\n");
    if (pack.has_ple)
        std::printf("n-gram table: type %u, %llu rows of %llu values (%llu B a row), %llu bytes at offset %llu\n", pack.ple.type_id,
                    (unsigned long long) pack.ple.rows, (unsigned long long) pack.ple.dim, (unsigned long long) pack.ple.row_bytes,
                    (unsigned long long) pack.ple.span.bytes, (unsigned long long) pack.ple.span.offset);
}

static void print_header(const Pack& pack, const PackProfile& profile) {
    std::printf("profile: %s (%lld layers, %lld experts, hidden %lld)\n", profile.name, (long long) profile.n_layers,
                (long long) profile.n_expert, (long long) profile.n_embd);
    std::printf("sections (%zu):\n", pack.sections.size());
    for (const PackSection& s : pack.sections)
        std::printf("  %-24s offset %-14llu bytes %-14llu (%.3f GiB)\n", s.name.c_str(), (unsigned long long) s.span.offset,
                    (unsigned long long) s.span.bytes, (double) s.span.bytes / (1ull << 30));
}

// the sections docs/model-file/qwen4-35b-a3b.md lists for the published pack (the other forms of the same weights are optional)
static int count_missing(const Pack& pack) {
    static const char* const kRequired[] = {"meta", "experts", "experts.layout", "gguf"};
    int missing = 0;
    for (const char* name : kRequired)
        if (pack.section(name) == nullptr) {
            std::printf("MISSING SECTION: %s\n", name);
            ++missing;
        }
    if (!pack.has_ple) {
        std::printf("MISSING: per_layer_token_embd.weight in the source tensors\n");
        ++missing;
    }
    return missing;
}

// reads the rows of the token through the chosen path; false (after the message) when the reader refuses
static bool print_rows(const Pack& pack, const Args& a) {
    std::string err;
    PleRows rows;
    PleRowsOptions opt;
    opt.mode = a.io;
    if (!rows.open(pack, opt, err)) {
        std::printf("REFUSED: n-gram rows: %s\n", err.c_str());
        return false;
    }
    uint32_t ids[kPleHeads];
    ple_rows(&a.token, a.prev, 1, pack.ple_consts, ids);
    std::vector<float> emb((size_t) kPleHeads * rows.dim());
    const auto t0 = std::chrono::steady_clock::now();
    if (!rows.embed(&a.token, a.prev, 1, pack.ple_consts, emb.data(), err)) {
        std::printf("REFUSED: n-gram rows: %s\n", err.c_str());
        return false;
    }
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    double sum = 0, abs_sum = 0;
    for (float v : emb) { sum += v; abs_sum += v < 0 ? -v : v; }
    std::printf("n-gram rows of token %d (prev %d %d) via %s%s%s: first read %.0f us, rows", a.token, a.prev[0], a.prev[1],
                rows.mode() == PleIo::Ram ? "memory" : "direct reads", rows.note().empty() ? "" : " - ", rows.note().c_str(), us);
    for (uint32_t id : ids) std::printf(" %u", id);
    std::printf("\n  decoded %zu values: sum %.6g, sum of magnitudes %.6g, fnv1a %016llx\n", emb.size(), sum, abs_sum,
                (unsigned long long) values::fnv1a_f32(emb));
    return true;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: pack_inspect PACK [--profile qwen4-35b-a3b]\n");
        return 2;
    }
    Args a;
    if (!parse_args(argc, argv, a)) return 2;
    Pack pack;
    std::string err;
    if (!read_pack(argv[1], *a.profile, pack, err)) {
        std::printf("REFUSED: %s\n", err.c_str());
        return 1;
    }
    print_header(pack, *a.profile);
    print_experts(pack);
    print_dense_and_head(pack);
    print_tensors_and_ple(pack);
    const int missing = count_missing(pack);
    if (a.want_rows && pack.has_ple && !print_rows(pack, a)) return 1;
    std::printf(missing ? "RESULT: reader accepted the pack, %d expected item(s) missing\n" : "RESULT: ok\n", missing);
    return missing ? 1 : 0;
}
