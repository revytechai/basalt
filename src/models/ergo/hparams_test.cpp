// src/models/ergo/hparams_test.cpp - Amazon Ergo pack hyperparameters (CPU-only): what the converter writes reads back,
// a pack the engine cannot run is refused with the key that is wrong, and the layer, expert and KV geometry the
// engine sizes its buffers from matches the numbers worked out by hand in basalt-cluster-plan/ergo-design.md.
#include "models/ergo/hparams.hpp"

#include <cmath>
#include <cstdio>
#include <map>
#include <string>

using basalt::MetaType;
using basalt::MetaValue;
using namespace basalt::models::ergo;

namespace {
int g_fail = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

MetaValue u(uint64_t v) {
    MetaValue m;
    m.type = MetaType::U32;
    m.u = v;
    return m;
}
MetaValue f(double v) {
    MetaValue m;
    m.type = MetaType::F32;
    m.f = v;
    return m;
}
MetaValue s(const std::string& v) {
    MetaValue m;
    m.type = MetaType::STRING;
    m.s = v;
    return m;
}

// The keys tools/convert/checkpoint_ergo.py model_kv() writes for the released Ergo checkpoint.
std::map<std::string, MetaValue> ergo_kv() {
    return {
        {"general.architecture", s("ergo")},
        {"ergo.block_count", u(64)},
        {"ergo.context_length", u(1048576)},
        {"ergo.embedding_length", u(4096)},
        {"ergo.vocab_size", u(262144)},
        {"ergo.attention.layer_norm_rms_epsilon", f(1e-6)},
        {"ergo.attention.head_count", u(64)},
        {"ergo.attention.head_count_kv", u(8)},
        {"ergo.attention.key_length", u(128)},
        {"ergo.attention.value_length", u(128)},
        {"ergo.attention.sliding_window", u(512)},
        {"ergo.attention.global_every_n_layers", u(4)},
        {"ergo.rope.dimension_count", u(128)},
        {"ergo.rope.freq_base", f(10000.0)},
        {"ergo.first_dense_blocks", u(1)},
        {"ergo.feed_forward_length", u(32768)},
        {"ergo.expert_count", u(256)},
        {"ergo.expert_used_count", u(8)},
        {"ergo.expert_shared_count", u(1)},
        {"ergo.expert_feed_forward_length", u(8192)},
        {"ergo.expert_shared_feed_forward_length", u(8192)},
        {"ergo.expert_routed_scaling_factor", f(2.8284271247461903)},
    };
}

std::string parse_map(const std::map<std::string, MetaValue>& kv, HParams& hp) {
    return parse(
        [&](const std::string& k) -> const MetaValue* {
            auto it = kv.find(k);
            return it == kv.end() ? nullptr : &it->second;
        },
        hp);
}

void test_reads_released_geometry() {
    HParams hp;
    std::string err = parse_map(ergo_kv(), hp);
    expect(err.empty(), "released geometry parses: " + err);
    expect(hp.n_layers == 64 && hp.hidden == 4096 && hp.vocab == 262144, "layers, hidden, vocab");
    expect(hp.n_heads == 64 && hp.n_kv == 8 && hp.head_dim == 128, "heads, kv heads, head_dim");
    expect(hp.window == 512 && hp.global_every == 4, "window and global period");
    expect(hp.n_dense == 1 && hp.dense_ff == 32768, "one dense layer of 32768");
    expect(hp.n_expert == 256 && hp.top_k == 8 && hp.expert_ff == 8192 && hp.shared_ff == 8192, "experts");
    expect(hp.scaling > 2.828 && hp.scaling < 2.829, "routed scaling sqrt(8)");
    expect(hp.eps > 0.9e-6 && hp.eps < 1.1e-6, "rms eps");
}

void test_layer_kinds() {
    HParams hp;
    const std::string err = parse_map(ergo_kv(), hp);
    expect(err.empty(), "layer-kinds fixture parses: " + err);
    if (!err.empty()) return;
    expect(!hp.is_global(0) && !hp.is_global(1) && !hp.is_global(2) && hp.is_global(3), "layer 3 is the first global");
    expect(hp.is_global(63) && !hp.is_global(62), "the last layer is global");
    int globals = 0;
    for (int64_t l = 0; l < hp.n_layers; ++l) globals += hp.is_global(l) ? 1 : 0;
    expect(globals == 16, "16 global layers of 64");
    expect(hp.is_dense(0) && !hp.is_dense(1), "only layer 0 is dense");
}

void test_expert_blob_and_kv_bytes() {
    HParams hp;
    const std::string err = parse_map(ergo_kv(), hp);
    expect(err.empty(), "expert/kv fixture parses: " + err);
    if (!err.empty()) return;
    // up [4096 -> 8192] and down [8192 -> 4096] in MXFP4: 17 bytes per 32 values, 34 MiB, already 4 KiB aligned.
    expect(hp.expert_blob_bytes() == 35651584ull, "expert blob is 35,651,584 bytes");
    expect(hp.expert_blob_bytes() % 4096 == 0, "expert blob is 4 KiB aligned");
    // fp8 KV at 256K: 16 global layers hold every position, 48 sliding layers only the 512-token window.
    const uint64_t per_pos = 2ull * 8 * 128;  // K and V, 8 kv heads, head_dim 128, one byte each
    const uint64_t want = 16ull * 262144 * per_pos + 48ull * 512 * per_pos;
    expect(hp.kv_bytes(262144, 1) == want, "fp8 KV bytes at 256K");
    expect(hp.kv_bytes(100, 1) == 64ull * 100 * per_pos, "short context: every layer holds every position");
}

void expect_refused(const char* key, const MetaValue* replace, const char* needle) {
    auto kv = ergo_kv();
    if (replace) kv[key] = *replace;
    else kv.erase(key);
    HParams hp;
    std::string err = parse_map(kv, hp);
    expect(err.find(needle) != std::string::npos,
           std::string("refuses ") + key + ": got '" + err + "', want '" + needle + "'");
}

void test_refuses_what_the_engine_cannot_run() {
    const MetaValue other_arch = s("ernie55"), zero = u(0), kv_not_dividing = u(5), too_many_used = u(300),
                    unaligned_ff = u(8200), unaligned_dense_ff = u(32770), unaligned_hidden = u(4097),
                    dense_covers_all = u(64), half = f(0.5), half_width = u(64),
                    two_shared = u(2), huge = u(uint64_t(1) << 62), string_count = s("64");
    expect_refused("general.architecture", &other_arch, "requires 'ergo'");
    expect_refused("general.architecture", nullptr, "general.architecture");
    expect_refused("ergo.block_count", nullptr, "ergo.block_count");
    expect_refused("ergo.expert_count", &zero, "ergo.expert_count");
    expect_refused("ergo.attention.head_count_kv", &kv_not_dividing, "head_count_kv");
    expect_refused("ergo.expert_used_count", &too_many_used, "expert_used_count");
    expect_refused("ergo.expert_feed_forward_length", &unaligned_ff, "multiple of 32");
    expect_refused("ergo.expert_shared_feed_forward_length", &unaligned_ff, "multiple of 32");
    expect_refused("ergo.feed_forward_length", &unaligned_dense_ff, "multiple of 32");
    expect_refused("ergo.embedding_length", &unaligned_hidden, "multiple of 32");
    expect_refused("ergo.first_dense_blocks", &dense_covers_all, "first_dense_blocks");
    expect_refused("ergo.attention.sliding_window", &zero, "sliding_window");
    // a float where a count belongs would truncate to 0 and divide by zero later: refused up front
    expect_refused("ergo.attention.head_count_kv", &half, "head_count_kv");
    expect_refused("ergo.attention.global_every_n_layers", &half, "global_every_n_layers");
    // a string where a count belongs is not silently turned into a number
    expect_refused("ergo.block_count", &string_count, "is not an integer");
    expect_refused("ergo.block_count", &huge, "block_count");
    // the dense MLP width is required when there is a dense layer
    expect_refused("ergo.feed_forward_length", nullptr, "feed_forward_length");
    // written by the converter, supported at one value only
    expect_refused("ergo.attention.value_length", &half_width, "value_length");
    expect_refused("ergo.attention.value_length", nullptr, "value_length");
    expect_refused("ergo.rope.dimension_count", &half_width, "rope.dimension_count");
    expect_refused("ergo.expert_shared_count", &two_shared, "expert_shared_count");
}

void test_refuses_non_finite_float() {
    const MetaValue inf = f(INFINITY);
    expect_refused("ergo.attention.layer_norm_rms_epsilon", &inf, "layer_norm_rms_epsilon");
}

void test_size_overflow_is_refused() {
    // parse() caps these at kMaxDim, but the geometry math must not wrap if a pack ever exceeds it.
    HParams huge;
    huge.n_layers = 1;
    huge.hidden = int64_t(1) << 40;
    huge.expert_ff = int64_t(1) << 40;
    huge.shared_ff = kMxfp4Block;
    huge.n_heads = 1;
    huge.n_kv = 1;
    huge.top_k = 1;
    huge.n_expert = 1;
    expect(huge.expert_blob_bytes() == 0, "an expert blob that does not fit is 0");
    const std::string err = detail::check_shape(huge);
    expect(err.find("expert_feed_forward_length") != std::string::npos,
           "check_shape refuses an expert blob that does not fit: got '" + err + "'");
    HParams kv_huge;
    kv_huge.n_kv = int64_t(1) << 40;
    kv_huge.head_dim = int64_t(1) << 40;
    expect(kv_huge.kv_bytes(1, 1) == 0, "KV bytes that do not fit are 0");
}

void test_default_hparams_is_global_safe() {
    HParams hp;
    expect(!hp.is_global(0), "a default HParams has no global layers");
}

void test_no_dense_layer() {
    auto kv = ergo_kv();
    kv["ergo.first_dense_blocks"] = u(0);
    kv.erase("ergo.feed_forward_length");  // no dense layer, so no dense width is needed
    HParams hp;
    const std::string err = parse_map(kv, hp);
    expect(err.empty(), "first_dense_blocks = 0 parses without feed_forward_length: " + err);
    expect(!hp.is_dense(0), "with no dense layer, layer 0 is MoE");
    expect(hp.kv_bytes(-1, 1) == 0 && hp.kv_bytes(0, 1) == 0, "no positions, no KV bytes");
}
}  // namespace

int main() {
    test_reads_released_geometry();
    test_layer_kinds();
    test_expert_blob_and_kv_bytes();
    test_refuses_what_the_engine_cannot_run();
    test_refuses_non_finite_float();
    test_size_overflow_is_refused();
    test_default_hparams_is_global_safe();
    test_no_dense_layer();
    std::printf("ergo_hparams_test: %s\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}
