// tests/offload/host_experts_test.cpp - HostExperts, the host side of MoeHandoff, is the engine's own CPU expert pool: rows rounded by
// native_quant_act, each expert's rows run by ExpertPool::run_split_multi_native, outputs bit for bit what the single-token reference
// (native_gu_rows, native_quant_h, native_down_rows) gives for each pair, whatever the number of rows an expert has (more than
// kernels::cpu::MAXT go in more than one job). No device kernels: the stream runs over the recording device only for its RAM places.
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/offload/host_experts.hpp"
#include "mxfp8_blobs.hpp"
#include "recording_backend.hpp"

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt;
namespace cpu = basalt::kernels::cpu;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

int main() {
    constexpr int kExperts = 6, kEmbd = 128, kFf = 128, kRows = 12;
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(GGML_TYPE_MXFP8, GGML_TYPE_MXFP8, kEmbd, kFf, f, err, 0.0f)) {
        std::fprintf(stderr, "native_fmt: %s\n", err.c_str());
        return 1;
    }
    fake::RecDevice dev;
    offload::Spec spec;
    spec.n_layers = 1;
    spec.n_expert = kExperts;
    spec.card_slots = 0;
    spec.homes = offload::ExpertHomes::plan(offload::Budgets::all_in_ram(kExperts, 0));
    spec.expert_bytes.assign((size_t) kExperts, f.bytes);
    offload::ExpertHomes homes(spec);
    offload::ExpertStream stream(dev, homes);
    CHECK(stream.open().ok);
    std::vector<std::vector<uint8_t>> blobs;
    for (int e = 0; e < kExperts; ++e) {
        blobs.push_back(mxfp8::make_blob(f, 900 + (uint32_t) e));
        std::memcpy(stream.ram_ptr(0, e), blobs.back().data(), f.bytes);
    }

    offload::HostExpertsSpec hs;
    hs.fmt = backend::ExpertFormat::Mxfp8;
    hs.n_embd = kEmbd;
    hs.n_ff = kFf;
    hs.rows_max = kRows;
    hs.workers = 3;
    offload::HostExperts host(stream, hs);
    CHECK(host.open().ok);
    offload::HostHooks hooks = host.hooks();

    std::mt19937 rng(5);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<float> x((size_t) kRows * kEmbd), rounded(x.size());
    for (float& v : x) v = dist(rng);
    hooks.quantise(kRows, x.data(), rounded.data());

    // the rounded rows are the Q8_0 values the CPU's own quantiser gives
    std::vector<std::vector<uint8_t>> act((size_t) kRows, std::vector<uint8_t>(std::max<size_t>(f.act_bytes, 64)));
    for (int r = 0; r < kRows; ++r) {
        cpu::native_quant_act(f, &x[(size_t) r * kEmbd], act[(size_t) r].data());
        std::vector<float> want(kEmbd);
        ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(act[(size_t) r].data(), want.data(), kEmbd);
        CHECK(std::memcmp(want.data(), &rounded[(size_t) r * kEmbd], kEmbd * 4) == 0);
    }

    // pairs: expert 2 takes ten rows (two jobs: more than MAXT), expert 4 three rows, expert 1 one row; pair index = row * 2 + slot
    std::vector<offload::HostPair> pairs;
    for (int r = 0; r < 10; ++r) pairs.push_back({r * 2, r, 2});
    for (int r : {1, 5, 11}) pairs.push_back({r * 2 + 1, r, 4});
    pairs.push_back({11 * 2, 11, 1});
    std::vector<float> out((size_t) kRows * 2 * kEmbd, -7.0f);
    const backend::Outcome o = hooks.compute(0, pairs, rounded.data(), out.data());
    CHECK(o.ok);
    for (const offload::HostPair& hp : pairs) {
        std::vector<float> ff(kFf), ref(kEmbd);
        std::vector<uint8_t> hq(std::max<size_t>(f.h_bytes, 64));
        const void* a = act[(size_t) hp.row].data();
        float* pf = ff.data();
        cpu::native_gu_rows(f, blobs[(size_t) hp.expert].data(), &a, 1, &pf, 0, kFf);
        cpu::native_quant_h(f, ff.data(), hq.data());
        const void* h = hq.data();
        float* pr = ref.data();
        cpu::native_down_rows(f, blobs[(size_t) hp.expert].data(), &h, 1, &pr, 0, kEmbd);
        CHECK(std::memcmp(ref.data(), &out[(size_t) hp.pair * kEmbd], kEmbd * 4) == 0);
    }
    // a pair no one asked for is left alone
    CHECK(out[(size_t) 1 * kEmbd] == -7.0f && out[(size_t) 2 * kEmbd - 1] == -7.0f);   // pair 1: row 0, second slot

    if (g_fail) return 1;
    std::printf("host_experts_test: ok\n");
    return 0;
}
