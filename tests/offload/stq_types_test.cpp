// tests/offload/stq_types_test.cpp - the STQ-Trellis (PAIR1) types the shaders read against the engine's own, by number, and every other type refused by its number wherever one comes in.
//
// The engine's constants for these types change with its kernels: when it learned the rates below 24, a type computed from them named another rate and still compiled. So the numbers stand here
// as numbers, 192 to 212 for 24 to 64 halfwords a tile and codewords of 16 bits, and neither the engine's constants nor the backend's are used to work them out.
// The op itself (stq_rows) refuses the same types in vulkan_stq_parity refusals. No device, no pack.
#include "basalt/backend/stq_types.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/models/qwen4a3b/vulkan_model.hpp"
#include "basalt/offload/host_experts.hpp"
#include "basalt/offload/moe_handoff.hpp"
#include "basalt/offload/pack_reader.hpp"
#include "recording_backend.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace basalt;
namespace cpu = basalt::kernels::cpu;

static int g_fail = 0;
#define CHECK_MSG(c, ...)                                                     \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #c); \
            std::fprintf(stderr, __VA_ARGS__);                                \
            std::fprintf(stderr, "\n");                                       \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

namespace {

constexpr int kEmbd = 128, kFf = 128, kExperts = 2;
constexpr uint64_t kCells = 128 * 128;

uint64_t blob_bytes(int rate) { return 3 * (kCells * (uint64_t) rate / 128) + 6 * (kEmbd + kFf); }   // three trellises, then six fp16 vectors

// what each place where a type comes in says of a layer whose second expert is of `type`; empty: it takes the type
struct Said { std::string reader, model, host, handoff; };

Said ask(int type) {
    Said s;
    uint64_t bytes = 0;
    if (!offload::known_expert_blob_bytes(type, kEmbd, kFf, bytes)) s.reader = "no size for type " + std::to_string(type);

    offload::PackProfile profile{};
    profile.n_layers = 1;
    profile.n_expert = kExperts;
    profile.n_embd = kEmbd;
    profile.ff = kFf;
    offload::Pack pack;
    pack.profile = &profile;
    pack.experts.expert_bytes = {{blob_bytes(24), blob_bytes(24 + 2 * (type - 192))}};   // the sizes are what makes it a layer with a type an expert
    pack.experts.expert_gu_type = {{192, type}};
    const std::string why = models::qwen4a3b::refusal(pack);
    if (why.find("expert 1") != std::string::npos) s.model = why;   // (this pack has no tensors either, which is refused after the experts)

    fake::RecDevice dev;
    offload::Spec spec;
    spec.n_layers = 1;
    spec.n_expert = kExperts;
    spec.card_slots = kExperts;
    spec.homes = offload::ExpertHomes::plan(offload::Budgets::all_in_ram(kExperts, kExperts));
    spec.expert_bytes = {blob_bytes(24), blob_bytes(24 + 2 * (type - 192))};
    offload::ExpertHomes homes(spec);
    offload::ExpertStream stream(dev, homes);
    CHECK_MSG(stream.open().ok, "the stream");
    offload::HostExpertsSpec hs;
    hs.fmt = backend::ExpertFormat::Stq;
    hs.n_embd = kEmbd;
    hs.n_ff = kFf;
    hs.n_expert = kExperts;
    hs.expert_types = {192, type};
    hs.rows_max = 1;
    hs.workers = 1;
    s.host = offload::HostExperts(stream, hs).open().why;
    offload::HandoffConfig cfg;
    cfg.rows_max = 1;
    cfg.k = 1;
    cfg.n_embd = kEmbd;
    cfg.n_ff = kFf;
    cfg.n_expert = kExperts;
    cfg.fmt = backend::ExpertFormat::Stq;
    cfg.expert_types = hs.expert_types;
    s.handoff = offload::MoeHandoff(dev, homes, stream, cfg).open().why;
    return s;
}

// the 21 types the shaders read are the engine's types of the same rates, and codewords
void the_numbers() {
    for (int i = 0; i < 21; ++i) {
        const int type = 192 + i, rate = 24 + 2 * i;
        CHECK_MSG(backend::stq_type_read(type) && backend::stq_type_rate(type) == rate && backend::stq_rate_type(rate) == type, "the backend's type %d: %d halfwords, type %d", type,
                  backend::stq_type_rate(type), backend::stq_rate_type(rate));
        CHECK_MSG(cpu::stq_pair_supported(type) && cpu::stq_pair_n(type) == rate, "the engine reads type %d as %d halfwords a tile, the shaders as %d", type, cpu::stq_pair_n(type), rate);
        CHECK_MSG(cpu::stq_pair_window(type) == 16, "the engine's codewords of type %d have %d bits, the shaders' 16", type, cpu::stq_pair_window(type));
        CHECK_MSG(cpu::stq_pair_matrix_bytes(type, kEmbd, kFf) == kCells * (size_t) rate / 128, "type %d: the engine's matrix has %zu bytes", type, cpu::stq_pair_matrix_bytes(type, kEmbd, kFf));
        uint64_t bytes = 0;
        CHECK_MSG(offload::known_expert_blob_bytes(type, kEmbd, kFf, bytes) && bytes == blob_bytes(rate), "type %d: the reader's blob has %llu bytes, not %llu", type, (unsigned long long) bytes,
                  (unsigned long long) blob_bytes(rate));
        const Said s = ask(type);
        CHECK_MSG(s.reader.empty() && s.model.empty() && s.host.empty() && s.handoff.empty(), "type %d is refused: %s | %s | %s | %s", type, s.reader.c_str(), s.model.c_str(), s.host.c_str(),
                  s.handoff.c_str());
    }
    for (const int type : {40, 164, 191, 213, 228}) CHECK_MSG(!backend::stq_type_read(type), "type %d", type);
}

// the engine's own kernels read 213 to 227 too: rates below 24, and codewords of 18 bits
void the_others_are_refused_by_number() {
    for (int type = 213; type <= 227; ++type) {
        const Said s = ask(type);
        const std::string number = "type " + std::to_string(type);
        CHECK_MSG(!s.reader.empty(), "the pack reader knows a size for type %d", type);
        for (const auto& [where, why] : {std::pair{"the model", &s.model}, std::pair{"the host's experts", &s.host}, std::pair{"the hand-off", &s.handoff}})
            CHECK_MSG(why->find(number) != std::string::npos && why->find("192 to 212") != std::string::npos, "%s, given type %d, said: \"%s\"", where, type, why->c_str());
    }
}

}  // namespace

int main() {
    the_numbers();
    the_others_are_refused_by_number();
    std::printf("stq_types_test: %s\n", g_fail == 0 ? "ok" : "FAILED");
    return g_fail == 0 ? 0 : 1;
}
