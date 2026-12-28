// tests/offload/auto_size_plan.cpp - not a test: the placement the program would choose for a pack, for cards of given sizes, with no device and no model run (the plan alone).
//   auto_size_plan PACK [--kv int8] [--max-context N] [--expert-cache N] [--host-gib G] GIB...
// Each GIB is a card whose driver gives that many GiB free (a memory budget); the line is the one the start prints, or the refusal.
#include "basalt/models/qwen4a3b/op_options.hpp"
#include "basalt/models/qwen4a3b/offload_profile.hpp"
#include "basalt/offload/pack_reader.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace q4 = basalt::models::qwen4a3b;

int main(int argc, char** argv) {
    if (argc < 3) { std::printf("usage: auto_size_plan PACK [--kv int8] [--max-context N] [--expert-cache N] [--host-gib G] GIB...\n"); return 2; }
    const std::string path = argv[1];
    bool int8 = false, ctx_given = false;
    long long ctx = 0;
    int slots = 0;
    double host_gib = 96;
    q4::Reserves reserves;
    std::vector<double> cards;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--kv" && i + 1 < argc) int8 = std::string(argv[++i]) == "int8";
        else if (a == "--max-context" && i + 1 < argc) { ctx = std::atoll(argv[++i]); ctx_given = true; }
        else if (a == "--expert-cache" && i + 1 < argc) slots = std::atoi(argv[++i]);
        else if (a == "--host-gib" && i + 1 < argc) host_gib = std::atof(argv[++i]);
        else if (a == "--vram-reserve-mib" && i + 1 < argc) { reserves.vram_mib = std::atoi(argv[++i]); reserves.vram_given = true; }
        else if (a == "--ram-reserve-mib" && i + 1 < argc) reserves.ram_mib = std::atoll(argv[++i]);
        else cards.push_back(std::atof(a.c_str()));
    }
    basalt::offload::Pack pack;
    std::string err;
    if (!basalt::offload::read_pack(path, basalt::offload::kQwen4A3b, pack, err)) { std::printf("REFUSED: %s\n", err.c_str()); return 1; }
    const std::string why = q4::refusal(pack);
    if (!why.empty()) { std::printf("REFUSED: %s\n", why.c_str()); return 1; }
    const int n_expert = (int) basalt::offload::kQwen4A3b.n_expert;
    for (const double gib : cards) {
        basalt::backend::Capabilities c;
        c.total_bytes = c.free_bytes = (uint64_t) (gib * 1073741824.0);
        c.free_source = basalt::backend::FreeBytesSource::Budget;
        const q4::Sizing s = q4::start_sizing(pack, c, (uint64_t) (host_gib * 1073741824.0), q4::start_options(ctx, slots, n_expert, int8), {ctx_given, slots > 0}, n_expert, reserves);
        std::printf("%5.1f GiB card: %s\n", gib, s.ok ? s.line.c_str() : ("REFUSED: " + s.err).c_str());
    }
    return 0;
}
