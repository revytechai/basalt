// tests/core/worker_options_test.cpp - a basalt expert worker's options: where it listens and which experts it holds.
// CPU only.
#include "basalt/core/worker_options.hpp"

#include "basalt/core/expert_worker.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/platform/socket.hpp"

#include <cstdio>
#include <string>

using namespace basalt::core;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("worker_options: %s -> %s\n", what.c_str(), ok ? "ok" : "FAILED");
    failures |= !ok;
}
}  // namespace

void worker_mode_checks() {
    // A main process with a remote expert worker keeps the VRAM experts as loaded (the adaptive tier would swap the
    // worker's experts, marked not resident so their activations reach the pool, back in and evict local ones)
    check(adapt_every_for_run(4, false) == 4 && adapt_every_for_run(1, false) == 1, "no worker: the adaptive tier keeps its period");
    check(adapt_every_for_run(4, true) == 0 && adapt_every_for_run(0, true) == 0, "a remote worker: the adaptive tier is off");

    // The worker flags' combinations, refused by the start's sources step (listen and experts are the worker's own)
    check(!worker_flag_conflict(false, true, false, true).empty(), "connect with listen is refused");
    check(!worker_flag_conflict(false, false, true, true).empty(), "connect with experts is refused");
    check(!worker_flag_conflict(false, true, false, false).empty(), "listen without --expert-worker is refused");
    check(!worker_flag_conflict(false, false, true, false).empty(), "experts without --expert-worker is refused");
    check(!worker_flag_conflict(true, false, false, true).empty(), "--expert-worker with --worker-connect is refused");
    check(worker_flag_conflict(false, true, false, false).find("--expert-worker") != std::string::npos,
          "the refusal of listen alone names --expert-worker");
    // a main process given the worker's own flags is refused for the combination, not told to add --expert-worker
    const std::string with_listen = worker_flag_conflict(false, true, false, true);
    check(with_listen.find("--worker-connect") != std::string::npos && with_listen.find("cannot be combined") != std::string::npos &&
              with_listen.find("--expert-worker") == std::string::npos,
          "connect with listen names the combination and does not advise --expert-worker");
    const std::string with_experts = worker_flag_conflict(false, false, true, true);
    check(with_experts.find("--worker-connect") != std::string::npos && with_experts.find("cannot be combined") != std::string::npos &&
              with_experts.find("--expert-worker") == std::string::npos,
          "connect with experts names the combination and does not advise --expert-worker");
    // --expert-worker needs both of its own flags
    check(!worker_flag_conflict(true, true, false, false).empty(), "--expert-worker without experts is refused");
    check(!worker_flag_conflict(true, false, true, false).empty(), "--expert-worker without listen is refused");
    const std::string missing = worker_flag_conflict(true, true, false, false);
    check(missing.find("--worker-listen") != std::string::npos && missing.find("--worker-experts") != std::string::npos,
          "the refusal names the two flags the worker needs");
    check(worker_flag_conflict(true, true, true, false).empty(), "a worker with its address and experts is fine");
    check(worker_flag_conflict(false, false, false, true).empty(), "the main process alone is fine");
    check(worker_flag_conflict(false, false, false, false).empty(), "no worker flag is fine");
    check(worker_flag_conflict(true, true, true, false, true).empty(), "a worker may be allowed the network");
    check(worker_flag_conflict(false, false, false, true, true).find("--worker-allow-network") != std::string::npos &&
              !worker_flag_conflict(false, false, false, false, true).empty(),
          "--worker-allow-network without --expert-worker is refused");
}

// Two layers of four experts, Q4_K gate, up and down; `gu` and `d` give layer 1's experts other types from `own` on.
basalt::kernels::cpu::ExpertLayout pack(int gu, int d, bool per_expert, int own) {
    basalt::kernels::cpu::ExpertLayout lay;
    lay.native = true;
    lay.n_layers = 2;
    lay.n_expert = 4;
    lay.fmt.resize(2);
    for (auto& f : lay.fmt) f.gu_type = f.up_type = f.d_type = 12;
    if (!per_expert) {
        lay.fmt[1].gu_type = lay.fmt[1].up_type = gu;
        lay.fmt[1].d_type = d;
        return lay;
    }
    lay.expert_bytes = {{}, {64, 64, 64, 64}};
    lay.expert_gu_type = lay.expert_up_type = lay.expert_d_type = {{}, {12, 12, 12, 12}};
    for (size_t e = (size_t) own; e < 4; ++e) {
        lay.expert_gu_type[1][e] = lay.expert_up_type[1][e] = gu;
        lay.expert_d_type[1][e] = d;
    }
    return lay;
}

void pack_checks() {
    using basalt::kernels::cpu::kExl3TypeBase;
    using basalt::kernels::cpu::kStqPairTypeBase;
    check(worker_pack_refusal(pack(12, 12, false, 0)).empty(), "a pack of one ggml format is fine");
    check(worker_pack_refusal(pack(12, 12, true, 4)).empty(), "experts listed one by one in the layer's format are fine");
    check(worker_pack_refusal({}).empty(), "a model without experts is fine");
    const std::string exl3 = worker_pack_refusal(pack(kExl3TypeBase + 4, kExl3TypeBase + 4, false, 0));
    check(exl3.find("layer 1's") != std::string::npos && exl3.find("EXL3/STQ") != std::string::npos, "EXL3 experts are refused: " + exl3);
    check(!worker_pack_refusal(pack(kStqPairTypeBase, kStqPairTypeBase, false, 0)).empty(), "STQ experts of one rate are refused");
    check(!worker_pack_refusal(pack(12, kStqPairTypeBase + 3, false, 0)).empty(), "an STQ down projection alone is refused");
    for (const int up : {kExl3TypeBase + 4, kStqPairTypeBase + 1}) {   // the loader refuses these too: this rule does not lean on it
        auto lay = pack(12, 12, false, 0);
        lay.fmt[1].up_type = up;
        check(worker_pack_refusal(lay).find("EXL3/STQ") != std::string::npos, "an up projection of type " + std::to_string(up) + " alone is refused");
    }
    const std::string mixed = worker_pack_refusal(pack(kStqPairTypeBase + 2, kStqPairTypeBase + 2, true, 3));
    check(mixed.find("layer 1's") != std::string::npos, "one expert of another rate is refused, the last one too: " + mixed);
}

void adapter_checks() {
    check(worker_adapter_refusal(false, false, true, true).empty(), "adapters without a worker are none of its business");
    check(worker_adapter_refusal(false, true, true, false).empty(), "an adapter that leaves the routed experts alone goes with a worker");
    check(worker_adapter_refusal(true, false, false, false).empty() && worker_adapter_refusal(false, true, false, false).empty(), "and so does none at all");
    const std::string experts = worker_adapter_refusal(false, true, true, true), worker = worker_adapter_refusal(true, false, true, false);
    check(experts.find("--worker-connect") != std::string::npos && experts.find("routed experts") != std::string::npos, "one that changes them is refused: " + experts);
    check(worker.find("--expert-worker") != std::string::npos && worker.find("main process") != std::string::npos, "a worker takes no adapter of its own: " + worker);
}

void listener_checks() {
    std::string err;
    auto l = open_worker_listener({"127.0.0.1", 0}, false, err);
    check(l != nullptr && listening_text(*l) == "listening on 127.0.0.1:" + std::to_string(l->port()) + " (not authenticated, not encrypted)",
          "the start line names the address and what the link lacks, on loopback too");
    check(open_worker_listener({"0.0.0.0", 0}, false, err) == nullptr, "an address other machines reach is refused");
    for (const char* part : {"0.0.0.0", "not a loopback address", "no authentication and no encryption", "private network only", "--worker-allow-network"})
        check(err.find(part) != std::string::npos, "the refusal says '" + std::string(part) + "'");
    l = open_worker_listener({"0.0.0.0", 0}, true, err);
    check(l != nullptr && listening_text(*l).find("0.0.0.0:") != std::string::npos, "and taken with --worker-allow-network");
}

void endpoint_checks() {
    std::string err;
    Endpoint ep;
    check(parse_endpoint("127.0.0.1:7100", kFlagWorkerListen, ep, err) && ep.host == "127.0.0.1" && ep.port == 7100, "host:port");
    check(parse_endpoint("[fd00::2]:7100", kFlagWorkerListen, ep, err) && ep.host == "fd00::2" && ep.port == 7100, "a bracketed IPv6 host");
    check(!parse_endpoint("127.0.0.1", kFlagWorkerListen, ep, err) && !err.empty(), "no port is refused with a reason");
    check(!parse_endpoint("127.0.0.1:0", kFlagWorkerListen, ep, err), "port 0 is refused");
    check(!parse_endpoint("127.0.0.1:65536", kFlagWorkerListen, ep, err), "a port past 65535 is refused");
    check(!parse_endpoint("127.0.0.1:71x", kFlagWorkerListen, ep, err), "a port with junk is refused");
    check(!parse_endpoint(":7100", kFlagWorkerListen, ep, err), "an empty host is refused");
    check(!parse_endpoint("fd00::2:7100", kFlagWorkerListen, ep, err), "an unbracketed IPv6 host is refused (the port would be ambiguous)");
    // Every refusal names the flag that was given, so the user is sent to the one they used and not to the other one.
    for (const char* flag : {kFlagWorkerListen, kFlagWorkerConnect}) {
        for (const char* text : {"[fd00::2]7100", "127.0.0.1", "127.0.0.1:0"}) {
            check(!parse_endpoint(text, flag, ep, err) && err.find(flag) == 0,
                  std::string("the refusal of '") + text + "' names " + flag + ": " + err);
        }
    }
}

void expert_set_checks() {
    std::string err;
    ExpertSet s;
    check(parse_expert_set("*/0-127", 40, 256, s, err) && s.size() == 40 * 128 && s.count({39, 127}) && !s.count({0, 128}),
          "all layers, experts 0-127");
    check(parse_expert_set("2-3/%2=1", 40, 256, s, err) && s.size() == 2 * 128 && s.count({2, 1}) && !s.count({2, 0}) &&
              !s.count({4, 1}),
          "layers 2-3, the odd experts");
    check(parse_expert_set("*/*", 2, 4, s, err) && s.size() == 8, "everything");
    check(!parse_expert_set("*/0-256", 40, 256, s, err) && !err.empty(), "an expert past the model's is refused");
    check(!parse_expert_set("40/*", 40, 256, s, err), "a layer past the model's is refused");
    check(!parse_expert_set("3-2/*", 40, 256, s, err), "a reversed range is refused");
    check(!parse_expert_set("*/%0=0", 40, 256, s, err), "modulus 0 is refused");
    check(!parse_expert_set("*/%2=2", 40, 256, s, err), "a remainder not below the modulus is refused");
    check(!parse_expert_set("*", 40, 256, s, err), "a spec without the slash is refused");
    check(!parse_expert_set("*/1-2x", 40, 256, s, err), "junk after a number is refused");
}

int main() {
    adapter_checks();
    endpoint_checks();
    expert_set_checks();
    worker_mode_checks();
    pack_checks();
    if (basalt::platform::kTcpLinkBuilt) listener_checks();

    std::printf("worker_options: %s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
