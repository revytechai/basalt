// tests/core/worker_options_test.cpp - a basalt expert worker's options: where it listens and which experts it holds.
// CPU only.
#include "basalt/core/worker_options.hpp"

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
    // 2816: a main process with a remote expert worker keeps the VRAM experts as loaded (the adaptive tier would swap the
    // worker's experts, marked not resident so their activations reach the pool, back in and evict local ones)
    check(adapt_every_for_run(4, false) == 4 && adapt_every_for_run(1, false) == 1, "no worker: the adaptive tier keeps its period");
    check(adapt_every_for_run(4, true) == 0 && adapt_every_for_run(0, true) == 0, "a remote worker: the adaptive tier is off");

    // 2816: the worker flags' combinations, refused by the start's sources step (listen and experts are the worker's own)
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

}

int main() {
    std::string err;
    Endpoint ep;
    check(parse_endpoint("127.0.0.1:7100", ep, err) && ep.host == "127.0.0.1" && ep.port == 7100, "host:port");
    check(parse_endpoint("[fd00::2]:7100", ep, err) && ep.host == "fd00::2" && ep.port == 7100, "a bracketed IPv6 host");
    check(!parse_endpoint("127.0.0.1", ep, err) && !err.empty(), "no port is refused with a reason");
    check(!parse_endpoint("127.0.0.1:0", ep, err), "port 0 is refused");
    check(!parse_endpoint("127.0.0.1:65536", ep, err), "a port past 65535 is refused");
    check(!parse_endpoint("127.0.0.1:71x", ep, err), "a port with junk is refused");
    check(!parse_endpoint(":7100", ep, err), "an empty host is refused");
    check(!parse_endpoint("fd00::2:7100", ep, err), "an unbracketed IPv6 host is refused (the port would be ambiguous)");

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

    worker_mode_checks();

    std::printf("worker_options: %s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
