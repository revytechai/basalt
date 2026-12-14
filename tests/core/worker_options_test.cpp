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

    std::printf("worker_options: %s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
