// src/core/worker_options.cpp - see basalt/core/worker_options.hpp
#include "basalt/core/worker_options.hpp"

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"

#include <charconv>

namespace basalt::core {

namespace {

// The whole of text as a non-negative decimal number no larger than max.
bool whole_number(const std::string& text, int64_t max, int64_t& out) {
    if (text.empty()) return false;
    const char* end = text.data() + text.size();
    auto [p, ec] = std::from_chars(text.data(), end, out);
    return ec == std::errc() && p == end && out >= 0 && out <= max;
}

// "*", "A" or "A-B" inside [0, n): the inclusive range [lo, hi].
bool parse_range(const std::string& text, int64_t n, int64_t& lo, int64_t& hi) {
    if (text == "*") {
        lo = 0;
        hi = n - 1;
        return n > 0;
    }
    const size_t dash = text.find('-');
    if (dash == std::string::npos) return whole_number(text, n - 1, lo) && (hi = lo, true);
    return whole_number(text.substr(0, dash), n - 1, lo) && whole_number(text.substr(dash + 1), n - 1, hi) && lo <= hi;
}

// The experts part: a range, or %M=R.
bool parse_experts(const std::string& text, int64_t n_expert, std::set<int64_t>& out) {
    out.clear();
    if (!text.empty() && text[0] == '%') {
        const size_t eq = text.find('=');
        int64_t m = 0, r = 0;
        if (eq == std::string::npos || !whole_number(text.substr(1, eq - 1), n_expert, m) || m == 0 ||
            !whole_number(text.substr(eq + 1), m - 1, r))
            return false;
        for (int64_t e = r; e < n_expert; e += m) out.insert(e);
        return true;
    }
    int64_t lo = 0, hi = 0;
    if (!parse_range(text, n_expert, lo, hi)) return false;
    for (int64_t e = lo; e <= hi; ++e) out.insert(e);
    return true;
}

}  // namespace

bool parse_endpoint(const std::string& text, const char* flag, Endpoint& out, std::string& err) {
    std::string host, port;
    const std::string said = std::string(flag) + ": ";
    if (!text.empty() && text[0] == '[') {
        const size_t close = text.find(']');
        if (close == std::string::npos || close + 1 >= text.size() || text[close + 1] != ':') {
            err = said + "a bracketed host is [HOST]:PORT, got '" + text + "'";
            return false;
        }
        host = text.substr(1, close - 1);
        port = text.substr(close + 2);
    } else {
        const size_t colon = text.find(':');
        if (colon == std::string::npos || text.find(':', colon + 1) != std::string::npos) {
            err = said + "HOST:PORT (an IPv6 host in brackets), got '" + text + "'";
            return false;
        }
        host = text.substr(0, colon);
        port = text.substr(colon + 1);
    }
    int64_t p = 0;
    if (host.empty() || !whole_number(port, 65535, p) || p == 0) {
        err = said + "a host and a port 1..65535, got '" + text + "'";
        return false;
    }
    out.host = host;
    out.port = (int) p;
    return true;
}

bool parse_expert_set(const std::string& text, int64_t n_layers, int64_t n_expert, ExpertSet& out, std::string& err) {
    const size_t slash = text.find('/');
    int64_t lo = 0, hi = 0;
    std::set<int64_t> experts;
    if (slash == std::string::npos || !parse_range(text.substr(0, slash), n_layers, lo, hi) ||
        !parse_experts(text.substr(slash + 1), n_expert, experts)) {
        err = "worker-experts: LAYERS/EXPERTS inside the model's " + std::to_string(n_layers) + " layers and " +
              std::to_string(n_expert) + " experts (* or A-B or A; experts also %M=R), got '" + text + "'";
        return false;
    }
    out.clear();
    for (int64_t l = lo; l <= hi; ++l)
        for (int64_t e : experts) out.insert({l, e});
    return true;
}

std::string worker_pack_refusal(const kernels::cpu::ExpertLayout& layout) {
    const auto own_format = [](int type) { return kernels::cpu::exl3_supported(type) || kernels::cpu::stq_pair_supported(type); };
    for (size_t l = 0; l < layout.fmt.size(); ++l) {
        const auto& f = layout.fmt[l];
        const auto layer = (int64_t) l;
        const char* why = own_format(f.gu_type) || own_format(f.up_type) || own_format(f.d_type) ? "are EXL3/STQ" : nullptr;
        for (int64_t e = 0; why == nullptr && layout.has_per_expert(layer) && e < layout.n_expert; ++e)
            if (layout.gu_type(layer, e) != f.gu_type || layout.d_type(layer, e) != f.d_type || layout.up_type(layer, e) != f.up_type)
                why = "have formats of their own";
        if (why != nullptr)
            return "layer " + std::to_string(l) + "'s experts " + why + ": an expert worker cannot compute them (remove --expert-worker or --worker-connect)";
    }
    return {};
}

std::string worker_flag_conflict(bool expert_worker, bool listen_given, bool experts_given, bool connect_given, bool allow_network) {
    if (!expert_worker && allow_network) return "--worker-allow-network is for --expert-worker: add --expert-worker or remove it";
    if (expert_worker && connect_given) return "--expert-worker and --worker-connect exclude each other";
    if (expert_worker && (!listen_given || !experts_given))
        return "--expert-worker needs --worker-listen HOST:PORT and --worker-experts LAYERS/EXPERTS";
    if (!expert_worker && connect_given && (listen_given || experts_given))
        return "the worker flags --worker-listen/--worker-experts cannot be combined with --worker-connect";
    if (!expert_worker && (listen_given || experts_given))
        return "--worker-listen and --worker-experts are for --expert-worker: add --expert-worker or remove them";
    return {};
}

std::string worker_adapter_refusal(bool expert_worker, bool connect_given, bool any, bool for_experts) {
    if (expert_worker && any) return "--expert-worker takes no --adapter: a worker computes its experts from the model file alone. Give the adapter to the main process";
    if (connect_given && for_experts)
        return "an adapter that changes routed experts does not go with --worker-connect: the worker would compute its experts without it. "
               "Leave the adapter or the worker out; an adapter that leaves the routed experts alone works with a worker";
    return {};
}

int adapt_every_for_run(int adapt_every, bool remote_worker) {
    return remote_worker ? 0 : adapt_every;
}

}  // namespace basalt::core
