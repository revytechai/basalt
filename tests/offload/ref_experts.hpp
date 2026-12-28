// tests/offload/ref_experts.hpp - the engine's CPU expert pool over every expert of every layer in RAM: the routed rows of the double references of forward_vulkan_test and
// model_vulkan_test (the two used to carry a copy each; they differ in what they put in RAM and in the pool's format, which the caller says).
#pragma once

#include "basalt/offload/expert_homes.hpp"
#include "basalt/offload/expert_stream.hpp"
#include "basalt/offload/host_experts.hpp"
#include "vulkan_test.hpp"

#include <cstring>
#include <memory>
#include <vector>

struct RefExpertsBase {
    vkt::Env env;
    std::unique_ptr<basalt::offload::ExpertHomes> homes;
    std::unique_ptr<basalt::offload::ExpertStream> stream;
    std::unique_ptr<basalt::offload::HostExperts> host;
    basalt::offload::HostHooks hooks;
    bool ok = false;
    int n_embd = 0;

    // every expert of every layer in RAM: `bytes(l, x)` the size of expert x's blob in layer l, `blob(l, x)` its bytes (a std::vector<uint8_t>), `hs` the pool's format and sizes
    template <class Bytes, class Blob>
    void open_all_in_ram(int layers, int experts, Bytes&& bytes, Blob&& blob, basalt::offload::HostExpertsSpec hs) {
        namespace off = basalt::offload;
        n_embd = hs.n_embd;
        off::Spec spec;
        spec.n_layers = layers;
        spec.n_expert = experts;
        spec.card_slots = 0;
        spec.homes = off::ExpertHomes::plan(off::Budgets::all_in_ram(experts, 0));
        for (int l = 0; l < layers; ++l)
            for (int x = 0; x < experts; ++x) spec.expert_bytes.push_back(bytes(l, x));
        homes = std::make_unique<off::ExpertHomes>(spec);
        stream = std::make_unique<off::ExpertStream>(*env.dev, *homes);
        if (!stream->open().ok) return;
        for (int l = 0; l < layers; ++l)
            for (int x = 0; x < experts; ++x) std::memcpy(stream->ram_ptr(l, x), blob(l, x).data(), bytes(l, x));
        if (!stream->seed().ok) return;
        host = std::make_unique<off::HostExperts>(*stream, hs);
        if (!host->open().ok) return;
        hooks = host->hooks();
        ok = true;
    }
    ~RefExpertsBase() { host.reset(); stream.reset(); homes.reset(); }
    std::vector<float> rows(int layer, const std::vector<float>& x, const std::vector<int>& ids) {
        std::vector<float> rounded(x.size());
        if (hooks.quantise) hooks.quantise(1, x.data(), rounded.data());
        else rounded = x;
        std::vector<basalt::offload::HostPair> pairs;
        for (size_t j = 0; j < ids.size(); ++j) pairs.push_back({(int) j, 0, ids[j]});
        std::vector<float> out(ids.size() * (size_t) n_embd, 0.0f);
        const basalt::backend::Outcome o = hooks.compute(layer, pairs, rounded.data(), out.data());
        if (!o.ok) { std::printf("FAIL: the reference experts: %s\n", o.why.c_str()); ++vkt::g_fail; }
        return out;
    }
};
