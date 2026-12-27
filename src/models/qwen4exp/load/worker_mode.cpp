// src/models/qwen4exp/load/worker_mode.cpp - see worker_mode.hpp
#include "worker_mode.hpp"

#include "basalt/core/expert_source.hpp"
#include "basalt/core/expert_worker.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/worker_options.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/socket.hpp"
#include "context.hpp"
#include "moe/pack_identity_file.hpp"

#include <cuda_runtime.h>

#include <vector>

namespace basalt::models::qwen4exp::generate {

namespace {

constexpr const char* kTag = "basalt worker";
constexpr int kAcceptMs = 24 * 60 * 60 * 1000;   // the worker waits a day for its main process
constexpr int kHelloMs = 10 * 60 * 1000;        // the main process waits for the worker's hello while the worker loads

std::unique_ptr<basalt::core::RemoteWorker> g_remote;

// The width and the experts of the model file, which both sides must have alike: from its section table, no weight is read.
bool worker_model(const Context& context, basalt::core::WorkerModel& model, std::string& err) {
    basalt::core::ModelFile file;
    if (file.open(context.o->model, err, true) && basalt::moe::expert_identity(file.sections(), model.pack, err)) {
        model.n_embd = context.g->n_embd;
        return true;
    }
    err = "worker mode: " + err;
    return false;
}

int fail(const std::string& why) {
    basalt::log::error(kTag, "%s", why.c_str());
    return 1;
}

}  // namespace

int run_expert_worker_mode(Context& context) {
    const auto& o = *context.o;
    const auto& g = *context.g;
    if (o.worker_listen.empty() || o.worker_experts.empty()) return fail("--expert-worker needs --worker-listen HOST:PORT and --worker-experts LAYERS/EXPERTS");
    basalt::core::Endpoint ep;
    std::string err;
    if (!basalt::core::parse_endpoint(o.worker_listen, basalt::core::kFlagWorkerListen, ep, err)) return fail(err);
    basalt::core::ExpertSet held;
    if (!basalt::core::parse_expert_set(o.worker_experts, g.n_layers, g.n_expert, held, err)) return fail(err);
    if (held.empty()) return fail("--worker-experts names no expert");
    basalt::core::WorkerModel model;
    if (!worker_model(context, model, err)) return fail(err);
    basalt::core::ExpertSource* src = *context.srcp;
    if (src == nullptr) return fail("the worker needs the model's experts");
    const auto listener = basalt::core::open_worker_listener(ep, o.worker_allow_network, err);   // before the experts load: a refusal comes at once
    if (!listener) return fail(err);

    const auto& lay = basalt::kernels::cpu::expert_layout();
    basalt::core::PeerExperts local;
    if (!local.open_plain(0, g.n_layers, g.n_expert, g.n_embd, g.n_ff, nullptr, err)) return fail("worker tier: " + err);
    std::vector<int64_t> sizes;
    for (const auto& [l, e] : held) sizes.push_back((int64_t) lay.blob_size(l, e));
    if (!local.open_slots(sizes, err)) return fail("worker slots: " + err);
    int32_t slot = 0;
    uint64_t bytes = 0;
    for (const auto& [l, e] : held) {
        const uint64_t n = lay.blob_size(l, e);
        const uint8_t* b = src->blob(l, e);
        if (b == nullptr) return fail("worker: layer " + std::to_string(l) + " expert " + std::to_string(e) + " has no bytes");
        if (cudaMemcpy(const_cast<uint8_t*>(local.slot_ptr(slot)), b, n, cudaMemcpyHostToDevice) != cudaSuccess)
            return fail("worker: copy of an expert to the GPU failed");
        local.admit(l, e, slot++);
        bytes += n;
    }
    basalt::log::info(kTag, "holding %zu experts, %.2f GiB on GPU 0; %s", held.size(), (double) bytes / (1024.0 * 1024 * 1024),
                      basalt::core::listening_text(*listener).c_str());
    const std::string queue = basalt::core::short_queue_text(listener->queue(), basalt::platform::kListenQueue);
    if (!queue.empty()) basalt::log::warn(kTag, "%s", queue.c_str());
    try {
        const auto skipped = [](const std::string& why) { basalt::log::warn(kTag, "%s; waiting for the next", why.c_str()); };
        if (!basalt::core::run_expert_worker(*listener, local, held, model, kAcceptMs, err, basalt::core::kHelloTakenMs, skipped)) return fail(err);
    } catch (const std::exception& e) {
        return fail(std::string("worker listen: ") + e.what());
    }
    basalt::log::info(kTag, "the main process closed; exiting");
    return 0;
}

std::unique_ptr<basalt::core::RemoteWorker> connect_worker(Context& context, std::string& err) {
    const auto& o = *context.o;
    basalt::core::Endpoint ep;
    basalt::core::WorkerModel model;
    if (!basalt::core::parse_endpoint(o.worker_connect, basalt::core::kFlagWorkerConnect, ep, err) || !worker_model(context, model, err)) return nullptr;
    basalt::log::info(kTag, "connecting to the expert worker at %s (waiting for its hello while it loads)",
                      o.worker_connect.c_str());
    const auto again = [](const std::string& why) { basalt::log::warn(kTag, "%s", why.c_str()); };
    auto rw = basalt::core::connect_expert_worker(ep, model, kHelloMs, err, again);
    if (!rw) err += "; start the worker first with --expert-worker --worker-listen HOST:PORT and check the address";
    return rw;
}

std::optional<int> start_worker_mode(Context& context) {
    auto& o = *context.o;
    auto& g = *context.g;
    std::string why = basalt::core::worker_flag_conflict(o.expert_worker, !o.worker_listen.empty(), !o.worker_experts.empty(),
                                                         !o.worker_connect.empty(), o.worker_allow_network);
    const bool either_side = o.expert_worker || !o.worker_connect.empty();
    if (why.empty() && either_side && !g.dense()) why = basalt::core::worker_pack_refusal(basalt::kernels::cpu::expert_layout());
    if (why.empty()) why = basalt::core::worker_adapter_refusal(o.expert_worker, !o.worker_connect.empty(), !o.adapters.empty(), false);
    if (why.empty() && !o.worker_connect.empty() && o.peer_device >= 1)   // set_peer_tier would refuse it, after the whole load
        why = "--worker-connect cannot be combined with a local peer GPU (gpu-mode peer): remove --worker-connect or use another --gpu-mode";
    if (!why.empty()) {
        basalt::log::error(kTag, "%s", why.c_str());
        return 2;
    }
    if (o.expert_worker) {
        if (g.dense()) {
            basalt::log::error(kTag, "--expert-worker needs a model with experts");
            return 2;
        }
        return run_expert_worker_mode(context);
    }
    if (!o.worker_connect.empty()) {
        std::string werr;
        auto rw = connect_worker(context, werr);
        if (!rw) {
            basalt::log::error(kTag, "%s", werr.c_str());
            return 1;
        }
        basalt::log::info(kTag, "connected to the expert worker at %s", o.worker_connect.c_str());
        set_remote_worker(std::move(rw));
        if (const int a = basalt::core::adapt_every_for_run(o.adapt_every, true); a != o.adapt_every) {
            o.adapt_every = a;   // the adaptive tier would swap the worker's experts back into VRAM
            basalt::log::info(kTag, "the adaptive expert tier is off: a remote expert worker is connected");
        }
    }
    return std::nullopt;
}

void set_peer_tier(basalt::core::ExpertDispatch& d, Context& context, basalt::core::ExpertPeer* local) {
    d.peer = local;
    basalt::core::ExpertPeer* rp = remote_peer();
    if (rp == nullptr) return;
    if (local != nullptr) {   // one launch and one finish a layer: a card here and the worker cannot both take the tier
        basalt::log::error(kTag, "--worker-connect cannot be combined with a local peer GPU (gpu-mode peer): remove --worker-connect or use another --gpu-mode");
        context.peer_tier_refusal = 2;
        return;
    }
    d.peer = rp;
    d.peer_first = true;
    if (context.host_res == nullptr || context.g == nullptr) {
        basalt::log::error(kTag, "no residency table to mark the worker's experts in: the worker's activations will not reach the pool; remove --worker-connect");
        context.peer_tier_refusal = 1;
        return;
    }
    // The doorbell copies a layer's activations to the host only when some routed expert is not resident, so the
    // worker's experts (copies this card also holds) read as not resident in the residency tables. Their slots stay.
    std::vector<int32_t>& host_res = *context.host_res;
    int32_t* d_res = context.d_res != nullptr ? *context.d_res : nullptr;
    const int64_t n_expert = context.g->n_expert;
    int64_t marked = 0;
    for (size_t i = 0; i < host_res.size(); ++i) {
        const int64_t l = (int64_t) i / n_expert, e = (int64_t) i % n_expert;
        if (host_res[i] >= 0 && rp->has(l, e)) { host_res[i] = -1; ++marked; }
    }
    if (d_res == nullptr || !context.res_put) {
        if (marked > 0) {   // nothing of the worker's is resident here: the device table had nothing to learn
            basalt::log::error(kTag, "the device residency table could not be updated: the worker's activations will not reach the pool; remove --worker-connect");
            context.peer_tier_refusal = 1;
        }
        return;
    }
    if (context.res_put(d_res) != cudaSuccess) {
        basalt::log::error(kTag, "writing the device residency table failed: the worker's activations will not reach the pool; remove --worker-connect");
        context.peer_tier_refusal = 1;
        return;
    }
    basalt::log::info(kTag, "%lld of the worker's experts read as not resident on this card, so their activations reach the pool", (long long) marked);
}

void set_remote_worker(std::unique_ptr<basalt::core::RemoteWorker> rw) {
    g_remote = std::move(rw);
    set_remote_peer(g_remote ? g_remote->peer.get() : nullptr);
}

}  // namespace basalt::models::qwen4exp::generate
