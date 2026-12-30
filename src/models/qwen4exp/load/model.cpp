#include "basalt/core/load_progress.hpp"
#include "basalt/model/rope_flags.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "models/qwen4exp/meta.hpp"
#include "context.hpp"
#include "diag_tier.hpp"

namespace basalt::models::qwen4exp::generate {

namespace {

// The adapters, then the common expert-tier flags, translated to this model's expert cache (diag_tier.hpp): a refusal by name, or N slots a layer and the adaptive swaps off. Not 0: the
// start ends with that code.
int adapters_and_tier(Context& context, basalt::core::ModelGeometry& g, int64_t top_k, basalt::adapter::Bank& adapters, DiagTierPlan& plan) {
    auto& o = *context.o;
    const bool tensor = context.tp != nullptr && context.tp->active;
    if (const int code = read_adapters(o, *context.split_same, tensor, *context.multi_gpu, g, adapters)) return code;
    if (g.adapters != nullptr) context.adapters = &adapters;
    DiagTierAsk ask;
    ask.vram = o.diag_tier_vram;
    ask.ram = o.diag_tier_ram;
    ask.frozen = o.diag_tier_frozen;
    ask.expert_cache = o.expert_cache;
    ask.n_layers = g.n_layers;
    ask.n_expert = g.n_expert;
    ask.top_k = (int) top_k;
    ask.have_profile = !o.expert_profile.empty();
    ask.cards = (*context.multi_gpu || o.peer_device >= 1 || tensor) ? 2 : 1;
    plan = plan_diag_tier(ask);
    if (!plan.refused.empty()) {
        basalt::log::error("basalt generate", "%s", plan.refused.c_str());
        return 2;
    }
    if (plan.freeze) {
        o.adapt_every = 0;
        o.adapt_swaps = 0;
        o.peer_adapt_swaps = 0;
        basalt::log::info("basalt generate", "--diag-tier-frozen: no adaptive swaps, the experts on the card are the load's");
    }
    if (plan.cap) o.expert_cache = plan.expert_cache;
    return 0;
}

// the profile cut to the plan's experts a layer, where it has a number of them
void cap_to_tier(const DiagTierPlan& plan, const basalt::core::ModelGeometry& g, std::vector<std::pair<int32_t, int32_t>>& profile) {
    if (!plan.cap) return;
    cap_profile_per_layer(profile, g.n_layers, g.n_expert, plan.per_layer);
    basalt::log::info("basalt generate", "--diag-tier-vram %d: the %d hottest experts of each of the %lld layers "
                         "on the card (--expert-cache %d)", plan.per_layer, plan.per_layer,
                      (long long) g.n_layers, plan.expert_cache);
}

}  // namespace

int model(Context& context) {
    auto& o = *context.o;
    auto& pack_files = *context.pack_files;
    auto& no_spec = *context.no_spec;
    auto& rope_cfg = *context.rope_cfg;
    auto& err = *context.err;

    basalt::core::LoadProgress::planning();
    basalt::core::ModelGeometry g;   // the model file's metadata sets it below
    int64_t K = 10;
    // THE ROPE CONFIG RESOLVES HERE, BEFORE ANY WEIGHT MOVES - the CLI and the model file have both spoken,
    // and `session_init` below builds the rope table from it and captures the kernels reading its constants
    // (rope_scaling.hpp); the only hard constraint is "set before that", and dying on a bad rope key beats
    // scanning gigabytes of shards first (precedence: basalt/model/rope_flags.hpp).
    {
        basalt::model::RopeKeys keys;   // the model file's rope keys, when it carries any
        {
            // the model file is the authority on its own MoE shape (a pruned variant has fewer experts);
            // everything else in the geometry is unchanged
            try {
                basalt::GgufFile model_gguf(o.native_shards.front());   // the metadata shard
                const std::string refused = geometry_from_meta(model_gguf, g);
                if (!refused.empty()) {
                    basalt::log::error("basalt generate", "%s: %s", o.model.c_str(), refused.c_str());
                    return 1;
                }
                select_shape(g);
                g.native_dense = o.native_dense;
                g.hc_bf16 = o.hc_bf16;
                g.dense_stq = o.dense_stq;
                g.dense_stq_max_in = o.dense_stq_max_in;
                g.dense_stq_max_out = o.dense_stq_max_out;
                g.dense_stq_max_ff = o.dense_stq_max_ff;
                K = g.n_expert_used;
                keys = basalt::model::rope_keys(model_gguf, "qwen4exp");
            } catch (const std::exception& e) {
                basalt::log::error("basalt generate", "reading the model's expert shape from %s: %s",
                             o.model.c_str(), e.what());
                return 1;
            }
        }
        if (!basalt::model::resolve_rope_scaling(o.rope, keys, o.max_context, "basalt generate", rope_cfg, err)) {
            basalt::log::error("basalt generate", "%s: %s", o.model.c_str(), err.c_str());
            return 2;
        }
        basalt::kernels::rope_scaling_set(rope_cfg);
    }
    basalt::adapter::Bank adapters;
    DiagTierPlan tier_plan;
    if (const int code = adapters_and_tier(context, g, K, adapters, tier_plan)) return code;
    basalt::core::LoadPlan reads;
    std::vector<std::function<bool(std::string&)>> after;
    basalt::core::Loader loader;
    {   // its copy streams on the cards whose weights are read before their caches are sized (the main card, a layer
        // split's stages), before anything is sized there; a tier card's come with its experts, after its slots are sized
        std::vector<int> devices;
        if (*context.multi_gpu) devices = o.gpus.peers();   // (the cut comes later; every card runs a stage)
        else if (context.tp != nullptr && context.tp->active) devices.push_back(context.tp->dev);
        devices.push_back(0);
        std::sort(devices.begin(), devices.end());
        devices.erase(std::unique(devices.begin(), devices.end()), devices.end());
        if (!loader.prepare(devices, err)) return fatal_start_error(err);
    }
    context.reads = &reads;
    context.after = &after;
    context.loader = &loader;
    basalt::core::NativeEmbed native_embed;
    {
        if ((o.spec < 2 && !no_spec) || (o.prefill_chunk <= 0 && o.tokens.size() > 1)) {
            basalt::log::error("basalt generate", "%s runs its experts in verify windows: it needs --spec T (T >= 2; "
                                 "--serve also takes 0) and --prefill CHUNK", o.model.c_str());
            return 2;
        }
        const auto embed_t0 = std::chrono::steady_clock::now();
        if (!native_embed.load(o.native_shards, g.n_embd, 248320, reads, err)) {
            return fatal_start_error(err);
        }
        basalt::core::set_native_embed(&native_embed);
        basalt::log::info("basalt generate", "%s %s (largest blob %.2f MB), token embedding "
                             "%s in mapped host memory (%.0f MiB, %.1f s), its first %lld rows in VRAM (%.1f MiB)",
                     o.model.c_str(), g.dense() ? "dense, no experts" : "experts", (double) basalt::kernels::cpu::expert_layout().max_blob / 1e6,
                     basalt::ggml_type_name((uint32_t) native_embed.type()), (double) native_embed.bytes() / 1048576.0,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - embed_t0).count(),
                     (long long) native_embed.hot_rows(), (double) native_embed.hot_bytes() / 1048576.0);
    }
    // Tensors served from the source tensors are not also loaded into the weight arena.
    std::set<std::string> skip;
    if (!arena_skip(o.native_shards, context.model_file->meta(), pack_files, skip, err)) return fatal_start_error(err);
    std::vector<std::pair<int32_t, int32_t>> profile;
    double peer_hot_share = 0;   // the peer's share of the hot pairs the profile was reordered for (0: none)
    if (!o.expert_profile.empty()) {
        int64_t pslots = 0;
        // --expert-profile-save's file from an earlier run of this model: the start places what that run's adaptive
        // tier learned instead of the model's profile (the same format; another model's file is refused by its shape)
        bool learned = false;
        if (o.serve && !o.expert_profile_save.empty()) {
            uint64_t bytes = 0;
            std::string perr;
            if (basalt::platform::file_size(o.expert_profile_save, bytes) && bytes > 0) {
                if (basalt::core::read_expert_profile(basalt::core::FileRange(o.expert_profile_save), g.n_layers,
                                                      g.n_expert, profile, pslots, perr)) {
                    learned = true;
                    o.expert_profile = o.expert_profile_save;
                } else {
                    basalt::log::warn("basalt generate", "%s not used (%s): the engine's profile instead",
                                      o.expert_profile_save.c_str(), perr.c_str());
                    profile.clear();
                }
            }
        }
        if (!learned && !basalt::core::read_expert_profile(basalt::core::FileRange(o.expert_profile), g.n_layers,
                                                           g.n_expert, profile, pslots, err)) {
            return fatal_start_error(err);
        }
        cap_to_tier(tier_plan, g, profile);
        // An explicit number truncates the ranked list ("what would 2,000 slots give" without rebuilding the file).
        // `--expert-cache 0` means auto: the profile ranks every pair.
        if (o.expert_cache == 0) o.expert_cache = -1;
        // Multi-GPU: the main card keeps the hottest pairs and one peer takes the pairs after its own.  With gpu-share given
        // on two cards the hottest are interleaved main/peer by the peer's share (peer_hot_share_order), so both cards
        // compute routed experts every layer.
        if (o.peer_device >= 1 && o.peer_devices.size() == 1 && o.gpus.given.size() == 2) {
            size_t at = 0, fill = 0;
            peer_hot_share = o.gpus.given[1];
            const size_t n_moved = peer_hot_share_order(profile, peer_hot_share, at, fill);
            if (at > 0)
                basalt::log::info("basalt generate", "peer hot share %.2f (gpu-share): %zu of the first %zu ranked pairs moved "
                                     "behind rank %zu (the peer's)", peer_hot_share, n_moved, at, fill);
        }
        basalt::log::info("basalt generate", "profile %s: %zu ranked pairs, built for %lld slots",
                     o.expert_profile.c_str(), profile.size(), (long long) pslots);
    }
    // the whole ranking as loaded, the prior of --expert-profile-save's order (a layer split keeps only CUDA0's pairs
    // in `profile` below).  Empty without --expert-profile-save.
    std::vector<std::pair<int32_t, int32_t>> profile_loaded;
    if (!o.expert_profile_save.empty()) profile_loaded = profile;

    if (context.tp != nullptr && context.tp->active) context.tp->g_full = g;
    context.g = &g;
    context.K = &K;
    context.skip = &skip;
    context.profile = &profile;
    context.peer_hot_share = &peer_hot_share;
    context.profile_loaded = &profile_loaded;
    return layer_plan(context);
}

}
