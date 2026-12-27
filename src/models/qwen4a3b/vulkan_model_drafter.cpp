// src/models/qwen4a3b/vulkan_model_drafter.cpp - the pack's own drafter beside the model: it is read from the pack, held to the model's options, planned into the device's memory, and run over the
// rows of the model's last pass (dflash2_pass.hpp). Without VulkanOptions::drafter nothing here runs.
#include "vulkan_model_core.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/models/qwen4a3b/dflash2_drafter.hpp"

#include <utility>

namespace basalt::models::qwen4a3b {

PackDrafter read_pack_drafter(const Pack& pack) {
    PackDrafter d;
    if (pack.section("dflash2") == nullptr) {
        d.kind = pack.section("dmtp") != nullptr ? "DMTP" : pack.section("mtp/dense") != nullptr ? "MTP" : "";
        if (!d.kind.empty()) d.refused = "of the drafters only DFlash 2 runs here";
        return d;
    }
    d.kind = "DFlash 2";
    if (pack.profile == nullptr) { d.refused = "the pack was not read against a profile"; return d; }
    core::ModelFile file;
    if (!file.open(pack.path, d.refused, true) || !file.load_meta(d.refused)) return d;
    const core::Json* record = file.meta().get("dflash2");
    if (record != nullptr && record->get("mean_layers") != nullptr) {
        d.kind = "DFlash 2 over the streams' mean (mean_layers)";
        d.refused = "the model hands out its layers' block inputs, not the mean of their streams";
        return d;
    }
    auto weights = std::make_shared<Dflash2Weights>();
    const Dflash2Target target{(int64_t) pack.profile->n_embd, (int64_t) pack.profile->n_layers, (int64_t) pack.profile->vocab};
    if (weights->open(file.meta(), file.range("dflash2"), file.range("mtp/draft_vocab"), target, d.refused)) d.weights = std::move(weights);
    return d;
}

void draft_with(VulkanOptions& opt, std::shared_ptr<const Dflash2Weights> drafter) {
    opt.hidden_layers = drafter ? drafter->shape.targets : std::vector<int>{};
    opt.drafter = std::move(drafter);
}

std::string drafter_refusal(const VulkanOptions& opt) {
    if (!opt.drafter) return "";
    constexpr int kDraftWindowRows = 16;   // a drafting window has 2 to 16 rows
    if (opt.dense_tokens && opt.dense_tokens_min_rows <= kDraftWindowRows)
        return "dense_tokens_min_rows " + std::to_string(opt.dense_tokens_min_rows) + " would run the 16-tokens form in a drafting window (2 to 16 rows), where it is slower (16 to 19 ms a window on a GB10): "
               "give it 17 or more (the default is 64: prompt chunks only), or leave dense_tokens out";
    if (opt.rewind_windows < 1 || opt.prefill_chunk < 2)
        return "a drafter's window is read in one pass and its wrong drafts are taken back: that needs prefill_chunk of 2 or more and rewind_windows of 1 or more, they are " + std::to_string(opt.prefill_chunk) +
               " and " + std::to_string(opt.rewind_windows);
    if (opt.hidden_layers != opt.drafter->shape.targets) return "the drafter reads other layers than hidden_layers names (draft_with() sets both)";
    return "";
}

uint64_t drafter_bytes(const Geo& g, const VulkanOptions& opt) { return opt.drafter ? Dflash2Pass::plan_bytes(*opt.drafter, g.V) : 0; }

bool Core::open_drafter(std::string& err) {
    if (!opt.drafter) return true;
    const Groups gr(*g);
    const Dflash2TargetSpans target{bundles->span(gr.embed, "token_embd.weight", glob.embed), bundles->span(gr.head, "head_i8", glob.head), g->V};
    auto drafts = std::make_unique<Dflash2Pass>();
    if (!drafts->open(*dev, *opt.drafter, target, err)) return false;
    drafter = std::make_unique<Dflash2Drafter>(std::move(drafts), [this] {
        enter(seq);   // the drafter follows the first sequence, whichever ran last
        return Dflash2Drafter::Rows{pass.hidden, pass.tokens.data()};
    });
    return true;
}

backend::OpDrafter* VulkanModel::drafter() { return seq_ == &impl_->seq ? impl_->drafter.get() : nullptr; }

}  // namespace basalt::models::qwen4a3b
