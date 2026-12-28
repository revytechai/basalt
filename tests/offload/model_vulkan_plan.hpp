// tests/offload/model_vulkan_plan.hpp - the cases and modes of the model's own test that do not fit in its file: the plan's device total against what the device was given (the
// attention layers' scratch is counted once a layer), the batched step's trace (the caller's options are kept, and a request for the ops' outputs is refused by name), and the serialising
// diagnostic (the device idled after every stage).
#pragma once

#include "model_vulkan_common.hpp"

namespace {

// the plan says what the device takes, and the device is asked: the two apart, in bytes
int plan_memory_against_the_device(const std::string& path, const q4::VulkanOptions& base) {
    q4::VulkanOptions o = base;
    o.expert_card_slots = E;
    o.max_cells = 320;
    o.prefill_chunk = 1;   // one row a chunk: the plan's scratch is the one row's own and the attention layers'
    Env e;
    open_or_skip(e);
    q4::VulkanModel model;
    std::string why;
    CHECK_MSG(model.open(*e.dev, modelpack::kProfile, path, o, why), "%s", why.c_str());
    // the device counts the host's buffers too: the experts' RAM and the hand-off's
    const uint64_t planned = model.memory().device_total() + model.memory().experts_ram + model.memory().handoff_host;
    const uint64_t taken = e.dev->memory_buffer_bytes();
    const long long apart = (long long) taken - (long long) planned;
    CHECK_MSG(std::llabs(apart) <= (long long) (planned / 50), "the plan is %lld bytes from what the device gave, more than a fiftieth of %llu", apart, (unsigned long long) planned);
    std::printf("the plan says %llu bytes with the host's buffers, the device gave %llu: %lld bytes apart\n", (unsigned long long) planned, (unsigned long long) taken, apart);
    std::printf("the plan: %s\n", model.memory().text().c_str());
    // the plan holds the scratch of every attention layer: the selection's row, the steps, the blocks' scores and the attention's partials
    const int qsa_layers = LAYERS / 4;   // the tiny model: every fourth layer is an attention layer
    const uint64_t per_layer = (1 + (uint64_t) WIDTH) * 4 + 4 * 4 + ((uint64_t) o.max_cells / IBLK + 2) * 4 + (uint64_t) backend::qsa_attend_scratch_floats(1, WIDTH, 64, NH, HD) * 4;
    CHECK_MSG(model.memory().qsa_scratch == (uint64_t) qsa_layers * per_layer, "the plan counts %llu bytes of attention scratch, %d layers need %llu",
              (unsigned long long) model.memory().qsa_scratch, qsa_layers, (unsigned long long) per_layer);
    return finish("model_vulkan_test plan-memory");
}

// the batched step's trace: the caller's options are kept, and a request for the ops' outputs there is refused by name (one row a step traces them)
void the_batched_trace(const std::string& path, const q4::VulkanOptions& base) {
    q4::VulkanOptions o = base;
    o.prefill_chunk = 4;
    Env e;
    open_or_skip(e);
    q4::VulkanModel model;
    std::string why;
    CHECK_MSG(model.open(*e.dev, modelpack::kProfile, path, o, why), "%s", why.c_str());
    const int32_t tokens[4] = {17, 201, 33, 5};
    // the ops' outputs in a batched step: refused by name, and no tracing is built
    q4::StepTrace ops;
    ops.want_ops = true;
    CHECK_MSG(!model.step_batch(tokens, 4, q4::HeadRows::None, nullptr, nullptr, why, &ops) && has(why, "want_ops"), "want_ops in a batched step: %s", why.c_str());
    // the caller's other options are kept
    q4::StepTrace keep;
    keep.want_experts_hidden = true;
    keep.only_op = "router_logits";
    CHECK_MSG(model.step_batch(tokens, 4, q4::HeadRows::None, nullptr, nullptr, why, &keep), "a batched step with a trace: %s", why.c_str());
    CHECK_MSG(keep.want_experts_hidden && keep.only_op == "router_logits", "the batched step dropped the caller's trace options");
    // and the one-token step still traces the ops' outputs
    q4::StepTrace one;
    one.want_ops = true;
    int greedy = 0;
    CHECK_MSG(model.step(tokens[0], nullptr, greedy, why, &one) && !one.ops.empty(), "the one-token step traces the ops' outputs: %s", why.c_str());
}

// the serialising diagnostic: the device idled after every stage and card op, and the run is bit for bit the free-running one's
void the_serialising_diagnostic(const std::string& path, const q4::VulkanOptions& base, const Trace& half) {
    q4::VulkanOptions ser = base;
    ser.serialize = true;
    const Trace t = run_model(path, ser);
    CHECK_MSG(t.ok, "serialized: %s", t.why.c_str());
    if (t.ok) {
        const int differ = differing_steps(t, half);
        std::printf("serialized (the device idled after every stage and card op): the logits are bit-identical to the free-running run at %zu of %zu steps\n", t.logits.size() - (size_t) differ, t.logits.size());
        CHECK(differ == 0 && t.tokens == half.tokens);
    }
}

}  // namespace
