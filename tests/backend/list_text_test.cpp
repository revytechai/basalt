// tests/backend/list_text_test.cpp - the exact text of --list-backends over two fixtures, and the exit code rule.
#include "basalt/backend/list.hpp"

#include "ops_account.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::backend;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)
#define CHECK_STR(got, want)                                                                         \
    do {                                                                                             \
        const std::string g_ = (got);                                                                \
        const std::string w_ = (want);                                                               \
        if (g_ != w_) { std::printf("FAIL %s:%d:\n--- got ---\n%s--- want ---\n%s---\n", __FILE__, __LINE__, g_.c_str(), w_.c_str()); ++g_fail; } \
    } while (0)

static constexpr uint64_t GiB = 1ull << 30;

static DeviceDesc gb10() {
    DeviceDesc d;
    d.index = 0;
    d.vendor = Vendor::Nvidia;
    d.vendor_id = kVendorIdNvidia;
    d.name = "NVIDIA GB10";
    d.uuid = "11111111111111111111111111111111";
    d.bus_id = "0000:01:00.0";
    d.kind = DeviceKind::Integrated;
    d.caps.unified_memory = true;
    d.caps.f16_arith = true;
    d.caps.subgroup_size = 32;
    d.caps.shared_bytes = 48 * 1024;
    d.caps.total_bytes = 120 * GiB;
    return d;
}

static DeviceDesc lavapipe() {
    DeviceDesc d;
    d.index = 0;
    d.vendor = Vendor::Software;
    d.vendor_id = kVendorIdMesa;
    d.name = "llvmpipe";
    d.uuid = "6d65736132362e332e31000000000000";
    d.kind = DeviceKind::Cpu;
    d.caps.f16_storage = true;
    d.caps.int8_dot = true;
    d.caps.subgroup_size = 4;
    d.caps.shared_bytes = 32 * 1024;
    d.caps.max_storage_buffers = 16;
    d.caps.total_bytes = 15 * GiB;
    return d;
}

static ProbeReport rep(const char* name, ProbeState s, std::vector<DeviceDesc> d, const OpTable& ops, const char* why = "") {
    ProbeReport r;
    r.name = name;
    r.state = s;
    r.devices = std::move(d);
    r.reason = why;
    r.ops = summarize_ops(ops);
    return r;
}

static Outcome noop(Device&, Queue&, Span, float) { return {}; }
static Outcome noop2(Device&, Queue&, Span, Span) { return {}; }
static Outcome noop1(Device&, Queue&, Span) { return {}; }
static Outcome noop_norm(Device&, Queue&, Span, Span, int, int, float, Span) { return {}; }
static Outcome noop_soft(Device&, Queue&, Span, int, int, Span) { return {}; }
static Outcome noop_mv(Device&, Queue&, Span, Span, Span, int, int) { return {}; }

static Outcome noop_kvw(Device&, Queue&, Span, Span, Span, int, int) { return {}; }
static Outcome noop_embed(Device&, Queue&, Span, Span, Span, int, int) { return {}; }
static Outcome noop_swiglu(Device&, Queue&, Span, Span, Span, int) { return {}; }
static Outcome noop_argmax(Device&, Queue&, Span, Span, int) { return {}; }

static Outcome noop_quant(Device&, Queue&, Span, Span, Span, int, int) { return {}; }
static Outcome noop_fp8(Device&, Queue&, Span, Span, Span, Span, int, int) { return {}; }
static Outcome noop_head(Device&, Queue&, Span, Span, Span, int, int, int) { return {}; }


static Outcome noop_qsa_gate(Device&, Queue&, Span, Span, Span, int, int) { return {}; }
static Outcome noop_stq_prep(Device&, Queue&, Span, Span, Span, Span, int, int) { return {}; }
static Outcome noop_stq_finish(Device&, Queue&, Span, Span, int, int) { return {}; }
static Outcome noop_stq_swiglu(Device&, Queue&, Span, Span, Span, int, float) { return {}; }

// an op that takes an arguments struct and does nothing
template <class Args>
static Outcome noop_args(Device&, Queue&, const Args&) { return {}; }

// the elementwise ops and attention
static void fill_elementwise(OpTable& t) {
    t.scale = noop;
    t.add = noop2;
    t.mul = noop2;
    t.silu = noop1;
    t.rms_norm_rows = noop_norm;
    t.softmax_rows = noop_soft;
    t.matmul = noop_args<MatmulArgs>;
    t.matvec = noop_mv;
    t.rope = noop_args<RopeArgs>;
    t.kv_write = noop_kvw;
    t.attention = noop_args<AttentionArgs>;
    t.matvec_q8_0 = noop_mv;
    t.embed_gather = noop_embed;
    t.add_rms_norm = noop_args<AddRmsNormArgs>;
}

// the embedding, the sampler and the router
static void fill_embedding_and_routing(OpTable& t) {
    t.swiglu = noop_swiglu;
    t.argmax = noop_argmax;
    t.sample = noop_args<SampleArgs>;
    t.moe_route = noop_args<MoeRouteArgs>;
    t.moe_gate_up_fp4 = noop_args<MoeGateUpFp4Args>;
    t.moe_down_fp4 = noop_args<MoeDownFp4Args>;
    t.moe_combine = noop_args<MoeCombineArgs>;
    t.quantize_q8_0 = noop_quant;
    t.matvec_i8_rows = noop_mv;
    t.matvec_fp8_rows = noop_fp8;
    t.matvec_bf16 = noop_mv;
    t.head_i8_w8a8 = noop_head;
    t.iq4nl_dequant_rows = noop_embed;
    t.moe_gate_up_banked = noop_args<MoeGateUpBankedArgs>;
}

// the experts' ops
static void fill_experts(OpTable& t) {
    t.moe_down_banked = noop_args<MoeDownBankedArgs>;
    t.hc_read = noop_args<HcReadArgs>;
    t.gdn_conv_silu_l2 = noop_args<GdnConvSiluL2Args>;
    t.gdn_alpha_beta = noop_args<GdnAlphaBetaArgs>;
    t.gdn_step_norm = noop_args<GdnStepNormArgs>;
    t.qsa_attend_splitk = noop_args<QsaAttendArgs>;
    t.qsa_merge = noop_args<QsaAttendArgs>;
    t.qsa_gate_apply = noop_qsa_gate;
    t.kv_append = noop_args<KvAppendArgs>;
    t.idx_key_append_pool = noop_args<IdxKeyAppendPoolArgs>;
    t.qsa_block_scores = noop_args<QsaBlockScoresArgs>;
    t.qsa_block_topk = noop_args<QsaBlockTopkArgs>;
    t.stq_prep = noop_stq_prep;
    t.stq_rows = noop_args<StqRowsArgs>;
}

// the dense formats
static void fill_dense(OpTable& t) {
    t.stq_finish = noop_stq_finish;
    t.stq_swiglu = noop_stq_swiglu;
    t.stq_experts = noop_args<StqExpertsArgs>;
    t.moe_plan = noop_args<MoePlanArgs>;
    t.hc_write = noop_args<HcWriteArgs>;
    t.ple_block = noop_args<PleBlockArgs>;
}

static OpTable full_ops() {
    OpTable t;
    fill_elementwise(t);
    fill_embedding_and_routing(t);
    fill_experts(t);
    fill_dense(t);
    return t;
}

static const char* kGone = "cudaGetDeviceCount: no CUDA-capable device is detected (code 100)";

/// What the cases share: the policy, the host's facts and the op tables' texts.
struct Fixture {
    const PolicyTable& table = default_policy();
    HostFacts host;
    OpTable two_less = full_ops();
    std::string full_t, none_t, noted_t, full_n, two_less_t, two_less_n;
    Fixture() {
        host.physical_cores = 20;
        host.isa = "neon";
        host.pinned_arena = true;
        two_less.matmul = nullptr;
        two_less.matvec = nullptr;
        full_t = ops_text(account_ops(full_ops()));
        none_t = ops_text(account_ops(OpTable{}));
        full_n = ops_count(account_ops(full_ops()));
        two_less_t = ops_text(account_ops(two_less));
        two_less_n = ops_count(account_ops(two_less));
        noted_t = two_less_t.substr(0, two_less_t.find(", missing")) + " (its models run elsewhere)";
    }
};

static void case_ops_summary() {
    // the op table's summary: counted from the table's vocabulary, whatever its size
    {
        const size_t vocabulary = op_table_names().size();
        const OpsSummary none = summarize_ops(OpTable{});
        CHECK(none.implemented == 0 && none.total == (int) vocabulary && none.missing.size() == vocabulary);
        const OpsAccount full = account_ops(full_ops());
        CHECK(full.problem.empty());
        CHECK(ops_implemented(full_ops()) == full.filled && ops_missing(full_ops()).size() == full.missing.size());
        OpTable six = full_ops();
        six.matmul = nullptr;
        six.matvec = nullptr;
        CHECK(ops_implemented(six) == full.filled - 2);
        const std::vector<const char*> miss = ops_missing(six);
        CHECK(miss.size() == full.missing.size() + 2);
        CHECK(std::find_if(miss.begin(), miss.end(), [](const char* n) { return std::string(n) == "matmul"; }) != miss.end());
        CHECK(std::find_if(miss.begin(), miss.end(), [](const char* n) { return std::string(n) == "matvec"; }) != miss.end());
    }
    // the summary of the table with matmul and matvec left out
}

static void case_fixture_one(const Fixture& fx) {
    // fixture 1: both available on an NVIDIA machine; vulkan fills six of the eight ops
    {
        const OpTable& six = fx.two_less;
        const std::vector<ProbeReport> reports = {rep("cuda", ProbeState::Available, {gb10()}, full_ops()),
                                                  rep("vulkan", ProbeState::Available, {gb10()}, six)};
        const BackendChoice choice = choose_backend({}, reports, fx.table);
        CHECK_STR(list_backends_text(reports, choice, fx.table, fx.host),
                  "cuda: available; devices: 1 (0: NVIDIA GB10); caps: unified memory, f16, subgroup 32, shared 48 KiB, memory 120 GiB; ops: " + fx.full_t + "\n"
                  "vulkan: available; devices: 1 (0: NVIDIA GB10); caps: unified memory, f16, subgroup 32, shared 48 KiB, memory 120 GiB; ops: " + fx.two_less_t + "\n" +
                  "hip: not compiled in\n"
                  "level-zero: not compiled in\n"
                  "metal: not compiled in\n"
                  "devices:\n"
                  "  cuda 0: NVIDIA GB10 [integrated], uuid 11111111.., pci 0000:01:00.0\n"
                  "  vulkan 0: NVIDIA GB10 [integrated], uuid 11111111.., pci 0000:01:00.0\n"
                  "pairing (cuda -> vulkan):\n"
                  "  cuda 0: NVIDIA GB10 = vulkan 0: NVIDIA GB10 (device uuid)\n"
                  "host: physical cores 20, ISA neon, pinned RAM arena: yes\n"
                  "auto would pick: cuda (NVIDIA GB10)\n");
        CHECK(list_backends_exit_code(reports) == 0);
    }
}

// a backend whose models do not run on the table says so in place of the names it lacks
static void case_ops_note(const Fixture& fx) {
    OpTable two_less = full_ops();
    two_less.matmul = nullptr;
    two_less.matvec = nullptr;
    std::vector<ProbeReport> reports = {rep("vulkan", ProbeState::Available, {lavapipe()}, two_less)};
    const BackendChoice choice = choose_backend({}, reports, fx.table);
    CHECK(list_backends_text(reports, choice, fx.table, HostFacts{}).find("ops: " + fx.two_less_t + "\n") != std::string::npos);
    reports[0].ops.note = "its models run elsewhere";
    CHECK(list_backends_text(reports, choice, fx.table, HostFacts{}).find("ops: " + fx.noted_t + "\n") != std::string::npos);
}

static void case_fixture_two(const Fixture& fx) {
    // fixture 2: cuda unavailable (empty op table), vulkan on lavapipe
    {
        const std::vector<ProbeReport> reports = {rep("cuda", ProbeState::Unavailable, {}, OpTable{}, kGone),
                                                  rep("vulkan", ProbeState::Available, {lavapipe()}, full_ops())};
        const BackendChoice choice = choose_backend({}, reports, fx.table);
        HostFacts bare;
        bare.physical_cores = 4;
        bare.isa = "none";
        CHECK_STR(list_backends_text(reports, choice, fx.table, bare),
                  std::string("cuda: unavailable, ") + kGone +
                      "; devices: 0; ops: " + fx.none_t + "\n" +
                      "vulkan: available; devices: 1 (0: llvmpipe); caps: f16 storage, int8 dot, subgroup 4, shared 32 KiB, storage buffers 16, memory 15 GiB; ops: " + fx.full_t + "\n" +
                      "hip: not compiled in\n"
                      "level-zero: not compiled in\n"
                      "metal: not compiled in\n"
                      "devices:\n"
                      "  vulkan 0: llvmpipe [cpu], uuid 6d657361.., no pci address\n"
                      "host: physical cores 4, ISA none, pinned RAM arena: no\n"
                      "auto would refuse: no backend can run on software devices\n"
                      "  vulkan: device 0 of vulkan is llvmpipe, a CPU implementation of the API and not a graphics card. Only a CPU device was offered: either this machine has no graphics card with a "
                      "Vulkan driver, or the card's driver failed to start (VK_LOADER_DEBUG=error shows why). To run on the CPU on purpose, name it with --device 0\n"
                      "  cuda: cudaGetDeviceCount: no CUDA-capable device is detected (code 100)\n");   // a CPU device is not chosen unless the user names it
        CHECK(list_backends_exit_code(reports) == 0);
    }
}

static void case_fixture_three(const Fixture& fx) {
    // fixture 3: nothing available: the refusal, and exit code 1
    {
        const std::vector<ProbeReport> reports = {rep("cuda", ProbeState::Unavailable, {}, OpTable{}, kGone)};
        const BackendChoice choice = choose_backend({}, reports, fx.table);
        const std::string text = list_backends_text(reports, choice, fx.table, fx.host);
        CHECK(text.find("auto would refuse: ") != std::string::npos);
        CHECK(text.find("auto would pick") == std::string::npos);
        CHECK(text.find(kGone) != std::string::npos);
        CHECK(list_backends_exit_code(reports) == 1);
        CHECK(list_backends_exit_code({}) == 1);
        // Available with no device is not available
        CHECK(list_backends_exit_code({rep("cuda", ProbeState::Available, {}, OpTable{})}) == 1);
    }
}

static void case_laptop(const Fixture& fx) {
    // a laptop: CUDA sees the NVIDIA dGPU; Vulkan lists the Intel iGPU first, then the same dGPU
    {
        DeviceDesc dgpu = gb10();
        dgpu.name = "NVIDIA dGPU";
        dgpu.kind = DeviceKind::Discrete;
        DeviceDesc igpu;
        igpu.index = 0;
        igpu.vendor = Vendor::Intel;
        igpu.vendor_id = kVendorIdIntel;
        igpu.name = "Intel iGPU";
        igpu.kind = DeviceKind::Integrated;
        igpu.uuid = "33333333333333333333333333333333";
        igpu.bus_id = "0000:00:02.0";
        DeviceDesc dgpu_vk = dgpu;
        dgpu_vk.index = 1;
        const std::vector<ProbeReport> reports = {rep("cuda", ProbeState::Available, {dgpu}, full_ops()), rep("vulkan", ProbeState::Available, {igpu, dgpu_vk}, full_ops())};
        const std::string text = list_backends_text(reports, choose_backend({}, reports, fx.table), fx.table, fx.host);
        CHECK(text.find("devices:\n  cuda 0: NVIDIA dGPU [discrete], uuid 11111111.., pci 0000:01:00.0\n  vulkan 0: Intel iGPU [integrated], uuid 33333333.., pci 0000:00:02.0\n"
                        "  vulkan 1: NVIDIA dGPU [discrete], uuid 11111111.., pci 0000:01:00.0\n") != std::string::npos);
        CHECK(text.find("pairing (cuda -> vulkan):\n  cuda 0: NVIDIA dGPU = vulkan 1: NVIDIA dGPU (device uuid)\n  vulkan 0: Intel iGPU: no device of cuda\n") != std::string::npos);
        // a device with no identity at all is unpaired
        DeviceDesc bare = gb10();
        bare.uuid.clear();
        bare.bus_id.clear();
        const std::vector<ProbeReport> two = {rep("cuda", ProbeState::Available, {bare}, full_ops()), rep("vulkan", ProbeState::Available, {bare}, full_ops())};
        const std::string t2 = list_backends_text(two, choose_backend({}, two, fx.table), fx.table, fx.host);
        CHECK(t2.find("  cuda 0: NVIDIA GB10 [integrated], no uuid, no pci address\n") != std::string::npos);
        CHECK(t2.find("  cuda 0: NVIDIA GB10: unpaired in vulkan (no uuid, pci address or luid to match)\n") != std::string::npos);
    }
}

static void case_int8_dot(const Fixture& fx) {
    // the integer-dot fast path that this build did not make: the line says so, with the compiler's version
    {
        DeviceDesc d = lavapipe();
        d.caps.int8_dot_note = "glslc lacks GL_EXT_integer_dot_product: shaderc v2023.8, glslang 14.0.0";
        std::vector<ProbeReport> r = {rep("vulkan", ProbeState::Available, {d}, full_ops())};
        const std::string a = list_backends_text(r, choose_backend({}, r, fx.table), fx.table, fx.host);
        CHECK(a.find("int8 dot, int-dot unavailable (glslc lacks GL_EXT_integer_dot_product: shaderc v2023.8, glslang 14.0.0), subgroup 4") != std::string::npos);
        d.caps.int8_dot_note.clear();
        r = {rep("vulkan", ProbeState::Available, {d}, full_ops())};
        const std::string b = list_backends_text(r, choose_backend({}, r, fx.table), fx.table, fx.host);
        CHECK(b.find("int-dot unavailable") == std::string::npos);
    }
}

static void case_free_memory(const Fixture& fx) {
    // free memory, and where the number comes from
    {
        DeviceDesc d = lavapipe();
        d.caps.free_bytes = 12 * GiB;
        d.caps.free_source = FreeBytesSource::Budget;
        std::vector<ProbeReport> r = {rep("vulkan", ProbeState::Available, {d}, full_ops())};
        const std::string a = list_backends_text(r, choose_backend({}, r, fx.table), fx.table, fx.host);
        CHECK(a.find(std::string("memory 15 GiB, free 12 GiB (budget); ops: ") + fx.full_t) != std::string::npos);
        d.caps.free_bytes = 512ull << 20;
        d.caps.free_source = FreeBytesSource::OwnAllocations;
        r = {rep("vulkan", ProbeState::Available, {d}, full_ops())};
        const std::string b = list_backends_text(r, choose_backend({}, r, fx.table), fx.table, fx.host);
        CHECK(b.find(std::string("memory 15 GiB, free 512 MiB (total minus own allocations); ops: ") + fx.full_t) != std::string::npos);
    }
}

static void case_host_visible(const Fixture& fx) {
    // host-visible device memory: said when the device has some, as its own item
    {
        DeviceDesc d = lavapipe();
        d.caps.host_visible_device_bytes = 256ull << 20;
        std::vector<ProbeReport> r = {rep("vulkan", ProbeState::Available, {d}, full_ops())};
        const std::string a = list_backends_text(r, choose_backend({}, r, fx.table), fx.table, fx.host);
        CHECK(a.find(std::string("memory 15 GiB, host-visible device memory: 256 MiB; ops: ") + fx.full_t) != std::string::npos);
        d.caps.host_visible_device_bytes = 0;
        r = {rep("vulkan", ProbeState::Available, {d}, full_ops())};
        const std::string b = list_backends_text(r, choose_backend({}, r, fx.table), fx.table, fx.host);
        CHECK(b.find("host-visible") == std::string::npos);
    }
}

static void case_no_model(const Fixture& fx) {
    // the refusal of a model on a backend no model runs on yet
    {
        CHECK_STR(no_model_text("vulkan", summarize_ops(full_ops()), "RoPE, a KV cache"),
                  "backend vulkan: no model was started on it; ops implemented: " + fx.full_n + "; a real pack still needs: RoPE, a KV cache");
        CHECK_STR(no_model_text("vulkan", summarize_ops(fx.two_less), ""),
                  "backend vulkan: no model was started on it; ops implemented: " + fx.two_less_n);
    }
}

static void case_binding_limit() {
    // the limit a bank is cut by: the smaller of what one binding spans and what one allocation holds, named for the one that binds (both when equal)
    {
        const BindingLimit a = binding_limit(4096, 8192);       // the binding range binds
        CHECK(a.bytes == 4096 && a.names.find("binding range") != std::string::npos && a.names.find("allocation") == std::string::npos);
        const BindingLimit b = binding_limit(4294967295ull, 4292870144ull);   // a driver whose allocation limit is under its binding range (a GB10 with NVIDIA's driver)
        CHECK(b.bytes == 4292870144ull && b.names.find("allocation size") != std::string::npos && b.names.find("binding range") == std::string::npos && b.names.find("4292870144") != std::string::npos);
        const BindingLimit c = binding_limit(2048, 2048);       // both
        CHECK(c.bytes == 2048 && c.names.find("binding range") != std::string::npos && c.names.find("allocation size") != std::string::npos);
        CHECK(binding_limit(4096, 0).bytes == 4096 && binding_limit(0, 4096).bytes == 4096 && binding_limit(0, 0).bytes == 0 && binding_limit(0, 0).names.empty());
        Capabilities caps;
        caps.max_storage_range_bytes = 4294967295ull;
        caps.max_buffer_bytes = 4292870144ull;
        CHECK(binding_limit(caps).bytes == 4292870144ull);
    }
}

// two devices, the second one probed: the line shows the memory of that one
static void the_caps_of_the_probed_device() {
    DeviceDesc small, large;
    small.index = 0;
    small.name = "small";
    small.caps.total_bytes = 1ull << 30;
    large.index = 1;
    large.name = "large";
    large.caps.total_bytes = 8ull << 30;
    ProbeReport r;
    r.name = "vulkan";
    r.state = ProbeState::Available;
    r.devices = {small, large};
    r.probed_device = 1;
    const std::string text = list_backends_text({r}, BackendChoice{}, default_policy(), HostFacts{});
    CHECK(text.find("memory 8 GiB") != std::string::npos && text.find("memory 1 GiB") == std::string::npos);
}

int main() {
    the_caps_of_the_probed_device();
    const Fixture fx;
    case_ops_summary();
    case_fixture_one(fx);
    case_ops_note(fx);
    case_fixture_two(fx);
    case_fixture_three(fx);
    case_laptop(fx);
    case_int8_dot(fx);
    case_free_memory(fx);
    case_host_visible(fx);
    case_no_model(fx);
    case_binding_limit();
    if (g_fail == 0) std::printf("list_text_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
