// tests/offload/model_vulkan_test.cpp - T6g: the model adapter (models::qwen4a3b::VulkanModel) over a pack WRITTEN TO DISK in the real layout (tests/offload/model_pack.hpp:
// the int8 projections, the FP8 hyper-connection matrices, the dense pool and its index, the Q8_0 embedding, the int8 head, the n-gram table, NVFP4 experts), on a Vulkan device
// (lavapipe in the host build), against the reference in double of tests/offload/tiny_model.hpp. The adapter reads the pack through the offload reader, places every tensor
// (a bundle a layer, resident or through the layer ring; the experts through the homes, the stream and the hand-off), and runs the token path; the test only gives it a path.
// Greedy over a prompt and ten generated tokens; the card holds half of each layer's experts. Then: the same run through the ring, every expert on the card, none on it;
// a pack with a tensor under the wrong name (a falsifier); and the refusals, each naming what is wrong (a trellis expert, a missing tensor, a wrong shape, a form the op would
// round, a pack without the int8 projections).
#include "model_vulkan_chunks.hpp"
#include "model_vulkan_plan.hpp"
#include "model_vulkan_common.hpp"
#include "model_vulkan_experts.hpp"

// (the tolerances, the traces and the comparison helpers are in model_vulkan_common.hpp)
// the whole test: what main made once (the weights, the pack on disk, the run with half the experts on the card) and one member for each section that follows
bool has_arg(int argc, char** argv, const char* word) {
    return std::any_of(argv + 1, argv + argc, [word](const char* a) { return std::string(a) == word; });
}

struct ModelRun {
    cpu::NativeFmt f;
    std::string err;
    Weights w;
    std::unique_ptr<synth::TempDir> dir;
    std::string path;
    std::vector<float> rope;
    off::Pack pack;
    q4::VulkanOptions base;
    q4::MemoryReport plan;
    backend::Workload wl;
    Trace half;
    std::unique_ptr<RefExperts> ex;
    Result ref;

    // the "determinism" mode: `determinism`, or `stq determinism`   // for a device where the runs below disagree: which knob is it? the same synthetic run, repeated and with one knob changed, bit for bit against the first
    int mode_determinism() {
        std::vector<std::pair<std::string, q4::VulkanOptions>> runs;
        runs.push_back({"default", base});
        runs.push_back({"default again", base});
        runs.push_back({"default a third time", base});
        { q4::VulkanOptions o = base; o.batch_commands = false; runs.push_back({"batch_commands off", o}); }
        { q4::VulkanOptions o = base; o.serialize = true; runs.push_back({"serialize on", o}); }
        Trace first;
        for (size_t i = 0; i < runs.size(); ++i) {
            const Trace t = run_model(path, runs[i].second, i == 0 ? nullptr : &first.tokens);   // the later runs read the first run's tokens: a divergence does not cascade
            CHECK_MSG(t.ok, "%s: %s", runs[i].first.c_str(), t.why.c_str());
            if (!t.ok) continue;
            if (i == 0) { first = t; std::printf("determinism: the first run, %zu steps\n", t.logits.size()); continue; }
            const Same s = compare_runs(first, t);
            std::printf("determinism: %-44s %2d of %zu steps differ from the first run (first at step %d, worst rel %.3g), tokens %s\n", runs[i].first.c_str(), s.differ, t.logits.size(), s.first_step, s.worst,
                        s.tokens_same ? "the same" : "DIFFER");
            CHECK_MSG(s.differ == 0, "%s: %d of %zu steps differ from the first run (first at step %d, worst rel %.3g)", runs[i].first.c_str(), s.differ, t.logits.size(), s.first_step, s.worst);
            CHECK_MSG(s.tokens_same, "%s: the tokens differ from the first run's", runs[i].first.c_str());
        }
        check_determinism_control();
        return finish("model_vulkan_test determinism");
    }

    // the "sync" mode: `sync`, or `stq sync`: run under the synchronization validation layer (ctest sets it): hazard barriers on, a step each way
    int mode_sync() {
        std::vector<std::pair<std::string, q4::VulkanOptions>> runs;
        { q4::VulkanOptions o = base; o.expert_card_slots = E; o.hazard_barriers = true; runs.push_back({"every expert on the card, device-routed", o}); }
        { q4::VulkanOptions o = base; o.hazard_barriers = true; runs.push_back({"half the experts on the host", o}); }
        { q4::VulkanOptions o = base; o.expert_card_slots = E; o.hazard_barriers = true; o.expert_rows = 4; o.dense_rows = true; o.attend_lanes = true; runs.push_back({"device-routed, kernel choices on", o}); }
        { q4::VulkanOptions o = base; o.expert_card_slots = E; o.hazard_barriers = true; o.route_rank = true; o.act_lanes = true; o.argmax_split = true; o.ple_late = true; o.flush_layers = 2; runs.push_back({"device-routed, every option of the idle round", o}); }
        for (const auto& r : runs) {
            std::string why;
            const Profiled p = profile_one_step(path, r.second, why);
            CHECK_MSG(p.ok, "%s: %s", r.first.c_str(), why.c_str());
            if (p.ok) std::printf("sync: %-44s one decode step: %llu barriers, %llu commands with none before them\n", r.first.c_str(), (unsigned long long) p.rep.barriers, (unsigned long long) p.rep.unbarriered);
        }
        return finish("model_vulkan_test sync");
    }

    // KernelChoices::dense_tokens in the batched prefill (chunks of 4 and 16) and in a verify window of 8 rows with the head on every row: the logits and the picks of every row, the
    // delta-net and n-gram state and every attention layer's cells, byte for byte the plain form's
    int mode_dense_tokens() {
        std::printf("dense tokens 16 a workgroup against the plain form: prompts in chunks of 4 and 16, then a verify window of 4 or 8 rows\n");
        for (const bool int8 : {false, true})
            for (const int chunk : {4, 16}) {
                q4::VulkanOptions o = base;
                o.kv_int8 = int8;
                o.expert_card_slots = E;
                o.max_cells = 64;
                q4::VulkanOptions d = o;
                d.dense_tokens = true;
                d.dense_tokens_min_rows = 2;   // these chunks are below the default's 64 rows; the form is what is tested here
                const int window = std::min(8, chunk);   // a window is a step_batch of at most the chunk's rows
                const Snapshot plain = window_snapshot(path, o, chunk, 21, window), dense = window_snapshot(path, d, chunk, 21, window);
                CHECK_MSG(plain.ok && dense.ok, "chunk %d, int8 %d: %s | %s", chunk, (int) int8, plain.why.c_str(), dense.why.c_str());
                if (!plain.ok || !dense.ok) continue;
                CHECK_MSG(dense.logits.size() == plain.logits.size() && !plain.logits.empty() && std::memcmp(dense.logits.data(), plain.logits.data(), plain.logits.size() * 4) == 0,
                          "chunk %d, int8 %d: the verify window's logits differ", chunk, (int) int8);
                CHECK_MSG(dense.picks == plain.picks && plain.picks.size() == (size_t) window, "chunk %d, int8 %d: the window's picks differ", chunk, (int) int8);
                CHECK_MSG(dense.running == plain.running, "chunk %d, int8 %d: the running state (delta-net, n-gram history) differs", chunk, (int) int8);
                CHECK_MSG(dense.cells == plain.cells, "chunk %d, int8 %d: the attention layers' cells differ", chunk, (int) int8);
                std::printf("chunk %d int8 %d: the window's %zu logits, %zu picks, the running state (%zu bytes) and %zu cell parts are the plain form's byte for byte\n", chunk, (int) int8, plain.logits.size(), plain.picks.size(),
                            plain.running.size(), plain.cells.size());
            }
        // the default (dense_tokens_min_rows 64): chunks of 64 rows take the 16-tokens form, the remainder of 2 rows and the step after it the plain one; the prompt in chunks of 64 is the token-by-token
        // prompt's state byte for byte, and so are the next step's logits and pick (the drafting windows below 64 rows take the plain form: vulkan_dense_tokens_minrows)
        for (const bool int8 : {false, true}) {
            q4::VulkanOptions o = base;
            o.kv_int8 = int8;
            o.expert_card_slots = E;
            o.max_cells = 192;
            q4::VulkanOptions d = o;
            d.dense_tokens = true;   // dense_tokens_min_rows stays at the model's default of 64
            const Snapshot tok = prefill_snapshot(path, o, 1, 130), dense = prefill_snapshot(path, d, 64, 130);   // the prompt alone: token by token has no batch to step
            CHECK_MSG(tok.ok && dense.ok, "chunks of 64, int8 %d: %s | %s", (int) int8, tok.why.c_str(), dense.why.c_str());
            if (!tok.ok || !dense.ok) continue;
            CHECK_MSG(dense.logits.size() == tok.logits.size() && !tok.logits.empty() && std::memcmp(dense.logits.data(), tok.logits.data(), tok.logits.size() * 4) == 0, "chunks of 64, int8 %d: the last row's logits differ from token by token", (int) int8);
            CHECK_MSG(dense.running == tok.running && dense.cells == tok.cells, "chunks of 64, int8 %d: the running state or the cells differ from token by token", (int) int8);
            std::printf("chunks of 64, int8 %d: 130 prompt tokens in chunks of 64 with the dense form (from 64 rows): the last row's logits, the state and the cells are token by token's byte for byte\n", (int) int8);
        }
        return finish("model_vulkan_test dense_tokens");
    }

    // KernelChoices::dense_matrix in the batched prefill (chunks of 32 and 128): the logits of the last row, byte for byte between the two chunk sizes (the form is grouping-invariant: a
    // token's result does not depend on the window's other tokens), and near the plain form's (the form adds in another order, and the activations are coded into fp16)
    int mode_dense_matrix() {
        std::printf("dense matrix products against the plain form: prompts in chunks of 32 and 128\n");
        for (const bool int8 : {false, true}) {
            q4::VulkanOptions o = base;
            o.kv_int8 = int8;
            o.expert_card_slots = E;
            o.max_cells = 192;
            q4::VulkanOptions d = o;
            d.dense_matrix = true;
            const Snapshot c32 = prefill_snapshot(path, d, 32, 130), c128 = prefill_snapshot(path, d, 128, 130), plain = prefill_snapshot(path, o, 32, 130);
            CHECK_MSG(c32.ok && c128.ok && plain.ok, "chunks of 32 and 128, int8 %d: %s | %s | %s", (int) int8, c32.why.c_str(), c128.why.c_str(), plain.why.c_str());
            if (!c32.ok || !c128.ok || !plain.ok) continue;
            CHECK_MSG(c32.logits.size() == c128.logits.size() && !c32.logits.empty() && std::memcmp(c32.logits.data(), c128.logits.data(), c32.logits.size() * 4) == 0,
                      "chunks of 32 and 128, int8 %d: the last row's logits differ", (int) int8);
            size_t differ = differing_values(c32.logits, plain.logits);
            const double worst = worst_rel(c32.logits, plain.logits);
            CHECK_MSG(c32.picks == plain.picks, "chunks of 32, int8 %d: the picks of the window differ from the plain form's", (int) int8);
            CHECK_MSG(same_pick(c32, plain), "chunks of 32, int8 %d: the prompt's last pick differs from the plain form's", (int) int8);
            CHECK_MSG(worst <= 0.05, "chunks of 32, int8 %d: the logits are not near the plain form's (worst relative %.6g)", (int) int8, worst);
            std::printf("chunks of 32 and 128, int8 %d: the last row's %zu logits are the same byte for byte and the picks are the plain form's; against the plain form %zu of %zu logits differ (worst relative %.6g)\n", (int) int8, c32.logits.size(), differ, c32.logits.size(), worst);
        }
        check_pick_control();
        return finish("model_vulkan_test dense_matrix");
    }

    // the modes a first or second argument names; -1: none, the whole test
    int named_mode(int argc, char** argv) {
        if (has_arg(argc, argv, "determinism")) return mode_determinism();
        if (has_arg(argc, argv, "sync")) return mode_sync();
        if (has_arg(argc, argv, "plan-memory")) return plan_memory_against_the_device(path, base);
        if (has_arg(argc, argv, "false-ids")) return ChunkModes{path, base}.mode_false_ids();
        if (has_arg(argc, argv, "chunk-memory")) return ChunkModes{path, base}.mode_chunk_memory();
        if (has_arg(argc, argv, "chunk-dispatches")) return ChunkModes{path, base}.mode_chunk_dispatches();
        if (has_arg(argc, argv, "large-chunks")) return ChunkModes{path, base}.mode_large_chunks();
        if (has_arg(argc, argv, "chunks")) return ChunkModes{path, base}.mode_chunks();
        if (has_arg(argc, argv, "dense_tokens")) return mode_dense_tokens();
        if (has_arg(argc, argv, "dense_matrix")) return mode_dense_matrix();
        if (has_arg(argc, argv, "expert_kernel")) return FF % 512 == 0 ? ExpertModes{path, base}.mode_expert_kernel() : ExpertModes{path, base}.mode_expert_kernel_refused();
        return -1;
    }

    // the pack on disk, its memory plan and the workload the model declares, and the run with half the experts on the card; -1: go on, else the test's exit code
    int prepare(int argc, char** argv) {
        g_stq = argc > 1 && std::string(argv[1]) == "stq";
        {
            Env probe_env;
            open_or_skip(probe_env);
            skip_without_fused_fma(*probe_env.dev);
        }
        if (!g_stq && !cpu::native_fmt(GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, N, FF, f, err, 0.0f)) {
            std::printf("FAIL native_fmt: %s\n", err.c_str());
            return 1;
        }
        // the blob seeds are 8 * (1000 + 100 layer) + expert (make_weights), so the layer and the expert come back out of the seed
        w = modelpack::weights_for(f, g_stq);
        dir = std::make_unique<synth::TempDir>();
        path = modelpack::write_model(dir->path, w, f, modelpack::Faults{}, "model.basalt");
        basalt::kernels::RopeScaling none;
        none.freq_base = 1e7;
        rope = basalt::backend::build_rope_table(none, NROT, 64 + 8);

        // ---- the memory the options ask for, from the pack alone, and the workload the model declares
        CHECK_MSG(off::read_pack(path, modelpack::kProfile, pack, err), "the pack on disk: %s", err.c_str());
        CHECK_MSG(q4::refusal(pack).empty(), "refusal: %s", q4::refusal(pack).c_str());
        base.expert_card_slots = E / 2;
        base.max_cells = 32;
        base.ring_slots = 2;
        if (const int code = named_mode(argc, argv); code != -1) return code;
        CHECK(q4::plan_memory(pack, base, plan, err));
        CHECK(plan.embedding == (uint64_t) VOCAB * N / 32 * 34 && plan.head == (uint64_t) VOCAB * N + 4 * VOCAB && plan.resident_layers == LAYERS && plan.ring == 0);
        wl = q4::workload_of(pack, base);
        {
            const std::vector<std::string>& names = backend::op_table_names();
            for (const std::string& op : wl.ops) CHECK_MSG(std::find(names.begin(), names.end(), op) != names.end(), "the workload names an op the table does not have: %s", op.c_str());
            CHECK(wl.device_bytes == plan.device_total() && wl.device_bytes > 0 && !wl.formats.empty());
            std::printf("workload: %zu ops, formats %s..., device %llu B; %s\n", wl.ops.size(), wl.formats[0].c_str(), (unsigned long long) wl.device_bytes, plan.text().c_str());
        }

        // ---- the whole path through the adapter, half the experts on the card
        half = run_model(path, base);
        CHECK_MSG(half.ok, "the forward: %s", half.why.c_str());
        if (!half.ok) return finish("model_vulkan_test");
        CHECK(half.report.card_pairs > 0 && half.report.host_pairs > 0);
        return -1;
    }

    // ROUTING ON THE DEVICE: with every expert on the card the device builds the experts' tables and no host waits in a layer; against the host routing the same run, bit for bit,
    // the GPU starts before the whole step is recorded (flush_layers), the n-gram rows are read while the first layers run (ple_late): the same bits, and the host time of a step without a trace
    void routing_idle_runs(const q4::VulkanOptions& all_dev, const Trace& td) {
    // IDLE: the GPU starts before the whole step is recorded (flush_layers) and the n-gram rows are read while the first layers run (ple_late): the same bits; the host's time by phase
    {
        std::vector<std::pair<std::string, q4::VulkanOptions>> runs;
        runs.push_back({"one submit a step (today)", all_dev});
        { q4::VulkanOptions o = all_dev; o.flush_layers = 1; runs.push_back({"flush_layers 1", o}); }
        { q4::VulkanOptions o = all_dev; o.flush_layers = 2; runs.push_back({"flush_layers 2", o}); }
        { q4::VulkanOptions o = all_dev; o.ple_late = true; runs.push_back({"ple_late", o}); }
        { q4::VulkanOptions o = all_dev; o.ple_late = true; o.flush_layers = 1; runs.push_back({"ple_late + flush_layers 1", o}); }
        { q4::VulkanOptions o = all_dev; o.argmax_split = true; runs.push_back({"argmax_split", o}); }
        { q4::VulkanOptions o = all_dev; o.route_rank = true; runs.push_back({"route_rank", o}); }
        { q4::VulkanOptions o = all_dev; o.act_lanes = true; runs.push_back({"act_lanes", o}); }
        { q4::VulkanOptions o = all_dev; o.route_rank = true; o.act_lanes = true; o.argmax_split = true; o.ple_late = true; o.flush_layers = 2; o.hazard_barriers = true; runs.push_back({"every option of this round", o}); }
        { q4::VulkanOptions o = all_dev; o.ple_late = true; o.flush_layers = 1; o.hazard_barriers = true; runs.push_back({"ple_late + flush_layers 1 + hazard barriers", o}); }
        { q4::VulkanOptions o = base; o.ple_late = true; o.flush_layers = 1; runs.push_back({"half the experts on the host: ple_late + flush_layers 1", o}); }
        Trace ref_all = td;
        q4::VulkanOptions hb = base;
        const Trace ref_half = run_model(path, hb);
        for (const auto& r : runs) {
            const Trace tr = run_model(path, r.second);
            CHECK_MSG(tr.ok, "%s: %s", r.first.c_str(), tr.why.c_str());
            if (!tr.ok) continue;
            const bool half = r.second.expert_card_slots != E;
            const Trace& ref = half ? ref_half : ref_all;
            CHECK_MSG(tr.tokens == ref.tokens && logits_distance(tr, ref) == 0.0, "%s: the logits or tokens are not the one-submit run's", r.first.c_str());
            std::vector<float> last;
            const q4::StepTimes u = untraced_times(path, r.second, &last);
            const double n = std::max(1, u.steps);
            std::printf("host a step, no trace (CI stand-in): %-62s ple %.3f upload %.3f layers %.3f head %.3f wait %.3f total %.3f ms, first submit after %.3f ms\n", r.first.c_str(), u.ple_ms / n,
                        u.upload_ms / n, u.layers_ms / n, u.head_ms / n, u.wait_ms / n, u.total_ms / n, u.lead_ms / n);
            CHECK_MSG(!last.empty() && last.size() == tr.logits.back().size() && std::memcmp(last.data(), tr.logits.back().data(), last.size() * 4) == 0, "%s: the untraced run's last logits are not the traced run's", r.first.c_str());
            if (r.second.flush_layers > 0 || r.second.ple_late) CHECK(u.lead_ms < u.layers_ms + u.head_ms + u.upload_ms + u.ple_ms);   // the GPU is started before the step is recorded
        }
    }
    }

    // the queue held at the head of each step: nothing runs until the host fires it, and the logits are the ungated run's
    void routing_held_gate(const q4::VulkanOptions& all_dev, const Trace& td) {
    // THE GPU HELD: the queue waits for the host at the head of each step (signal_from_host); the step runs on another thread, so its host part (the uploads, the late n-gram rows, the flushes,
    // the recording of every layer) is all done while nothing executes, and blocks in the readback. Nothing may have run (the step is not finished), and once the host opens the gate
    // the logits are the ungated run's bit for bit: no host write was consumed early or lost behind the gate.
    {
        q4::VulkanOptions oh = all_dev;
        oh.ple_late = true;
        oh.flush_layers = 1;
        Env eh;
        open_or_skip(eh);
        VulkanDevice& hd = *eh.dev;
        q4::VulkanModel hm;
        std::string hwhy;
        CHECK_MSG(hm.open(hd, modelpack::kProfile, path, oh, hwhy), "the held-gate model: %s", hwhy.c_str());
        for (int s = 0; s < 3 && hm.is_open(); ++s) {
            std::unique_ptr<backend::Event> gate;
            CHECK(hd.signal_from_host(hd.queue(), gate).ok);
            std::vector<float> lg;
            int greedy = 0;
            std::string swhy;
            bool sok = false;
            std::atomic<bool> finished{false};
            std::thread th([&] { sok = hm.step(kPromptIds[s], &lg, greedy, swhy, nullptr); finished = true; });
            std::this_thread::sleep_for(std::chrono::milliseconds(400));
            CHECK_MSG(!finished.load(), "step %d finished while the gate was held", s);
            CHECK(gate->fire().ok);
            th.join();
            CHECK_MSG(sok, "held step %d: %s", s, swhy.c_str());
            CHECK_MSG(sok && s < (int) td.logits.size() && lg.size() == td.logits[(size_t) s].size() && std::memcmp(lg.data(), td.logits[(size_t) s].data(), lg.size() * 4) == 0,
                      "held step %d: the logits are not the ungated run's", s);
        }
        std::printf("held gate: 3 decode steps with the queue held at the head of each (ple_late, flush_layers 1): not finished while held, the ungated run's bits once opened\n");
    }
    }

    void routing_hazard_barriers(const q4::VulkanOptions& all_dev, const Trace& td) {
    // HAZARD BARRIERS: a command waits only for those it conflicts with: the same bits, every expert on the card or half on the host (batched), and fewer barriers in a decode step
    {
        q4::VulkanOptions ov = all_dev;
        ov.hazard_barriers = true;
        const Trace to = run_model(path, ov);
        CHECK_MSG(to.ok, "hazard barriers (device-routed): %s", to.why.c_str());
        if (to.ok) CHECK_MSG(to.tokens == td.tokens && logits_distance(to, td) == 0.0, "hazard barriers (device-routed): the logits or tokens are not the full-barrier run's");
        q4::VulkanOptions oh = base;
        oh.hazard_barriers = true;
        q4::VulkanOptions oh0 = base;
        const Trace tho = run_model(path, oh), th0 = run_model(path, oh0);
        CHECK_MSG(tho.ok && th0.ok, "hazard barriers (half the experts on the host): %s | %s", tho.why.c_str(), th0.why.c_str());
        if (tho.ok && th0.ok) CHECK_MSG(tho.tokens == th0.tokens && logits_distance(tho, th0) == 0.0, "hazard barriers (half the experts on the host): the logits or tokens are not the full-barrier run's");
        std::string pwo, pwn;
        const Profiled po = profile_one_step(path, ov, pwo), pn = profile_one_step(path, all_dev, pwn);
        CHECK_MSG(po.ok && pn.ok, "the profile of a step with hazard barriers %s | without %s", pwo.c_str(), pwn.c_str());
        if (po.ok && pn.ok) {
            std::printf("one decode step, every expert on the card: %llu barriers between %llu commands with the barrier before each, %llu barriers and %llu commands with none before them under hazard barriers\n",
                        (unsigned long long) pn.rep.barriers, (unsigned long long) (pn.rep.dispatches + pn.rep.copies), (unsigned long long) po.rep.barriers, (unsigned long long) po.rep.unbarriered);
            CHECK(pn.rep.unbarriered == 0 && po.rep.barriers < pn.rep.barriers && po.rep.unbarriered > 0);   // independent commands exist in the step
        }
    }
    }

    // the alternative kernel forms: the same bits as the plain kernels
    void routing_kernel_forms(const q4::VulkanOptions& all_dev, const Trace& td) {
    // the alternative kernel forms (KernelChoices): the same bits as the plain kernels, with every expert on the card (device-routed) and with half on the host
    for (const int rows : {4, 8}) {
        q4::VulkanOptions kc = all_dev;
        kc.expert_rows = rows;
        kc.dense_rows = true;
        kc.shuffle_tree = true;   // used where the device's subgroups are 32 wide, else the shared-memory tree: the same bits
        kc.attend_lanes = true;   // used where the device takes the 512-lane workgroup, else the plain attention: the same bits
        const Trace tk = run_model(path, kc);
        CHECK_MSG(tk.ok, "kernel choices (expert rows %d): %s", rows, tk.why.c_str());
        if (tk.ok) CHECK_MSG(tk.tokens == td.tokens && logits_distance(tk, td) == 0.0, "kernel choices (expert rows %d): the logits or tokens are not the plain kernels'", rows);
    }
    {
        q4::VulkanOptions kh = base;
        kh.expert_rows = 8;
        kh.dense_rows = true;
        kh.attend_lanes = true;
        const Trace tkh = run_model(path, kh);
        CHECK_MSG(tkh.ok, "kernel choices, experts on the host: %s", tkh.why.c_str());
        if (tkh.ok) CHECK_MSG(tkh.tokens == half.tokens && logits_distance(tkh, half) == 0.0, "kernel choices, half the experts on the host: the logits or tokens are not the plain kernels'");
    }
    }

    // the device's own choice (#2968): with NO option given the model runs the forms the device's table proves, says so in its start text, and gives the plain kernels' bits; "all" turns them off
    void routing_default_kernels(const q4::VulkanOptions& all_dev, const Trace& td) {
        static const VulkanDevice::ProvenForm table[] = {{"expert_rows", 4, "test"}, {"shuffle_tree", 1, "test"}, {"attend_lanes", 1, "test"}, {"hazard_barriers", 1, "test"},
                                                         {"flush_layers", 2, "test"}, {"ple_late", 1, "test"}, {"route_rank", 1, "test"}, {"argmax_split", 1, "test"}};
        const Trace own = run_model(path, all_dev, nullptr, {nullptr, 0, true});
        CHECK_MSG(own.ok && own.startup.find("kernels: ") != std::string::npos && own.startup.find("off (expert_rows") != std::string::npos, "the start text of a model with no option does not say which kernels run and why a form is off: %s", own.startup.c_str());
        CHECK_MSG(own.tokens == td.tokens && logits_distance(own, td) == 0.0, "the device's own default kernels: the logits or tokens are not the plain kernels'");
        CHECK_MSG(own.startup.find("fused ops on") != std::string::npos && own.startup.find("BF16 matvec 4 rows a workgroup") != std::string::npos, "the device's own defaults do not run the proven forms: %s", own.startup.c_str());
        defaults_run_what_they_say(path, all_dev);
        const Trace on = run_model(path, all_dev, nullptr, {table, sizeof table / sizeof table[0]});
        CHECK_MSG(on.ok, "default kernels: %s", on.why.c_str());
        if (!on.ok) return;
        CHECK_MSG(on.startup.find("NVFP4 experts 4 rows a workgroup") != std::string::npos && on.startup.find("submitted every 2 layers") != std::string::npos, "a device that can run more than the plain kernels runs the plain ones with no option given: %s", on.startup.c_str());
        CHECK_MSG(on.tokens == td.tokens && logits_distance(on, td) == 0.0, "the default kernels' logits or tokens are not the plain kernels'");
        CHECK_MSG(on.memory.text() == td.memory.text(), "the memory plan of the default kernels differs from the plain one (an option costs memory the plan must count): %s | %s", on.memory.text().c_str(), td.memory.text().c_str());
        q4::VulkanOptions off = all_dev;
        off.kernels_off = "all";
        const Trace plain = run_model(path, off, nullptr, {table, sizeof table / sizeof table[0]});
        CHECK_MSG(plain.ok && plain.startup.find("NVFP4 experts plain") != std::string::npos && plain.startup.find("in one submit") != std::string::npos && plain.startup.find("turned off by --kernels-off all") != std::string::npos,
                  "--kernels-off all did not turn the default kernels off: %s", plain.startup.c_str());
        off.kernels_off = "expert_rows,shufle";
        const Trace bad = run_model(path, off);
        CHECK_MSG(!bad.ok && bad.why.find("'shufle' is not a kernel choice") != std::string::npos, "an unknown name in --kernels-off is not refused with the valid names: %s", bad.why.c_str());
    }

    // the step submitted in pieces: the same bits, and a submit for each piece
    void routing_flush_in_pieces(const q4::VulkanOptions& all_dev, const Trace& td, const Profiled& pd) {
    // the step submitted in pieces (flush_layers): the same bits, and a submit for each piece (the GPU starts after the first layers are recorded, not after the whole step)
    for (const int every : {1, 3}) {
        q4::VulkanOptions fl = all_dev;
        fl.flush_layers = every;
        const Trace tf = run_model(path, fl);
        CHECK_MSG(tf.ok, "flush_layers %d: %s", every, tf.why.c_str());
        if (tf.ok) CHECK_MSG(tf.tokens == td.tokens && logits_distance(tf, td) == 0.0, "flush_layers %d: the logits or tokens differ from one submit a step", every);
        std::string pwf;
        const Profiled pf = profile_one_step(path, fl, pwf);
        CHECK_MSG(pf.ok, "the profile with flush_layers %d: %s", every, pwf.c_str());
        if (pf.ok) {
            const int pieces = (LAYERS + every - 1) / every;   // a piece each `every` layers, the last one with the head (submitted by the pick's read)
            std::printf("one decode step submitted in pieces of %d layers: %llu submits (one submit a step: %llu)\n", every, (unsigned long long) pf.rep.submits, (unsigned long long) pd.rep.submits);
            CHECK(pf.rep.submits == (uint64_t) pieces && pf.rep.sem_waits == 0);
        }
    }
    }

    void case_routing_on_the_device() {
        // the same tokens, and what a decode step costs in submits and waits (the profiler's counters)
        q4::VulkanOptions all_dev = base;
        all_dev.expert_card_slots = E;
        q4::VulkanOptions all_host = all_dev;
        all_host.device_routing = false;
        const Trace td = run_model(path, all_dev), th = run_model(path, all_host);
        CHECK_MSG(td.ok && th.ok, "every expert on the card, routed by the device %s | by the host %s", td.why.c_str(), th.why.c_str());
        if (td.ok && th.ok) {
            const double d = logits_distance(td, th);
            std::printf("every expert on the card, routed on the device against by the host: logits differ by %.3g, the tokens %s\n", d, td.tokens == th.tokens ? "are the same" : "DIFFER");
            CHECK(td.tokens == th.tokens && d == 0.0);
            CHECK(td.report.host_pairs == 0 && td.report.card_pairs == th.report.card_pairs);
        }
        std::string pwd, pwh;
        const Profiled pd = profile_one_step(path, all_dev, pwd), ph = profile_one_step(path, all_host, pwh);
        CHECK_MSG(pd.ok && ph.ok, "the profile of a step, routed by the device %s | by the host %s", pwd.c_str(), pwh.c_str());
        if (pd.ok && ph.ok) {
            std::printf("one decode step with every expert on the card (lavapipe host counters), routed by the host: %llu submits, %llu semaphore waits, %llu fence waits; routed on the device: %llu submits, "
                        "%llu semaphore waits, %llu fence waits\n", (unsigned long long) ph.rep.submits, (unsigned long long) ph.rep.sem_waits, (unsigned long long) ph.rep.fence_waits,
                        (unsigned long long) pd.rep.submits, (unsigned long long) pd.rep.sem_waits, (unsigned long long) pd.rep.fence_waits);
            CHECK(pd.rep.sem_waits == 0 && ph.rep.sem_waits == (uint64_t) LAYERS);   // ONE wait on the router's event in every layer (the done event is not waited for), none routed on the device
            CHECK(pd.rep.submits <= 2 && pd.rep.fence_waits <= 1);                     // the whole step is one submit and one wait (the read of its pick)
            CHECK(pd.rep.submits < ph.rep.submits);
            routing_idle_runs(all_dev, td);
            routing_held_gate(all_dev, td);
            routing_hazard_barriers(all_dev, td);
            routing_kernel_forms(all_dev, td);
            routing_default_kernels(all_dev, td);
            routing_flush_in_pieces(all_dev, td, pd);
        }
    }

    // the commands submitted one by one (VulkanOptions::batch_commands off) against `half`, which batched them: the same run, bit for bit (every logit of every step, and the tokens)
    void case_the_commands_submitted_one_by_one() {
        q4::VulkanOptions unbatched = base;
        unbatched.batch_commands = false;
        const Trace one = run_model(path, unbatched);
        CHECK_MSG(one.ok, "the run with commands one by one: %s", one.why.c_str());
        if (one.ok) {
            const double d = logits_distance(one, half);
            std::printf("commands submitted one by one against in batches: logits differ by %.3g, the tokens %s\n", d, one.tokens == half.tokens ? "are the same" : "DIFFER");
            CHECK(one.tokens == half.tokens && d == 0.0);
            CHECK(one.report.card_pairs == half.report.card_pairs && one.report.host_pairs == half.report.host_pairs);
        }
    }

    // the decode step with experts on the host runs its commands one by one by default (measured on a GB10: batched it was slower, 3.0 against 5.7 tok/s, the GPU idle behind the hand-off's round
    // trips); VulkanOptions::batch_host_routed batches it; the prompt's chunks (step_batch) stay batched. The same bits either way.
    void case_the_host_routed_decode_step_unbatched() {
        q4::VulkanOptions bh = base;
        bh.batch_host_routed = true;
        std::string pwa, pwb;
        const Profiled pa = profile_one_step(path, base, pwa), pb = profile_one_step(path, bh, pwb);
        CHECK_MSG(pa.ok && pb.ok, "the profile of a host-routed step, default %s | batched %s", pwa.c_str(), pwb.c_str());
        if (pa.ok && pb.ok) {
            std::printf("a decode step with experts on the host: %llu submits by default (one by one), %llu with batch_host_routed\n", (unsigned long long) pa.rep.submits, (unsigned long long) pb.rep.submits);
            CHECK(pa.rep.submits >= pa.rep.dispatches + pa.rep.copies && pb.rep.submits * 4 < pa.rep.submits);
        }
        const Trace tb = run_model(path, bh);
        CHECK_MSG(tb.ok, "batched host-routed run: %s", tb.why.c_str());
        if (tb.ok) CHECK(tb.tokens == half.tokens && logits_distance(tb, half) == 0.0);
    }

    // FUSED OPS: the hyper-connection read's four norms are one dispatch and its scale + silu one, the shared expert's tail (scale, hc_write, add, hc_write) is one: the same bits as the unfused ops
    // (VulkanOptions::fusion off), every logit of every step and the tokens, and 11 dispatches fewer a layer in a decode step (each of the two reads: 3 norms and 1 scale+silu, 8; the shared expert's tail: 3)
    void case_the_fused_ops() {
        q4::VulkanOptions fused = base;   // base is plain: fusion off
        fused.fusion = true;
        CHECK(!base.fusion);
        const Trace tf = run_model(path, fused);
        CHECK_MSG(tf.ok, "fused run: %s", tf.why.c_str());
        if (tf.ok) {
            const double d = logits_distance(tf, half);
            std::printf("fused ops against unfused: logits differ by %.3g, the tokens %s\n", d, tf.tokens == half.tokens ? "are the same" : "DIFFER");
            CHECK(tf.tokens == half.tokens && d == 0.0);
        }
        std::string pwf, pwu;
        const Profiled pf = profile_one_step(path, fused, pwf), pu = profile_one_step(path, base, pwu);
        CHECK_MSG(pf.ok && pu.ok, "the profile of a fused step %s | unfused %s", pwf.c_str(), pwu.c_str());
        if (pf.ok && pu.ok) {
            std::printf("dispatches in one decode step: %llu unfused, %llu fused (%llu fewer, %d layers)\n", (unsigned long long) pu.rep.dispatches, (unsigned long long) pf.rep.dispatches,
                        (unsigned long long) (pu.rep.dispatches - pf.rep.dispatches), LAYERS);
            CHECK(pu.rep.dispatches - pf.rep.dispatches == (uint64_t) (11 * LAYERS + 4));   // + the final mixer's read: its 3 norms and the scale+silu
        }
    }

    // the profile of one decode step over the adapter: every dispatch and copy of the step is a sample with a label, the counters agree, the table's shares are of the step's wall time
    void case_the_profile_of_one_decode_step() {
        std::string pw;
        q4::VulkanOptions batched_host = base;
        batched_host.batch_host_routed = true;   // base runs a decode step with experts on the host unbatched (the default: see VulkanOptions::batch_host_routed); this one batches it
        const Profiled pr = profile_one_step(path, batched_host, pw);
        CHECK_MSG(pr.ok, "the profile of a step: %s", pw.c_str());
        q4::VulkanOptions unbatched = base;
        unbatched.batch_commands = false;
        std::string pw2;
        const Profiled pi = profile_one_step(path, unbatched, pw2);
        CHECK_MSG(pi.ok, "the profile of a step, commands one by one: %s", pw2.c_str());
        if (pr.ok && pi.ok) {
            // the same step's commands, submitted one by one and in batches: every command a submit, against a few a layer (the router's event, the card's experts and the combine, the rest)
            CHECK(pi.rep.submits >= pi.rep.dispatches + pi.rep.copies);
            CHECK(pr.rep.dispatches == pi.rep.dispatches && pr.rep.copies == pi.rep.copies);
            CHECK(pr.rep.submits * 4 < pi.rep.submits && pr.rep.submits <= (uint64_t) (6 * LAYERS + 12));
            std::printf("submits in one decode step over the adapter (lavapipe, host counters): %llu one by one (%llu dispatches, %llu copies), %llu batched (%.1f a layer)\n",
                        (unsigned long long) pi.rep.submits, (unsigned long long) pi.rep.dispatches, (unsigned long long) pi.rep.copies, (unsigned long long) pr.rep.submits,
                        (double) pr.rep.submits / LAYERS);
        }
        if (pr.ok) {
            CHECK(pr.rep.dropped == 0 && pr.rep.dispatches > 0);
            CHECK(pr.rep.samples.size() >= pr.rep.dispatches + pr.rep.copies);   // the readbacks' own staging copies are samples too
            for (const auto& s : pr.rep.samples) CHECK(!s.label.empty());
            CHECK(pr.rep.sem_waits == (uint64_t) LAYERS && pr.rep.readbacks >= 1);   // the hand-off waits for the router's event, ONE a layer (not for its own done event too); the step ends by reading its pick
            CHECK(pr.table.gpu_busy_ms > 0 && pr.table.busy_pct > 0 && pr.table.busy_pct <= 100.0 && pr.table.gap_ms >= 0);
            CHECK(!pr.table.rows.empty() && pr.table.rows[0].gpu_ms >= pr.table.rows.back().gpu_ms);
            double pct = 0;
            for (const auto& r : pr.table.rows) pct += r.pct;
            CHECK(std::fabs(pct - pr.table.busy_pct) < 1e-6);                    // the rows add up to the busy share
            std::printf("a decode step profiled over the adapter (lavapipe: a CI stand-in): %.0f dispatches, %.0f copies, %llu submits, GPU busy %.2f ms of %.2f ms\n%s", (double) pr.rep.dispatches,
                        (double) pr.rep.copies, (unsigned long long) pr.rep.submits, pr.table.gpu_busy_ms, pr.table.step_ms, pr.table.text.c_str());
        }
    }

    // the timed protocol over the adapter: a reset makes every run the same run, and it is the run above's
    void case_the_timed_protocol_over_the_adapter() {
        std::string sw;
        const speed::Result sp = run_speed(path, base, sw);
        CHECK_MSG(sp.ok, "the timed protocol: %s", sw.c_str());
        if (sp.ok) {
            CHECK(sp.same_tokens && sp.runs.size() == 3);
            CHECK(sp.runs[0].tokens == std::vector<int>(half.tokens.begin() + kPrompt, half.tokens.end()));
            CHECK(sp.prefill_tps.median > 0 && sp.decode_tps.median > 0 && sp.decode_tps.min <= sp.decode_tps.median && sp.decode_tps.median <= sp.decode_tps.max);
            std::printf("the timed protocol (3 runs, 2 warm-up steps) over the adapter: every run made the same %d tokens, the run above's; decode %.1f tok/s median (CI stand-in: lavapipe)\n", kGenerate,
                        sp.decode_tps.median);
        }
    }

    // the same protocol with the prompt in chunks of 4 (the batched prefill): the same generated tokens
    void case_the_same_protocol_with_the_prompt() {
        q4::VulkanOptions ch = base;
        ch.prefill_chunk = 4;
        Env e2;
        open_or_skip(e2);
        q4::VulkanModel model;
        std::string why;
        CHECK_MSG(model.open(*e2.dev, modelpack::kProfile, path, ch, why), "chunked open: %s", why.c_str());
        speed::Params p;
        p.prompt_len = kPrompt; p.gen = kGenerate; p.runs = 2; p.warmup = 4; p.chunk = 4;
        const speed::Result r = speed::run(
            std::vector<int>(kPromptIds, kPromptIds + kPrompt), p, speed_step(model), speed_reset(model), speed_clock(),
            [&](const int* toks, int n, int& pick, std::string& w) { std::vector<int32_t> ids(toks, toks + n); return model.prefill(ids.data(), n, nullptr, pick, w); });
        CHECK_MSG(r.ok, "the chunked timed protocol: %s", r.why.c_str());
        if (r.ok) {
            CHECK(r.same_tokens && r.runs[0].tokens == std::vector<int>(half.tokens.begin() + kPrompt, half.tokens.end()));
            std::printf("the timed protocol with the prompt in chunks of 4: the same %d tokens as the token-by-token run (prefill %.1f tok/s on lavapipe, a CI stand-in)\n", kGenerate, r.prefill_tps.median);
        }
    }

    int case_against_the_double_reference() {
        CHECK(half.memory.device_total() == plan.device_total());
        std::printf("%s", half.startup.c_str());
        ex = std::make_unique<RefExperts>(w, f);
        CHECK(ex->ok);
        if (!ex->ok) return finish("model_vulkan_test");
        ref = reference_run(w, rope, *ex, half);
        std::printf("through the adapter over %d steps: experts half on the card (%lld pairs on it, %lld through the host); against double: worst logit %.3g (tolerance %.0e), worst stack %.3g (%.0e); "
                    "the reference's argmax is the device's token at all but %d of %d generated steps; smallest margin %.3g\n",
                    kSteps, (long long) half.report.card_pairs, (long long) half.report.host_pairs, ref.worst_logit, kLogitTol, ref.worst_stack, kStackTol, ref.argmax_wrong, kGenerate, ref.min_margin);
        CHECK(ref.worst_logit <= kLogitTol);
        CHECK(ref.worst_stack <= kStackTol);
        CHECK(ref.argmax_wrong == 0);
        CHECK(ref.min_margin > 2 * kLogitTol);

        // ---- the int8 KV cache (--kv int8): K and V as codes with an f16 scale per 64 values, the engine's rule, half the cache. The device run against the reference that holds K and V by that
        // rule; the falsifiers: the same device run against the f16 reference, and the f16 run against the int8 reference, must not agree (the rule is not rounding noise), and the cache is smaller
        return -1;
    }

    void case_the_int8_kv_cache() {
        q4::VulkanOptions i8 = base;
        i8.kv_int8 = true;
        const Trace t8 = run_model(path, i8);
        CHECK_MSG(t8.ok, "the int8 cache: %s", t8.why.c_str());
        if (t8.ok && !g_stq) {
            const Result r8 = reference_run(w, rope, *ex, t8, true);
            const Result r8_f16 = reference_run(w, rope, *ex, t8, false);
            const Result r16_i8 = reference_run(w, rope, *ex, half, true);
            std::printf("int8 cache: against the int8 reference worst stack %.3g logit %.3g; against the f16 reference stack %.3g logit %.3g; the f16 run against the int8 reference stack %.3g logit %.3g\n",
                        r8.worst_stack, r8.worst_logit, r8_f16.worst_stack, r8_f16.worst_logit, r16_i8.worst_stack, r16_i8.worst_logit);
            // the tiny model's attention is mild, so the rule moves the stacks by ~1e-5 (the logits by 5e-8, below the head's own noise): the bound is the device's own noise floor against the
            // reference (3.6e-7 on the f16 cache) with room, and the falsifiers are the other pairings, which sit 30 times above it
            constexpr double kInt8StackTol = 1.5e-6;
            CHECK_MSG(r8.worst_logit <= kLogitTol && r8.worst_stack <= kInt8StackTol, "the int8 run is not the int8 rule's: stack %.3g (bound %.3g) logit %.3g", r8.worst_stack, kInt8StackTol, r8.worst_logit);
            CHECK_MSG(r8_f16.worst_stack > 3 * kInt8StackTol && r16_i8.worst_stack > 3 * kInt8StackTol, "the int8 and the f16 caches are indistinguishable by the reference");
            q4::MemoryReport m16, m8;
            off::Pack pk;
            CHECK(off::read_pack(path, modelpack::kProfile, pk, err));
            CHECK(q4::plan_memory(pk, base, m16, err) && q4::plan_memory(pk, i8, m8, err));
            CHECK_MSG(m8.kv < m16.kv, "the int8 cache is not smaller: %llu against %llu bytes", (unsigned long long) m8.kv, (unsigned long long) m16.kv);
            // the batched prompt pass writes the same codes: a prompt of 21 tokens read one a step and in passes of 4 gives the same text and the same logits (the int8 rule per row)
            std::vector<int32_t> p21;
            for (int i = 0; i < 21; ++i) p21.push_back((i * 37 + 11) % VOCAB);
            const PromptRun one8 = run_prompt(path, i8, p21, 1, 6), bat8 = run_prompt(path, i8, p21, 4, 6);
            CHECK_MSG(one8.ok && bat8.ok, "int8 prompt runs: %s %s", one8.why.c_str(), bat8.why.c_str());
            if (one8.ok && bat8.ok) {
                double worst = 0;
                for (size_t r = 0; r < std::min(one8.next_logits.size(), bat8.next_logits.size()); ++r) worst = std::max(worst, worst_rel(bat8.next_logits[r], one8.next_logits[r]));
                CHECK_MSG(bat8.next == one8.next && bat8.batched_rows >= 20 && worst <= kLogitTol, "the int8 cache after a batched prompt: tokens %s, %d rows batched, worst logit %.3g", bat8.next == one8.next ? "equal" : "DIFFER", bat8.batched_rows, worst);
            }
        }
    }

    // the prompt in chunks of 4 and 16 against the token-by-token run: bit-identical logits, the same picks and decoded tokens
    void prefill_chunks_against_one(const std::vector<int32_t>& prompt, const PromptRun& one, int kLongPrompt, int kGen) {
    for (const int chunk : {4, 16}) {
        const PromptRun bat = run_prompt(path, base, prompt, chunk, kGen);
        CHECK_MSG(bat.ok, "chunk %d: %s", chunk, bat.why.c_str());
        if (!bat.ok) continue;
        CHECK(bat.logits.size() == one.logits.size() && bat.batched_rows >= kLongPrompt - 1);
        size_t rows_exact = 0, stack_vals = 0, expert_vals = 0;
        double worst_logit = 0, worst_stack = 0;
        for (size_t r = 0; r < std::min(one.logits.size(), bat.logits.size()); ++r) {
            rows_exact += differing_values(bat.logits[r], one.logits[r]) == 0 ? 1 : 0;
            worst_logit = std::max(worst_logit, worst_rel(bat.logits[r], one.logits[r]));
            for (size_t l = 0; l < one.stacks[r].size() && l < bat.stacks[r].size(); ++l) {
                stack_vals += differing_values(bat.stacks[r][l], one.stacks[r][l]);
                worst_stack = std::max(worst_stack, worst_rel(bat.stacks[r][l], one.stacks[r][l]));
                expert_vals += differing_values(bat.expert_in[r][l], one.expert_in[r][l]);
            }
        }
        std::printf("batched prefill, %d tokens in chunks of %d (%d rows through step_batch): the logits are bit-identical to the token-by-token run at %zu of %zu rows (worst rel %.3g), "
                    "%zu stack values and %zu expert-input values differ (worst stack rel %.3g); the picks %s; the %d tokens decoded after the prompt %s, their logits worst rel %.3g\n",
                    kLongPrompt, chunk, bat.batched_rows, rows_exact, one.logits.size(), worst_logit, stack_vals, expert_vals, worst_stack, bat.picks == one.picks ? "are the same" : "DIFFER", kGen,
                    bat.next == one.next ? "are the same" : "DIFFER", [&] { double w = 0; for (size_t g = 0; g < one.next_logits.size() && g < bat.next_logits.size(); ++g) w = std::max(w, worst_rel(bat.next_logits[g], one.next_logits[g])); return w; }());
        CHECK(bat.picks == one.picks);
        CHECK(bat.next == one.next);
        CHECK_MSG(worst_logit <= kQuietStep && worst_stack <= kQuietStep, "worst logit %.3g, worst stack %.3g", worst_logit, worst_stack);
        for (size_t g = 0; g < one.next_logits.size() && g < bat.next_logits.size(); ++g) CHECK_MSG(worst_rel(bat.next_logits[g], one.next_logits[g]) <= kQuietStep, "decode step %zu after the prompt", g);
    }
    }

    // the same chunks with every command its own submission: the same bits
    void prefill_unbatched_against_one(const std::vector<int32_t>& prompt, const PromptRun& one, int kGen) {
    {   // the same chunks with every command its own submission: the same bits (the stream of copies between the sparse-attention dispatches must finish)
        q4::VulkanOptions unb = base;
        unb.batch_commands = false;
        const PromptRun bat = run_prompt(path, unb, prompt, 16, kGen);
        CHECK_MSG(bat.ok, "unbatched chunk 16: %s", bat.why.c_str());
        if (bat.ok) {
            size_t differ = 0;
            for (size_t r = 0; r < one.logits.size() && r < bat.logits.size(); ++r) differ += differing_values(bat.logits[r], one.logits[r]);
            std::printf("batched prefill, chunks of 16 with every command its own submission: %zu logit values differ from the token-by-token run, the picks %s\n", differ, bat.picks == one.picks ? "are the same" : "DIFFER");
            CHECK(differ == 0 && bat.picks == one.picks && bat.next == one.next);
        }
    }
    }

    // the compare can fail: one prompt token changed and the batched run's last logits move
    void prefill_falsifier(const std::vector<int32_t>& prompt, const PromptRun& one, int kLongPrompt) {
    // the compare can fail: one prompt token changed (the last, so the earlier rows agree) and the batched run's last logits move
    std::vector<int32_t> other = prompt;
    other.back() = (other.back() + 91) % VOCAB;
    const PromptRun fal = run_prompt(path, base, other, 16, 0);
    CHECK_MSG(fal.ok, "falsifier prompt: %s", fal.why.c_str());
    if (fal.ok) {
        const double moved = worst_rel(fal.logits.back(), one.logits.back());
        std::printf("falsifier: the last prompt token changed, the batched last row's logits move by %.3g (needs more than %.0e)\n", moved, kQuietStep);
        CHECK(moved > 100 * kQuietStep);
        CHECK(worst_rel(fal.logits[kLongPrompt - 2], one.logits[kLongPrompt - 2]) <= kQuietStep);   // the rows before it do not move: a row never sees a later token
    }
    }

    void case_batched_prefill() {
        constexpr int kLongPrompt = 21, kGen = 6;   // the cache holds 32 cells and the selection 7: from cell 8 on the indexer really selects
        std::vector<int32_t> prompt;
        for (int i = 0; i < kLongPrompt; ++i) prompt.push_back((i * 37 + 11) % VOCAB);
        const PromptRun one = run_prompt(path, base, prompt, 1, kGen);
        CHECK_MSG(one.ok, "token-by-token prompt: %s", one.why.c_str());
        if (one.ok) {
            prefill_chunks_against_one(prompt, one, kLongPrompt, kGen);
            prefill_unbatched_against_one(prompt, one, kGen);
            prefill_falsifier(prompt, one, kLongPrompt);
            prefill_dense_tokens_against_plain(prompt, kGen);
        }
    }

    // KernelChoices::dense_tokens in the batched prefill (the dense matvecs and the head of a window with a workgroup a (row, 16 tokens)): every row's logits, stacks and expert inputs and the
    // decoded tokens are the plain form's bit for bit, at the chunk sizes of the tests above
    void prefill_dense_tokens_against_plain(const std::vector<int32_t>& prompt, int kGen) {
        for (const int chunk : {4, 16}) {
            q4::VulkanOptions dt = base;
            dt.dense_tokens = true;
            dt.dense_tokens_min_rows = 2;   // chunks of 4 and 16 are below the default's 64 rows; the form is what is tested here
            const PromptRun plain = run_prompt(path, base, prompt, chunk, kGen), dense = run_prompt(path, dt, prompt, chunk, kGen);
            CHECK_MSG(plain.ok && dense.ok, "dense tokens, chunk %d: %s | %s", chunk, plain.why.c_str(), dense.why.c_str());
            if (!plain.ok || !dense.ok) continue;
            size_t differing = 0;
            for (size_t r = 0; r < std::min(plain.logits.size(), dense.logits.size()); ++r) {
                differing += differing_values(dense.logits[r], plain.logits[r]);
                for (size_t l = 0; l < plain.stacks[r].size() && l < dense.stacks[r].size(); ++l) differing += differing_values(dense.stacks[r][l], plain.stacks[r][l]) + differing_values(dense.expert_in[r][l], plain.expert_in[r][l]);
            }
            std::printf("dense tokens 16 a workgroup, chunks of %d: %zu values differ from the plain form's across %zu rows; the picks %s, the decoded tokens %s\n", chunk, differing, plain.logits.size(),
                        dense.picks == plain.picks ? "are the same" : "DIFFER", dense.next == plain.next ? "are the same" : "DIFFER");
            CHECK(differing == 0 && dense.logits.size() == plain.logits.size() && dense.batched_rows >= plain.batched_rows);
            CHECK(dense.picks == plain.picks && dense.next == plain.next);
            for (size_t g = 0; g < plain.next_logits.size() && g < dense.next_logits.size(); ++g) CHECK(differing_values(dense.next_logits[g], plain.next_logits[g]) == 0);
        }
    }

    // a chunk size with device routing on against off (the same bits), and against the token-by-token device-routed run
    void routed_chunk_against(const PromptRun& tok, const std::vector<int32_t>& prompt, const q4::VulkanOptions& dev_on, const q4::VulkanOptions& dev_off, int chunk, int kLongPrompt, int kGen) {
        const PromptRun on = run_prompt(path, dev_on, prompt, chunk, kGen), off = run_prompt(path, dev_off, prompt, chunk, kGen);
        CHECK_MSG(on.ok && off.ok, "chunk %d, device routing on %s | off %s", chunk, on.why.c_str(), off.why.c_str());
        if (!on.ok || !off.ok) return;
        size_t differ = 0;
        CHECK(on.logits.size() == off.logits.size() && on.batched_rows >= kLongPrompt - 1);
        for (size_t r = 0; r < std::min(on.logits.size(), off.logits.size()); ++r) {
            differ += differing_values(on.logits[r], off.logits[r]);
            for (size_t l = 0; l < on.stacks[r].size() && l < off.stacks[r].size(); ++l) {
                differ += differing_values(on.stacks[r][l], off.stacks[r][l]);
                differ += differing_values(on.expert_in[r][l], off.expert_in[r][l]);
            }
        }
        for (size_t g = 0; g < on.next_logits.size() && g < off.next_logits.size(); ++g) differ += differing_values(on.next_logits[g], off.next_logits[g]);
        std::printf("batched prefill in chunks of %d with every expert on the card (%d rows through step_batch, up to %d pairs a layer): device-routed against host-routed, %zu values differ; "
                    "the picks %s, the decode after the prompt %s\n", chunk, on.batched_rows, chunk * TOP, differ, on.picks == off.picks ? "are the same" : "DIFFER", on.next == off.next ? "is the same" : "DIFFERS");
        CHECK(differ == 0 && on.picks == off.picks && on.next == off.next);
        if (tok.ok) {
            double worst = 0;
            size_t rows_exact = 0;
            for (size_t r = 0; r < std::min(on.logits.size(), tok.logits.size()); ++r) {
                worst = std::max(worst, worst_rel(on.logits[r], tok.logits[r]));
                rows_exact += differing_values(on.logits[r], tok.logits[r]) == 0 ? 1 : 0;
            }
            std::printf("  and against the token-by-token device-routed run: %zu of %zu rows' logits bit-identical, worst rel %.3g; the picks %s\n", rows_exact, tok.logits.size(), worst,
                        on.picks == tok.picks ? "are the same" : "DIFFER");
            CHECK(on.picks == tok.picks && on.next == tok.next && worst <= kQuietStep);
        }
    }

    void case_routing_on_the_device_under_the_batched_prefill() {
        constexpr int kLongPrompt = 21, kGen = 4;
        std::vector<int32_t> prompt;
        for (int i = 0; i < kLongPrompt; ++i) prompt.push_back((i * 37 + 11) % VOCAB);
        q4::VulkanOptions dev_on = base;
        dev_on.expert_card_slots = E;
        q4::VulkanOptions dev_off = dev_on;
        dev_off.device_routing = false;
        const PromptRun tok = run_prompt(path, dev_on, prompt, 1, kGen);
        CHECK_MSG(tok.ok, "token-by-token, device routing on: %s", tok.why.c_str());
        for (const int chunk : {4, 16}) {
            routed_chunk_against(tok, prompt, dev_on, dev_off, chunk, kLongPrompt, kGen);
        }
    }

    void case_the_layers_through_the_ring() {
        q4::VulkanOptions ring = base;
        ring.layer_budget_bytes = half.memory.layer_bundles * 85 / 100;
        const Trace r = run_model(path, ring);
        CHECK_MSG(r.ok, "the ring run: %s", r.why.c_str());
        if (r.ok) {
            const double d = logits_distance(r, half);
            std::printf("layers through the ring (%d resident, %d slots, %llu layer moves): logits differ from the all-resident run by %.3g, the tokens %s\n", r.memory.resident_layers, r.memory.ring_slots,
                        (unsigned long long) (r.ring.copies + r.ring.direct_writes), d, r.tokens == half.tokens ? "are the same" : "DIFFER");
            CHECK(r.memory.ring_slots > 0 && r.memory.resident_layers < LAYERS && r.ring.copies + r.ring.direct_writes > (uint64_t) r.memory.resident_layers);
            CHECK(r.tokens == half.tokens);
            CHECK(d <= kLogitTol);
        }
        CHECK_MSG(tie::controls_hold(), "the controls of the rounding tie do not hold");
        for (const int slots : {E, 0}) {
            q4::VulkanOptions o2 = base;
            o2.expert_card_slots = slots;
            const Trace t = run_model(path, o2);
            CHECK_MSG(t.ok, "slots %d: %s", slots, t.why.c_str());
            if (!t.ok) continue;
            const double d = logits_distance(t, half);
            int quiet = 0;   // steps within the rounding of the SwiGLU's exponential: the rest, if any, are steps where a router tie went the other way
            for (size_t i = 0; i < std::min(t.logits.size(), half.logits.size()); ++i)
                quiet += rel_err(t.logits[i], std::vector<double>(half.logits[i].begin(), half.logits[i].end())) <= kQuietStep ? 1 : 0;
            if (g_stq) std::printf("%d of %zu steps within %.0e of the half-and-half run's\n", quiet, t.logits.size(), kQuietStep);
            if (g_stq) CHECK_MSG(quiet >= (int) t.logits.size() - 1, "at most one step may differ by more than %.0e (a router tie), %d of %zu are quiet", kQuietStep, quiet, t.logits.size());
            std::printf("%s the card: logits differ from the half-and-half run by %.3g, the tokens %s\n", slots ? "every expert on" : "no expert on", d, t.tokens == half.tokens ? "are the same" : "DIFFER");
            CHECK(t.tokens == half.tokens);
            if (g_stq) { CHECK_MSG(d <= kLogitTolStqRuns, "logits differ by %.3g", d); continue; }
            const size_t first = tie::first_tie(half.expert_in, t.expert_in);
            if (first < t.logits.size()) std::printf("  an input of the experts sits on the edge of two codes in step %zu, and the runs take one each: from there the logits are held to %.0e\n", first, tie::kAfterTie);
            for (size_t i = 0; i < std::min(t.logits.size(), half.logits.size()); ++i) {
                const double at = rel_err(t.logits[i], std::vector<double>(half.logits[i].begin(), half.logits[i].end()));
                CHECK_MSG(at <= tie::limit(i, first, kLogitTol), "step %zu: logits differ by %.3g", i, at);
            }
        }
    }

    void case_the_cache_in_banks() {
        q4::VulkanOptions bk = base;
        bk.binding_range_bytes = 2048;
        q4::MemoryReport mp;
        CHECK(q4::plan_memory(pack, bk, mp, err));
        CHECK_MSG(mp.kv_banks == 4 && mp.kv_pages_per_bank == 2, "the plan: %d banks of %d pages", mp.kv_banks, mp.kv_pages_per_bank);
        CHECK(has(mp.text(), "4 bank(s) of 2 pages"));
        std::printf("plan with a binding of 2 KiB: %s\n", mp.text().c_str());
        const Trace t = run_model(path, bk);
        CHECK_MSG(t.ok, "banked cache: %s", t.why.c_str());
        if (t.ok) {
            const int differ = differing_steps(t, half);
            std::printf("the cache in %d banks of %d pages (the tokens cross the boundary at cell 8): the logits are bit-identical to the one-pool run at %zu of %zu steps, the tokens %s\n", t.memory.kv_banks,
                        t.memory.kv_pages_per_bank, t.logits.size() - (size_t) differ, t.logits.size(), t.tokens == half.tokens ? "are the same" : "DIFFER");
            CHECK(differ == 0 && t.tokens == half.tokens && t.memory.kv_banks == 4);
        }
        // a device whose allocation limit is under its binding range (a GB10 with NVIDIA's driver: range 4294967295, allocation 4292870144): the banks are cut by the smaller, and the
        // refusal names the one that binds. Here a binding of 4 KiB and an allocation of 2 KiB: banks of 2 pages (the allocation), not 4 (the binding)
        {
            q4::VulkanOptions al = base;
            al.binding_range_bytes = 4096;
            al.allocation_limit_bytes = 2048;
            q4::MemoryReport ma;
            CHECK(q4::plan_memory(pack, al, ma, err));
            CHECK_MSG(ma.kv_banks == 4 && ma.kv_pages_per_bank == 2, "binding 4096, allocation 2048: %d banks of %d pages", ma.kv_banks, ma.kv_pages_per_bank);
            al.allocation_limit_bytes = 1024;   // one page an allocation: 8 banks, over the 4
            CHECK(!q4::plan_memory(pack, al, ma, err) && has(err, "allocation size") && has(err, "1024") && has(err, "at most 4") && !has(err, "binding range"));
            std::printf("a binding of 4 KiB over an allocation of 1 KiB: %s\n", err.c_str());
            al.binding_range_bytes = 512;
            al.allocation_limit_bytes = 4096;
            CHECK(!q4::plan_memory(pack, al, ma, err) && has(err, "binding range") && has(err, "512"));
            std::printf("a binding of 512 bytes: %s\n", err.c_str());
        }
        // more banks than the ops take, or a page above the binding: refused in the plan with the numbers
        q4::VulkanOptions many = base;
        many.binding_range_bytes = 1024;
        q4::MemoryReport mm;
        CHECK(!q4::plan_memory(pack, many, mm, err) && has(err, "8 banks") && has(err, "at most 4"));
        std::printf("a binding of 1 KiB: %s\n", err.c_str());
        many.binding_range_bytes = 512;
        CHECK(!q4::plan_memory(pack, many, mm, err) && has(err, "one page"));
        std::printf("a binding of 512 bytes: %s\n", err.c_str());
    }

    void case_teacher_forced_parity() {
        tracecmp::Trace ref, same_text, other_text;
        std::string why;
        CHECK_MSG(trace_run(path, base, 10, nullptr, ref, why), "reference trace: %s", why.c_str());
        q4::VulkanOptions none_on_card = base;
        none_on_card.expert_card_slots = 0;
        CHECK_MSG(trace_run(path, none_on_card, 10, &ref.tokens, same_text, why), "teacher-forced trace: %s", why.c_str());
        const tracecmp::Summary s = tracecmp::compare(ref, same_text, 1e-6);
        std::printf("teacher-forced, none of the experts on the card against half of them, the same tokens fed: %d steps, KL mean %.2e max %.2e, top-1 %d of %d, max |dlogit| %.2e\n", s.steps, s.mean_kl, s.max_kl,
                    s.top1_agree, s.steps, s.max_abs);
        CHECK(s.why.empty() && s.steps == 10 && s.top1_agree == 10 && s.max_kl < 1e-6 && s.first_above == -1);
        // the teacher's tokens are what is fed: this run's own picks are the free run's (it is the same text), and a falsifier feeds other tokens, which is another distribution
        std::vector<int32_t> shifted = ref.tokens;
        for (int32_t& t : shifted) t = (t + 37) % 256;
        CHECK_MSG(trace_run(path, base, 10, &shifted, other_text, why), "shifted teacher trace: %s", why.c_str());
        const tracecmp::Summary d = tracecmp::compare(ref, other_text, 1e-6);
        std::printf("falsifier, the same placement fed other tokens: KL mean %.2e max %.2e, the first step above 1e-6 is %d (needs a step above)\n", d.mean_kl, d.max_kl, d.first_above);
        CHECK(d.first_above >= 1 && d.max_kl > 1e-4);   // step 0 reads the same prompt: the texts part from step 1
        CHECK(d.per_step[0].kl == 0.0);
    }

    void case_the_rotation_from_the_models_keys() {
        modelpack::Faults fy;
        fy.rope_scaling_type = "yarn";
        fy.rope_factor = 8.0;
        fy.rope_orig_ctx = 32.0;
        Weights wy = w;
        synth::TempDir dy;
        const std::string yarn_path = modelpack::write_model(dy.path, wy, f, fy, "yarn.basalt");
        basalt::kernels::RopeScaling ys;
        ys.type = basalt::kernels::RopeScalingType::YaRN;
        ys.freq_base = 1e7;
        ys.factor = 8.0;
        ys.orig_ctx = 32.0;
        ys.ext_factor = 1.0;
        const std::vector<float> yrope = basalt::backend::build_rope_table(ys, NROT, 64 + 8);
        std::string rtext, rerr;
        CHECK(q4::rope_description(yarn_path, modelpack::kProfile, base, rtext, rerr) && has(rtext, "yarn") && has(rtext, "factor 8") && has(rtext, "trained context 32"));
        std::printf("%s\n", rtext.c_str());
        CHECK(q4::rope_description(path, modelpack::kProfile, base, rtext, rerr) && has(rtext, "none"));
        const Trace yt = run_model(yarn_path, base);
        CHECK_MSG(yt.ok, "yarn pack: %s", yt.why.c_str());
        if (yt.ok) {
            const Result yr = reference_run(w, yrope, *ex, yt);
            const Result nr = reference_run(w, rope, *ex, yt);   // the same device run against the TRAINED angles: the reference that ignores the keys
            std::printf("a pack that names yarn (factor 8, trained context 32): against the double reference with that YaRN rotation worst stack %.3g and logit %.3g (tolerance %.0e); against the trained angles worst stack %.3g\n",
                        yr.worst_stack, yr.worst_logit, kStackTol, nr.worst_stack);
            CHECK(yr.worst_logit <= kLogitTol && yr.worst_stack <= kStackTol);
            CHECK(nr.worst_stack > 20 * kStackTol);   // the scaling matters at these positions (the stacks, which the device's own head input does not hide): a model that ignored the keys is far from the reference
        }
    }


    void case_the_serialising_diagnostic() { the_serialising_diagnostic(path, base, half); }

    void case_the_batched_trace() { the_batched_trace(path, base); }

    void case_the_per_op_dump() {
        const std::vector<q4::TracedOp>& a = half.ops;
        CHECK_MSG(a.size() == (size_t) (1 + 3 * 14 + 8 + 2), "ops of a step: %zu", a.size());   // embedding, three delta-net layers of 14 (8 and the six inside the block), one attention layer of 8, the final mixer and the logits
        q4::VulkanOptions none_on_card = base;
        none_on_card.expert_card_slots = 0;
        const Trace nc = run_model(path, none_on_card, &half.tokens);
        CHECK(nc.ok && nc.ops.size() == a.size());
        double ratio = 0;   // the first differing op's worst difference over its largest value
        const auto first_diff = [&](const std::vector<q4::TracedOp>& x, const std::vector<q4::TracedOp>& y, double tol, int& layer) -> std::string {
            for (size_t i = 0; i < std::min(x.size(), y.size()); ++i) {
                const double r = op_ratio(x[i], y[i]);
                if (r > tol) { layer = x[i].layer; ratio = r; return x[i].name; }
            }
            return "";
        };
        int layer = -9;
        // the card's and the host's experts are bit-identical for NVFP4; the STQ chain differs by the rounding of the SwiGLU's exponential, which one op shows at 3e-5 of its largest value
        // (the first differing op against 1e-5) and the layers after it carry on: the worst op over the step is printed, and bounded by kOpTierTolStq
        const double op_tol = g_stq ? kOpTierTolStq : 1e-5;
        const std::string same = first_diff(a, nc.ops, op_tol, layer);
        if (g_stq) {
            double worst_op = 0;
            for (size_t i = 0; i < std::min(a.size(), nc.ops.size()); ++i) worst_op = std::max(worst_op, op_ratio(a[i], nc.ops[i]));
            std::printf("per-op dump, STQ: the worst op over the step differs between the tiers by %.3g of its largest value (bound %.0e)\n", worst_op, kOpTierTolStq);
        }
        std::printf("per-op dump at step %d: %zu ops; half the experts on the card against none on it: %s\n", kOpsStep, a.size(), same.empty() ? (g_stq ? "every op agrees to 3e-4 of its largest value" : "every op agrees to 1e-5 of its largest value") : ("FIRST DIFFERENCE " + same).c_str());
        CHECK_MSG(same.empty(), "tier changed an op: %s layer %d", same.c_str(), layer);
        Weights w3 = w;
        synth::TempDir d3;
        modelpack::Faults fx3;
        fx3.swap_shexp = true;
        const Trace sw = run_model(modelpack::write_model(d3.path, w3, f, fx3, "swapped2.basalt"), base, &half.tokens);
        CHECK(sw.ok && sw.ops.size() == a.size());
        const std::string found = first_diff(a, sw.ops, 1e-4, layer);
        std::printf("per-op dump, the shared expert's gate and up swapped: the first op that differs is %s of layer %d\n", found.c_str(), layer);
        CHECK(found == "shared_expert" && layer == 0);
    }

    void case_the_falsifier_swapped_shared_expert() {
        Weights w2 = w;   // the swap happens in the file only; the reference keeps the true weights
        synth::TempDir d2;
        modelpack::Faults fx;
        fx.swap_shexp = true;
        const std::string bad = modelpack::write_model(d2.path, w2, f, fx, "swapped.basalt");
        const Trace t = run_model(bad, base);
        CHECK_MSG(t.ok, "swapped: %s", t.why.c_str());
        if (t.ok) {
            const double d = logits_distance(t, half);
            std::printf("falsifier, tensors under the wrong names (the shared expert's gate and up swapped in the file): the logits move by %.3g (needs more than %.3g)\n", d, kFalsifierFactor * kLogitTol);
            CHECK(d > kFalsifierFactor * kLogitTol);
        }
    }

    void case_the_refusals() {
        const auto try_pack = [&](const modelpack::Faults& fx, const char* name, std::string& why) {
            Weights wf = w;
            synth::TempDir d;
            const std::string p = modelpack::write_model(d.path, wf, f, fx, name);
            Env e;
            open_or_skip(e);
            q4::VulkanModel m;
            const bool ok = m.open(*e.dev, modelpack::kProfile, p, base, why);
            return ok;
        };
        std::string why;
        modelpack::Faults stq;
        stq.stq_layer = 2;
        stq.stq_expert = 5;
        CHECK(!try_pack(stq, "stq.basalt", why));
        std::printf("a trellis expert: %s\n", why.c_str());
        CHECK(has(why, "layer 2") && has(why, "expert 5") && has(why, "164") && has(why, "STQ") && has(why, "NVFP4"));
        if (g_stq) {
            // an expert's rate read from the wrong line: two layout lines of different rates swap their types, the blobs staying; the reader refuses, naming the expert and both sizes
            modelpack::Faults sw;
            sw.swap_types_layer = 1;
            CHECK(!try_pack(sw, "swapped_types.basalt", why));
            std::printf("two experts' types swapped in the layout: %s\n", why.c_str());
            CHECK(has(why, "layer 1") && has(why, "expert 0") && has(why, "type"));
        }
        modelpack::Faults miss;
        miss.drop_dense = "blk.2.ssm_a";
        CHECK(!try_pack(miss, "missing.basalt", why));
        std::printf("a missing tensor: %s\n", why.c_str());
        CHECK(has(why, "blk.2.ssm_a") && has(why, "layer 2"));
        modelpack::Faults shape;
        shape.wrong_shape_i8 = "blk.3.attn_k.weight";
        CHECK(!try_pack(shape, "shape.basalt", why));
        std::printf("a wrong shape: %s\n", why.c_str());
        CHECK(has(why, "blk.3.attn_k.weight") && has(why, "64") && has(why, "128"));
        modelpack::Faults form;
        form.f32_dense = "blk.0.ffn_gate_inp.weight";
        CHECK(!try_pack(form, "form.basalt", why));
        std::printf("a form the op would round: %s\n", why.c_str());
        CHECK(has(why, "blk.0.ffn_gate_inp.weight") && has(why, "round"));
        modelpack::Faults none;
        none.no_dense_i8 = true;
        CHECK(!try_pack(none, "nodense.basalt", why));
        std::printf("no int8 projections: %s\n", why.c_str());
        CHECK(has(why, "dense_i8"));
        // a pack that is not there, and a model that is not open
        q4::VulkanModel closed;
        std::string e3;
        int g = 0;
        CHECK(!closed.step(1, nullptr, g, e3) && has(e3, "not open"));
        Env e4;
        open_or_skip(e4);
        q4::VulkanModel nope;
        CHECK(!nope.open(*e4.dev, modelpack::kProfile, (dir->path / "absent.basalt").string(), base, e3));
    }

};

int main(int argc, char** argv) {
    ModelRun m;
    if (const int rc = m.prepare(argc, argv); rc >= 0) return rc;
    m.case_routing_on_the_device();
    m.case_the_commands_submitted_one_by_one();
    m.case_the_host_routed_decode_step_unbatched();
    m.case_the_fused_ops();
    m.case_the_profile_of_one_decode_step();
    m.case_the_timed_protocol_over_the_adapter();
    m.case_the_same_protocol_with_the_prompt();
    if (const int rc = m.case_against_the_double_reference(); rc >= 0) return rc;
    m.case_the_int8_kv_cache();
    m.case_batched_prefill();
    m.case_routing_on_the_device_under_the_batched_prefill();
    m.case_the_layers_through_the_ring();
    m.case_the_cache_in_banks();
    m.case_teacher_forced_parity();
    m.case_the_rotation_from_the_models_keys();
    m.case_the_serialising_diagnostic();
    m.case_the_batched_trace();
    m.case_the_per_op_dump();
    m.case_the_falsifier_swapped_shared_expert();
    m.case_the_refusals();
    return finish("model_vulkan_test");
}
