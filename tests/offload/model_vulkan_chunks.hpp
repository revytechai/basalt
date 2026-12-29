// tests/offload/model_vulkan_chunks.hpp - the modes of model_vulkan_test about a prompt read in long passes: what they leave behind against a read token by token, what they take of the device, and
// how many commands they are.
#pragma once

#include "model_vulkan_common.hpp"

namespace {

struct ChunkModes {
    const std::string& path;          // the pack on disk
    const q4::VulkanOptions& base;

    // what plan_memory says a larger chunk costs is what the open model takes for it, on the device: the sizing chooses the chunk by that figure
    void chunk_memory() {
        struct Taken { uint64_t device = 0, planned = 0; };
        const auto taken = [&](int chunk) {
            Taken t;
            q4::VulkanOptions o = base;
            o.prefill_chunk = chunk;
            o.expert_card_slots = E;
            o.max_cells = 320;
            o.rewind_windows = 1;   // its log keeps the rows of a decode window, not the prompt chunk's
            Env e;
            open_or_skip(e);
            q4::VulkanModel model;
            std::string why;
            CHECK_MSG(model.open(*e.dev, modelpack::kProfile, path, o, why), "chunk %d: %s", chunk, why.c_str());
            t.device = e.dev->memory_buffer_bytes();
            t.planned = model.memory().device_total() + model.memory().handoff_host;
            return t;
        };
        const Taken small = taken(16), large = taken(q4::kMaxPrefillChunk);
        const double real = (double) (large.device - small.device), said = (double) (large.planned - small.planned);
        std::printf("a chunk of %d rows takes %.1f MiB more of the device than one of 16; plan_memory says %.1f MiB\n", q4::kMaxPrefillChunk, real / 1048576.0, said / 1048576.0);
        CHECK_MSG(said >= real * 0.99 && said <= real * 1.05, "plan_memory is off by %.1f percent", 100.0 * (said - real) / real);
    }

    // the commands (dispatches and copies) of one prompt pass: they may not grow with its rows, but for the n-gram block, which one layer runs in windows of rows
    int mode_chunk_dispatches() {
        constexpr uint64_t kNgramDispatches = 4;   // the key, the value, the gate and the convolution of a call (backend ple_block)
        constexpr int kNgramWindow = 64;           // the rows of a call in a pass above a decode window's; there, a call a row
        const auto ngram = [](int rows) { return kNgramDispatches * (uint64_t) (rows <= q4::kDecodeWindowRows ? rows : (rows + kNgramWindow - 1) / kNgramWindow); };
        // the workgroups of the experts' grouped shaders for one room of the routing plan: the same for every size of a pass, when only the rooms that jobs can need are started
        std::vector<uint64_t> per_room;
        const auto pass = [&](int rows) {
            q4::VulkanOptions o = base;
            o.prefill_chunk = rows;
            o.expert_card_slots = E;
            o.max_cells = 2112;
            Env e;
            open_or_skip(e);
            q4::VulkanModel model;
            std::string why;
            CHECK_MSG(model.open(*e.dev, modelpack::kProfile, path, o, why), "%d rows: %s", rows, why.c_str());
            std::vector<int32_t> tokens((size_t) rows);
            for (int i = 0; i < rows; ++i) tokens[(size_t) i] = (i * 37 + 11) % VOCAB;
            const auto commands = [&] { return e.dev->dispatch_commands() + e.dev->copy_commands(); };
            const auto experts = [&] { return e.dev->shader_workgroups(ShaderId::MoeGateUpGroupedNvfp4) + e.dev->shader_workgroups(ShaderId::MoeDownGroupedNvfp4); };
            const uint64_t before = commands(), groups = experts();
            CHECK_MSG(model.step_batch(tokens.data(), rows, q4::HeadRows::None, nullptr, nullptr, why), "%d rows: %s", rows, why.c_str());
            const uint64_t all = commands() - before, started = experts() - groups;
            const int pairs = rows * TOP;
            const uint64_t rooms = (uint64_t) LAYERS * (uint64_t) backend::moe_plan_most_jobs(pairs, E, off::kHandoffGroupMax);
            std::printf("a pass of %d rows: the experts' shaders took %llu workgroups for %llu rooms (%d pairs a layer)\n", rows, (unsigned long long) started, (unsigned long long) rooms, pairs);
            CHECK_MSG(started > 0 && started % rooms == 0, "%d rows: %llu workgroups of the experts are no multiple of the %llu rooms", rows, (unsigned long long) started, (unsigned long long) rooms);
            per_room.push_back(started / rooms);
            std::printf("a pass of %d rows: %llu dispatches and copies, %llu of them the n-gram block's\n", rows, (unsigned long long) all, (unsigned long long) ngram(rows));
            return all - ngram(rows);
        };
        const uint64_t small = pass(16), large = pass(q4::kMaxPrefillChunk);
        CHECK_MSG(per_room[0] == per_room[1], "%llu workgroups a room for 16 rows, %llu for %d: rooms that no job can need are started", (unsigned long long) per_room[0], (unsigned long long) per_room[1],
                  q4::kMaxPrefillChunk);
        // the routing plan of more than 2048 pairs is three dispatches a layer in place of one
        CHECK_MSG(large <= small + 2 * LAYERS, "without the n-gram block: %llu commands for %d rows, %llu for 16", (unsigned long long) large, q4::kMaxPrefillChunk, (unsigned long long) small);
        return finish("model_vulkan_test chunk-dispatches");
    }

    // experts outside the model in the routing plans of all three sizes (moe_plan, moe_plan_big, moe_plan_blocks): the pass fails with a sentence, and the caller never gets a token made from it
    int mode_false_ids() {
        const auto refused = [&](int rows, q4::HeadRows head, const char* words) {
            q4::VulkanOptions o = base;
            o.prefill_chunk = rows;
            o.expert_card_slots = E;
            o.max_cells = 2112;
            o.false_ids_for_test = true;
            Env e;
            open_or_skip(e);
            q4::VulkanModel model;
            std::string why;
            CHECK_MSG(model.open(*e.dev, modelpack::kProfile, path, o, why), "%d rows: %s", rows, why.c_str());
            std::vector<int32_t> tokens((size_t) rows);
            for (int i = 0; i < rows; ++i) tokens[(size_t) i] = (i * 37 + 11) % VOCAB;
            int greedy = 0;
            why.clear();
            const bool went = rows == 1 ? model.step(tokens[0], nullptr, greedy, why, nullptr) : model.step_batch(tokens.data(), rows, head, nullptr, nullptr, why);
            CHECK_MSG(!went && has(why, words) && has(why, "layer 0"), "%d rows: want \"%s\" and the layer, got: %s", rows, words, went ? "a pass that went well" : why.c_str());
            std::printf("%d rows of false ids: %s\n", rows, why.c_str());
        };
        refused(1, q4::HeadRows::Last, "more expert jobs than the pass has room for");
        refused(16, q4::HeadRows::Last, "more expert jobs than the pass has room for");
        refused(128, q4::HeadRows::Last, "experts the model does not have");
        refused(128, q4::HeadRows::None, "experts the model does not have");   // a chunk in the middle of a prompt: nothing is read back
        refused(q4::kMaxPrefillChunk, q4::HeadRows::Last, "experts the model does not have");
        {   // a whole prompt of three chunks: no logits and no token
            q4::VulkanOptions o = base;
            o.expert_card_slots = E;
            o.max_cells = 320;
            o.false_ids_for_test = true;
            const Snapshot s = prefill_snapshot(path, o, 128, 300);
            CHECK_MSG(!s.ok && s.logits.empty() && has(s.why, "experts the model does not have"), "a prompt of 300 tokens of false ids: %zu logits, %s", s.logits.size(), s.ok ? "it went well" : s.why.c_str());
        }
        return finish("model_vulkan_test false-ids");
    }

    int mode_chunk_memory() {
        chunk_memory();
        return finish("model_vulkan_test chunk-memory");
    }

    // the "chunks" mode: `chunks`, or `stq chunks`: after a prompt of n tokens the state is the token-by-token one's, byte for byte, for chunks of 16 and 128 rows, the lengths around the chunk sizes and a prompt
    // of several chunks, both KV formats, with every expert on the card (the plan on the device, up to 1024 pairs) and with half on the host
    struct Form { bool int8; int card; };   // the KV form, and the experts of a layer on the card
    int compare_chunks(const std::vector<Form>& forms, const std::vector<int>& prompts, const std::vector<int>& chunks, int cells, const char* name) {
        std::string sizes;
        for (const int c : chunks) sizes += (sizes.empty() ? "" : ", ") + std::to_string(c);
        std::printf("chunks of %s rows against token by token\n", sizes.c_str());
        for (const auto& [int8, card] : forms)
            for (const int n : prompts) {
                q4::VulkanOptions o = base;
                o.kv_int8 = int8;
                o.expert_card_slots = card;
                o.max_cells = cells;
                const int failures_before = g_fail;
                const Snapshot ref = prefill_snapshot(path, o, 1, n);
                CHECK_MSG(ref.ok, "token by token (n %d): %s", n, ref.why.c_str());
                for (const int chunk : chunks) {
                    const Snapshot got = prefill_snapshot(path, o, chunk, n);
                    CHECK_MSG(got.ok, "chunk %d (n %d, int8 %d, card slots %d): %s", chunk, n, (int) int8, card, got.why.c_str());
                    if (!ref.ok || !got.ok) continue;
                    CHECK_MSG(got.logits.size() == ref.logits.size() && std::memcmp(got.logits.data(), ref.logits.data(), ref.logits.size() * 4) == 0, "chunk %d (n %d, int8 %d, card slots %d): the last logits differ",
                              chunk, n, (int) int8, card);
                    CHECK_MSG(got.running == ref.running, "chunk %d (n %d, int8 %d, card slots %d): the running state (delta-net, n-gram history) differs", chunk, n, (int) int8, card);
                    CHECK_MSG(got.cells == ref.cells, "chunk %d (n %d, int8 %d, card slots %d): the attention layers' cells differ", chunk, n, (int) int8, card);
                    say_first_difference(got, ref);
                }
                if (g_fail != failures_before) {   // an error of the model or a difference: said above with its reason; this line must not say the opposite
                    std::printf("n=%d int8=%d card_slots=%d: NOT equal to token by token (%d failure(s) above)\n", n, (int) int8, card, g_fail - failures_before);
                    continue;
                }
                std::printf("n=%d int8=%d card_slots=%d: chunks %s equal token by token (logits, running state %zu bytes, %zu cell parts)\n", n, (int) int8, card, sizes.c_str(), ref.running.size(), ref.cells.size());
            }
        return finish(name);
    }

    int mode_chunks() { return compare_chunks({{false, E}, {false, E / 2}, {true, E}, {true, E / 2}}, {1, 15, 16, 17, 127, 128, 129, 300}, {16, 128}, 320, "model_vulkan_test chunks"); }
    // the chunks the sizing may choose where there is room, to the largest: a prompt just past one chunk, and one just past the largest. Two of the four forms: a token-by-token run is long here
    int mode_large_chunks() { return compare_chunks({{false, E}, {true, E / 2}}, {513, 2100}, {16, 128, 512, q4::kMaxPrefillChunk}, 2112, "model_vulkan_test large-chunks"); }

    // KernelChoices::int8_matrix in the batched prefill (chunks of 32 and 128) with the int8 head (dense_act_w8a8): the logits of the last row, byte for byte against the plain head's (the form is EXACT:
    // an int32 sum is the same in any order), and the same between the two chunk sizes
    int mode_int8_matrix() {
        std::printf("the int8 head's matrix products against the plain head: prompts in chunks of 32 and 128\n");
        q4::VulkanOptions o = base;
        o.dense_act_w8a8 = true;   // the int8 head: the activations are rounded to int8 a token
        o.expert_card_slots = E;
        o.max_cells = 192;
        q4::VulkanOptions m = o;
        m.int8_matrix = true;
        const Snapshot c32 = prefill_snapshot(path, m, 32, 130), c128 = prefill_snapshot(path, m, 128, 130), plain = prefill_snapshot(path, o, 32, 130);
        CHECK_MSG(c32.ok && c128.ok && plain.ok, "chunks of 32 and 128: %s | %s | %s", c32.why.c_str(), c128.why.c_str(), plain.why.c_str());
        if (!c32.ok || !c128.ok || !plain.ok) return finish("model_vulkan_test int8_matrix");
        CHECK_MSG(c32.logits.size() == plain.logits.size() && !c32.logits.empty() && std::memcmp(c32.logits.data(), plain.logits.data(), c32.logits.size() * 4) == 0,
                  "chunks of 32: the last row's logits differ from the plain head's");
        CHECK_MSG(c32.logits.size() == c128.logits.size() && !c128.logits.empty() && std::memcmp(c32.logits.data(), c128.logits.data(), c32.logits.size() * 4) == 0,
                  "chunks of 32 and 128: the last row's logits differ");
        CHECK_MSG(c32.picks == plain.picks && same_pick(c32, plain), "chunks of 32: the prompt's last pick differs from the plain head's");
        if (c32.startup.find("int8_matrix cannot run") != std::string::npos) std::printf("the device cannot run the int8 matrix head: the plain head ran for all\n");
        else
            for (const Snapshot* s : {&c32, &c128}) {
                const int chunk = s == &c32 ? 32 : 128;
                CHECK_MSG(s->ran.find("head_i8_matrix") != std::string::npos, "chunks of %d: the int8 matrix head did not run:\n%s", chunk, s->ran.c_str());
                CHECK_MSG(s->startup.find("int8 head on int8 cooperative matrices") != std::string::npos, "chunks of %d: the plan does not name the int8 matrix head: %s", chunk, s->startup.c_str());
            }
        CHECK_MSG(plain.ran.find("head_i8_matrix") == std::string::npos, "chunks of 32: the int8 matrix head ran without being asked:\n%s", plain.ran.c_str());
        const size_t differ = differing_values(c32.logits, plain.logits);
        std::printf("chunks of 32 and 128: the last row's %zu logits are the plain head's byte for byte, and the same between the two chunk sizes (%zu of %zu differ)\n", c32.logits.size(), differ, c32.logits.size());
        check_pick_control();
        return finish("model_vulkan_test int8_matrix");
    }

    // VulkanOptions::dense_act_min_rows: with the limit at a prompt's chunks, a prompt read in whole chunks of 32 has the bits of rounding everywhere, one read in chunks of 31, of 16 or a token at a time
    // the bits of no rounding, and one of 32 rows and 2 more those of neither
    int mode_prompt_act() {
        q4::VulkanOptions f32 = base;
        f32.expert_card_slots = E;
        f32.max_cells = 192;
        q4::VulkanOptions all = f32, prompt = f32;
        all.dense_act_w8a8 = prompt.dense_act_w8a8 = true;
        prompt.dense_act_min_rows = q4::VulkanOptions::kPromptRows;
        struct Case { int chunk, tokens; bool like_all, like_f32; };
        for (const Case& c : {Case{32, 64, true, false}, Case{31, 31, false, true}, Case{16, 64, false, true}, Case{32, 1, false, true}, Case{1, 34, false, true}, Case{32, 34, false, false}}) {
            const Snapshot p = prefill_snapshot(path, prompt, c.chunk, c.tokens), a = prefill_snapshot(path, all, c.chunk, c.tokens), f = prefill_snapshot(path, f32, c.chunk, c.tokens);
            CHECK_MSG(p.ok && a.ok && f.ok, "%d tokens in chunks of %d: %s | %s | %s", c.tokens, c.chunk, p.why.c_str(), a.why.c_str(), f.why.c_str());
            if (!p.ok || !a.ok || !f.ok) continue;
            CHECK_MSG(!a.logits.empty() && differing_values(a.logits, f.logits) != 0, "%d tokens in chunks of %d: rounding changes nothing, so this case shows nothing", c.tokens, c.chunk);
            CHECK_MSG((differing_values(p.logits, a.logits) == 0) == c.like_all, "%d tokens in chunks of %d: %s rounding everywhere", c.tokens, c.chunk, c.like_all ? "not the bits of" : "the bits of");
            CHECK_MSG((differing_values(p.logits, f.logits) == 0) == c.like_f32, "%d tokens in chunks of %d: %s no rounding", c.tokens, c.chunk, c.like_f32 ? "not the bits of" : "the bits of");
        }
        return finish("model_vulkan_test prompt_act");
    }

    // the modes of this file that an argument names; -1: none
    int named_mode(int argc, char** argv) {
        if (has_arg(argc, argv, "false-ids")) return mode_false_ids();
        if (has_arg(argc, argv, "chunk-memory")) return mode_chunk_memory();
        if (has_arg(argc, argv, "chunk-dispatches")) return mode_chunk_dispatches();
        if (has_arg(argc, argv, "large-chunks")) return mode_large_chunks();
        if (has_arg(argc, argv, "chunks")) return mode_chunks();
        if (has_arg(argc, argv, "int8_matrix")) return mode_int8_matrix();
        if (has_arg(argc, argv, "prompt_act")) return mode_prompt_act();
        return -1;
    }
};

}  // namespace
