// tests/offload/watched_model.hpp - what the session tests put between a session (model/op_session.hpp) and the VulkanModel: the model itself, watched, and made to fail; and a drafter
// that knows the text.
#pragma once

#include "basalt/backend/op_drafter.hpp"
#include "basalt/backend/op_model.hpp"
#include "basalt/models/qwen4a3b/vulkan_model.hpp"
#include "drafter_context.hpp"

#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "model_pack.hpp"
#include "nvfp4_blobs.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace tiny {

/// The small model with NVFP4 experts as a pack in `dir`: its path. `change` changes its weights first.
inline std::string write_small_model(const std::filesystem::path& dir, const char* name = "model.basalt", const std::function<void(Weights&)>& change = {}, const modelpack::Beside& beside = {}) {
    basalt::kernels::cpu::NativeFmt f;
    std::string err;
    if (!basalt::kernels::cpu::native_fmt(GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, N, FF, f, err, 0.0f)) {
        std::printf("FAIL native_fmt: %s\n", err.c_str());
        std::exit(1);
    }
    Weights w = make_weights([&](uint32_t seed) { return nvfp4::make_blob(f, seed); }, true);
    if (change) change(w);
    return modelpack::write_model(dir, w, f, modelpack::Faults{}, name, beside);
}

/// The model, counting what it reads and what it sends. One call may do its work and then report a failure, which leaves its state past where its caller thinks it is.
struct Watched final : basalt::backend::OpModel {
    basalt::models::qwen4a3b::VulkanModel m;
    long read = 0, resets = 0;      // tokens read, resets; those of the sequences beside this one are counted here too
    long* counted = &read;
    long rows_sent = 0;             // rows of logits a window of rows sent to the host, all at once or one by one
    int fail_in = 0;                // the call that fails, counted down (0: none)
    bool row_by_row = false;        // keeps_row_logits(): this wrapper keeps the rows where a model keeps them on its device
    std::vector<int32_t> pass;      // the tokens of the last pass
    std::unique_ptr<basalt::backend::OpDrafter> own;   // a drafter put in the place of the model's

    bool fails(std::string& err) {
        if (fail_in == 0 || --fail_in > 0) return false;
        err = "an injected failure";
        return true;
    }
    basalt::backend::OpDrafter* drafter() override { return own ? own.get() : m.drafter(); }
    basalt::backend::Device& device() override { return m.device(); }
    bool step(int t, std::vector<float>* l, int& g, std::string& e) override {
        ++*counted;
        pass.assign(1, t);
        return m.step(t, l, g, e, nullptr) && !fails(e);
    }
    bool step_batch(const int32_t* t, int n, basalt::backend::HeadRows h, std::vector<float>* l, std::vector<int>* g, std::string& e) override {
        *counted += n;
        pass.assign(t, t + n);
        const bool all = h == basalt::backend::HeadRows::All;
        if (all && l != nullptr) rows_sent += n;
        if (all && l == nullptr) {
            if (!row_by_row) { e = "a window without a place for its logits"; return false; }
            l = &kept_;
        }
        return m.step_batch(t, n, h, l, g, e, nullptr) && !fails(e);
    }
    bool last_logits(std::vector<float>& o, std::string& e) override { return m.last_logits(o, e); }
    bool keeps_row_logits() const override { return row_by_row; }
    bool row_logits(int row, std::vector<float>& out, std::string&) override {
        ++rows_sent;
        const std::ptrdiff_t v = m.vocab();
        out.assign(kept_.begin() + row * v, kept_.begin() + (row + 1) * v);
        return true;
    }
    int max_rows() const override { return m.max_rows(); }
    int window_rows() const override { return m.window_rows(); }
    int draft_rows() const override { return m.draft_rows(); }
    bool reset(std::string& e) override { ++resets; return m.reset(e); }
    bool rewind_to(int p, std::string& e) override { return m.rewind_to(p, e); }
    void arm_rewind(bool on) override { m.arm_rewind(on); }
    void set_stop(std::function<bool()> stop) override { m.set_stop(std::move(stop)); }
    bool stopped() const override { return m.stopped(); }
    uint64_t running_bytes() const override { return m.running_bytes(); }
    bool save_running(uint8_t* d, uint64_t n, std::string& e) override { return m.save_running(d, n, e); }
    bool restore_running(int p, const uint8_t* s, uint64_t n, std::string& e) override { return m.restore_running(p, s, n, e); }
    std::vector<CellLayer> cell_layers() const override { return m.cell_layers(); }
    bool read_cells(int l, CellPart p, uint64_t o, void* h, uint64_t n, std::string& e) override { return m.read_cells(l, p, o, h, n, e); }
    bool write_cells(int l, CellPart p, uint64_t o, const void* h, uint64_t n, std::string& e) override { return m.write_cells(l, p, o, h, n, e); }
    bool adopt(const int32_t* t, int n, const uint8_t* r, uint64_t b, std::string& e) override { return m.adopt(t, n, r, b, e); }
    std::unique_ptr<basalt::backend::OpModel> beside(std::string& e) override {
        auto w = std::make_unique<Watched>();
        w->row_by_row = row_by_row;
        w->counted = counted;
        if (!w->m.open_beside(m, e)) return nullptr;
        return w;
    }
    int position() const override { return m.position(); }
    int capacity() const override { return m.capacity(); }
    int vocab() const override { return m.vocab(); }
    std::string startup() const override { return m.startup(); }

private:
    std::vector<float> kept_;
};

/// A drafter that has read `texts` before: where what it was given of the sequence, and the anchor, stand in one of them, it drafts how that text goes on, some drafts wrong on purpose. It
/// takes the tokens from the model's last pass, as a real one takes the hidden states, so a commit of a wrong row, a gap or a late commit shows as a context that is no text's.
struct KnowingDrafter final : basalt::backend::OpDrafter {
    Watched& model;
    std::vector<std::vector<int32_t>> texts;
    int drafts_a_call = 7, least = 4;
    int wrong_every = 0;                          // every k-th draft is wrong, and has a low chance
    int fail_commit_in = 0, fail_begin_in = 0, fail_end_in = 0, fail_reset_in = 0;   // the call that fails, counted down (0: none)
    enum class Junk { None, Token, Chance } junk = Junk::None;

    std::vector<int32_t> context;                 // the tokens it has read, from position `from`
    int64_t from = 0;
    long commits = 0, begins = 0, made = 0, lost = 0, failures = 0, resets = 0;   // lost: begins whose context is in no text
    std::string broken;                           // the first call against the contract

    explicit KnowingDrafter(Watched& m) : model(m) {}
    int block() const override { return drafts_a_call; }
    int min_context() const override { return least; }
    bool reset(std::string& err) override {
        ++resets;
        context.clear();
        from = -1;
        return !fails(fail_reset_in, err);
    }
    bool commit(int64_t pos, int rows, std::string& err) override {
        ++commits;
        if (from < 0) from = pos;
        if (pos != from + (int64_t) context.size()) note("a commit at " + std::to_string(pos) + " after position " + std::to_string(from + (int64_t) context.size()));
        if (rows < 1 || rows > (int) model.pass.size()) note("a commit of " + std::to_string(rows) + " rows, the pass had " + std::to_string(model.pass.size()));
        else context.insert(context.end(), model.pass.begin(), model.pass.begin() + rows);
        return !fails(fail_commit_in, err);
    }
    bool begin(int32_t anchor, int64_t pos, int n, std::string& err) override {
        ++begins;
        if (from < 0) from = pos;
        if (pos != from + (int64_t) context.size()) note("drafts at " + std::to_string(pos) + ", it has read up to " + std::to_string(from + (int64_t) context.size()));
        if (n < 1 || n > drafts_a_call) note("asked for " + std::to_string(n) + " drafts");
        ask_ = n;
        next_ = nullptr;
        bool short_text = false;   // a text that holds fewer tokens than the drafter has read
        for (const std::vector<int32_t>& t : texts) {
            if (next_ != nullptr) break;
            if ((int64_t) t.size() <= pos || t[(size_t) pos] != anchor) continue;
            if (!context_fits(t, from, context.size())) { short_text = true; continue; }
            if (!context_matches(t, context, from)) continue;
            next_ = t.data() + pos + 1;
            room_ = (int) ((int64_t) t.size() - pos - 1);
        }
        if (next_ == nullptr && short_text) note("the drafter has read " + std::to_string(context.size()) + " tokens and no text holds them");
        lost += next_ == nullptr;
        return !fails(fail_begin_in, err);
    }
    bool end(int32_t* ids, float* chance, int& n, std::string& err) override {
        const int most = std::min(n, ask_);
        n = 0;
        for (; next_ != nullptr && n < most && n < room_; ++n) {
            const bool wrong = wrong_every > 0 && ++made % wrong_every == 0;
            ids[n] = wrong ? next_[n] ^ 1 : next_[n];
            chance[n] = wrong ? 0.4f : 0.97f;
        }
        if (junk == Junk::Token && n > 1) ids[1] = (int32_t) 1 << 30;
        if (junk == Junk::Chance)
            for (int i = 0; i < n; ++i) chance[i] = i % 3 == 0 ? NAN : i % 3 == 1 ? 7.0f : -2.0f;
        return !fails(fail_end_in, err);
    }

private:
    bool fails(int& in, std::string& err) {
        if (in == 0 || --in > 0) return false;
        ++failures;
        err = "an injected failure of the drafter";
        return true;
    }
    void note(const std::string& what) { if (broken.empty()) broken = what; }
    const int32_t* next_ = nullptr;
    int room_ = 0, ask_ = 0;
};

}  // namespace tiny
