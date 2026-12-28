// include/basalt/models/qwen4a3b/dflash2_drafter.hpp - the DFlash 2 drafter as the drafter of a model (backend/op_drafter.hpp): the session's calls, passed on to Dflash2Pass.
#pragma once

#include "basalt/backend/op_drafter.hpp"
#include "basalt/models/qwen4a3b/dflash2_pass.hpp"

#include <algorithm>
#include <functional>
#include <memory>
#include <utility>

namespace basalt::models::qwen4a3b {

class Dflash2Drafter final : public backend::OpDrafter {
public:
    /// What the model's last pass left of its rows: the hidden states, f32 [rows][targets x n_embd] on the drafter's device, and the rows' tokens.
    struct Rows { backend::Span taps; const int32_t* ids = nullptr; };
    using LastPass = std::function<Rows()>;

    Dflash2Drafter(std::unique_ptr<Dflash2Pass> pass, LastPass rows) : pass_(std::move(pass)), last_(std::move(rows)) {}

    std::string kind() const override { return "DFlash 2"; }
    int block() const override { return pass_->shape().block - 1; }
    int min_context() const override { return pass_->shape().window / 2; }
    bool reset(std::string&) override {
        pass_->reset();
        return true;
    }
    bool commit(int64_t pos, int rows, std::string& err) override {
        const Rows kept = last_();
        backend::Span taps = kept.taps;
        const uint64_t row = (uint64_t) pass_->taps_width();
        pass_->note(kept.ids, rows);
        for (int done = 0; done < rows; done += Dflash2Pass::kCommitRows, taps.offset += (uint64_t) Dflash2Pass::kCommitRows * row)
            if (!pass_->commit(taps, pos + done, std::min(rows - done, Dflash2Pass::kCommitRows), err)) return false;
        return true;
    }
    bool begin(int32_t anchor, int64_t pos, int n, std::string& err) override { return pass_->begin(anchor, pos, n, err); }
    bool end(int32_t* ids, float* chance, int& n, std::string& err) override {
        Dflash2Drafts d;
        if (!pass_->end(d, err)) return false;
        n = std::min(n, (int) d.ids.size());
        std::copy_n(d.ids.begin(), n, ids);
        std::copy_n(d.chance.begin(), n, chance);
        return true;
    }

private:
    std::unique_ptr<Dflash2Pass> pass_;
    LastPass last_;
};

}  // namespace basalt::models::qwen4a3b
