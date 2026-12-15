// src/spec/drafter_adapter.hpp - the existing per-model DSpark drafters behind the generic drafter interface (2823).
//
// DeepSeek-V4.1, Inkling 2 and ERNIE-5.5 each ship their own DSpark drafter with its own call shape: a window (session)
// index, inject/commit of target features, and draft_begin/draft_end or draft. Rather than a second draft
// implementation, each is reached through the generic Drafter by a small backend that maps the generic calls onto the
// model's own calls for one window. The backend owns the model-specific types, so this header stays host-only and free
// of any model header.
//
//   Backend must provide:
//     const DrafterDecl& decl() const;
//     int tap_width() const;
//     bool commit(const float* taps, int n_rows, int64_t pos0, std::string& err);
//     bool draft(int32_t anchor, int64_t pos, DraftBlock& out, std::string& err);
#pragma once

#include "spec/drafter.hpp"

#include <memory>
#include <utility>

namespace basalt::spec {

template <class Backend>
class AdaptedDrafter : public Drafter {
public:
    explicit AdaptedDrafter(Backend backend) : backend_(std::move(backend)) {}
    const DrafterDecl& decl() const override { return backend_.decl(); }
    int tap_width() const override { return backend_.tap_width(); }
    bool commit(const float* taps, int n_rows, int64_t pos0, std::string& err) override {
        return backend_.commit(taps, n_rows, pos0, err);
    }
    bool draft(int32_t anchor, int64_t pos, DraftBlock& out, std::string& err) override {
        out = DraftBlock{};
        if (!backend_.draft(anchor, pos, out, err)) {
            out = DraftBlock{};
            return false;
        }
        if ((int) out.tokens.size() > decl().block_size) {
            err = "drafter: more drafts than the block size";
            out = DraftBlock{};
            return false;
        }
        if (!out.confidence.empty() && out.confidence.size() != out.tokens.size()) {
            err = "drafter: one confidence per draft is required";
            out = DraftBlock{};
            return false;
        }
        return true;
    }
private:
    Backend backend_;
};

template <class Backend>
std::unique_ptr<Drafter> adapt_drafter(Backend backend) {
    return std::make_unique<AdaptedDrafter<Backend>>(std::move(backend));
}

}  // namespace basalt::spec
