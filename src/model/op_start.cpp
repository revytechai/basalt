// src/model/op_start.cpp - the start of a model on a backend (model/op_start.hpp).
#include "basalt/model/op_start.hpp"

#include "basalt/model/op_session.hpp"

#include <algorithm>
#include <utility>

namespace basalt::model {

namespace {

/// The loaded model of a start on a backend: it owns the backend, the device and the model, in the order they must go.
class OpLoadedModel final : public LoadedModel {
public:
    OpLoadedModel(ModelDesc desc, std::unique_ptr<backend::Backend> b, std::unique_ptr<backend::Device> d, std::unique_ptr<backend::OpModel> m)
        : desc_(std::move(desc)), backend_(std::move(b)), device_(std::move(d)), model_(std::move(m)) {}
    ~OpLoadedModel() override {
        beside_.clear();
        model_.reset();    // the model frees its buffers on the device first
        device_.reset();   // then the device, then the backend that opened it
        backend_.reset();
    }
    const ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return model_->capacity(); }   // the positions the model holds: serve and generate clamp to it as they do to a CUDA model's own context
    Result plan(const LoadRequest&, core::LoadPlan&, std::vector<std::unique_ptr<ModelSession>>&) override {
        return {Status::NotImplemented, "a model on a backend is started by start_op_model, not by the loader"};
    }
    Result attach(const LoadRequest&, std::vector<std::unique_ptr<ModelSession>>&) override {
        return {Status::NotImplemented, "a model on a backend is started by start_op_model, not by the loader"};
    }
    backend::OpModel& model() { return *model_; }
    /// The next sequence of the model, for one more session; null with `err` where it has none.
    backend::OpModel* one_more(std::string& err) {
        std::unique_ptr<backend::OpModel> m = model_->beside(err);
        if (!m) return nullptr;
        beside_.push_back(std::move(m));
        return beside_.back().get();
    }

private:
    ModelDesc desc_;
    std::unique_ptr<backend::Backend> backend_;
    std::unique_ptr<backend::Device> device_;
    std::unique_ptr<backend::OpModel> model_;
    std::vector<std::unique_ptr<backend::OpModel>> beside_;   // the sequences of the sessions after the first
};

}  // namespace

Result start_op_model(const ModelDesc& desc, const char* arch, const std::string& backend_name, OpModelRequest& request,
                      std::unique_ptr<backend::Backend> backend, std::unique_ptr<backend::Device> device, Started& out) {
    const OpModelFactory make = find_op_model(arch, backend_name);
    if (make == nullptr) return {Status::NotImplemented, std::string(arch) + " has no model on the " + backend_name + " backend"};
    if (!device) return {Status::Error, "no " + backend_name + " device to start " + arch + " on"};
    std::string err;
    std::unique_ptr<backend::OpModel> model = make(*device, request, err);
    if (!model) return {Status::Error, std::string(arch) + " on " + backend_name + ": " + err};
    auto loaded = std::make_unique<OpLoadedModel>(desc, std::move(backend), std::move(device), std::move(model));
    std::vector<std::unique_ptr<ModelSession>> sessions;
    for (int i = 0; i < std::max(1, request.sessions); ++i) {
        backend::OpModel* sequence = i == 0 ? &loaded->model() : loaded->one_more(err);
        if (sequence == nullptr)
            return {Status::Refused, std::string(arch) + " on " + backend_name + " does not run " + std::to_string(request.sessions) + " requests at once (--max-running): " + err};
        auto session = std::make_unique<OpSession>(*sequence, arch);
        session->set_prompt_checkpoint_rows(request.prompt_checkpoint_rows);
        session->set_window_rows(request.window_rows);
        session->set_timed_drafts(!request.reproducible);
        session->set_others(request.sessions > 1);
        if (session->max_lookup_window() < request.window_rows)   // (max_window() is narrower where a drafter of the model's own makes shorter blocks)
            return {Status::Refused, std::string(arch) + " on " + backend_name + " cannot take rejected drafts back: no verify window of " + std::to_string(request.window_rows) + " rows (--spec)"};
        sessions.push_back(std::move(session));
    }
    out.sessions = std::move(sessions);
    out.model = std::move(loaded);
    return {};
}

}  // namespace basalt::model
