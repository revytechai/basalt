// tests/program/no_cuda_parts_test.cpp - the parts a build without CUDA has of its own: the refusal of a model it does not hold,
// the shared pointer the serve loop's worker reads where the standard library has no atomic one, and the checkpoint copies.
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/locked_shared_ptr.hpp"
#include "basalt/model/adapter.hpp"
#include "../../src/program/serve/state_home.hpp"

#include <atomic>
#include <cstdio>
#include <memory>
#include <string>
#include <thread>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

static bool has(const std::string& s, const char* w) { return s.find(w) != std::string::npos; }

// the value the shared pointer holds: it reads the pointer back when it goes, so a store that still held the lock would deadlock
struct PointerValue {
    basalt::core::LockedSharedPtr<PointerValue>* back;
    int n;
    ~PointerValue() { if (back != nullptr) (void) back->load(); }
};

// a Basalt model left out here: named, with why, and without the CUDA build's advice, which would not help
static void a_model_left_out() {
    const std::string t = basalt::model::unavailable_architecture("deepseek41");
    std::printf("%s\n", t.c_str());
    CHECK(has(t, "'deepseek41'") && has(t, "without CUDA") && has(t, "only qwen4exp") && !has(t, "DBASALT_MODELS"));
}

// no Basalt model at all: the ordinary text
static void no_model_at_all() {
    CHECK(has(basalt::model::unavailable_architecture("llama"), "no model adapter is registered"));
}

// the pointer: empty, stored, shared with the reader, dropped by a null store, the value replaced released outside the lock
static void the_shared_pointer() {
    basalt::core::LockedSharedPtr<PointerValue> p;
    CHECK(p.load() == nullptr);
    p.store(std::shared_ptr<PointerValue>(new PointerValue{&p, 1}));
    std::shared_ptr<PointerValue> held = p.load();
    CHECK(held && held->n == 1 && held.use_count() == 2);
    p.store(std::shared_ptr<PointerValue>(new PointerValue{&p, 2}));
    CHECK(held->n == 1 && held.use_count() == 1 && p.load()->n == 2);
    p.store(nullptr);
    CHECK(p.load() == nullptr);
    held.reset();
}

// a reader beside a writer sees a whole value or none
static void a_reader_beside_a_writer() {
    basalt::core::LockedSharedPtr<PointerValue> p;
    std::atomic<bool> stop{false}, bad{false};
    std::thread reader([&] {
        while (!stop.load()) if (const auto v = p.load(); v && (v->n < 0 || v->n >= 20000)) bad.store(true);
    });
    for (int i = 0; i < 20000; ++i) p.store(std::shared_ptr<PointerValue>(new PointerValue{nullptr, i}));
    stop.store(true);
    reader.join();
    CHECK(!bad.load() && p.load()->n == 19999);
}

// a checkpoint of a backend's session is host bytes alone: nothing to copy, so every copy succeeds; one that lists device bytes is refused by name
static void the_checkpoint_copies() {
    namespace core = basalt::core;
    std::string err;
    uint8_t host[8] = {};
    core::RunningState rs;
    rs.head.resize(64);
    core::CheckpointDeferral d;
    CHECK(core::checkpoint_copy_out({}, nullptr, err) && core::checkpoint_copy_in({}, nullptr, err));
    CHECK(core::checkpoint_copy_out({{host, {}}}, nullptr, err) && core::checkpoint_copy_in({{host, {{nullptr, 0}}}}, nullptr, err));
    CHECK(core::running_copy_out(rs, host, err) && core::running_copy_in(rs, host, err));
    CHECK(d.save({{host, {}}}, nullptr, host, err) && d.pending() == nullptr && d.finish(err) && d.restore({{host, {}}}, nullptr, err) && err.empty());
    const core::DeviceRegion region{host, 4};
    const auto refused = [&](bool ok) { const bool r = !ok && has(err, "without CUDA"); err.clear(); return r; };
    CHECK(refused(core::checkpoint_copy_out({{host, {region}}}, nullptr, err)));
    CHECK(refused(core::checkpoint_copy_in({{host, {region}}}, nullptr, err)));
    CHECK(refused(d.save({{host, {region}}}, nullptr, host, err)) && d.pending() == nullptr);
    CHECK(refused(d.restore({{host, {region}}}, nullptr, err)));
    CHECK(refused(d.reserve(4, err)));
    for (int where = 0; where < 3; ++where) {
        core::RunningState device = rs;
        if (where == 0) device.regions = {region};
        else if (where == 1) device.peer_regions = {region};
        else device.further = {{{region}, nullptr, 2}};
        CHECK(refused(core::running_copy_out(device, host, err)));
        CHECK(refused(core::running_copy_in(device, host, err)));
    }
}

// a session that answers with the state it is given
struct StateSession final : basalt::model::ModelSession {
    basalt::core::RunningState state;
    basalt::model::Status status = basalt::model::Status::Ok;
    basalt::model::Result decode_window(const basalt::model::DecodeRequest&) override { return {}; }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
    basalt::model::Result running_state(int64_t, bool, basalt::core::RunningState& s) override { s = state; return {status, ""}; }
};

// a session is of another backend when it says so, and not when its regions happen to hold no byte: a ring model's do at position 0, on CUDA, and its checkpoints stay page-locked
static void the_home_of_a_state() {
    namespace serve = basalt::program::serve;
    StateSession s;
    CHECK(!serve::state_home(s).on_host);   // no region at all
    s.state.head.resize(16);
    s.state.regions = {{nullptr, 0}, {nullptr, 0}};
    CHECK(serve::state_home(s).probed && !serve::state_home(s).on_host);   // rings of no cell yet
    s.state.regions.clear();
    s.state.host_only = true;
    CHECK(serve::state_home(s).on_host);
    s.status = basalt::model::Status::NotImplemented;
    CHECK(!serve::state_home(s).probed && !serve::state_home(s).on_host);
}

int main() {
    a_model_left_out();
    the_home_of_a_state();
    no_model_at_all();
    the_shared_pointer();
    a_reader_beside_a_writer();
    the_checkpoint_copies();
    if (g_fail == 0) std::printf("no_cuda_parts_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
