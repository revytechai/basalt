// tests/red/slots/qwen4exp/red_slots_test.cpp - the red test of the row slots:qwen4exp.
//
// WHAT IT CHECKS.  The model keeps as many slots as its batch window holds (the Qwen4 model's own count), so a start on
// another backend must run that many requests at once: every one of them answered, each reply the reply of the same
// request alone, and the engine's own counters show they were computed together.
//
// THE MEASUREMENT.  "At the same time" is measured inside the engine, not around the call: the number of commands the
// engine made. One request alone costs D commands, N requests in turns cost N x D, and N requests computed together
// cost about D. The check holds the company run to the second: it must cost less than twice what one request alone
// costs. The old way (the interval around the call) counted the wait for a turn as work, so a subject that took its
// turns passed it.
//
// THE SUBJECT.  An interface the check drives, so the program and the fakes answer the same calls. The program as it is
// is the program's own start (src/model/op_start.cpp) of the small pack, with the requests it is asked to run. The
// setting is asked of the program's own code first (the factory of the 35B model, src/models/qwen4a3b/op_factory.cpp:
// check_requests), so the refusal is the program's words and comes before the pack is read. The company run and the
// solo baseline are two starts, each with its own number of sessions, so that a backend holding exactly the claimed
// number of them is not refused for the sum of the two. The company run asks for its windows in the one call that
// carries several requests (ModelSession::decode_batch, include/basalt/model/adapter.hpp): a backend that computes
// them together reads the weights once, and the engine's own counters say so.
//
// THE FAKES.  Four small honest implementations on the host: the right one computes the requests together, the wrong
// one answers each of them with the whole batch's sum, and the two lazy ones let the requests wait in turns: one with
// the calls overlapping, one after the other.
//
// THE CONTROL.  The neighbouring setting that works today: the requests the backend runs at once (kProgramRequests).
// The check demands the replies there and not the together-ness: today's backend takes the requests in turns, so no
// setting it runs today is computed together, and the control proves that the real path reaches the end of the check.
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "red_code.hpp"
#include "red_start.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace md = basalt::model;
namespace bk = basalt::backend;

namespace {

/// The slots the model keeps: the most sequences one batch window holds the state of.
constexpr int kModelSlots = basalt::kernels::kMaxBatchSlots;
/// The requests the backend runs at once: the neighbouring setting, the control's.
constexpr int kBackendRequests = basalt::models::qwen4a3b::kProgramRequests;
/// The tokens of a request: three, from its number.
constexpr int kTokens = 3;
/// The host model's own pick: the way a token is mixed in, the range it is folded into and the range it ends in.
constexpr long long kPickMix = 31;
constexpr long long kPickFold = 97;
constexpr long long kPickRange = 251;
/// The engine's own count of the commands a run made.
using Commands = uint64_t;
/// How many times the company run may cost what one request alone costs: the requests are computed together when the
/// run costs less than this. One request alone costs D, N requests in turns cost N x D, and D x 2 sits between them.
constexpr Commands kTogetherFactor = 2;
/// The commands the host model's engine makes for one pass over the weights.
constexpr Commands kCommandsPerPass = 1;

/// The replies of a run of the requests, and the engine's own count of the commands it made for it.
struct Run {
    std::vector<std::string> replies;
    Commands commands = 0;
};

/// What the check asks of a subject: a start with the requests at once, and the work each of them does.
struct Slots {
    virtual ~Slots() = default;
    const char* name = "a subject";
    /// The start with that many requests at once. False with the reason when the start refuses.
    virtual bool start(int requests, std::string& why) = 0;
    /// The reply of one request, run on its own, and the engine's count for it.
    virtual Run run_alone(int request) = 0;
    /// The replies of the requests, run at once, and the engine's count for the run.
    virtual Run run_at_once() = 0;
};

/// The tokens of a request, from its number.
std::vector<int32_t> tokens_of(int request) {
    std::vector<int32_t> tokens;
    for (int i = 0; i < kTokens; ++i) tokens.push_back((int32_t) (request + i));
    return tokens;
}

/// The reply of a request, from its tokens alone: the host model's own pick.
std::string pick_of(const std::vector<int32_t>& tokens) {
    long long pick = 0;
    for (int32_t token : tokens) pick = (pick * kPickMix + (token % kPickFold)) % kPickRange;
    return std::to_string(pick);
}

// ---------------------------------------------------------------------------------------------------------------- the program as it is

/// The program's own start of the small pack, with the requests it is asked to run.
///
/// The requests run in turns on one thread, the way the server runs the sessions of one model ("the windows of several
/// requests run one after another, not in one pass, on the server's one thread", include/basalt/model/op_session.hpp).
/// The engine's own counters say which of the two that is: a turn each, or one pass for all of them.
///
/// The company run and the solo baseline are two starts, each with its own number of sessions, so that a backend
/// that holds exactly the claimed number of them is not refused for the sum of the two.
class ProgramSlots final : public Slots {
public:
    ProgramSlots() { name = "the program as it is"; }

    bool start(int requests, std::string& why) override {
        if (redsupport::injected_failure(why)) return false;   // a start that failed for another reason
        // the setting first, in the program's own words: the factory of the 35B model refuses it before the pack is read
        if (!basalt::models::qwen4a3b::check_requests(requests, why)) return false;
        dir = std::make_unique<synth::TempDir>();
        const std::string path = tiny::write_small_model(dir->path);
        if (!start_run(company_, company_device_, path, requests, why)) return false;
        if (!start_run(alone_, alone_device_, path, requests, why)) return false;
        count = requests;
        return true;
    }

    Run run_alone(int request) override {
        Run run;
        const Commands before = commands(alone_device_);
        run.replies.push_back(reply_of(*alone_, request, request));
        run.commands = commands(alone_device_) - before;
        return run;
    }

    Run run_at_once() override {
        Run run;
        run.replies.assign((size_t) count, "");
        const Commands before = commands(company_device_);
        std::vector<std::vector<int32_t>> tokens((size_t) count);
        std::vector<md::DecodeRequest> windows((size_t) count);
        std::vector<int32_t> next((size_t) count, -1);
        std::vector<md::ModelSession*> sessions((size_t) count, nullptr);
        for (int i = 0; i < count; ++i) {
            tokens[(size_t) i] = tokens_of(i);
            md::DecodeRequest window;
            window.tokens = tokens[(size_t) i].data();
            window.n_tokens = (int) tokens[(size_t) i].size();
            window.pos = 0;
            window.next_token = &next[(size_t) i];
            windows[(size_t) i] = window;
            sessions[(size_t) i] = company_->sessions[(size_t) i].get();
        }
        // the requests in one step: the call that carries several of them
        const md::Result result = company_->sessions[0]->decode_batch(sessions.data(), windows.data(), count);
        for (int i = 0; i < count; ++i) {
            run.replies[(size_t) i] = result.ok() ? std::to_string(next[(size_t) i]) : "error: " + result.message;
        }
        run.commands = commands(company_device_) - before;
        return run;
    }

private:
    /// One start: the small pack and the sessions it is asked to run, on a device of its own.
    bool start_run(std::unique_ptr<md::Started>& started, bk::Device*& device, const std::string& path, int requests,
                   std::string& why) {
        vkt::Env env;
        vkt::open_or_skip(env);
        md::OpModelRequest request;
        request.path = path;
        request.window_rows = 1;
        request.window_rows_given = true;
        request.sessions = requests;
        request.reproducible = true;
        started = std::make_unique<md::Started>();
        const md::Result result = redsupport::start_small(env, request, *started, &device);
        if (!result.ok()) {
            why = result.message;
            return false;
        }
        return true;
    }

    /// The engine's own count of the commands it made.
    static Commands commands(bk::Device* device) {
        if (device == nullptr) return 0;
        return static_cast<vkt::VulkanDevice*>(device)->dispatch_commands();
    }

    /// The reply of a request: the token the model picks after the request's tokens, in one session of its own.
    std::string reply_of(md::Started& started, int session, int request) {
        if ((int) started.sessions.size() <= session) return "no session";
        const std::vector<int32_t> tokens = tokens_of(request);
        int32_t next = -1;
        md::DecodeRequest window;
        window.tokens = tokens.data();
        window.n_tokens = (int) tokens.size();
        window.pos = 0;
        window.next_token = &next;
        const md::Result result = started.sessions[(size_t) session]->decode_window(window);
        if (!result.ok()) return "error: " + result.message;
        return std::to_string(next);
    }

    std::unique_ptr<synth::TempDir> dir;
    std::unique_ptr<md::Started> company_;
    std::unique_ptr<md::Started> alone_;
    bk::Device* company_device_ = nullptr;
    bk::Device* alone_device_ = nullptr;
    int count = 0;
};

// ---------------------------------------------------------------------------------------------------------------- the fakes

/// A host model that answers the requests from their tokens, and runs them the way the subject's manner says.
class HostSlots : public Slots {
public:
    /// The right fake computes the requests together (one pass over the weights for all of them); the wrong one answers
    /// each of them from the whole batch's tokens (a batching that mixes the rows); the two lazy ones let them wait in
    /// turns: one with the calls overlapping, one after the other.
    enum class Manner { Right, Wrong, Lazy, Serial };

    explicit HostSlots(Manner manner) : manner_(manner) { name = "a host subject"; }

    bool start(int requests, std::string& why) override {
        if (requests < 1) {
            why = "no requests";
            return false;
        }
        count = requests;
        return true;
    }

    Run run_alone(int request) override {
        Run run;
        run.replies.push_back(pick_of(tokens_of(request)));
        run.commands = kCommandsPerPass;
        return run;
    }

    Run run_at_once() override {
        Run run;
        run.replies.assign((size_t) count, "");
        if (manner_ == Manner::Lazy) return run_in_turns(run, true);
        if (manner_ == Manner::Serial) return run_in_turns(run, false);
        run.commands = kCommandsPerPass;   // the requests in one pass over the weights
        for (int i = 0; i < count; ++i) run.replies[(size_t) i] = reply_in_batch(i);
        return run;
    }

private:
    /// The requests in turns: the engine makes a pass for each of them, one after the other. With `overlapping` the
    /// calls are all in flight at once, so the wait for a turn is inside every call.
    Run run_in_turns(Run& run, bool overlapping) {
        std::mutex engine;   // the engine takes one request at a time
        std::atomic<int> passes{0};
        const auto work = [this, &engine, &passes](int i) {
            std::lock_guard<std::mutex> guard(engine);
            ++passes;
            reply_in_batch(i);
        };
        if (!overlapping) {
            for (int i = 0; i < count; ++i) work(i);
        } else {
            std::vector<std::thread> workers;
            for (int i = 0; i < count; ++i) workers.emplace_back(work, i);
            for (std::thread& worker : workers) worker.join();
        }
        run.commands = (Commands) passes * kCommandsPerPass;
        for (int i = 0; i < count; ++i) run.replies[(size_t) i] = reply_in_batch(i);
        return run;
    }

    /// The reply of a request in the batch: from its own tokens, or from the whole batch's tokens.
    std::string reply_in_batch(int request) {
        if (manner_ != Manner::Wrong) return pick_of(tokens_of(request));
        std::vector<int32_t> all;
        for (int i = 0; i < count; ++i) {
            const std::vector<int32_t> tokens = tokens_of(i);
            all.insert(all.end(), tokens.begin(), tokens.end());
        }
        return pick_of(all);
    }

    Manner manner_;
    int count = 0;
};

// ---------------------------------------------------------------------------------------------------------------- the check

/// The check: the start runs as many requests at once as it is asked to, every one of them is answered with the reply it
/// gives alone, and (where the setting asks for it) the engine's own counters show they were computed together.
bool check(Slots& subject, int requests, bool together) {
    std::string why;
    if (!subject.start(requests, why)) {
        redsupport::report({"op-absent", "--max-running"},
                           std::string(subject.name) + " does not run " + std::to_string(requests) + " requests at once: " + why);
        return false;
    }
    const Run company = subject.run_at_once();
    if ((int) company.replies.size() != requests) {
        std::printf("RED op-absent: %s answered %d of the %d requests\n", subject.name, (int) company.replies.size(),
                    requests);
        return false;
    }
    Commands alone_commands = 0;
    for (int request = 0; request < requests; ++request) {
        const Run alone = subject.run_alone(request);
        if (alone_commands == 0) alone_commands = alone.commands;
        if (company.replies[(size_t) request] != alone.replies.front()) {
            std::printf("RED wrong-value: %s answers request %d with %s, the request alone gives %s\n", subject.name,
                        request, company.replies[(size_t) request].c_str(), alone.replies.front().c_str());
            return false;
        }
    }
    if (together && company.commands >= kTogetherFactor * alone_commands) {
        std::printf("RED wrong-value: %s does not compute the %d requests together: the engine made %llu commands for "
                    "them and %llu for one request alone, and %d requests in turns cost %llu\n",
                    subject.name, requests, (unsigned long long) company.commands, (unsigned long long) alone_commands,
                    requests, (unsigned long long) (requests * alone_commands));
        return false;
    }
    std::printf("ok: %s runs %d requests at once, %llu commands for them and %llu for one request alone\n", subject.name,
                requests, (unsigned long long) company.commands, (unsigned long long) alone_commands);
    return true;
}

/// The limit's own cases: the requests the backend runs today are taken, and one request more than that is refused
/// with the program's own words.
bool limit_cases(std::string& why) {
    std::string err;
    if (!basalt::models::qwen4a3b::check_requests(kBackendRequests, err)) {
        why = std::string("the backend refuses the requests it runs today: ") + err;
        return false;
    }
    if (basalt::models::qwen4a3b::check_requests(kBackendRequests + 1, err)) {
        why = "the backend takes one request more than it runs at once";
        return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string subject = argc > 1 ? argv[1] : "--subject=real";
    std::string why;
    if (!limit_cases(why)) {
        std::printf("RED op-absent: the program's own limit is wrong: %s\n", why.c_str());
        return 1;
    }
    if (subject == "--subject=right") {
        HostSlots host(HostSlots::Manner::Right);
        return check(host, kModelSlots, true) ? 0 : 1;
    }
    if (subject == "--subject=wrong") {
        HostSlots host(HostSlots::Manner::Wrong);
        return check(host, kModelSlots, true) ? 0 : 1;
    }
    if (subject == "--subject=lazy") {
        HostSlots waiting(HostSlots::Manner::Lazy);
        HostSlots serial(HostSlots::Manner::Serial);
        const bool first = check(waiting, kModelSlots, true);
        const bool second = check(serial, kModelSlots, true);
        return (first && second) ? 0 : 1;
    }
    if (subject == "--subject=control") {
        ProgramSlots program;
        return check(program, kBackendRequests, false) ? 0 : 1;
    }
    ProgramSlots program;
    return check(program, kModelSlots, true) ? 0 : 1;
}
