// tests/red/flag-engine/rope-scaling/red_rope_scaling_test.cpp - the red test of the row flag-engine:rope-scaling.
//
// WHAT IT CHECKS.  A start on a backend other than CUDA that is given --rope-scaling must rotate the positions with the
// linear scaling the flag asks for: the logits at a position are the ones a pack gives whose own rope keys carry that
// factor, which the program runs today, and they are not the ones the run without the flag gives.
//
// THE FACTOR.  The factor stands in the program's options, where the command line puts it (--rope-scale F), and the pack
// keeps its own factor 1. From there every step is the program's: the options into the request (start_on_backend), the
// request into the model's options (asked_options). A program that loses the factor on the way rotates with the trained
// angles, and the check sees it.
//
// THE SUBJECT.  An interface the check drives, so the program and the fakes answer the same calls. The program as it is
// is the program's own start (src/program/generate/backend_start.cpp) of a small pack whose own rope keys name the linear scaling. The
// flag is asked of the program's own code first (the flag table of the backend, src/program/cli/backend_flags.cpp), so the
// refusal is the program's words. The check fails with the code flag-refused.
//
// THE FAKES.  Three small honest implementations on the host: the right one shrinks the angles by the factor, the wrong
// one grows them by it, and the lazy one takes the flag and rotates with the trained angles.
//
// THE LAZY FAKE IS THE PROGRAM ITSELF.  The lazy run is the program's own start with the flag taken and the factor left
// out of the options: the same pack, the same calls, the same check. A check that only sees the flag accepted would turn
// green the moment somebody changed a constant, so the lazy run must fail the check too. It is the program and not a
// host model, because only the program shows that the factor does not reach the model.
//
// THE CONTROL.  The neighbouring setting that works today: the factor 1. The factor 1 changes nothing (the run is the
// run without the flag), and the pack with the factor 2 of its own gives other logits: the check sees a rotation.
#include "backend_flags.hpp"
#include "red_code.hpp"
#include "red_measure.hpp"
#include "red_start.hpp"

#include "basalt/program/options.hpp"
#include "program/generate/backend_start.hpp"
#include "stub_adapter.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace md = basalt::model;
namespace cli = basalt::program::cli;

namespace {

/// The flag the row names, and the factor it asks for.
constexpr const char* kFlag = "--rope-scaling";
/// The code the entry records.
constexpr const char* kCode = "flag-refused";
constexpr double kFactor = 2.0;
/// The factor the control runs: the scaling that changes nothing.
constexpr double kFactorOne = 1.0;
/// The width of the row the rotation turns.
constexpr int kWidth = 32;
/// The width of the logits.
constexpr int kVocab = 8;
/// The frequency base the angles are computed with.
constexpr double kFreqBase = 1000000.0;
/// The positions the check looks at, from the first to the last: far enough from the start for the rotation to show.
constexpr int kFirstPosition = 2, kLastPosition = 16;
/// The token the check reads at every position.
constexpr int kToken = 7;
/// The context the scaling was trained for: the pack's own rope keys say it.
constexpr int kTrainedContext = 4096;
/// The sessions the positions need: one for every position.
constexpr int kSessions = kLastPosition + 1;

/// Where a start has its factor from.
enum class From {
    Nowhere,   ///< no scaling: the trained angles
    Pack,      ///< the pack's own rope keys, which the program runs today
    Options,   ///< the program's options, the flag's refusal not asked
    Flag,      ///< the flag, which the backend may refuse, and then the options
};

/// What the check runs: the factor the positions are rotated with, and where it comes from.
struct Scaling {
    double factor = kFactor;
    From from = From::Flag;
};

/// What the check asks of a subject: a start with the linear scaling, and the logits of one token at a position.
struct Rope {
    virtual ~Rope() = default;
    const char* name = "a subject";
    /// The start with that factor. False with the reason when the start refuses.
    virtual bool start(const Scaling& scaling, std::string& why) = 0;
    /// The logits of one token at that position, with the tokens before it in the cache.
    virtual std::vector<float> logits_at(int position, int token) = 0;
};

/// Whether two sets of logits are the same numbers, up to a thousandth of a millionth.
bool same_logits(const std::vector<float>& got, const std::vector<float>& want) {
    if (got.size() != want.size() || got.empty()) return false;
    double size = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double away = std::fabs((double) got[i] - (double) want[i]);
        if (!std::isfinite((double) got[i]) || away > 1e-6 * (1.0 + std::fabs((double) want[i]))) return false;
        size += (double) want[i] * (double) want[i];
    }
    return size > 0.0;
}

/// The small pack with the linear scaling and `factor` in the model's own rope keys. Where the flag is to bring the
/// factor the pack's is 1, so a program that takes the flag and does nothing with it rotates with the trained angles.
std::string write_linear_pack(const std::filesystem::path& dir, double factor) {
    basalt::kernels::cpu::NativeFmt f;
    std::string err;
    if (!basalt::kernels::cpu::native_fmt(GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, tiny::N, tiny::FF, f, err, 0.0f)) return "";
    tiny::Weights w = tiny::make_weights([&](uint32_t seed) { return nvfp4::make_blob(f, seed); }, true);
    modelpack::Faults faults;
    faults.rope_scaling_type = "linear";
    faults.rope_factor = factor;
    faults.rope_orig_ctx = kTrainedContext;
    return modelpack::write_model(dir, w, f, faults, "model.basalt");
}

// ---------------------------------------------------------------------------------------------------------------- the program as it is

/// The program's own start of a small pack.
class ProgramRope final : public Rope {
public:
    /// The program as it is, and the lazy program: the flag taken and the factor not used.
    enum class Manner { Real, Lazy };

    explicit ProgramRope(Manner manner = Manner::Real) : manner_(manner) {
        name = manner == Manner::Real ? "the program as it is" : "the program that takes the flag and does nothing with it";
    }

    bool start(const Scaling& scaling, std::string& why) override {
        if (redsupport::injected_failure(why)) return false;   // a start that failed for another reason
        bool use_factor = true;
        if (scaling.from == From::Flag) {
            // the flag first, in the program's own words: the flag table of the backend refuses it by name
            const cli::StartFlagVerdict verdict = cli::check_start_flags({kFlag}, "", "", "vulkan", "");
            if (!verdict.refusals.empty() && manner_ == Manner::Real) {
                why = verdict.refusals.front();
                return false;
            }
            // a flag the backend ignores (a notice) carries no factor
            if (!verdict.notices.empty()) use_factor = false;
        }
        if (manner_ == Manner::Lazy) use_factor = false;   // the lazy program: the flag taken, the factor not used
        vkt::Env env;
        vkt::open_or_skip(env);
        dir = std::make_unique<synth::TempDir>();
        // the options as the command line fills them for a server with a request for every position, no drafts
        basalt::program::CommonOptions o;
        o.model = scaling.from == From::Nowhere ? tiny::write_small_model(dir->path)
                                                : write_linear_pack(dir->path, scaling.from == From::Pack ? scaling.factor : kFactorOne);
        o.arch = "tiny";
        o.backend_chosen = "vulkan";
        o.device = "0";   // a CPU implementation runs only when the device is named
        o.serve = true;
        o.batch = kSessions;
        o.spec = 1;
        o.spec_given = true;
        o.reproducible = true;
        if (use_factor && (scaling.from == From::Flag || scaling.from == From::Options)) o.rope.scale = scaling.factor;
        const md::ModelDesc desc = redsupport::small_model();
        const stub::StubAdapter adapter("tiny", "tiny");
        started = std::make_unique<md::Started>();
        const md::Result result = basalt::program::generate::start_on_backend(o, adapter, desc, *started);
        if (!result.ok()) {
            why = result.message;
            return false;
        }
        return true;
    }

    std::vector<float> logits_at(int position, int token) override {
        std::vector<float> out;
        if (!started || (int) started->sessions.size() <= position) return out;
        md::ModelSession& session = *started->sessions[(size_t) position];
        // the tokens before the position: the same in every run, so the rotation is the only difference, and each another
        // one, so that what attention takes from them depends on how far away they are
        if (position > 0) {
            std::vector<int32_t> before((size_t) position);
            for (int i = 0; i < position; ++i) before[(size_t) i] = (int32_t) ((token + 1 + i) % tiny::VOCAB);
            md::DecodeRequest prefix;
            prefix.tokens = before.data();
            prefix.n_tokens = position;
            prefix.pos = 0;
            if (!session.decode_window(prefix).ok()) return out;
        }
        const int32_t one = token;
        md::DecodeRequest window;
        window.tokens = &one;
        window.n_tokens = 1;
        window.pos = position;
        out.assign((size_t) tiny::VOCAB, 0.0f);
        window.logits = out.data();
        const md::Result result = session.decode_window(window);
        if (!result.ok()) return {};
        return out;
    }

private:
    Manner manner_;
    std::unique_ptr<synth::TempDir> dir;
    std::unique_ptr<md::Started> started;
};

// ---------------------------------------------------------------------------------------------------------------- the fakes

/// A host model whose rotation follows the factor the start was given.
class HostRope : public Rope {
public:
    /// The right fake shrinks the angles by the factor; the wrong one grows them by it.
    enum class Manner { Right, Wrong };

    explicit HostRope(Manner manner) : manner_(manner) { name = "a host subject"; }

    bool start(const Scaling& scaling, std::string&) override {
        factor_ = scaling.from == From::Nowhere ? kFactorOne : scaling.factor;
        return true;
    }

    std::vector<float> logits_at(int position, int token) override {
        std::vector<double> row((size_t) kWidth);
        for (int i = 0; i < kWidth; ++i) {
            row[(size_t) i] = 1.0 + 0.5 * std::sin(0.3 * (double) (token + 1) * (double) (i + 1));
        }
        const double angle = angle_of(position);
        for (int pair = 0; pair < kWidth / 2; ++pair) {
            const double theta = angle * std::pow(kFreqBase, -2.0 * (double) pair / (double) (kWidth / 2));
            const double x = row[(size_t) (2 * pair)], y = row[(size_t) (2 * pair + 1)];
            row[(size_t) (2 * pair)] = x * std::cos(theta) - y * std::sin(theta);
            row[(size_t) (2 * pair + 1)] = x * std::sin(theta) + y * std::cos(theta);
        }
        std::vector<float> out((size_t) kVocab, 0.0f);
        for (int j = 0; j < kVocab; ++j) {
            double sum = 0.0;
            for (int i = 0; i < kWidth; ++i) {
                sum += 0.1 * std::cos(0.2 * (double) (j + 1) * (double) (i + 1)) * row[(size_t) i];
            }
            out[(size_t) j] = (float) sum;
        }
        return out;
    }

private:
    /// The angle of the position: the trained one by the factor, the wrong way round for the wrong fake.
    double angle_of(int position) const {
        return manner_ == Manner::Right ? (double) position / factor_ : (double) position * factor_;
    }

    Manner manner_;
    double factor_ = kFactorOne;
};

// ---------------------------------------------------------------------------------------------------------------- the check

/// The check: the start takes the flag, and at every position the logits are the ones of the pack that carries the factor
/// itself and not the ones of the run without the flag. The same tokens stand before the position in all three runs, so
/// the rotation is the only difference.
///
/// The factor 1 (the control) changes nothing: the run is the run without the flag, and not the pack with a factor.
bool check(Rope& scaled, Rope& plain, Rope& packed, const Scaling& scaling) {
    std::string why;
    if (!scaled.start(scaling, why) || !plain.start({kFactorOne, From::Nowhere}, why) || !packed.start({kFactor, From::Pack}, why)) {
        redsupport::report({kCode, kFlag}, why);
        return false;
    }
    const bool changes = scaling.factor != kFactorOne;
    for (int position = kFirstPosition; position <= kLastPosition; ++position) {
        const std::vector<float> got = scaled.logits_at(position, kToken);
        const std::vector<float> trained = plain.logits_at(position, kToken), by_pack = packed.logits_at(position, kToken);
        if (!same_logits(got, changes ? by_pack : trained)) {
            std::printf("RED wrong-value: %s, factor %g, position %d: the logits are not the ones of the %s\n", scaled.name,
                        scaling.factor, position, changes ? "pack that carries the factor" : "run without scaling");
            return false;
        }
        if (same_logits(got, changes ? trained : by_pack)) {
            std::printf("RED wrong-value: %s, factor %g, position %d: the logits are the ones of the %s too: nothing is scaled\n",
                        scaled.name, scaling.factor, position, changes ? "run without scaling" : "pack that carries a factor");
            return false;
        }
    }
    std::printf("ok: %s rotates the positions as the factor %g asks\n", scaled.name, scaling.factor);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string subject = argc > 1 ? argv[1] : "--subject=real";
    if (subject == "--subject=right") {
        HostRope scaled(HostRope::Manner::Right);
        HostRope plain(HostRope::Manner::Right);
        HostRope packed(HostRope::Manner::Right);
        return check(scaled, plain, packed, Scaling{}) ? 0 : 1;
    }
    if (subject == "--subject=wrong") {
        HostRope scaled(HostRope::Manner::Wrong);
        HostRope plain(HostRope::Manner::Right);
        HostRope packed(HostRope::Manner::Right);
        return check(scaled, plain, packed, Scaling{}) ? 0 : 1;
    }
    if (subject == "--subject=lazy") {
        // the lazy fake is the program itself: the flag taken, the factor not used. The two runs it compares with are
        // the program as it is, so the difference is the factor alone.
        ProgramRope scaled(ProgramRope::Manner::Lazy);
        ProgramRope plain;
        ProgramRope packed;
        return check(scaled, plain, packed, Scaling{}) ? 0 : 1;
    }
    if (subject == "--subject=control") {
        ProgramRope scaled;
        ProgramRope plain;
        ProgramRope packed;
        Scaling control;
        control.factor = kFactorOne;
        control.from = From::Options;
        return check(scaled, plain, packed, control) ? 0 : 1;
    }
    ProgramRope scaled;
    ProgramRope plain;
    ProgramRope packed;
    return check(scaled, plain, packed, Scaling{}) ? 0 : 1;
}
