// tests/red/kv/qwen4exp-nvfp4/red_kv_nvfp4_test.cpp - the red test of the row kv:Qwen4-35B-A3B/nvfp4.
//
// WHAT IT CHECKS.  The Qwen4-35B-A3B model's own --kv list holds the nvfp4 form (src/models/qwen4exp/flags.cpp), so a
// start on another backend must run the cache in that form: in the bytes the form needs, and with logits that are the
// fp16 ones up to a bound but not the same numbers.
//
// THE SUBJECT.  An interface the check drives, so the program and the fakes answer the same calls. The program as it is
// is the program's own start (src/model/op_start.cpp) of the small pack, with the cache form the check asks for. The
// setting is asked of the program's own code first (the backend's own parser,
// include/basalt/models/qwen4a3b/op_options.hpp: parse_kv), so the refusal is the program's words and comes before the
// pack is read. The check fails with the code form-refused.
//
// THE BYTES OF THE FORM.  nvfp4 is E2M1 codes (four bits a value) with an E4M3 scale (eight bits) per sixteen values:
// four and a half bits a value against the sixteen of fp16, so the cache holds 4.5/16 = 0.28125 of what fp16 holds. The
// scale is per block of sixteen, so a value is within a sixth of the block's largest of its fp16 value (the codes are 0,
// 0.5, 1, 1.5, 2, 3, 4 and 6, so the step that holds a value is at most a sixth of the block's largest): the logits, a
// mean over the cache, are within that share of their own size.
//
// THE FAKES.  Three small honest implementations on the host: the right one holds the cells in the form's bytes, the
// wrong one holds them in another form's bytes, and the lazy one takes the form and stores fp16.
//
// THE CONTROL.  The neighbouring form that works today: int8. The int8 cache holds a byte a value and an f16 scale per
// sixty-four values, so it holds 8.25/16 = 0.515625 of what fp16 holds; and a value is within a two hundred and
// fifty-fourth of the block's largest, so the logits are within that share a layer of the small model of their own size.
#include "basalt/core/conversation_cache.hpp"
#include "red_code.hpp"
#include "red_measure.hpp"
#include "red_start.hpp"
#include "ref_helpers.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace md = basalt::model;
namespace q4 = basalt::models::qwen4a3b;

namespace {

/// The form the row names, and the form beside it.
constexpr const char* kForm = "nvfp4";
constexpr const char* kBeside = "fp16";
/// The neighbouring form the control runs: the one the backend runs today.
constexpr const char* kControlForm = "int8";
/// The share of the bytes the nvfp4 form holds against fp16: four and a half bits a value against sixteen.
constexpr double kFormShare = 4.5 / 16.0;
/// The share of the bytes the int8 form holds against fp16: a byte a value and an f16 scale per sixty-four of them.
constexpr double kInt8Share = 8.25 / 16.0;
/// How far the share may be from the form's own figure.
constexpr double kShareTolerance = 1e-6;
/// How far the logits may be from the fp16 ones: the codes carry one mantissa bit, so a value is within a sixth of the
/// block's largest of its fp16 value, and the logits are a mean over the cache.
constexpr double kLogitBound = 0.35;
/// How far the int8 logits may be from the fp16 ones: an int8 code is within a two hundred and fifty-fourth of the
/// block's largest of its value, and the small model reads the cache in each of its layers.
constexpr double kInt8LogitBound = 4.0 / 254.0;
/// The width of a cached row: the keys and the values of one position.
constexpr int kWidth = 64;
/// The width of the logits.
constexpr int kVocab = 16;
/// The tokens the check reads: a window the small model runs in one pass.
constexpr int kTokens = 16;
/// The values of one block of the form: the scale is per block of them.
constexpr int kBlock = 16;
/// The E2M1 codes: the sign, then the magnitude (0, 0.5, 1, 1.5, 2, 3, 4, 6).
constexpr int kCodeCount = 8;
/// The sign bit of a code.
constexpr int kCodeSign = 8;
/// The largest magnitude a code holds: the scale of a block is its largest over this.
constexpr double kLargestCode = 6.0;
/// The E4M3 codes: the engine reads them all, and the scale of a block is one of them.
constexpr int kAllCodes = 256;
/// The int8 form's scale: a byte a value.
constexpr double kInt8Scale = 127.0;
/// The bytes of a block of the form: the codes (four bits a value) and the scale (a byte).
constexpr int kBlockBytes = 9;
/// The host model's own row: the amplitude of its values and the rate they turn at.
constexpr double kRowAmplitude = 0.5;
constexpr double kRowScale = 0.7;
/// The head's rows: the weight of a value and the rate they turn at.
constexpr double kHeadWeight = 0.05;
constexpr double kHeadScale = 0.31;

/// The form the check runs, and what it holds and answers.
struct Form {
    const char* name = kForm;   ///< the form's name
    double share = kFormShare;  ///< the share of the bytes it holds against fp16
    double bound = kLogitBound; ///< how far its logits may be from the fp16 ones
};

/// What the check asks of a subject: a start with a cache form, the cache it holds and the logits it answers with.
struct Cache {
    virtual ~Cache() = default;
    const char* name = "a subject";
    /// The start with that cache form. False with the reason when the start refuses the form.
    virtual bool start(const std::string& form, std::string& why) = 0;
    /// The tokens are read into the cache. False with the reason when the read fails.
    virtual bool read(const std::vector<int32_t>& tokens, std::string& why) = 0;
    /// The device memory the cache holds, in bytes.
    virtual size_t device_bytes() const = 0;
    /// The logits after the last token.
    virtual std::vector<float> logits() const = 0;
};

/// The tokens the check reads: the same ones for every form.
std::vector<int32_t> the_tokens() {
    std::vector<int32_t> tokens;
    for (int i = 0; i < kTokens; ++i) tokens.push_back((int32_t) (i * 7 + 3));
    return tokens;
}

// ---------------------------------------------------------------------------------------------------------------- the program as it is

/// The program's own start of the small pack, with the cache form the check asks for.
class ProgramCache final : public Cache {
public:
    ProgramCache() { name = "the program as it is"; }

    bool start(const std::string& form, std::string& why) override {
        if (redsupport::injected_failure(why)) return false;   // a start that failed for another reason
        // the setting first, in the program's own words: the backend's own parser refuses the form before the pack is read
        bool int8 = false;
        if (!q4::parse_kv(form, int8, why)) return false;
        dir = std::make_unique<synth::TempDir>();
        md::OpModelRequest request;
        request.path = tiny::write_small_model(dir->path);
        request.kv = form;
        return redsupport::start_one(request, started, why);
    }

    bool read(const std::vector<int32_t>& tokens, std::string& why) override {
        if (!started || started->sessions.empty()) {
            why = "the program did not start with that form";
            return false;
        }
        values.assign((size_t) tiny::VOCAB, 0.0f);
        md::DecodeRequest window;
        window.tokens = tokens.data();
        window.n_tokens = (int) tokens.size();
        window.logits = values.data();
        const md::Result result = started->sessions[0]->decode_window(window);
        if (!result.ok()) {
            why = result.message;
            return false;
        }
        bytes = cells_bytes();
        return true;
    }

    size_t device_bytes() const override { return bytes; }

    std::vector<float> logits() const override { return values; }

private:
    /// The bytes the cells of the positions read hold: the keys and the values, and the scales the int8 form adds. The
    /// pooled keys are left out: they are the same in every form.
    size_t cells_bytes() const {
        if (!started || started->sessions.empty()) return 0;
        std::vector<basalt::core::ConversationKv> images;
        std::string why;
        if (!started->sessions[0]->save_cells(images, kTokens).ok()) return 0;
        size_t total = 0;
        for (const basalt::core::ConversationKv& image : images) {
            total += image.k.size() + image.v.size() + image.k_scale.size() + image.v_scale.size();
        }
        return total;
    }

    std::unique_ptr<synth::TempDir> dir;
    std::unique_ptr<md::Started> started;
    size_t bytes = 0;
    std::vector<float> values;
};

// ---------------------------------------------------------------------------------------------------------------- the fakes

/// A host model with a cache: it holds the keys and the values of the positions read, in the form it was given.
class HostCache : public Cache {
public:
    /// The right fake holds the cells in the form's bytes; the wrong one in another form's bytes (int8, a byte a
    /// value); the lazy one takes the form and stores fp16.
    enum class Manner { Right, Wrong, Lazy };

    explicit HostCache(Manner manner) : manner_(manner) { name = "a host subject"; }

    bool start(const std::string& wanted, std::string& why) override {
        if (wanted != kForm && wanted != kBeside) {
            why = "no such form";
            return false;
        }
        form = wanted;
        held.clear();
        return true;
    }

    bool read(const std::vector<int32_t>& tokens, std::string& why) override {
        (void) why;
        held.clear();
        for (int32_t token : tokens) {
            std::vector<float> row = value_of(token);
            if (form == kForm && manner_ == Manner::Right) row = to_the_form(row);
            else if (form == kForm && manner_ == Manner::Wrong) row = to_int8(row);
            held.push_back(row);
        }
        return true;
    }

    size_t device_bytes() const override {
        const size_t rows = held.size() * 2;   // the keys and the values of every position
        if (form == kBeside || (form == kForm && manner_ == Manner::Lazy)) return rows * (size_t) kWidth * 2;
        if (form == kForm && manner_ == Manner::Wrong) return rows * (size_t) kWidth;
        return rows * (size_t) kWidth * kBlockBytes / kBlock;   // the codes (four bits a value) and the scale (a byte per block)
    }

    std::vector<float> logits() const override { return logits_of(held); }

private:
    /// The value a position holds: the token's own row, scaled by the position.
    std::vector<float> value_of(int32_t token) {
        std::vector<float> row((size_t) kWidth);
        for (int i = 0; i < kWidth; ++i) {
            row[(size_t) i] = (float) (1.0 + kRowAmplitude * std::sin(kRowScale * (double) (token + 1) * (double) (i + 1)));
        }
        return row;
    }

    /// The row in the form's codes: a scale (an E4M3 code) per block of sixteen and four bits a value.
    std::vector<float> to_the_form(const std::vector<float>& row) {
        std::vector<float> out((size_t) kWidth);
        for (size_t block = 0; block < row.size() / 16; ++block) {
            double largest = 0.0;
            for (int i = 0; i < kBlock; ++i) largest = std::max(largest, std::fabs((double) row[block * kBlock + (size_t) i]));
            const double scale = largest / kLargestCode;   // the largest code
            const double kept = (double) reftest::e4m3_ref(scale_code(scale));
            for (int i = 0; i < kBlock; ++i) {
                const double value = (double) row[block * kBlock + (size_t) i];
                const int code = code_of(value / (kept > 0.0 ? kept : scale));
                out[block * kBlock + (size_t) i] = (float) (value_of_code(code) * kept);
            }
        }
        return out;
    }

    /// The row in int8: a byte a value.
    std::vector<float> to_int8(const std::vector<float>& row) {
        std::vector<float> out((size_t) kWidth);
        for (size_t i = 0; i < kWidth; ++i) out[i] = std::round(row[i] * (float) kInt8Scale) / (float) kInt8Scale;
        return out;
    }

    /// The E2M1 code of a value: the nearest of the eight magnitudes.
    static int code_of(double value) {
        const double magnitude = std::fabs(value);
        int best = 0;
        double error = 1e30;
        for (int code = 0; code < kCodeCount; ++code) {
            const double away = std::fabs(magnitude - value_of_code(code));
            if (away < error) {
                error = away;
                best = code;
            }
        }
        return best | (value < 0.0 ? kCodeSign : 0);
    }

    /// The value of an E2M1 code: the sign, then the magnitude.
    static double value_of_code(int code) {
        static const double kMagnitudes[kCodeCount] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
        const double magnitude = kMagnitudes[code & 7];
        return (code & 8) ? -magnitude : magnitude;
    }

    /// The E4M3 code of a scale: the nearest of the codes the engine reads.
    static uint8_t scale_code(double value) {
        int best = 0;
        double error = 1e30;
        for (int code = 0; code < kAllCodes; ++code) {
            const double away = std::fabs(reftest::e4m3_ref((uint8_t) code) - value);
            if (away < error) {
                error = away;
                best = code;
            }
        }
        return (uint8_t) best;
    }

    /// The logits of the cache: the head's rows over the values held, averaged over the positions.
    static std::vector<float> logits_of(const std::vector<std::vector<float>>& held) {
        std::vector<float> out((size_t) kVocab, 0.0f);
        if (held.empty()) return out;
        for (int j = 0; j < kVocab; ++j) {
            double sum = 0.0;
            for (const std::vector<float>& row : held) {
                for (int i = 0; i < kWidth; ++i) {
                    const double weight = kHeadWeight * std::cos(kHeadScale * (double) (j + 1) * (double) (i + 1));
                    sum += weight * (double) row[(size_t) i];
                }
            }
            out[(size_t) j] = (float) (sum / (double) held.size());
        }
        return out;
    }

    Manner manner_;
    std::string form;
    std::vector<std::vector<float>> held;
};

// ---------------------------------------------------------------------------------------------------------------- the check

/// The check: the form the model declares is run, in the bytes the form needs, and the logits are the fp16 ones up to a
/// bound but not the same numbers.
bool check(Cache& subject, const Form& form) {
    std::string why;
    if (!subject.start(form.name, why)) {
        redsupport::report({"form-refused", std::string("--kv ") + form.name},
                           std::string(subject.name) + " refuses the " + form.name + " cache form by name: " + why);
        return false;
    }
    if (!subject.read(the_tokens(), why)) {
        std::printf("RED wrong-value: %s does not read into the %s cache: %s\n", subject.name, form.name, why.c_str());
        return false;
    }
    const size_t form_bytes = subject.device_bytes();
    const std::vector<float> form_logits = subject.logits();
    if (!subject.start(kBeside, why)) {
        redsupport::report({"form-refused", std::string("--kv ") + kBeside},
                           std::string(subject.name) + " refuses the " + std::string(kBeside) + " cache form by name: " + why);
        return false;
    }
    if (!subject.read(the_tokens(), why)) {
        std::printf("RED wrong-value: %s does not read into the %s cache: %s\n", subject.name, kBeside, why.c_str());
        return false;
    }
    const size_t beside_bytes = subject.device_bytes();
    const std::vector<float> beside_logits = subject.logits();
    if (beside_bytes == 0) {
        std::printf("RED wrong-value: %s holds no cache to compare with\n", subject.name);
        return false;
    }
    const double share = (double) form_bytes / (double) beside_bytes;
    if (std::fabs(share - form.share) > kShareTolerance) {
        std::printf("RED wrong-value: %s holds the %s cache in %g of the bytes of %s, the form needs %g\n", subject.name,
                    form.name, share, kBeside, form.share);
        return false;
    }
    if (form_logits == beside_logits) {
        std::printf("RED wrong-value: %s answers with the %s logits, bit for bit: the cache holds nothing of the form\n",
                    subject.name, kBeside);
        return false;
    }
    for (size_t i = 0; i < form_logits.size(); ++i) {
        if (!std::isfinite((double) form_logits[i])) {
            std::printf("RED wrong-value: %s answers with a number that is not finite\n", subject.name);
            return false;
        }
    }
    const double distance = redsupport::distance_of(form_logits, beside_logits);
    if (distance > form.bound) {
        std::printf("RED wrong-value: %s answers %g away from the %s logits, the bound is %g\n", subject.name, distance,
                    kBeside, form.bound);
        return false;
    }
    std::printf("ok: %s runs the %s cache in %g of the bytes of %s, the logits %g away\n", subject.name, form.name, share,
                kBeside, distance);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string subject = argc > 1 ? argv[1] : "--subject=real";
    const Form form;
    if (subject == "--subject=right") {
        HostCache host(HostCache::Manner::Right);
        return check(host, form) ? 0 : 1;
    }
    if (subject == "--subject=wrong") {
        HostCache host(HostCache::Manner::Wrong);
        return check(host, form) ? 0 : 1;
    }
    if (subject == "--subject=lazy") {
        HostCache host(HostCache::Manner::Lazy);
        return check(host, form) ? 0 : 1;
    }
    if (subject == "--subject=control") {
        ProgramCache program;
        Form control;
        control.name = kControlForm;
        control.share = kInt8Share;
        control.bound = kInt8LogitBound;
        return check(program, control) ? 0 : 1;
    }
    ProgramCache program;
    return check(program, form) ? 0 : 1;
}
