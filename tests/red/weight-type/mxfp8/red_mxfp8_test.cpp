// tests/red/weight-type/mxfp8/red_mxfp8_test.cpp - the red test of the rows weight-type:46-MXFP8 and
// pack:Qwen4-35B-A3B-MXFP8.basalt.
//
// WHAT IT CHECKS.  The MXFP8 experts are proved on the device (the shaders are there and the arithmetic is checked
// against the host), but the model's open refuses a pack that carries them by name (src/models/qwen4a3b/
// vulkan_model_plan.cpp: the refusal names the expert type), so the format never reaches the model on this backend.
// The check starts a small pack whose experts are MXFP8 and reads one step of it from the session, against the whole
// small model computed on the host in double.
//
// THE SUBJECT.  An interface the check drives, so the program and the fakes answer the same calls. The program as it is
// is the program's own start (src/model/op_start.cpp) of that pack, and its step is the session's own (decode_window
// and the logits it answers): the experts run on the device, in the placement the model gives them.
//
// THE REFERENCE.  The whole small model on the host, in double (tests/offload/tiny_model.hpp: forward_ref), with the
// experts the test decodes itself: the pack's own blobs, read by the test's own decoder and computed by the test's own
// SwiGLU. The reference never asks the device for a value.
//
// THE BLOB.  MXFP8 is 128 values in four sub-blocks of 32, each with a UE8M0 scale (2^(d - 127)) and 32 E4M3 codes.
// NVFP4, the form beside it, is 64 values in four sub-blocks of 16, each with a UE4M3 scale and 16 E2M1 codes.
//
// THE CONTROL.  The neighbouring form that works today: NVFP4. The same small pack with NVFP4 experts, the session's
// own step, against the same reference with that form's decoder.
#include "basalt/backend/rope_table.hpp"
#include "basalt/kernels/rope_scaling.hpp"
#include "basalt/offload/pack_reader.hpp"
#include "basalt/offload/ple_rows.hpp"
#include "mxfp8_blobs.hpp"
#include "nvfp4_blobs.hpp"
#include "red_code.hpp"
#include "red_measure.hpp"
#include "red_start.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace md = basalt::model;
namespace off = basalt::offload;

namespace {

using tiny::E;
using tiny::FF;
using tiny::LAYERS;
using tiny::N;
using tiny::NROT;
using tiny::VOCAB;

/// The form the pack's experts carry.
enum class Form { Mxfp8, Nvfp4 };

/// How a host subject reads the pack's experts: the right ones, another expert's ones, or the codes of another form.
enum class Manner { Right, Wrong, Lazy };

/// The name of a form.
const char* form_name(Form form) { return form == Form::Mxfp8 ? "MXFP8" : "NVFP4"; }

/// The tokens the step reads: every fifth one, from the second.
constexpr int kTokens = 4;
constexpr int kTokenStep = 5;
constexpr int kTokenFirst = 2;
/// The values of one MXFP8 block, and the bytes they take: four sub-blocks of 32 values, each with a scale byte.
constexpr int kBlockValues = 128;
constexpr int kSubBlocks = 4;
constexpr int kSubBlockValues = 32;
constexpr int kBlockBytes = 132;
/// The values of one NVFP4 block, and the bytes they take: four sub-blocks of 16 values, each with a scale byte.
constexpr int kNvfp4BlockValues = 64;
constexpr int kNvfp4SubBlocks = 4;
constexpr int kNvfp4SubBlockValues = 16;
constexpr int kNvfp4BlockBytes = 36;
/// The E4M3 code: the sign, the exponent (bias seven) and the three mantissa bits.
constexpr int kE4M3ExponentShift = 3;
constexpr uint8_t kE4M3ExponentMask = 0x0F;
constexpr uint8_t kE4M3MantissaMask = 0x07;
constexpr int kE4M3MantissaSteps = 8;
constexpr uint8_t kE4M3SignMask = 0x80;
constexpr int kE4M3Bias = 7;
constexpr int kE4M3SubnormalExponent = -9;
constexpr int kE4M3NaNExponent = 15;
constexpr int kE4M3NaNMantissa = 7;
/// The UE8M0 scale byte: the exponent of a power of two, bias 127; 0xFF is the NaN.
constexpr uint8_t kUe8m0NaN = 0xFF;
constexpr int kUe8m0Bias = 127;
/// The UE4M3 scale byte: the exponent (bias seven) and the three mantissa bits; 0x7F is the NaN.
constexpr uint8_t kUe4m3NaN = 0x7F;
constexpr int kUe4m3ExponentShift = 3;
constexpr int kUe4m3ExponentMask = 0x0F;
constexpr int kUe4m3MantissaMask = 0x07;
constexpr int kUe4m3Bias = 7;
constexpr int kUe4m3SubnormalExponent = -9;
/// The E2M1 codes: the sign, then the magnitude.
constexpr int kE2m1Codes = 8;
constexpr int kE2m1Sign = 8;
constexpr int kE2m1MagnitudeMask = 7;
/// The nibbles of an NVFP4 code byte: the low one the value j of the sub-block, the high one the value j + 8.
constexpr int kNibbleMask = 0x0F;
constexpr int kNibbleShift = 4;
/// The values of the activation the experts read: thirty-two of them to a block.
constexpr int kActivationBlock = 32;
/// The largest code of a Q8_0 block.
constexpr double kQ8LargestCode = 127.0;
/// How far the session's logits may be from the reference's: the control's own distance (the NVFP4 pack through the
/// same session against the same reference with that form's decoder) is 1.9e-07, and the bound leaves the MXFP8
/// experts' own arithmetic room: the device's MXFP8 kernel rounds its own way, and the head rounds its row to int8,
/// where a value on a rounding boundary may fall either way between the device's f32 row and the reference's double
/// one. It is a thousand times smaller than the nearest fake, which is 1.0 away.
constexpr double kBound = 1e-3;
/// The base the pack's own rope keys name: the model's trained rotation.
constexpr double kRopeBase = 1e7;
/// The positions the rope table holds over the ones the run reads (the model holds its own plus eight).
constexpr int kRopeSlack = 8;
/// The exit status of a run that cannot happen: the repository's own code for a failed test.
constexpr int kNoLayout = 2;

/// The tokens the step reads: the same ones for every subject.
std::vector<int32_t> the_tokens() {
    std::vector<int32_t> tokens;
    for (int i = 0; i < kTokens; ++i) tokens.push_back((int32_t) (i * kTokenStep + kTokenFirst));
    return tokens;
}

/// The layout of a form's blobs: the widths the pack's profile names.
const basalt::kernels::cpu::NativeFmt& layout(Form form) {
    static basalt::kernels::cpu::NativeFmt mxfp8 = [] {
        basalt::kernels::cpu::NativeFmt made;
        std::string err;
        basalt::kernels::cpu::native_fmt(GGML_TYPE_MXFP8, GGML_TYPE_MXFP8, N, FF, made, err, 0.0f);
        return made;
    }();
    static basalt::kernels::cpu::NativeFmt nvfp4 = [] {
        basalt::kernels::cpu::NativeFmt made;
        std::string err;
        basalt::kernels::cpu::native_fmt(GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, N, FF, made, err, 0.0f);
        return made;
    }();
    return form == Form::Mxfp8 ? mxfp8 : nvfp4;
}

/// The value of an E4M3 code: the sign, the exponent (bias seven) and the three mantissa bits.
double e4m3_of(uint8_t code) {
    const int exponent = (code >> kE4M3ExponentShift) & kE4M3ExponentMask;
    const int mantissa = code & kE4M3MantissaMask;
    if (exponent == kE4M3NaNExponent && mantissa == kE4M3NaNMantissa) return 0.0;
    const double value = exponent == 0 ? std::ldexp((double) mantissa, kE4M3SubnormalExponent)
                                       : std::ldexp(1.0 + (double) mantissa / kE4M3MantissaSteps, exponent - kE4M3Bias);
    return (code & kE4M3SignMask) ? -value : value;
}

/// The value of a UE8M0 scale byte: 2^(d - 127).
double ue8m0_of(uint8_t code) { return code == kUe8m0NaN ? 0.0 : std::ldexp(1.0, (int) code - kUe8m0Bias); }

/// The value of a UE4M3 scale byte: the exponent (bias seven) and the three mantissa bits. The engine's table holds
/// the E2M1 codes doubled and this scale halved, so the value of a code is the magnitude times this scale.
double ue4m3_of(uint8_t code) {
    code &= 0x7F;
    if (code == 0 || code == kUe4m3NaN) return 0.0;
    const int exponent = (code >> kUe4m3ExponentShift) & kUe4m3ExponentMask;
    const int mantissa = code & kUe4m3MantissaMask;
    return exponent == 0 ? std::ldexp((double) mantissa, kUe4m3SubnormalExponent)
                          : std::ldexp(1.0 + (double) mantissa / 8.0, exponent - kUe4m3Bias);
}

/// The value of an E2M1 code: the sign, then the magnitude.
double e2m1_of(uint8_t code) {
    static const double kMagnitudes[kE2m1Codes] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double magnitude = kMagnitudes[code & kE2m1MagnitudeMask];
    return (code & kE2m1Sign) ? -magnitude : magnitude;
}

/// The 128 values of an MXFP8 block: four sub-blocks of 32, each with a UE8M0 scale and 32 E4M3 codes.
void decode_mxfp8_block(const uint8_t* block, double* out) {
    for (int s = 0; s < kSubBlocks; ++s) {
        const double scale = ue8m0_of(block[s]);
        for (int j = 0; j < kSubBlockValues; ++j) {
            out[kSubBlockValues * s + j] = e4m3_of(block[kSubBlocks + kSubBlockValues * s + j]) * scale;
        }
    }
}

/// The 64 values of an NVFP4 block: four sub-blocks of 16, each with a UE4M3 scale and 16 E2M1 codes (the low nibble
/// the value j of the sub-block, the high nibble the value j + 8).
void decode_nvfp4_block(const uint8_t* block, double* out) {
    for (int s = 0; s < kNvfp4SubBlocks; ++s) {
        const double scale = ue4m3_of(block[s]);
        for (int j = 0; j < kNvfp4SubBlockValues / 2; ++j) {
            const uint8_t byte = block[kNvfp4SubBlocks + kNvfp4SubBlockValues / 2 * s + j];
            out[kNvfp4SubBlockValues * s + j] = e2m1_of(byte & kNibbleMask) * scale;
            out[kNvfp4SubBlockValues * s + j + kNvfp4SubBlockValues / 2] =
                e2m1_of(byte >> kNibbleShift) * scale;
        }
    }
}

/// A row of a blob, decoded by the test itself: the values in whole blocks.
void decode_row(const uint8_t* row, int n_in, double* out, Form form) {
    if (form == Form::Mxfp8) {
        for (int block = 0; block < n_in / kBlockValues; ++block) {
            decode_mxfp8_block(row + (size_t) block * kBlockBytes, out + (size_t) block * kBlockValues);
        }
        return;
    }
    for (int block = 0; block < n_in / kNvfp4BlockValues; ++block) {
        decode_nvfp4_block(row + (size_t) block * kNvfp4BlockBytes, out + (size_t) block * kNvfp4BlockValues);
    }
}

/// The activation the experts read: the engine's Q8_0 rule restated (ggml's quantize_row_q8_0), per thirty-two values
/// the largest one's a hundred and twenty-seventh. The codes come from that scale, the value the engine stores is its
/// half, and every code is the nearest one.
std::vector<double> q8_0_row(const std::vector<double>& x) {
    std::vector<double> out(x.size(), 0.0);
    for (size_t g = 0; g * kActivationBlock < x.size(); ++g) {
        double largest = 0.0;
        for (int i = 0; i < kActivationBlock; ++i) {
            largest = std::max(largest, std::fabs(x[g * kActivationBlock + (size_t) i]));
        }
        const float scale = (float) (largest / kQ8LargestCode);
        const float id = scale != 0.0f ? 1.0f / scale : 0.0f;
        const float stored = vkt::from_half(vkt::to_half(scale));
        for (int i = 0; i < kActivationBlock; ++i) {
            const double value = (double) ((float) x[g * kActivationBlock + (size_t) i] * id);
            const double code = std::max(-kQ8LargestCode, std::min(kQ8LargestCode, std::round(value)));
            out[g * kActivationBlock + (size_t) i] = code * (double) stored;
        }
    }
    return out;
}

/// The scales of a blob: the NVFP4 tail carries the gate's, the up's and the down's; the other forms carry none.
struct Scales {
    double gate = 1.0, up = 1.0, down = 1.0;
};

/// The scales of a blob's tail.
Scales tail_scales(const std::vector<uint8_t>& blob, const basalt::kernels::cpu::NativeFmt& f) {
    Scales s;
    if (f.tail == 0 || blob.size() < f.tail) return s;
    float tail[4] = {1.0f, 1.0f, 1.0f, 0.0f};
    std::memcpy(tail, blob.data() + blob.size() - f.tail, sizeof tail);
    s.gate = (double) tail[0];
    s.up = (double) tail[1];
    s.down = (double) tail[2];
    return s;
}

/// The dot of two rows.
double dot_of(const std::vector<double>& a, const std::vector<double>& b) {
    double sum = 0.0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) sum += a[i] * b[i];
    return sum;
}

/// One expert's rows: the gate and the up rows against the activation, the SwiGLU of the two, then the down row
/// against it. The blob is the test's own: it decodes it, it scales it and it rounds the activation.
std::vector<double> expert_rows(const std::vector<uint8_t>& blob, Form form, const std::vector<double>& x) {
    const basalt::kernels::cpu::NativeFmt& f = layout(form);
    const Scales scales = tail_scales(blob, f);
    const std::vector<double> qx = q8_0_row(x);
    std::vector<double> values((size_t) f.n_embd, 0.0), down((size_t) f.n_ff, 0.0);
    std::vector<double> h((size_t) f.n_ff, 0.0);
    for (int j = 0; j < f.n_ff; ++j) {
        decode_row(blob.data() + (size_t) j * f.gu_row, (int) f.n_embd, values.data(), form);
        const double gate = dot_of(values, qx) * scales.gate;
        decode_row(blob.data() + f.up_off + (size_t) j * f.up_row, (int) f.n_embd, values.data(), form);
        const double up = dot_of(values, qx) * scales.up;
        h[(size_t) j] = gate / (1.0 + std::exp(-gate)) * up;
    }
    const std::vector<double> qh = q8_0_row(h);
    std::vector<double> out((size_t) f.n_embd, 0.0);
    for (int i = 0; i < f.n_embd; ++i) {
        decode_row(blob.data() + f.down_off + (size_t) i * f.d_row, (int) f.n_ff, down.data(), form);
        out[(size_t) i] = dot_of(down, qh) * scales.down;
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------------------- the reference

/// The whole small model on the host, in double: the reference, and the fakes that read the experts in another manner.
class HostModel {
public:
    HostModel(const tiny::Weights& weights, Form form, Manner manner)
        : weights_(weights), form_(form), manner_(manner) {}

    /// The logits of the tokens: the whole model, one token at a time.
    bool logits(const std::string& pack_path, const std::vector<int32_t>& tokens, std::vector<double>& out, std::string& why);

private:
    /// The rows of the experts the router took, of one layer.
    std::vector<float> routed_rows(int layer, const std::vector<float>& x, const std::vector<int>& ids);
    /// The form this model reads the blobs in: the lazy one reads the codes of the form beside it.
    Form read_form() const {
        if (manner_ != Manner::Lazy) return form_;
        return form_ == Form::Mxfp8 ? Form::Nvfp4 : Form::Mxfp8;
    }

    const tiny::Weights& weights_;
    Form form_;
    Manner manner_;
};

/// The rows of the experts the router took: the routed expert's own blob, or another one's (the wrong fake).
std::vector<float> HostModel::routed_rows(int layer, const std::vector<float>& x, const std::vector<int>& ids) {
    std::vector<float> out((size_t) ids.size() * (size_t) N, 0.0f);
    const std::vector<double> xd(x.begin(), x.end());
    for (size_t j = 0; j < ids.size(); ++j) {
        const int expert = manner_ == Manner::Wrong ? (ids[j] + 1) % E : ids[j];
        const std::vector<uint8_t>& blob = weights_.layer[(size_t) layer].blobs[(size_t) expert];
        const std::vector<double> rows = expert_rows(blob, read_form(), xd);
        for (int i = 0; i < N; ++i) out[j * (size_t) N + (size_t) i] = (float) rows[(size_t) i];
    }
    return out;
}

/// The logits of the tokens: the whole model on the host, in double, with the experts the test decodes itself.
bool HostModel::logits(const std::string& pack_path, const std::vector<int32_t>& tokens, std::vector<double>& out,
                        std::string& why) {
    // the rotation the model resolves from the pack's own keys: the trained angles, the base the pack names
    basalt::kernels::RopeScaling scaling;
    scaling.freq_base = kRopeBase;
    const std::vector<float> rope = basalt::backend::build_rope_table(scaling, NROT, (int) tokens.size() + kRopeSlack);
    // the n-gram rows of the tokens: the engine's hash over the pack's own table
    off::Pack pack;
    if (!off::read_pack(pack_path, modelpack::kProfile, pack, why)) return false;
    off::PleRows ple;
    off::PleRowsOptions options;
    options.mode = off::PleIo::Auto;
    if (!ple.open(pack, options, why)) return false;
    std::vector<int32_t> prev((size_t) tokens.size() * 2, off::kPleNullToken);
    for (size_t i = 0; i < tokens.size(); ++i) {
        prev[i * 2] = i >= 2 ? tokens[i - 2] : off::kPleNullToken;
        prev[i * 2 + 1] = i >= 1 ? tokens[i - 1] : off::kPleNullToken;
    }
    std::vector<float> rows((size_t) tokens.size() * (size_t) N, 0.0f);
    if (!ple.embed(tokens.data(), prev.data(), (int) tokens.size(), pack.ple_consts, rows.data(), why)) return false;
    // the model, one token at a time
    tiny::RefModel model(weights_, rope);
    model.experts = [this](int layer, const std::vector<float>& x, const std::vector<int>& ids) {
        return routed_rows(layer, x, ids);
    };
    out.clear();
    for (size_t t = 0; t < tokens.size(); ++t) {
        const std::vector<float> emb16(rows.begin() + (ptrdiff_t) t * N, rows.begin() + (ptrdiff_t) (t + 1) * N);
        out = tiny::forward_ref(model, tokens[t], (int) t, emb16, nullptr);
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------- the subjects

/// What the check asks of a subject: a start that opens a pack, and one step of it.
struct Subject {
    virtual ~Subject() = default;
    const char* name = "a subject";
    /// The start that opens the pack. False with the reason when the start refuses it.
    virtual bool start(const std::string& pack, std::string& why) = 0;
    /// One step of the pack: the logits it answers with. False with the reason when the step fails.
    virtual bool step(const std::vector<int32_t>& tokens, std::vector<float>& logits, std::string& why) = 0;
};

/// The program as it is: the program's own start of the pack, and the session's own step.
class ProgramSubject final : public Subject {
public:
    ProgramSubject() { name = "the program as it is"; }

    bool start(const std::string& pack, std::string& why) override {
        if (redsupport::injected_failure(why)) return false;   // a start that failed for another reason
        md::OpModelRequest request;
        request.path = pack;
        return redsupport::start_one(request, started, why);
    }

    bool step(const std::vector<int32_t>& tokens, std::vector<float>& logits, std::string& why) override {
        if (!started || started->sessions.empty()) {
            why = "the program did not start with that pack";
            return false;
        }
        logits.assign((size_t) VOCAB, 0.0f);
        md::DecodeRequest window;
        window.tokens = tokens.data();
        window.n_tokens = (int) tokens.size();
        window.logits = logits.data();
        const md::Result result = started->sessions[0]->decode_window(window);
        if (!result.ok()) {
            why = result.message;
            return false;
        }
        return true;
    }

private:
    std::unique_ptr<md::Started> started;
};

/// A host subject: the whole small model on the host, with the experts read in its own manner.
class HostSubject final : public Subject {
public:
    HostSubject(const tiny::Weights& weights, Form form, Manner manner) : model_(weights, form, manner) {
        name = "a host subject";
    }

    bool start(const std::string& pack, std::string& why) override {
        path = pack;
        (void) why;
        return true;
    }

    bool step(const std::vector<int32_t>& tokens, std::vector<float>& logits, std::string& why) override {
        std::vector<double> want;
        if (!model_.logits(path, tokens, want, why)) return false;
        logits.assign(want.begin(), want.end());
        return true;
    }

private:
    HostModel model_;
    std::string path;
};

// ---------------------------------------------------------------------------------------------------------------- the check

/// The check: the pack with the experts of that form opens, and the subject's logits are the reference's.
bool check(Subject& subject, const std::string& pack, const tiny::Weights& weights, Form form, double bound) {
    std::string why;
    if (!subject.start(pack, why)) {
        redsupport::report({"form-refused", "this pack is refused"},
                           std::string(subject.name) + " does not open a pack whose experts are " + form_name(form) + ": " + why);
        return false;
    }
    std::vector<float> got;
    if (!subject.step(the_tokens(), got, why)) {
        std::printf("RED not-supported: %s does not read a step of the %s experts: %s\n", subject.name, form_name(form),
                    why.c_str());
        return false;
    }
    HostModel reference(weights, form, Manner::Right);
    std::vector<double> want;
    if (!reference.logits(pack, the_tokens(), want, why)) {
        std::printf("FAIL: the reference: %s\n", why.c_str());
        return false;
    }
    if (got.size() != want.size() || got.empty()) {
        std::printf("RED wrong-value: %s answers with %d logits, the reference has %d\n", subject.name, (int) got.size(),
                    (int) want.size());
        return false;
    }
    for (float value : got) {
        if (!std::isfinite(value)) {
            std::printf("RED wrong-value: %s answers with a number that is not finite\n", subject.name);
            return false;
        }
    }
    const std::vector<float> want_float(want.begin(), want.end());
    const double distance = redsupport::distance_of(got, want_float);
    if (distance > bound) {
        std::printf("RED wrong-value: %s answers %g away from the reference, the bound is %g\n", subject.name, distance,
                    bound);
        return false;
    }
    std::printf("ok: %s reads the %s experts, the logits %g away from the reference\n", subject.name, form_name(form),
                distance);
    return true;
}

/// The pack whose experts are MXFP8, and the weights it was written from.
struct Pack {
    tiny::Weights weights;
    std::string path;
};

/// The two packs the check knows: the MXFP8 one, and the NVFP4 one the control reads.
void the_packs(synth::TempDir& dir, Pack& mxfp8, Pack& nvfp4) {
    basalt::kernels::cpu::NativeFmt mxfp8_fmt, nvfp4_fmt;
    std::string err;
    if (!basalt::kernels::cpu::native_fmt(GGML_TYPE_MXFP8, GGML_TYPE_MXFP8, N, FF, mxfp8_fmt, err, 0.0f) ||
        !basalt::kernels::cpu::native_fmt(GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, N, FF, nvfp4_fmt, err, 0.0f)) {
        std::printf("FAIL: the layout: %s\n", err.c_str());
        std::exit(kNoLayout);
    }
    mxfp8.weights = tiny::make_weights([&](uint32_t seed) { return mxfp8::make_blob(mxfp8_fmt, seed); }, true);
    for (int l = 0; l < LAYERS; ++l)
        for (int e = 0; e < E; ++e) mxfp8.weights.expert_types.push_back(GGML_TYPE_MXFP8);
    mxfp8.path = modelpack::write_model(dir.path, mxfp8.weights, mxfp8_fmt, modelpack::Faults{}, "mxfp8.basalt");
    nvfp4.weights = modelpack::weights_for(nvfp4_fmt, false);
    nvfp4.path = modelpack::write_model(dir.path, nvfp4.weights, nvfp4_fmt, modelpack::Faults{}, "nvfp4.basalt");
}

}  // namespace

int main(int argc, char** argv) {
    const std::string subject = argc > 1 ? argv[1] : "--subject=real";
    synth::TempDir dir;
    Pack mxfp8, nvfp4;
    the_packs(dir, mxfp8, nvfp4);
    if (subject == "--subject=right") {
        HostSubject host(mxfp8.weights, Form::Mxfp8, Manner::Right);
        return check(host, mxfp8.path, mxfp8.weights, Form::Mxfp8, kBound) ? 0 : 1;
    }
    if (subject == "--subject=wrong") {
        HostSubject host(mxfp8.weights, Form::Mxfp8, Manner::Wrong);
        return check(host, mxfp8.path, mxfp8.weights, Form::Mxfp8, kBound) ? 0 : 1;
    }
    if (subject == "--subject=lazy") {
        HostSubject host(mxfp8.weights, Form::Mxfp8, Manner::Lazy);
        return check(host, mxfp8.path, mxfp8.weights, Form::Mxfp8, kBound) ? 0 : 1;
    }
    if (subject == "--subject=control") {
        ProgramSubject program;
        return check(program, nvfp4.path, nvfp4.weights, Form::Nvfp4, kBound) ? 0 : 1;
    }
    ProgramSubject program;
    return check(program, mxfp8.path, mxfp8.weights, Form::Mxfp8, kBound) ? 0 : 1;
}
