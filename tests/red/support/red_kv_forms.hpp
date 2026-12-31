// tests/red/support/red_kv_forms.hpp - what the cache form red tests share: the form, the program that starts the
// small pack with it, the fakes that hold the cells in a form's bytes, and the check.
//
// WHAT IT CHECKS.  The model's own --kv list holds the form, so a start on another backend must run the cache in that
// form: in the bytes the form needs, and with logits that are the fp16 ones up to a bound but not the same numbers.
//
// THE SUBJECT.  An interface the check drives, so the program and the fakes answer the same calls. The program as it is
// is the program's own start (src/model/op_start.cpp) of the small pack, with the cache form the check asks for. The
// setting is asked of the program's own code first (the backend's own parser,
// include/basalt/models/qwen4a3b/op_options.hpp: parse_kv), so the refusal is the program's words and comes before the
// pack is read. The check fails with the code form-refused.
//
// THE BYTES OF A FORM.  A form holds the keys and the values of a position, and each side in its own form: the bytes
// are the codes and the scales that form needs. fp16 is two bytes a value. int8 is a byte a value and an f16 scale per
// sixty-four values (8.25 bits a value). nvfp4 is E2M1 codes (four bits a value) with an E4M3 scale (a byte) per sixteen
// values (4.5 bits a value). k8v4 keeps the keys int8 and holds the values in Q4_0 (four bits a value with an f16 scale
// per thirty-two values, 4.5 bits a value). k8v5 holds the keys in Q8_0 (eight bits a value with an f16 scale per
// thirty-two values, 8.5 bits a value) and the values in Q5_1 (five bits a value with an f16 scale and an f16 least
// value per thirty-two values, 6 bits a value).
//
// THE FAKES.  Small honest implementations on the host, not tables of the expected answers: the right one holds the
// cells in the form's bytes, the wrong one holds them in another form's bytes, and the lazy one takes the form and
// stores fp16.
//
// THE CONTROL.  The neighbouring form that works today: int8. The int8 cache holds a byte a value and an f16 scale per
// sixty-four values, so it holds 8.25/16 = 0.515625 of what fp16 holds; and a value is within a two hundred and
// fifty-fourth of the block's largest, so the logits are within that share a layer of the small model of their own size.
#pragma once

#include "basalt/core/conversation_cache.hpp"
#include "red_code.hpp"
#include "red_measure.hpp"
#include "red_start.hpp"
#include "ref_helpers.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace redsupport {

/// One side of the cache (the keys or the values): the form it is held in and what that form costs.
struct KvSide {
    const char* name = "fp16";  ///< the form the side is held in
    double bits = 16.0;         ///< the bits a value takes, the scale of its block included
};

/// A cache form: the two sides it holds and what the form costs and answers.
struct KvForm {
    const char* name = "fp16";  ///< the form's name, as --kv names it
    KvSide keys;                ///< the form the keys are held in
    KvSide values;              ///< the form the values are held in
    double share = 1.0;         ///< the share of the bytes it holds against fp16
    double bound = 0.0;         ///< how far its logits may be from the fp16 ones
};

/// The form beside the one the check runs: fp16, the form every form is measured against.
inline KvForm kv_fp16() {
    KvForm form;
    form.name = "fp16";
    form.keys = {"fp16", 16.0};
    form.values = {"fp16", 16.0};
    form.share = 1.0;
    form.bound = 0.0;
    return form;
}

/// The form the control runs: int8, the form the backend runs today.
inline KvForm kv_int8() {
    KvForm form;
    form.name = "int8";
    form.keys = {"int8", 8.25};
    form.values = {"int8", 8.25};
    form.share = 8.25 / 16.0;
    form.bound = 4.0 / 254.0;
    return form;
}

/// The nvfp4 form: E2M1 codes with an E4M3 scale per sixteen values, on both sides.
inline KvForm kv_nvfp4() {
    KvForm form;
    form.name = "nvfp4";
    form.keys = {"nvfp4", 4.5};
    form.values = {"nvfp4", 4.5};
    form.share = 4.5 / 16.0;
    form.bound = 0.35;
    return form;
}

/// The k8v4 form: the keys stay int8 and the values are held in Q4_0.
inline KvForm kv_k8v4() {
    KvForm form;
    form.name = "k8v4";
    form.keys = {"int8", 8.25};
    form.values = {"q4_0", 4.5};
    form.share = (8.25 + 4.5) / 32.0;
    form.bound = 0.1;
    return form;
}

/// The k8v5 form: the keys are held in Q8_0 and the values in Q5_1, both turned.
inline KvForm kv_k8v5() {
    KvForm form;
    form.name = "k8v5";
    form.keys = {"q8_0", 8.5};
    form.values = {"q5_1", 6.0};
    form.share = (8.5 + 6.0) / 32.0;
    form.bound = 0.06;
    return form;
}

/// The width of a cached row: the keys and the values of one position.
inline constexpr int kKvWidth = 64;
/// The width of the logits.
inline constexpr int kKvVocab = 16;
/// The tokens the check reads: a window the small model runs in one pass.
inline constexpr int kKvTokens = 16;
/// The values of one block of a form: the scale is per block of them.
inline constexpr int kKvBlock = 16;
/// The E2M1 codes: the sign, then the magnitude (0, 0.5, 1, 1.5, 2, 3, 4 and 6).
inline constexpr int kKvCodeCount = 8;
/// The sign bit of a code.
inline constexpr int kKvCodeSign = 8;
/// The largest magnitude a code holds: the scale of a block is its largest over this.
inline constexpr double kKvLargestCode = 6.0;
/// The E4M3 codes: the engine reads them all, and the scale of a block is one of them.
inline constexpr int kKvAllCodes = 256;
/// The values that share a scale in the int8 form, and in the forms made of ggml's blocks (Q4_0, Q8_0 and Q5_1).
inline constexpr size_t kKvInt8Block = 64;
inline constexpr size_t kKvGgmlBlock = 32;
/// The largest code of a signed byte.
inline constexpr double kKvByteCodes = 127.0;
/// The codes of Q4_0: sixteen, the zero at the ninth, so the value of the largest magnitude is the lowest code.
inline constexpr double kKvQ4Zero = 8.0;
inline constexpr double kKvQ4Codes = 15.0;
/// The codes of Q5_1: thirty-two from the block's least value to its largest.
inline constexpr double kKvQ5Codes = 31.0;
/// The host model's own row: the amplitude of its values and the rate they turn at.
inline constexpr double kKvRowAmplitude = 0.5;
inline constexpr double kKvRowScale = 7.0 / 10.0;
/// The head's rows: the weight of a value and the rate they turn at.
inline constexpr double kKvHeadWeight = 0.05;
inline constexpr double kKvHeadScale = 0.31;
/// How far the share of the bytes may be from the form's own figure.
inline constexpr double kKvShareTolerance = 1e-6;

/// The tokens the check reads: the same ones for every form.
inline std::vector<int32_t> kv_tokens() {
    std::vector<int32_t> tokens;
    for (int i = 0; i < kKvTokens; ++i) tokens.push_back((int32_t) (i * 7 + 3));
    return tokens;
}

/// What the check asks of a subject: a start with a cache form, the cache it holds and the logits it answers with.
struct KvCache {
    virtual ~KvCache() = default;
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

// ---------------------------------------------------------------------------------------------------------------- the program as it is

/// The program's own start of the small pack, with the cache form the check asks for.
class ProgramKvCache final : public KvCache {
public:
    ProgramKvCache() { name = "the program as it is"; }

    bool start(const std::string& form, std::string& why) override {
        if (injected_failure(why)) return false;   // a start that failed for another reason
        // the setting first, in the program's own words: the backend's own parser refuses the form before the pack is read
        bool int8 = false;
        if (!basalt::models::qwen4a3b::parse_kv(form, int8, why)) return false;
        dir = std::make_unique<synth::TempDir>();
        basalt::model::OpModelRequest request;
        request.path = tiny::write_small_model(dir->path);
        request.kv = form;
        return start_one(request, started, why);
    }

    bool read(const std::vector<int32_t>& tokens, std::string& why) override {
        if (!started || started->sessions.empty()) {
            why = "the program did not start with that form";
            return false;
        }
        values.assign((size_t) tiny::VOCAB, 0.0f);
        basalt::model::DecodeRequest window;
        window.tokens = tokens.data();
        window.n_tokens = (int) tokens.size();
        window.logits = values.data();
        const basalt::model::Result result = started->sessions[0]->decode_window(window);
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
        if (!started->sessions[0]->save_cells(images, kKvTokens).ok()) return 0;
        size_t total = 0;
        for (const basalt::core::ConversationKv& image : images) {
            total += image.k.size() + image.v.size() + image.k_scale.size() + image.v_scale.size();
        }
        return total;
    }

    std::unique_ptr<synth::TempDir> dir;
    std::unique_ptr<basalt::model::Started> started;
    size_t bytes = 0;
    std::vector<float> values;
};

// ---------------------------------------------------------------------------------------------------------------- the fakes

/// A host model with a cache: it holds the keys and the values of the positions read, in the form it was given.
class HostKvCache final : public KvCache {
public:
    /// The right fake holds the cells in the form's bytes; the wrong one in another form's bytes (int8, a byte a
    /// value); the lazy one takes the form and stores fp16.
    enum class Manner { Right, Wrong, Lazy };

    HostKvCache(Manner manner, const KvForm& form) : manner_(manner), form_(form) { name = "a host subject"; }

    bool start(const std::string& wanted, std::string& why) override {
        if (wanted != form_.name && wanted != kv_fp16().name && wanted != kv_int8().name) {
            why = "no such form";
            return false;
        }
        form = wanted;
        // the sides the subject holds: the form it was asked for, and what the manner does with it
        if (wanted == form_.name && manner_ == Manner::Wrong) {
            keys_side = kv_int8().keys;
            values_side = kv_int8().values;
        } else if (wanted == form_.name && manner_ == Manner::Lazy) {
            keys_side = kv_fp16().keys;
            values_side = kv_fp16().values;
        } else if (wanted == kv_int8().name) {
            keys_side = kv_int8().keys;
            values_side = kv_int8().values;
        } else if (wanted == kv_fp16().name) {
            keys_side = kv_fp16().keys;
            values_side = kv_fp16().values;
        } else {
            keys_side = form_.keys;
            values_side = form_.values;
        }
        held_keys.clear();
        held_values.clear();
        return true;
    }

    bool read(const std::vector<int32_t>& tokens, std::string& why) override {
        (void) why;
        held_keys.clear();
        held_values.clear();
        for (int32_t token : tokens) {
            const std::vector<float> row = value_of(token);
            held_keys.push_back(quantize(row, keys_side));
            held_values.push_back(quantize(row, values_side));
        }
        return true;
    }

    size_t device_bytes() const override {
        const size_t positions = held_keys.size();
        return positions * (side_bytes(keys_side) + side_bytes(values_side));
    }

    std::vector<float> logits() const override { return logits_of(held_values); }

private:
    /// The bytes one position's side holds: the codes of the values and the scales of the blocks they sit in.
    static size_t side_bytes(const KvSide& side) {
        return (size_t) ((double) kKvWidth * side.bits / 8.0);
    }

    /// The value a position holds: the token's own row, scaled by the position.
    std::vector<float> value_of(int32_t token) {
        std::vector<float> row((size_t) kKvWidth);
        for (int i = 0; i < kKvWidth; ++i) {
            row[(size_t) i] = (float) (1.0 + kKvRowAmplitude * std::sin(kKvRowScale * (double) (token + 1) * (double) (i + 1)));
        }
        return row;
    }

    /// The row in the side's codes: what the side's format gives back for each value.
    static std::vector<float> quantize(const std::vector<float>& row, const KvSide& side) {
        const std::string form = side.name;
        if (form == "fp16") return row;
        if (form == "nvfp4") return to_e2m1(row);
        std::vector<float> out = row;
        const size_t block = form == "int8" ? kKvInt8Block : kKvGgmlBlock;
        for (size_t first = 0; first < out.size(); first += block) {
            if (form == "q4_0") hold_q4(&out[first], block);
            else if (form == "q5_1") hold_q5(&out[first], block);
            else hold_bytes(&out[first], block);
        }
        return out;
    }

    /// A block in signed bytes with one scale: the int8 form's sixty-four values, or a Q8_0 block's thirty-two.
    static void hold_bytes(float* v, size_t n) {
        double largest = 0.0;
        for (size_t i = 0; i < n; ++i) largest = std::max(largest, std::fabs((double) v[i]));
        if (largest == 0.0) return;
        const double scale = largest / kKvByteCodes;
        for (size_t i = 0; i < n; ++i) v[i] = (float) (std::round((double) v[i] / scale) * scale);
    }

    /// A Q4_0 block: the scale is the value of the largest magnitude, with its sign, over the lowest code.
    static void hold_q4(float* v, size_t n) {
        double peak = 0.0;
        for (size_t i = 0; i < n; ++i)
            if (std::fabs((double) v[i]) > std::fabs(peak)) peak = (double) v[i];
        if (peak == 0.0) return;
        const double scale = peak / -kKvQ4Zero;
        for (size_t i = 0; i < n; ++i) {
            const double code = std::clamp(std::floor((double) v[i] / scale + kKvQ4Zero + 0.5), 0.0, kKvQ4Codes);
            v[i] = (float) ((code - kKvQ4Zero) * scale);
        }
    }

    /// A Q5_1 block: the least value and a scale, and the codes count up from the least value.
    static void hold_q5(float* v, size_t n) {
        const double least = (double) *std::min_element(v, v + n), most = (double) *std::max_element(v, v + n);
        if (most == least) return;
        const double scale = (most - least) / kKvQ5Codes;
        for (size_t i = 0; i < n; ++i) v[i] = (float) (least + std::round(((double) v[i] - least) / scale) * scale);
    }

    /// The row in the E2M1 codes: a scale (an E4M3 code) per block of sixteen and four bits a value.
    static std::vector<float> to_e2m1(const std::vector<float>& row) {
        std::vector<float> out((size_t) kKvWidth);
        for (size_t block = 0; block < row.size() / kKvBlock; ++block) {
            double largest = 0.0;
            for (int i = 0; i < kKvBlock; ++i)
                largest = std::max(largest, std::fabs((double) row[block * kKvBlock + (size_t) i]));
            const double scale = largest / kKvLargestCode;
            const double kept = (double) reftest::e4m3_ref(scale_code(scale));
            for (int i = 0; i < kKvBlock; ++i) {
                const double value = (double) row[block * kKvBlock + (size_t) i];
                const int code = code_of(value / (kept > 0.0 ? kept : scale));
                out[block * kKvBlock + (size_t) i] = (float) (value_of_code(code) * kept);
            }
        }
        return out;
    }

    /// The E2M1 code of a value: the nearest of the eight magnitudes.
    static int code_of(double value) {
        const double magnitude = std::fabs(value);
        int best = 0;
        double error = 1e30;
        for (int code = 0; code < kKvCodeCount; ++code) {
            const double away = std::fabs(magnitude - value_of_code(code));
            if (away < error) {
                error = away;
                best = code;
            }
        }
        return best | (value < 0.0 ? kKvCodeSign : 0);
    }

    /// The value of an E2M1 code: the sign, then the magnitude.
    static double value_of_code(int code) {
        static const double kMagnitudes[kKvCodeCount] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
        const double magnitude = kMagnitudes[code & 7];
        return (code & kKvCodeSign) ? -magnitude : magnitude;
    }

    /// The E4M3 code of a scale: the nearest of the codes the engine reads.
    static uint8_t scale_code(double value) {
        int best = 0;
        double error = 1e30;
        for (int code = 0; code < kKvAllCodes; ++code) {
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
        std::vector<float> out((size_t) kKvVocab, 0.0f);
        if (held.empty()) return out;
        for (int j = 0; j < kKvVocab; ++j) {
            double sum = 0.0;
            for (const std::vector<float>& row : held) {
                for (int i = 0; i < kKvWidth; ++i) {
                    const double weight = kKvHeadWeight * std::cos(kKvHeadScale * (double) (j + 1) * (double) (i + 1));
                    sum += weight * (double) row[(size_t) i];
                }
            }
            out[(size_t) j] = (float) (sum / (double) held.size());
        }
        return out;
    }

    Manner manner_;
    std::string form;
    KvForm form_;
    KvSide keys_side;
    KvSide values_side;
    std::vector<std::vector<float>> held_keys;
    std::vector<std::vector<float>> held_values;
};

// ---------------------------------------------------------------------------------------------------------------- the check

/// The check: the form the model declares is run, in the bytes the form needs, and the logits are the fp16 ones up to a
/// bound but not the same numbers.
inline bool kv_check(KvCache& subject, const KvForm& form) {
    const KvForm beside = kv_fp16();
    std::string why;
    if (!subject.start(form.name, why)) {
        report({"form-refused", std::string("--kv ") + form.name},
               std::string(subject.name) + " refuses the " + form.name + " cache form by name: " + why);
        return false;
    }
    if (!subject.read(kv_tokens(), why)) {
        std::printf("RED wrong-value: %s does not read into the %s cache: %s\n", subject.name, form.name, why.c_str());
        return false;
    }
    const size_t form_bytes = subject.device_bytes();
    const std::vector<float> form_logits = subject.logits();
    if (!subject.start(beside.name, why)) {
        report({"form-refused", std::string("--kv ") + beside.name},
               std::string(subject.name) + " refuses the " + beside.name + " cache form by name: " + why);
        return false;
    }
    if (!subject.read(kv_tokens(), why)) {
        std::printf("RED wrong-value: %s does not read into the %s cache: %s\n", subject.name, beside.name, why.c_str());
        return false;
    }
    const size_t beside_bytes = subject.device_bytes();
    const std::vector<float> beside_logits = subject.logits();
    if (beside_bytes == 0) {
        std::printf("RED wrong-value: %s holds no cache to compare with\n", subject.name);
        return false;
    }
    const double share = (double) form_bytes / (double) beside_bytes;
    if (std::fabs(share - form.share) > kKvShareTolerance) {
        std::printf("RED wrong-value: %s holds the %s cache in %g of the bytes of %s, the form needs %g\n", subject.name,
                    form.name, share, beside.name, form.share);
        return false;
    }
    if (form_logits == beside_logits) {
        std::printf("RED wrong-value: %s answers with the %s logits, bit for bit: the cache holds nothing of the form\n",
                    subject.name, beside.name);
        return false;
    }
    for (size_t i = 0; i < form_logits.size(); ++i) {
        if (!std::isfinite((double) form_logits[i])) {
            std::printf("RED wrong-value: %s answers with a number that is not finite\n", subject.name);
            return false;
        }
    }
    const double distance = distance_of(form_logits, beside_logits);
    if (distance > form.bound) {
        std::printf("RED wrong-value: %s answers %g away from the %s logits, the bound is %g\n", subject.name, distance,
                    beside.name, form.bound);
        return false;
    }
    std::printf("ok: %s runs the %s cache in %g of the bytes of %s, the logits %g away\n", subject.name, form.name, share,
                beside.name, distance);
    return true;
}

/// The whole check of one form: the five subjects the runner runs.
inline int kv_main(const KvForm& form, int argc, char** argv) {
    const std::string subject = argc > 1 ? argv[1] : "--subject=real";
    if (subject == "--subject=right") {
        HostKvCache host(HostKvCache::Manner::Right, form);
        return kv_check(host, form) ? 0 : 1;
    }
    if (subject == "--subject=wrong") {
        HostKvCache host(HostKvCache::Manner::Wrong, form);
        return kv_check(host, form) ? 0 : 1;
    }
    if (subject == "--subject=lazy") {
        HostKvCache host(HostKvCache::Manner::Lazy, form);
        return kv_check(host, form) ? 0 : 1;
    }
    if (subject == "--subject=control") {
        ProgramKvCache program;
        return kv_check(program, kv_int8()) ? 0 : 1;
    }
    ProgramKvCache program;
    return kv_check(program, form) ? 0 : 1;
}

}  // namespace redsupport
