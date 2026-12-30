// tests/red/support/red_code.hpp - the code a red test reports: the refusal it stands for, and nothing else.
//
// A start that fails for another reason (the device lost, no memory, a broken pack) is not the refusal the entry
// stands for. The helper prints the code of the entry only for that refusal, which it knows by the program's own
// words (the flag's name, the form's name, the limit the program says) or by the outcome's kind (a start that
// refused the request). Every other failure prints "RED unexpected: " and its text, so the runner refuses the entry
// instead of taking it for the red the entry stands for.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <string>

namespace redsupport {

/// The refusal an entry stands for: the code the entry records, and the word that names the refusal in the
/// program's own words.
struct Refusal {
    std::string code;   ///< the code the entry records (flag-refused, form-refused, op-absent)
    std::string word;   ///< the word the program's own words carry
};

/// The outcome's kind: a start that refused the request (the refusal the entry stands for), or another failure.
enum class Outcome { Refused, Other };

/// Whether the text carries the word: the failure is the refusal the entry stands for.
inline bool names(const std::string& text, const std::string& word) {
    return !word.empty() && text.find(word) != std::string::npos;
}

/// Whether the failure is the refusal the entry stands for: the program's own words name it, or the outcome's kind
/// is the one the entry stands for.
inline bool is_refusal(const Refusal& refusal, const std::string& text, Outcome outcome) {
    return outcome == Outcome::Refused || names(text, refusal.word);
}

/// Prints the code of the refusal with the text: "RED <code>: <text>". When the failure is another one, the code is
/// not the entry's: "RED unexpected: <text>".
inline void report(const Refusal& refusal, const std::string& text, Outcome outcome = Outcome::Other) {
    if (is_refusal(refusal, text, outcome)) {
        std::printf("RED %s: %s\n", refusal.code.c_str(), text.c_str());
        return;
    }
    std::printf("RED unexpected: %s\n", text.c_str());
}

/// The fault a run is asked to inject (BASALT_RED_FAULT): the start fails with these words instead of opening the
/// model, so a run can be shown to fail for a reason that is not the refusal the entry stands for. False when no
/// fault is asked for.
inline bool injected_failure(std::string& why) {
    const char* fault = std::getenv("BASALT_RED_FAULT");
    if (fault == nullptr || fault[0] == '\0') return false;
    why = std::string("the ") + fault + " (injected)";
    return true;
}

}  // namespace redsupport
