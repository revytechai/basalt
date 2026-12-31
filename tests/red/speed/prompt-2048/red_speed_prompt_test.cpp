// tests/red/speed/prompt-2048/red_speed_prompt_test.cpp - the red test of the row speed:prompt-2048.
//
// WHAT IT CHECKS.  The read of a 2048-token prompt on this backend must be at least as fast as the CUDA run of the same
// day on the same host.
//
// THE MEASUREMENT, THE RUNS, THE SUBJECT, THE FAKES AND THE CONTROL.  These are the helper's (tests/red/support/
// red_speed.hpp): both engines say how many tokens of the prompt they read in how many milliseconds, the check reads
// that line out of the run's output, three runs of each engine are compared on their medians, the program as it is runs
// the two engines over the same pack and the same prompt, and the control is the CUDA run held against itself.
//
// THE PROMPT.  The ids of the prompt are counted: the row names the read of a prompt of 2048 ids, and a prompt of
// another size is a read of another row. The environment names the prompt's file.
//
// THE PROMPT'S OWN CASES.  The program checks its own counter before it uses it: every case of the table (the ids it
// takes and the ones it must refuse) must hold, or the program says which one does not and fails.
#include "red_speed.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

namespace {

/// The ids the prompt of the row holds: the read of a prompt of another size is a read of another row.
constexpr int kPromptTokens = 2048;
/// The name the environment holds the prompt's file by.
constexpr const char* kTokens = "BASALT_RED_TOKENS";
/// The exit status of a run that could not happen: the repository's own code for a skipped test.
constexpr int kSkipped = 77;
/// The most characters of a word that is no id which the message shows.
constexpr size_t kShownOfAWord = 20;

/// The contents of a file: empty when it is not there.
std::string read_file(const std::string& path) {
    std::ifstream file(path);
    if (!file.good()) return "";
    std::ostringstream out;
    out << file.rdbuf();
    return out.str();
}

/// The ids of a prompt, separated as the program takes them, by commas or white space. False with the words of the case
/// when one is not a number.
bool count_ids(const std::string& text, int& count, std::string& why) {
    count = 0;
    std::string words = text;
    std::replace(words.begin(), words.end(), ',', ' ');
    std::istringstream in(words);
    for (std::string id; in >> id; ++count) {
        if (id.find_first_not_of("0123456789") == std::string::npos) continue;
        why = "the prompt holds '" + id.substr(0, kShownOfAWord) + "', which is not an id";
        return false;
    }
    return true;
}

/// The words of a prompt that is not the size the row names: empty when the prompt is the size the row names.
std::string wrong_size_words(int count) {
    if (count == kPromptTokens) return "";
    return "the prompt has " + std::to_string(count) + " ids, not " + std::to_string(kPromptTokens);
}

/// The size rule's own cases: the ids the prompt holds, and the words it must fail with when the size is not the
/// row's.
struct SizeCase {
    int count;         ///< the ids the prompt holds
    const char* words; ///< the words it must fail with (empty: the size is the row's)
};

constexpr SizeCase kSizeCases[] = {
    {2048, ""},
    {2047, "the prompt has 2047 ids, not 2048"},
    {0, "the prompt has 0 ids, not 2048"},
};

/// The size rule's own cases: every one of them must hold, or the program says which one does not.
bool size_cases(std::string& why) {
    for (const SizeCase& one : kSizeCases) {
        const std::string words = wrong_size_words(one.count);
        if (one.words[0] == '\0') {
            if (words != std::string()) {
                why = "the size rule refuses a prompt of the row's size: " + words;
                return false;
            }
            continue;
        }
        if (words != one.words) {
            why = std::string("the size rule says '") + words + "' where it must say '" + one.words + "'";
            return false;
        }
    }
    return true;
}

/// The prompt's own cases: the ids it counts, and the ones it must refuse with the words of that case.
struct PromptCase {
    const char* text;   ///< the prompt's text
    int count;          ///< the ids it holds
    const char* words;  ///< the words the counter must fail with (empty: it must take the ids)
};

constexpr PromptCase kPromptCases[] = {
    {"1 2 3\n4 5\n", 5, ""},
    {"1,2, 3\n4,5\n", 5, ""},
    {"1,2x", 0, "the prompt holds '2x', which is not an id"},
    {"", 0, ""},
    {"12\n\n34\n", 2, ""},
    {"1 x 3\n", 0, "the prompt holds 'x', which is not an id"},
};

/// The prompt's own cases: every one of them must hold, or the program says which one does not.
bool prompt_cases(std::string& why) {
    for (const PromptCase& one : kPromptCases) {
        int count = 0;
        std::string words;
        const bool read = count_ids(one.text, count, words);
        if (one.words[0] == '\0') {
            if (!read) {
                why = std::string("the counter refuses ids it must take: ") + words;
                return false;
            }
            if (count != one.count) {
                why = std::string("the counter counts ") + std::to_string(count) + " ids where it must count " +
                      std::to_string(one.count);
                return false;
            }
            continue;
        }
        if (read) {
            why = std::string("the counter takes ids it must refuse: ") + one.text;
            return false;
        }
        if (words != one.words) {
            why = std::string("the counter says '") + words + "' where it must say '" + one.words + "'";
            return false;
        }
    }
    return true;
}

/// The prompt the environment names: its ids are counted, and a prompt of another size is a read of another row.
int check_the_prompt() {
    const char* given = getenv(kTokens);
    if (given == nullptr || given[0] == '\0') {
        std::printf("SKIP needs the prompt: %s must name it\n", kTokens);
        return kSkipped;
    }
    int ids = 0;
    std::string why;
    if (!count_ids(read_file(given), ids, why)) {
        std::printf("RED wrong-value: the prompt: %s\n", why.c_str());
        return 1;
    }
    if (ids != kPromptTokens) {
        std::printf("RED wrong-value: %s\n", wrong_size_words(ids).c_str());
        return 1;
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string subject = argc > 1 ? argv[1] : "--subject=real";
    std::string why;
    if (!prompt_cases(why)) {
        std::printf("RED wrong-value: the program's own prompt reader is wrong: %s\n", why.c_str());
        return 1;
    }
    if (!size_cases(why)) {
        std::printf("RED wrong-value: the program's own prompt size rule is wrong: %s\n", why.c_str());
        return 1;
    }
    if (subject == "--subject=real") {
        const int rc = check_the_prompt();
        if (rc != 0) return rc;
    }
    constexpr redsupport::Speed kRow = {"the read of a 2048-token prompt", redsupport::SpeedLine::Prefill,
                                         2048, 1, "", false, "BASALT_RED_TOKENS"};
    return redsupport::speed_main(kRow, argc, argv);
}
