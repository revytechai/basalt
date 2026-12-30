// tests/red/speed/prompt-2048/red_speed_prompt_test.cpp - the red test of the row speed:prompt-2048.
//
// WHAT IT CHECKS.  The read of a 2048-token prompt on this backend must be at least as fast as the CUDA run of the same
// day on the same host.
//
// THE MEASUREMENT.  Both engines say how many tokens of the prompt they read in how many milliseconds: "batched prefill N
// tokens in T ms" in the log of the start on a backend (src/program/generate/adapter.cpp), "prefill N tokens in T ms" in
// the figures of the CUDA run. The check reads that line out of the run's output. Timing the whole process would not do:
// the start's own seconds are in that time and hide the prompt. The number of tokens must be the whole prompt but its last
// token, which the first window reads: a run that read a part of it has not read the row's prompt. The reader takes the
// whole of the time and only a finite number above zero: a line that carries something else (nan, inf, 12x, a number
// below zero) is refused, with the words of that case.
//
// THE SUBJECT.  An interface the check drives, so the program and the fakes answer the same calls: the output of the
// Vulkan run and of the CUDA run of the same day. The program as it is runs the two engines over the same pack and the
// same prompt; it needs a GPU and a real pack (the environment names the two binaries, the pack and the prompt), and
// without them it says so and exits 77: it does not run against the real program, and the runner never counts it as red.
// The runner does not hand it the set's software driver: an entry that asks for a card runs on the machine's own driver.
// A run is started with an argument vector, one argument each and the standard error in the same pipe, so a path with a
// space in it is one argument and reaches the program whole.
//
// THE FAKES.  Captured lines of the engine's own shape: the right one says the Vulkan run read the prompt faster, the
// wrong one slower, and the lazy one read a part of the prompt only and says its short time.
//
// THE CONTROL.  The CUDA run held against itself: the program as it is captures its two runs in the folder the runner made
// for this run (BASALT_RED_RUN_DIR), and the control reads the CUDA capture as both. It passes where the two times are
// equal, which shows that the check reaches its end on what a real run left. Without the captures it skips.
//
// THE PROMPT.  The ids of the prompt are counted: the row names the read of a prompt of 2048 ids, and a prompt of
// another size is a read of another row. The program says how many ids the prompt holds.
//
// THE READER'S OWN CASES.  The program checks its reader before it uses it: every case of the table (the lines it takes
// and the ones it must refuse) must hold, or the program says which one does not and fails. The prompt's own cases are
// checked the same way.
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace {

/// The name of each environment variable the real run needs.
constexpr const char* kVulkanBin = "BASALT_RED_VULKAN_BIN";
constexpr const char* kCudaBin = "BASALT_RED_CUDA_BIN";
constexpr const char* kPack = "BASALT_RED_PACK";
constexpr const char* kTokens = "BASALT_RED_TOKENS";
/// The name the runner hands the folder of its own run over by: the files of the two runs lie in it, so a run never
/// reads the files of an earlier run or of another run at the same time.
constexpr const char* kRunDir = "BASALT_RED_RUN_DIR";
/// The exit status of a run that could not happen: the repository's own code for a skipped test.
constexpr int kSkipped = 77;
/// The word both engines' lines carry before the count of the tokens, and what the log of a start on a backend puts before it.
constexpr const char* kReadWord = "prefill ";
constexpr const char* kLogPrefix = "basalt generate: batched ";
/// What stands between the count of the tokens and the milliseconds, and after them.
constexpr const char* kTokensIn = " tokens in ";
constexpr const char* kMs = " ms";
/// The ids the prompt of the row holds: the read of a prompt of another size is a read of another row.
constexpr int kPromptTokens = 2048;
/// The milliseconds the fakes' captured lines say: the Vulkan run faster than the CUDA run, and slower than it.
constexpr double kFasterMs = 900.0;
constexpr double kSlowerMs = 1000.0;
constexpr double kSlowestMs = 1200.0;
/// The files the real runs are captured in: the folder the runner made for this run.
constexpr const char* kVulkanCapture = "basalt-red-speed-vulkan.log";
constexpr const char* kCudaCapture = "basalt-red-speed-cuda.log";

/// The folder the runner made for this run: the files of the two runs lie in it. Empty when the runner did not name
/// it: a run without it has nowhere to put the files, and says so.
std::string run_dir() {
    const char* given = getenv(kRunDir);
    if (given == nullptr || given[0] == '\0') return "";
    return std::string(given);
}

/// The path of a capture file: the folder of this run and the file's name.
std::string capture_path(const std::string& folder, const char* name) {
    return folder + "/" + name;
}

/// What the check asks of a subject: the output of the two runs, one per backend.
struct Runs {
    virtual ~Runs() = default;
    const char* name = "a subject";
    /// The output of the Vulkan run.
    virtual std::string vulkan_output() = 0;
    /// The output of the CUDA run of the same day.
    virtual std::string cuda_output() = 0;
};

/// The number the line carries: the whole of it, finite and above zero.
bool parse_time(const std::string& text, double& ms, std::string& why);

/// The text without the spaces at its ends: the number the line carries, with nothing around it.
std::string trim(const std::string& text);

/// The prompt's milliseconds out of a run's output: the line in which the engine says how many tokens it read in what time.
///
/// False with the words of the case in `why` and the text the line carried in `text` when no line says it, when the tokens
/// are not the row's prompt, or when the time is no number to compare with: one that is not a number (nan), not finite
/// (inf), not a whole number (12x) or below zero.
bool read_prompt_ms(const std::string& output, double& ms, std::string& why, std::string& text) {
    const std::string prefix = kLogPrefix, word = kReadWord, between = kTokensIn;
    std::istringstream lines(output);
    for (std::string line; std::getline(lines, line);) {
        size_t at = line.compare(0, prefix.size(), prefix) == 0 ? prefix.size() : 0;
        if (line.compare(at, word.size(), word) != 0) continue;   // the line begins with it: the same words inside another line are not the engine's own
        at += word.size();
        const size_t middle = line.find(between, at);
        const size_t stop = middle == std::string::npos ? middle : line.find(kMs, middle + between.size());
        if (stop == std::string::npos) continue;
        text = trim(line.substr(at, middle - at));
        if (text != std::to_string(kPromptTokens - 1)) {
            why = "the run did not read the whole prompt";
            return false;
        }
        text = line.substr(middle + between.size(), stop - middle - between.size());
        return parse_time(text, ms, why);
    }
    why = "the run says nothing about the prompt's read";
    text.clear();
    return false;
}

/// The number the line carries: the whole of it, finite and above zero.
bool parse_time(const std::string& text, double& ms, std::string& why) {
    const std::string whole = trim(text);
    char* end = nullptr;
    const double value = std::strtod(whole.c_str(), &end);
    if (end == whole.c_str() || *end != '\0') {
        why = "the run's prompt time is not a whole number";
        return false;
    }
    if (std::isnan(value)) {
        why = "the run's prompt time is not a number";
        return false;
    }
    if (!std::isfinite(value)) {
        why = "the run's prompt time is not finite";
        return false;
    }
    if (value < 0.0) {
        why = "the run's prompt time is negative";
        return false;
    }
    if (value == 0.0) {
        why = "the run's prompt time is zero";
        return false;
    }
    ms = value;
    return true;
}

/// The text without the spaces at its ends: the number the line carries, with nothing around it.
std::string trim(const std::string& text) {
    const size_t first = text.find_first_not_of(" \t\r");
    if (first == std::string::npos) return "";
    const size_t last = text.find_last_not_of(" \t\r");
    return text.substr(first, last - first + 1);
}

/// The words of a failure of the reader: what it says and the text it saw.
std::string fault_words(const std::string& why, const std::string& text) {
    return text.empty() ? why : why + ": '" + text + "'";
}

/// The output of a run: its own words, on stdout and on stderr.
std::string capture(const std::vector<std::string>& argv) {
    const std::optional<std::string> out = basalt::platform::capture_output(argv, true);
    return out ? *out : std::string();
}

/// The contents of a file: empty when it is not there.
std::string read_file(const std::string& path) {
    std::ifstream file(path);
    if (!file.good()) return "";
    std::ostringstream out;
    out << file.rdbuf();
    return out.str();
}

/// The most characters of a word that is no id which the message shows.
constexpr size_t kShownOfAWord = 20;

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

/// The runs of the program as it is: the two engines, the same pack and the same prompt.
class ProgramRuns final : public Runs {
public:
    ProgramRuns() { name = "the program as it is"; }

    std::string vulkan_output() override { return run("vulkan", kVulkanCapture); }

    std::string cuda_output() override { return run("cuda", kCudaCapture); }

private:
    /// One run: the engine, the pack and the prompt. Its output is captured in a file of the folder this run was
    /// given, so the control reads those two files and no other.
    std::string run(const char* backend, const char* capture_file) {
        const char* binary = getenv(backend == std::string("cuda") ? kCudaBin : kVulkanBin);
        const char* pack = getenv(kPack);
        const char* tokens = getenv(kTokens);
        if (binary == nullptr || pack == nullptr || tokens == nullptr) return "";
        // one argument each: a path with a space in it stays one argument
        const std::vector<std::string> argv = {binary, "--model", pack, "--tokens-file", tokens,
                                               "--max-new", "1", "--backend", backend};
        const std::string out = capture(argv);
        std::ofstream file(capture_path(run_dir(), capture_file));
        file << out;
        return out;
    }
};

/// The captured line of a fake's run: the tokens read and the milliseconds, in the words of the log or of the CUDA run's figures.
std::string captured(double ms, bool log, int tokens = kPromptTokens - 1) {
    return (log ? kLogPrefix + std::string(kReadWord) : "prefill                  ") + std::to_string(tokens) + kTokensIn + std::to_string((long long) ms) + kMs + "\n";
}

/// The fakes: the right one reads the prompt faster, the wrong one slower, the lazy one a part of the prompt.
class CapturedRuns final : public Runs {
public:
    CapturedRuns(const char* name, const std::string& vulkan, const std::string& cuda) : vulkan_(vulkan), cuda_(cuda) {
        this->name = name;
    }

    std::string vulkan_output() override { return vulkan_; }

    std::string cuda_output() override { return cuda_; }

private:
    std::string vulkan_;
    std::string cuda_;
};

/// The CUDA run the program as it is captured, as both runs: as fast as the reference is what the check asks for.
class CapturedFiles final : public Runs {
public:
    CapturedFiles() { name = "the captured CUDA run against itself"; }

    std::string vulkan_output() override { return cuda_output(); }

    std::string cuda_output() override { return read_file(capture_path(run_dir(), kCudaCapture)); }

    /// Whether both files are there.
    static bool there() {
        const std::string folder = run_dir();
        if (folder.empty()) return false;
        std::ifstream vulkan(capture_path(folder, kVulkanCapture));
        std::ifstream cuda(capture_path(folder, kCudaCapture));
        return vulkan.good() && cuda.good();
    }
};

/// The check: the Vulkan run reads the prompt at least as fast as the CUDA run of the same day.
bool check(Runs& subject) {
    double vulkan_ms = 0.0, cuda_ms = 0.0;
    std::string why, text;
    if (!read_prompt_ms(subject.vulkan_output(), vulkan_ms, why, text)) {
        std::printf("RED wrong-value: %s: %s\n", subject.name, fault_words(why, text).c_str());
        return false;
    }
    if (!read_prompt_ms(subject.cuda_output(), cuda_ms, why, text)) {
        std::printf("RED wrong-value: %s: %s\n", subject.name, fault_words(why, text).c_str());
        return false;
    }
    if (vulkan_ms > cuda_ms) {
        std::printf("RED too-slow: %s reads the prompt in %g ms, the CUDA run of the same day in %g ms\n", subject.name,
                    vulkan_ms, cuda_ms);
        return false;
    }
    std::printf("ok: %s reads the prompt in %g ms, the CUDA run of the same day in %g ms\n", subject.name, vulkan_ms,
                cuda_ms);
    return true;
}

/// The fakes' runs: the right one reads the prompt faster, the wrong one slower, the lazy one a part of the prompt.
int fake_run(const std::string& subject) {
    if (subject == "--subject=right") {
        CapturedRuns runs("the right fake", captured(kFasterMs, true), captured(kSlowerMs, false));
        return check(runs) ? 0 : 1;
    }
    if (subject == "--subject=wrong") {
        CapturedRuns runs("the wrong fake", captured(kSlowestMs, true), captured(kSlowerMs, false));
        return check(runs) ? 0 : 1;
    }
    CapturedRuns runs("the lazy fake", captured(kFasterMs, true, kPromptTokens / 2), captured(kSlowerMs, false));
    return check(runs) ? 0 : 1;
}

/// The control: the CUDA run the program as it is captured, held against itself.
int control_run() {
    const std::string folder = run_dir();
    if (folder.empty()) {
        std::printf("SKIP needs the runner's folder: %s must name it\n", kRunDir);
        return kSkipped;
    }
    if (!CapturedFiles::there()) {
        std::printf("SKIP needs the two captured runs: %s and %s must be in %s\n", kVulkanCapture, kCudaCapture,
                    folder.c_str());
        return kSkipped;
    }
    CapturedFiles runs;
    return check(runs) ? 0 : 1;
}

/// The program as it is: the two engines, when the environment names them.
int real_run() {
    if (getenv(kVulkanBin) == nullptr || getenv(kCudaBin) == nullptr || getenv(kPack) == nullptr ||
        getenv(kTokens) == nullptr) {
        std::printf("SKIP needs a GPU and a pack: %s, %s, %s and %s must name them\n", kVulkanBin, kCudaBin, kPack,
                    kTokens);
        return kSkipped;
    }
    const std::string folder = run_dir();
    if (folder.empty()) {
        std::printf("SKIP needs the runner's folder: %s must name it\n", kRunDir);
        return kSkipped;
    }
    // the prompt's ids: the read of a prompt of another size is a read of another row
    int ids = 0;
    std::string why;
    if (!count_ids(read_file(getenv(kTokens)), ids, why)) {
        std::printf("RED wrong-value: the prompt: %s\n", why.c_str());
        return 1;
    }
    if (ids != kPromptTokens) {
        std::printf("RED wrong-value: %s\n", wrong_size_words(ids).c_str());
        return 1;
    }
    ProgramRuns runs;
    return check(runs) ? 0 : 1;
}

/// One case of the reader: the line the engine wrote, and the words the reader must fail with (empty: it must take
/// the number).
struct ReaderCase {
    const char* line;
    const char* words;
};

/// The reader's own cases: the two lines it takes, and the ones it must refuse with the words of that case.
constexpr ReaderCase kReaderCases[] = {
    {"basalt generate: batched prefill 2047 tokens in 900 ms", ""},
    {"prefill                  2047 tokens in 564.1 ms  ->  3628.74 tok/s", ""},
    {"prefill 2047 tokens in -5 ms", "the run's prompt time is negative"},
    {"prefill 2047 tokens in nan ms", "the run's prompt time is not a number"},
    {"prefill 2047 tokens in inf ms", "the run's prompt time is not finite"},
    {"prefill 2047 tokens in 12x ms", "the run's prompt time is not a whole number"},
    {"prefill 2047 tokens in 0 ms", "the run's prompt time is zero"},
    {"prefill 1024 tokens in 300 ms", "the run did not read the whole prompt"},
    {"decode                   1 tokens in 40.2 ms", "the run says nothing about the prompt's read"},
    {"basalt serve: batched prefill 2047 tokens in 900 ms", "the run says nothing about the prompt's read"},
    {"the figures: prefill 2047 tokens in 900 ms", "the run says nothing about the prompt's read"},
};

/// The reader's own cases: every one of them must hold, or the program says which one does not.
bool reader_cases(std::string& why) {
    for (const ReaderCase& one : kReaderCases) {
        double ms = 0.0;
        std::string words, text;
        const bool read = read_prompt_ms(one.line, ms, words, text);
        if (one.words[0] == '\0') {
            if (!read) {
                why = std::string("the reader refuses a number it must take: ") + words;
                return false;
            }
            continue;
        }
        if (read) {
            why = std::string("the reader takes a number it must refuse: ") + one.line;
            return false;
        }
        if (words != one.words) {
            why = std::string("the reader says '") + words + "' where it must say '" + one.words + "'";
            return false;
        }
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string subject = argc > 1 ? argv[1] : "--subject=real";
    std::string why;
    if (!reader_cases(why)) {
        std::printf("RED wrong-value: the program's own reader is wrong: %s\n", why.c_str());
        return 1;
    }
    if (!prompt_cases(why)) {
        std::printf("RED wrong-value: the program's own prompt reader is wrong: %s\n", why.c_str());
        return 1;
    }
    if (!size_cases(why)) {
        std::printf("RED wrong-value: the program's own prompt size rule is wrong: %s\n", why.c_str());
        return 1;
    }
    if (subject == "--subject=control") return control_run();
    if (subject == "--subject=real") return real_run();
    return fake_run(subject);
}
