// tests/red/support/red_speed.hpp - what the speed red tests share: the run of an engine, the line it prints, and the
// comparison of the two engines.
//
// THE MEASUREMENT.  Both engines say how long they took in the line they print: the prompt's read in the log of the
// start on a backend ("batched prefill N tokens in T ms", src/program/generate/adapter.cpp) and the decode in the line
// that closes the run ("prompt P ms, N tokens in T ms", the same file). The check reads that line out of the run's
// output. Timing the whole process would not do: the start's own seconds are in that time and hide the run.
//
// THE RUNS.  The program runs each engine three times, in turn: the Vulkan engine, the CUDA engine, the Vulkan
// engine, the CUDA engine, the Vulkan engine, the CUDA engine. The comparison takes the median of the three of each,
// so one slow run of one engine does not decide the row.
//
// THE SUBJECT.  An interface the check drives, so the program and the fakes answer the same calls: the output of the
// runs of the two engines. The program as it is runs the two engines over the same pack and the same prompt; it needs
// a GPU and a real pack (the environment names the two binaries and the pack), and without them it says so and exits
// 77: it does not run against the real program, and the runner never counts it as red. The runner does not hand it
// the set's software driver: an entry that asks for a card runs on the machine's own driver. A run is started with an
// argument vector, one argument each and the standard error in the same pipe, so a path with a space in it is one
// argument and reaches the program whole.
//
// THE FAKES.  Captured lines of the engine's own shape: the right one says the Vulkan run was faster, the wrong one
// slower, and the lazy one did not do the thing the row asks (it read a part of the prompt, it decoded fewer tokens,
// it drafted nothing).
//
// THE CONTROL.  The CUDA run held against itself: the program captures its runs in the folder the runner made for
// this run (BASALT_RED_RUN_DIR), and the control reads the CUDA captures as both. It passes where the two medians
// are equal, which shows that the check reaches its end on what a real run left. Without the captures it skips.
#pragma once

#include "basalt/platform/file.hpp"
#include "basalt/platform/process.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace redsupport {

/// The line a row is read from: the prompt's read or the decode.
enum class SpeedLine { Prefill, Decode };

/// What one row asks of the engines: the line it is read from, the lengths it gives and the arguments its run needs.
struct Speed {
    const char* name = "a row";           ///< the row's name
    SpeedLine line = SpeedLine::Prefill;  ///< the line the engine prints that the row is read from
    int prompt_tokens = 0;                ///< the ids the prompt holds (0: the run reads no prompt)
    int decoded = 0;                      ///< the tokens the run decodes
    const char* extra = "";               ///< the arguments the run needs beside the common ones
    bool drafted = false;                 ///< the run must draft: the engine's own line must say that it did
    const char* tokens_env = "";          ///< the variable that names the prompt's file (empty: the program writes one)
    const char* code = "too-slow";        ///< the code the entry reports when the row is not reached
};

/// The failure of a reader: the words of the case, the text it saw, and the code the entry reports for it.
struct SpeedFault {
    std::string why;    ///< the words of the case
    std::string text;   ///< the text the reader saw
    const char* code;   ///< the code the entry reports
};

/// The name of each environment variable the real run needs.
inline constexpr const char* kVulkanBin = "BASALT_RED_VULKAN_BIN";
inline constexpr const char* kCudaBin = "BASALT_RED_CUDA_BIN";
inline constexpr const char* kPack = "BASALT_RED_PACK";
/// The name the runner hands the folder of its own run over by: the files of the runs lie in it, so a run never reads
/// the files of an earlier run or of another run at the same time.
inline constexpr const char* kRunDir = "BASALT_RED_RUN_DIR";
/// The exit status of a run that could not happen: the repository's own code for a skipped test.
inline constexpr int kSkipped = 77;
/// The word the line of the prompt's read carries before the count of the tokens.
inline constexpr const char* kReadWord = "prefill ";
/// The log of a start on a backend puts this before the word.
inline constexpr const char* kLogPrefix = "basalt generate: batched ";
/// What stands between the count of the tokens and the milliseconds.
inline constexpr const char* kTokensIn = " tokens in ";
/// The milliseconds of a line end with this.
inline constexpr const char* kMs = " ms";
/// The word the line of the decode carries before the prompt's own time.
inline constexpr const char* kDecodeWord = "prompt ";
/// The word the table of figures at the end of a run begins the line of the decode with.
inline constexpr const char* kDecodeRow = "decode ";
/// The word that table begins the line of the drafting with, and what the program's own log lines begin with.
inline constexpr const char* kSpeculationRow = "speculation ";
inline constexpr const char* kGenerateLog = "basalt generate: ";
/// What stands before the counts of the accepted and the offered drafts in that table.
inline constexpr const char* kDraftsAccepted = "drafts accepted ";
/// The word the line of the drafting carries before its windows.
inline constexpr const char* kWindowsWord = "windows ";
/// The word the line of the drafting carries after the count of the tokens it read.
inline constexpr const char* kTokensColon = "tokens: ";

/// The folder the runner made for this run: the files of the runs lie in it. Empty when the runner did not name it.
inline std::string speed_run_dir() {
    const char* given = getenv(kRunDir);
    if (given == nullptr || given[0] == '\0') return "";
    return std::string(given);
}

/// The path of a capture file: the folder of this run and the file's name.
inline std::string speed_capture_path(const std::string& folder, const std::string& name) {
    return folder + "/" + name;
}

/// The contents of a file: empty when it is not there.
inline std::string speed_read_file(const std::string& path) {
    std::ifstream file(path);
    if (!file.good()) return "";
    std::ostringstream out;
    out << file.rdbuf();
    return out.str();
}

/// The text without the spaces at its ends.
inline std::string speed_trim(const std::string& text) {
    const size_t first = text.find_first_not_of(" \t\r");
    if (first == std::string::npos) return "";
    const size_t last = text.find_last_not_of(" \t\r");
    return text.substr(first, last - first + 1);
}

/// The number the text carries: the whole of it, finite and above zero.
inline bool speed_parse_time(const std::string& text, double& ms, std::string& why) {
    const std::string whole = speed_trim(text);
    char* end = nullptr;
    const double value = std::strtod(whole.c_str(), &end);
    if (end == whole.c_str() || *end != '\0') {
        why = "the run's time is not a whole number";
        return false;
    }
    if (std::isnan(value)) {
        why = "the run's time is not a number";
        return false;
    }
    if (!std::isfinite(value)) {
        why = "the run's time is not finite";
        return false;
    }
    if (value < 0.0) {
        why = "the run's time is negative";
        return false;
    }
    if (value == 0.0) {
        why = "the run's time is zero";
        return false;
    }
    ms = value;
    return true;
}

/// The words of a failure of the reader: what it says and the text it saw.
inline std::string speed_fault_words(const std::string& why, const std::string& text) {
    return text.empty() ? why : why + ": '" + text + "'";
}

/// The count of the tokens and the milliseconds out of the tail of a line of the prompt's read.
///
/// False with the words of the case in `why` and the text the line carried in `text` when the tail carries no count of
/// the tokens or no time.
inline bool speed_read_tokens_and_time(const std::string& tail, int& tokens, double& ms, std::string& why,
                                       std::string& text) {
    const size_t middle = tail.find(kTokensIn);
    if (middle == std::string::npos) {
        why = "the line carries no count of the tokens";
        text = tail;
        return false;
    }
    const size_t stop = tail.find(kMs, middle + strlen(kTokensIn));
    if (stop == std::string::npos) {
        why = "the line carries no time";
        text = tail;
        return false;
    }
    text = speed_trim(tail.substr(0, middle));
    const std::string count = text;
    char* end = nullptr;
    const long value = std::strtol(count.c_str(), &end, 10);
    if (end == count.c_str() || *end != '\0' || value < 0 || value > INT_MAX) {
        why = "the line carries no count of the tokens";
        return false;
    }
    tokens = (int) value;
    text = tail.substr(middle + strlen(kTokensIn), stop - middle - strlen(kTokensIn));
    return speed_parse_time(text, ms, why);
}

/// The time of the prompt's read out of a run's output: the line in which the engine says how many tokens it read in
/// what time.
///
/// False with the words of the case in `why` and the text the line carried in `text` when no line says it, when the
/// tokens are not the whole prompt, or when the time is no number to compare with.
inline bool speed_read_prefill(const std::string& output, int prompt_tokens, double& ms, std::string& why,
                               std::string& text) {
    std::string said;
    std::istringstream lines(output);
    for (std::string line; std::getline(lines, line);) {   // the last one is the run's: a line before it is of a warm-up
        const size_t at = line.compare(0, strlen(kLogPrefix), kLogPrefix) == 0 ? strlen(kLogPrefix) : 0;
        if (line.compare(at, strlen(kReadWord), kReadWord) == 0) said = line.substr(at + strlen(kReadWord));
    }
    text.clear();
    if (said.empty()) {
        why = "the run says nothing about the prompt's read";
        return false;
    }
    int tokens = 0;
    if (!speed_read_tokens_and_time(said, tokens, ms, why, text)) return false;
    if (tokens != prompt_tokens - 1) {
        why = "the run did not read the whole prompt";
        text = std::to_string(tokens);
        return false;
    }
    text = speed_trim(said);
    return true;
}

/// The rest of a line that says the decode, from the count of the tokens on: the line that closes a run ("prompt P ms, N
/// tokens in T ms") or the decode's line of the table of figures ("decode   N tokens in T ms"). Empty for another line.
inline std::string speed_decode_tail(const std::string& line) {
    if (line.compare(0, strlen(kDecodeRow), kDecodeRow) == 0) return line.substr(strlen(kDecodeRow));
    if (line.compare(0, strlen(kGenerateLog), kGenerateLog) != 0) return "";
    const size_t at = line.find(kDecodeWord);
    if (at == std::string::npos) return "";
    const size_t comma = line.find(" ms, ", at);
    const size_t space = line.find(' ', at + strlen(kDecodeWord));
    return comma == std::string::npos || space != comma ? "" : line.substr(comma + strlen(" ms, "));
}

/// The tokens and the time out of a line that says the decode. False when the line is not such a line.
inline bool speed_split_decode(const std::string& line, std::string& tokens, std::string& time) {
    std::istringstream rest(speed_decode_tail(line));
    std::string word;
    if (!(rest >> tokens)) return false;
    if (!(rest >> word) || word != "tokens") return false;
    if (!(rest >> word) || word != "in") return false;
    if (!(rest >> time)) return false;
    if (!(rest >> word) || word != "ms") return false;
    return true;
}

/// The time of the decode out of a run's output: the line that closes the run, which says how long the prompt took,
/// how many tokens were made and how long they took.
///
/// False with the words of the case in `why` and the text the line carried in `text` when no line says it, when the
/// tokens are not the row's, or when the time is no number to compare with.
inline bool speed_read_decode(const std::string& output, int decoded, double& ms, std::string& why, std::string& text) {
    std::string tokens_text, time_text;
    std::istringstream lines(output);
    for (std::string line; std::getline(lines, line);) {   // the last one is the run's: a line before it is of a warm-up
        std::string tokens, time;
        if (speed_split_decode(line, tokens, time)) {
            tokens_text = tokens;
            time_text = time;
        }
    }
    text = tokens_text;
    if (tokens_text.empty()) {
        why = "the run says nothing about the decode";
        return false;
    }
    if (tokens_text != std::to_string(decoded)) {
        why = "the run did not decode the tokens the row names";
        return false;
    }
    text = time_text;
    return speed_parse_time(time_text, ms, why);
}

/// The drafts a line says were offered: the line that closes a drafting run ("windows W of S tokens: A of O drafts
/// accepted") or the one of the table of figures ("drafts accepted A of O"). Below zero for another line.
inline long long speed_offered(const std::string& line) {
    const bool table = line.compare(0, strlen(kSpeculationRow), kSpeculationRow) == 0;
    if (!table && line.compare(0, strlen(kGenerateLog), kGenerateLog) != 0) return -1;   // the model's own text, or another log
    size_t at = table ? line.find(kDraftsAccepted) : std::string::npos;
    if (at != std::string::npos) {
        at += strlen(kDraftsAccepted);
    } else {
        at = line.find(kWindowsWord);
        if (at != std::string::npos) at = line.find(kTokensColon, at);
        if (at == std::string::npos) return -1;
        at += strlen(kTokensColon);
    }
    std::istringstream rest(line.substr(at));
    long long accepted = 0, offered = 0;
    std::string word;
    const bool read = (rest >> accepted) && (rest >> word) && word == "of" && (rest >> offered);
    return read ? offered : -1;
}

/// Whether the run did about drafting what the row asks: a row with the drafter wants a run that offered drafts, and a
/// plain row one that offered none.
inline bool speed_read_drafted(const std::string& output, bool wanted, std::string& why) {
    long long offered = -1;
    std::istringstream lines(output);
    for (std::string line; std::getline(lines, line);) {
        const long long said = speed_offered(line);
        if (said >= 0) offered = said;
    }
    if (!wanted) {
        why = "the run drafted, and the row is the plain decode";
        return offered <= 0;
    }
    why = offered < 0 ? "the run says nothing about its drafting" : "the run drafted nothing";
    return offered > 0;
}

/// The time of the row out of a run's output: the line the row names, and the drafting when the row asks for it.
///
/// The fault carries the code the entry reports: a run that says nothing the row reads is a wrong value, and a run
/// that took the setting and did not do it is the code of the row itself.
inline bool speed_read(const Speed& row, const std::string& output, double& ms, SpeedFault& fault) {
    if (output.empty()) {   // not the row's failure: the runner refuses this code
        fault.code = "unexpected";
        fault.why = "the engine did not start";
        return false;
    }
    fault.code = "wrong-value";
    if (row.line == SpeedLine::Prefill) {
        if (!speed_read_prefill(output, row.prompt_tokens, ms, fault.why, fault.text)) return false;
    } else {
        if (!speed_read_decode(output, row.decoded, ms, fault.why, fault.text)) return false;
    }
    if (row.line == SpeedLine::Decode && !speed_read_drafted(output, row.drafted, fault.why)) {
        fault.text.clear();
        if (row.drafted) fault.code = row.code;
        return false;
    }
    return true;
}

/// The middle of three numbers: the median, so one slow run of one engine does not decide the row.
inline double speed_median(std::vector<double> values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

/// The comparison: the Vulkan run is at least as fast as the CUDA run of the same day, on the medians of the three
/// runs of each.
inline bool speed_compare(const Speed& row, const std::vector<double>& vulkan_ms, const std::vector<double>& cuda_ms) {
    const double vulkan = speed_median(vulkan_ms), cuda = speed_median(cuda_ms);
    if (vulkan > cuda) {
        std::printf("RED %s: %s takes %g ms, the CUDA run of the same day %g ms\n", row.code, row.name, vulkan, cuda);
        return false;
    }
    std::printf("ok: %s takes %g ms, the CUDA run of the same day %g ms\n", row.name, vulkan, cuda);
    return true;
}

/// The captured line of a run: the engine's own shape, with the time it says.
inline std::string speed_captured(const Speed& row, double ms, int tokens) {
    if (row.line == SpeedLine::Prefill) {
        return std::string(kLogPrefix) + kReadWord + std::to_string(tokens) + kTokensIn + std::to_string((long long) ms) +
               kMs + "\n";
    }
    return std::string("basalt generate: ") + kDecodeWord + "10 ms, " + std::to_string(tokens) + kTokensIn +
           std::to_string((long long) ms) + kMs + "\n";
}

/// The captured line of a drafting run: the engine's own shape, with the drafts it offered.
inline std::string speed_captured_drafted(int offered) {
    return std::string("basalt generate: ") + kWindowsWord + "4 of 4.00 tokens: 2 of " + std::to_string(offered) +
           " drafts accepted; draft 1.00 ms, verify 2.00 ms per window\n";
}

/// The words of a run that did not end with 0: they carry no figure, whatever the run printed before it failed.
inline std::string speed_failed_words(const std::string& status) {
    return "the run ended with the status " + status + ": its figures do not count\n";
}

/// The output of a run that ended with 0: its own words, on stdout and then on stderr, which passes through a file in the
/// folder of this run. How the run ended comes from the platform and not from anything the run prints.
inline std::string speed_capture(const std::vector<std::string>& argv, const std::string& folder) {
    static int runs = 0;
    const std::string errors = speed_capture_path(folder, "stderr-" + std::to_string(++runs) + ".txt");
    basalt::platform::PipedChild run;
    std::string why, out;
    if (!basalt::platform::spawn_piped(argv, errors, run, why)) return speed_failed_words("of no start (" + why + ")");
    basalt::platform::close_fd(run.in_fd);
    char part[4096];
    for (int64_t n; (n = basalt::platform::pipe_read(run.out_fd, part, sizeof part)) > 0;) out.append(part, (size_t) n);
    basalt::platform::close_fd(run.out_fd);
    const int status = basalt::platform::child_wait(run.child, -1);
    basalt::platform::child_close(run.child);
    return status == 0 ? out + speed_read_file(errors) : speed_failed_words(std::to_string(status));
}

/// The program as the engine of its own check: it says the line of an engine and ends with the status it is told.
inline constexpr const char* kEndsWith = "--ends-with=";
inline constexpr const char* kEngineLine = "basalt generate: batched prefill 511 tokens in 900 ms";
inline constexpr const char* kEngineErrorLine = "a word on stderr";

/// The capture's own cases: a run that prints its line and fails says nothing but its status, and one that ends with 0
/// says its words.
inline bool speed_capture_cases(const char* self, const std::string& folder, std::string& why) {
    const auto run = [&](const std::string& status) { return speed_capture({self, kEndsWith + status}, folder); };
    const std::string good = run("0");
    const size_t line = good.find(kEngineLine), error_line = good.find(kEngineErrorLine);
    if (line == std::string::npos || error_line == std::string::npos || error_line < line) why = "a run that ended with 0 gives: " + good;
    for (const char* status : {"1", "2", "77", "139"})
        if (run(status) != speed_failed_words(status)) why = "a run that ended with " + std::string(status) + " gives: " + run(status);
    return why.empty();
}

/// The prompt's file: the one the environment names, or one the program writes with the row's ids.
inline bool speed_prompt_file(const Speed& row, const std::string& folder, std::string& path, std::string& why) {
    if (row.tokens_env[0] != '\0') {
        const char* given = getenv(row.tokens_env);
        if (given == nullptr || given[0] == '\0') {
            why = std::string(row.tokens_env) + " must name the prompt's file";
            return false;
        }
        path = given;
        return true;
    }
    if (folder.empty()) {
        why = std::string(kRunDir) + " must name the folder of this run";
        return false;
    }
    path = speed_capture_path(folder, "prompt.ids");
    std::ofstream file(path);
    if (!file.good()) {
        why = "the prompt's file cannot be written";
        return false;
    }
    for (int i = 0; i < row.prompt_tokens; ++i) file << (i % 2 == 0 ? "1 " : "2 ");
    return true;
}

/// The argument vector of one run: the engine, the pack, the prompt and the row's own arguments.
inline std::vector<std::string> speed_argv(const char* binary, const std::string& pack, const std::string& prompt,
                                           const Speed& row, const std::string& backend) {
    std::vector<std::string> argv = {binary, "--model", pack, "--tokens-file", prompt, "--max-new",
                                     std::to_string(row.decoded), "--backend", backend};
    std::istringstream extra(row.extra);
    for (std::string word; extra >> word;) argv.push_back(word);
    return argv;
}

/// One run of an engine: the engine's own output, kept in the folder of this run so the control reads it.
inline std::string speed_run(const Speed& row, const char* backend, const std::string& folder, int number) {
    const char* binary = getenv(backend == std::string("cuda") ? kCudaBin : kVulkanBin);
    const char* pack = getenv(kPack);
    if (binary == nullptr || pack == nullptr) return "";
    std::string prompt, why;
    if (!speed_prompt_file(row, folder, prompt, why)) return "";
    const std::string out = speed_capture(speed_argv(binary, pack, prompt, row, backend), folder);
    std::ofstream file(speed_capture_path(folder, std::string(backend) + "-" + std::to_string(number) + ".log"));
    file << out;
    return out;
}

/// The six runs of the program as it is: the Vulkan engine and the CUDA engine, three times each, in turn.
inline void speed_runs(const Speed& row, const std::string& folder, std::vector<std::string>& vulkan,
                       std::vector<std::string>& cuda) {
    for (int i = 0; i < 3; ++i) {
        vulkan.push_back(speed_run(row, "vulkan", folder, i));
        cuda.push_back(speed_run(row, "cuda", folder, i));
    }
}

/// The times of the row out of the outputs of the runs: the fault when a run says nothing the row asks.
inline bool speed_times(const Speed& row, const std::vector<std::string>& outputs, std::vector<double>& times,
                        SpeedFault& fault) {
    for (const std::string& out : outputs) {
        double ms = 0.0;
        if (!speed_read(row, out, ms, fault)) return false;
        times.push_back(ms);
    }
    return true;
}

/// The program as it is: the two engines, three times each, in turn.
inline int speed_real(const Speed& row) {
    const std::string folder = speed_run_dir();
    if (folder.empty()) {
        std::printf("SKIP needs the runner's folder: %s must name it\n", kRunDir);
        return kSkipped;
    }
    if (getenv(kVulkanBin) == nullptr || getenv(kCudaBin) == nullptr || getenv(kPack) == nullptr) {
        std::printf("SKIP needs a GPU and a pack: %s, %s and %s must name them\n", kVulkanBin, kCudaBin, kPack);
        return kSkipped;
    }
    std::vector<std::string> vulkan, cuda;
    speed_runs(row, folder, vulkan, cuda);
    std::vector<double> vulkan_ms, cuda_ms;
    SpeedFault fault;
    if (!speed_times(row, vulkan, vulkan_ms, fault)) {
        std::printf("RED %s: the Vulkan run: %s\n", fault.code, speed_fault_words(fault.why, fault.text).c_str());
        return 1;
    }
    if (!speed_times(row, cuda, cuda_ms, fault)) {
        std::printf("RED %s: the CUDA run: %s\n", fault.code, speed_fault_words(fault.why, fault.text).c_str());
        return 1;
    }
    return speed_compare(row, vulkan_ms, cuda_ms) ? 0 : 1;
}

/// The fakes: the right one is faster, the wrong one slower, the lazy one did not do what the row asks.
inline int speed_fake(const Speed& row, const std::string& subject) {
    const int tokens = row.line == SpeedLine::Prefill ? row.prompt_tokens - 1 : row.decoded;
    const double vulkan_ms = subject == "--subject=wrong" ? 1200.0 : 900.0;   // the lazy one is fast: what it left out must give it away
    const double cuda_ms = 1000.0;
    int fake_tokens = tokens;
    if (subject == "--subject=lazy" && !row.drafted) fake_tokens = row.line == SpeedLine::Prefill ? tokens / 2 : tokens - 1;
    std::string vulkan = speed_captured(row, vulkan_ms, fake_tokens);
    std::string cuda = speed_captured(row, cuda_ms, tokens);
    if (row.drafted) {
        vulkan += subject == "--subject=lazy" ? speed_captured_drafted(0) : speed_captured_drafted(4);
        cuda += speed_captured_drafted(4);
    }
    std::vector<double> vulkan_ms_values, cuda_ms_values;
    SpeedFault fault;
    if (!speed_times(row, {vulkan}, vulkan_ms_values, fault)) {
        std::printf("RED %s: the Vulkan run: %s\n", fault.code, speed_fault_words(fault.why, fault.text).c_str());
        return 1;
    }
    if (!speed_times(row, {cuda}, cuda_ms_values, fault)) {
        std::printf("RED %s: the CUDA run: %s\n", fault.code, speed_fault_words(fault.why, fault.text).c_str());
        return 1;
    }
    return speed_compare(row, vulkan_ms_values, cuda_ms_values) ? 0 : 1;
}

/// The control: the CUDA runs the program as it is captured, held against themselves.
inline int speed_control(const Speed& row) {
    const std::string folder = speed_run_dir();
    if (folder.empty()) {
        std::printf("SKIP needs the runner's folder: %s must name it\n", kRunDir);
        return kSkipped;
    }
    std::vector<std::string> cuda;
    for (int i = 0; i < 3; ++i) {
        const std::string out = speed_read_file(speed_capture_path(folder, "cuda-" + std::to_string(i) + ".log"));
        if (out.empty()) {
            std::printf("SKIP needs the captured runs: cuda-%d.log must be in %s\n", i, folder.c_str());
            return kSkipped;
        }
        cuda.push_back(out);
    }
    std::vector<double> cuda_ms;
    SpeedFault fault;
    if (!speed_times(row, cuda, cuda_ms, fault)) {
        std::printf("RED %s: the captured CUDA run: %s\n", fault.code, speed_fault_words(fault.why, fault.text).c_str());
        return 1;
    }
    return speed_compare(row, cuda_ms, cuda_ms) ? 0 : 1;
}

/// One case of a reader: the line the engine wrote, the row it is read for, and the words the reader must fail with
/// (empty: it must take the number).
struct SpeedCase {
    SpeedLine line;    ///< the row the line is read for
    bool drafted;      ///< the row asks for the drafting
    const char* text;  ///< the line the engine wrote
    const char* words; ///< the words the reader must fail with (empty: it must take the number)
};

/// The reader's own cases: every one of them must hold, or the program says which one does not.
inline bool speed_reader_cases(std::string& why) {
    const SpeedCase cases[] = {
        {SpeedLine::Prefill, false, "basalt generate: batched prefill 511 tokens in 900 ms", ""},
        {SpeedLine::Prefill, false, "prefill                  511 tokens in 564.1 ms  ->  3628.74 tok/s", ""},
        {SpeedLine::Prefill, false,
         "basalt generate: batched prefill 64 tokens in 90 ms\nbasalt generate: batched prefill 511 tokens in 900 ms", ""},
        {SpeedLine::Prefill, false, "basalt generate: batched prefill 4294967807 tokens in 900 ms",
         "the line carries no count of the tokens"},
        {SpeedLine::Prefill, false, "basalt generate: batched prefill 511 tokens in -5 ms",
         "the run's time is negative"},
        {SpeedLine::Prefill, false, "basalt generate: batched prefill 511 tokens in nan ms",
         "the run's time is not a number"},
        {SpeedLine::Prefill, false, "basalt generate: batched prefill 511 tokens in inf ms",
         "the run's time is not finite"},
        {SpeedLine::Prefill, false, "basalt generate: batched prefill 511 tokens in 12x ms",
         "the run's time is not a whole number"},
        {SpeedLine::Prefill, false, "basalt generate: batched prefill 511 tokens in 0 ms", "the run's time is zero"},
        {SpeedLine::Prefill, false, "basalt generate: batched prefill 255 tokens in 300 ms",
         "the run did not read the whole prompt"},
        {SpeedLine::Prefill, false, "basalt generate: batched prefill 511 tokens",
         "the line carries no count of the tokens"},
        {SpeedLine::Prefill, false, "basalt generate: decode 1 tokens in 40.2 ms",
         "the run says nothing about the prompt's read"},
        {SpeedLine::Prefill, false, "basalt serve: batched prefill 511 tokens in 900 ms",
         "the run says nothing about the prompt's read"},
        {SpeedLine::Prefill, false, "the figures: prefill 511 tokens in 900 ms",
         "the run says nothing about the prompt's read"},
        {SpeedLine::Decode, false, "basalt generate: prompt 100 ms, 32 tokens in 900 ms", ""},
        {SpeedLine::Decode, false, "decode                   32 tokens in 204.6 ms  ->  156.39 tok/s", ""},
        {SpeedLine::Decode, false,
         "speculation              12 rounds of 8, drafts accepted 20 of 27 (0.741), 2.67 tokens per round\ndecode      "
         "             32 tokens in 204.6 ms  ->  156.39 tok/s",
         "the run drafted, and the row is the plain decode"},
        {SpeedLine::Decode, true,
         "speculation              12 rounds of 8, drafts accepted 20 of 27 (0.741), 2.67 tokens per round\ndecode      "
         "             32 tokens in 204.6 ms  ->  156.39 tok/s",
         ""},
        {SpeedLine::Decode, false, "decode 31 tokens in 1 ms\nbasalt generate: prompt 10 ms, 32 tokens in 900 ms", ""},
        {SpeedLine::Decode, false, "drafts accepted 1 of 1\nbasalt generate: prompt 10 ms, 32 tokens in 900 ms", ""},
        {SpeedLine::Decode, true, "drafts accepted 1 of 1\nbasalt generate: prompt 10 ms, 32 tokens in 900 ms",
         "the run says nothing about its drafting"},
        {SpeedLine::Decode, false, "", "the engine did not start"},
        {SpeedLine::Decode, false, "basalt generate: prompt 100 ms, 31 tokens in 900 ms",
         "the run did not decode the tokens the row names"},
        {SpeedLine::Decode, false, "basalt generate: prompt 100 ms, 32 tokens in 0 ms", "the run's time is zero"},
        {SpeedLine::Decode, false, "basalt generate: prompt 100 ms, 32 tokens in -5 ms", "the run's time is negative"},
        {SpeedLine::Decode, false,
         "basalt generate: prompt path warmup: 64 and 64 tokens, short warmup 64 tokens in 0.1 s",
         "the run says nothing about the decode"},
        {SpeedLine::Decode, true,
         "basalt generate: prompt 100 ms, 32 tokens in 900 ms\nbasalt generate: windows 4 of 4.00 tokens: 2 of 4 drafts "
         "accepted; draft 1.00 ms, verify 2.00 ms per window",
         ""},
        {SpeedLine::Decode, true,
         "basalt generate: prompt 100 ms, 32 tokens in 900 ms\nbasalt generate: windows 4 of 0.00 tokens: 0 of 0 drafts "
         "accepted; draft 0.00 ms, verify 2.00 ms per window",
         "the run drafted nothing"},
        {SpeedLine::Decode, true, "basalt generate: prompt 100 ms, 32 tokens in 900 ms",
         "the run says nothing about its drafting"},
    };
    for (const SpeedCase& one : cases) {
        const Speed row{"a case", one.line, 512, 32, "", one.drafted, "", "too-slow"};
        double ms = 0.0;
        SpeedFault fault;
        const bool read = speed_read(row, one.text, ms, fault);
        if (one.words[0] == '\0') {
            if (!read) {
                why = std::string("the reader refuses a line it must take: ") + fault.why;
                return false;
            }
            continue;
        }
        if (read) {
            why = std::string("the reader takes a line it must refuse: ") + one.text;
            return false;
        }
        if (fault.why != one.words) {
            why = std::string("the reader says '") + fault.why + "' where it must say '" + one.words + "'";
            return false;
        }
    }
    return true;
}

/// The whole check of one row: the five subjects the runner runs.
inline int speed_main(const Speed& row, int argc, char** argv) {
    const std::string first = argc > 1 ? argv[1] : "";
    if (first.rfind(kEndsWith, 0) == 0) {   // the engine of the capture's own check
        std::printf("%s\n", kEngineLine);
        std::fprintf(stderr, "%s\n", kEngineErrorLine);
        return std::atoi(first.c_str() + std::strlen(kEndsWith));
    }
    std::string why;
    if (!speed_reader_cases(why)) {
        std::printf("RED wrong-value: the program's own reader is wrong: %s\n", why.c_str());
        return 1;
    }
    const std::string folder = speed_run_dir();
    if (!folder.empty() && !speed_capture_cases(argv[0], folder, why)) {
        std::printf("RED unexpected: the program's own capture is wrong: %s\n", why.c_str());
        return 1;
    }
    const std::string subject = argc > 1 ? argv[1] : "--subject=real";
    if (subject == "--subject=real") return speed_real(row);
    if (subject == "--subject=control") return speed_control(row);
    return speed_fake(row, subject);
}

}  // namespace redsupport
