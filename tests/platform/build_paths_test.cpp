// tests/platform/build_paths_test.cpp - the record basalt-build.paths beside a build's programs (include/basalt/platform/file.hpp,
// BuildPaths): what it says, when it is believed and when it is refused. CPU only. The owner rule is checked on the pure function
// (only root can make a file of another owner); the rest runs on files in a scratch folder.
#include "basalt/platform/file.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>

#if !defined(_WIN32)
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using namespace basalt::platform;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("build_paths %-70s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    failures |= !ok;
}

void write(const fs::path& p, const std::string& text, mode_t mode = 0644) {
    std::ofstream(p, std::ios::binary) << text;
#if !defined(_WIN32)
    ::chmod(p.c_str(), mode);
#else
    (void) mode;
#endif
}

void check_text() {
    const BuildPaths p = parse_build_paths("source_root=/a/src\r\nbin_dir=/a/build/bin\nvenv=/a/build/.venv \nother=1\n");
    check(p.source_root == "/a/src" && p.bin_dir == "/a/build/bin" && p.venv == "/a/build/.venv", "the three lines are read, CR and trailing blanks dropped");
    const BuildPaths q = parse_build_paths("nothing here\n");
    check(q.source_root.empty() && q.venv.empty() && q.bin_dir.empty(), "a text without them gives empty fields");
}

void check_owner_rule() {
    check(build_paths_refusal(true, 1000, 0644, 1000) == nullptr, "the program's owner, mode 0644: believed");
    check(build_paths_refusal(true, 0, 0644, 1000) == nullptr, "root's file, mode 0644: believed");
    check(build_paths_refusal(true, 1001, 0644, 1000) != nullptr, "another user's file: refused");
    check(build_paths_refusal(true, 1000, 0664, 1000) != nullptr, "writable by group: refused");
    check(build_paths_refusal(true, 1000, 0646, 1000) != nullptr, "writable by others: refused");
    check(build_paths_refusal(false, 1000, 0644, 1000) != nullptr, "not a regular file: refused");
}

// what the record says, as the build writes it, for the programs' folder `bin`
std::string record_for(const fs::path& bin) { return "source_root=/the/source\nbin_dir=" + bin.string() + "\nvenv=/the/venv\n"; }

#if !defined(_WIN32)
// build_paths_for(prog) as the program sees it, and what it said on stderr meanwhile
struct Asked {
    BuildPaths paths;
    std::string said;
    bool failed = false;   // the scratch file could not be made: nothing was asked
};
Asked ask(const std::string& prog, const fs::path& scratch, int round) {
    const std::string log = (scratch / ("stderr" + std::to_string(round))).string();
    std::fflush(stderr);
    const int saved = ::dup(2);
    std::FILE* f = std::freopen(log.c_str(), "w", stderr);
    Asked a;
    if (f == nullptr) {   // the scratch file is not there: stderr is not usable any more, and the program was not asked
        a.failed = true;
        a.said = "the scratch file " + log + " cannot be made: the test cannot go on";
        return a;
    }
    a.paths = build_paths_for(prog);
    std::fflush(f);
    ::dup2(saved, 2);
    ::close(saved);
    std::ifstream in(log);
    a.said.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return a;
}

// The same, but the test cannot go on without the scratch file: it ends with the reason.
Asked must_ask(const std::string& prog, const fs::path& scratch, int round) {
    const Asked a = ask(prog, scratch, round);
    if (a.failed) {
        std::printf("build_paths %s\n", a.said.c_str());
        std::exit(1);
    }
    return a;
}

void check_record_beside_program(const fs::path& t) {
    std::error_code ec;
    const fs::path bin = fs::canonical(t, ec) / "build" / "bin";
    fs::create_directories(bin);
    write(bin / "basalt", "program", 0755);
    const std::string prog = (bin / "basalt").string();
    int round = 0;

    Asked a = must_ask(prog, t, ++round);
    check(a.paths.source_root.empty() && a.said.empty(), "no record: nothing is used and nothing is said");

    write(bin / "basalt-build.paths", record_for(bin));
    a = must_ask(prog, t, ++round);
    check(a.paths.source_root == "/the/source" && a.paths.venv == "/the/venv" && a.said.empty(), "a record written for the folder is believed");

    // a link to the program: the real file's folder counts
    fs::create_directories(t / "links");
    fs::create_symlink(bin / "basalt", t / "links" / "basalt");
    a = must_ask((t / "links" / "basalt").string(), t, ++round);
    check(a.paths.source_root == "/the/source" && a.said.empty(), "started through a link to the program, the real folder counts");

    // a bin_dir written as a link to the folder is the same folder
    fs::create_symlink(bin, t / "binlink");
    write(bin / "basalt-build.paths", "source_root=/the/source\nbin_dir=" + (t / "binlink").string() + "\n");
    a = must_ask(prog, t, ++round);
    check(a.paths.source_root == "/the/source", "bin_dir naming the folder through a link is the same folder");

    // the folder copied somewhere else (another machine, an image): refused, with the reason
    write(bin / "basalt-build.paths", record_for(bin));
    const fs::path copy = t / "elsewhere" / "bin";
    fs::create_directories(copy);
    fs::copy_file(bin / "basalt", copy / "basalt");
    fs::copy_file(bin / "basalt-build.paths", copy / "basalt-build.paths");
    ::chmod((copy / "basalt").c_str(), 0755);
    a = must_ask((copy / "basalt").string(), t, ++round);
    check(a.paths.source_root.empty() && a.said.find("written for another folder") != std::string::npos, "the folder copied elsewhere: refused, written for another folder");
    check(a.said.find((copy / "basalt-build.paths").string()) != std::string::npos, "the line names the file, in the folder it was found");
    const Asked again = must_ask((copy / "basalt").string(), t, ++round);
    check(again.paths.source_root.empty() && again.said.empty(), "the same record is said once per process");

    // the build folder moved: the record names a folder that is not there any more
    const fs::path moved = t / "build2";
    fs::rename(t / "build", moved);
    a = must_ask((moved / "bin" / "basalt").string(), t, ++round);
    check(a.paths.source_root.empty() && a.said.find("written for another folder") != std::string::npos, "the build folder moved: refused");
    fs::rename(moved, t / "build");

    // a record anyone in the group can write, a link, a pipe
    write(bin / "basalt-build.paths", record_for(bin), 0664);
    a = must_ask(prog, t, ++round);
    check(a.paths.source_root.empty() && a.said.find("writable by group or others") != std::string::npos, "a record the group can write: refused");
    fs::remove(bin / "basalt-build.paths");
    write(t / "real.paths", record_for(bin));
    fs::create_symlink(t / "real.paths", bin / "basalt-build.paths");
    a = must_ask(prog, t, ++round);
    check(a.paths.source_root.empty() && a.said.find("a link") != std::string::npos, "a record that is a link: refused");
    fs::remove(bin / "basalt-build.paths");
    ::mkfifo((bin / "basalt-build.paths").c_str(), 0644);
    a = must_ask(prog, t, ++round);
    check(a.paths.source_root.empty() && a.said.find("not a regular file") != std::string::npos, "a record that is a named pipe: refused, and the program does not wait");
    fs::remove(bin / "basalt-build.paths");
}

// the record names a source folder and an environment of the given modes: what is kept, what is dropped, what is said
void check_run_trust(const fs::path& t) {
    std::error_code ec;
    const fs::path bin = fs::canonical(t, ec) / "trust" / "bin";
    fs::create_directories(bin);
    write(bin / "basalt", "program", 0755);
    const std::string prog = (bin / "basalt").string();
    int round = 100;
    const auto record = [&](const fs::path& source, const fs::path& venv) {
        write(bin / "basalt-build.paths", "source_root=" + source.string() + "\nbin_dir=" + bin.string() + "\nvenv=" + venv.string() + "\n");
    };
    const auto folder = [&](const char* name, mode_t mode) {
        const fs::path d = fs::canonical(t, ec) / "trust" / name;
        fs::create_directories(d);
        ::chmod(d.c_str(), mode);
        return d;
    };
    // an environment: <name>/bin/python, a file of its own (a copy of the interpreter, not a link)
    const auto venv = [&](const char* name, mode_t top, mode_t binmode, mode_t python) {
        const fs::path v = folder(name, 0755);
        fs::create_directories(v / "bin");
        write(v / "bin" / "python", "interpreter", python);
        ::chmod((v / "bin").c_str(), binmode);
        ::chmod(v.c_str(), top);
        return v;
    };
    const fs::path good_src = folder("src-good", 0755), group_src = folder("src-group", 0775), open_src = folder("src-open", 0777);
    const fs::path good_venv = venv("venv-good", 0755, 0755, 0755);

    record(good_src, good_venv);
    Asked a = must_ask(prog, t, ++round);
    check(a.paths.source_root == good_src.string() && a.paths.venv == good_venv.string() && a.said.empty(), "a source folder and an environment nobody else can write: kept, nothing said");

    // the scratch folders have the group this system gives them: the user's private one (nothing to say) or a shared one
    struct stat st{};
    const bool own_group = ::stat(group_src.c_str(), &st) == 0 && only_owner_in_group((uint32_t) st.st_uid, (uint32_t) st.st_gid);
    std::printf("build_paths the group of the scratch folders is %s\n", own_group ? "the user's private one" : "a shared one");
    record(group_src, good_venv);
    a = must_ask(prog, t, ++round);
    check(a.paths.source_root == group_src.string() && (own_group ? a.said.empty() : a.said.find("writable by its group: whoever is in that group decides what runs") != std::string::npos),
          "a source folder the group can write: kept, and said when others are in the group");

    record(open_src, good_venv);
    a = must_ask(prog, t, ++round);
    check(a.paths.source_root.empty() && a.paths.venv == good_venv.string(), "a source folder anyone can write: not used");
    check(a.said.find("writable by everyone") != std::string::npos && a.said.find("build as the account that runs the program") != std::string::npos,
          "the line says why and what to do");

    const fs::path group_dirs = venv("venv-group", 0775, 0775, 0755);
    record(good_src, group_dirs);
    a = must_ask(prog, t, ++round);
    check(a.paths.venv == group_dirs.string() && (own_group ? a.said.empty() : a.said.find("Python environment folder") != std::string::npos),
          "an environment whose folders the group can write: kept, and said when others are in the group");

    const fs::path group_python = venv("venv-python-group", 0755, 0755, 0775);
    record(good_src, group_python);
    a = must_ask(prog, t, ++round);
    check(own_group ? a.paths.venv == group_python.string() && a.said.empty() : a.paths.venv.empty() && a.said.find("venv-python-group/bin/python is writable by its group") != std::string::npos,
          "an interpreter the group can write: refused when others are in the group");

    const fs::path open_python = venv("venv-python-open", 0755, 0755, 0777);
    record(good_src, open_python);
    a = must_ask(prog, t, ++round);
    check(a.paths.venv.empty() && a.paths.source_root == good_src.string(), "an interpreter anyone can write: the environment is not used, the source folder is");

    const fs::path open_bin = venv("venv-bin-open", 0755, 0777, 0755);
    record(good_src, open_bin);
    a = must_ask(prog, t, ++round);
    check(a.paths.venv.empty(), "an environment whose bin folder anyone can write: not used");

    const fs::path open_top = venv("venv-top-open", 0777, 0755, 0755);
    record(good_src, open_top);
    a = must_ask(prog, t, ++round);
    check(a.paths.venv.empty(), "an environment folder anyone can write: not used");
}
#endif

void check_private_group_rule() {
    check(is_private_group("ann", 1000, "ann", 1000, {}), "the user's own group, nobody listed: private");
    check(is_private_group("ann", 1000, "ann", 1000, {"ann"}), "the user alone is listed: private");
    check(!is_private_group("ann", 1000, "ann", 1000, {"ann", "bob"}), "another member: shared");
    check(!is_private_group("ann", 100, "users", 100, {}), "a common first group: shared, its members are not listed there");
    check(!is_private_group("ann", 1000, "staff", 50, {}), "a second group: shared");
    check(!is_private_group("", 0, "", 0, {}), "no names: not private");
    check(!only_owner_in_group(0xfffffff0u, 0xfffffff0u), "a user and a group the system does not know: not private");
}

void check_run_trust_rule() {
    const char* why = nullptr;
    check(run_trust(1000, 0755, 1000, &why) == RunTrust::trusted && why == nullptr, "the program's owner, mode 0755: trusted");
    check(run_trust(0, 0755, 1000, &why) == RunTrust::trusted, "root's, mode 0755: trusted");
    check(run_trust(0, 0700, 1000, nullptr) == RunTrust::trusted, "no reason wanted: no crash");
    check(run_trust(1001, 0755, 1000, &why) == RunTrust::refused && why != nullptr, "another user's: refused, with the reason");
    check(run_trust(1000, 0757, 1000, &why) == RunTrust::refused, "writable by everyone: refused");
    check(run_trust(1000, 0775, 1000, &why) == RunTrust::group_writable && why != nullptr, "writable by the group: kept, said");
    check(run_trust(1001, 0775, 1000, &why) == RunTrust::refused, "another user's and group-writable: refused");
}
// A scratch file that cannot be made: the test says so and ends. It is the last case: a failed freopen leaves stderr
// unusable, so nothing after it can be said.
void scratch_that_cannot_be_made(const fs::path& t) {
    const Asked a = ask("/nowhere/basalt", t / "no-folder", 1);
    check(a.said.find("cannot be made") != std::string::npos, "a scratch file that cannot be made is reported: " + a.said);
}
}  // namespace

int main() {
    check_text();
    check_owner_rule();
    check_run_trust_rule();
    check_private_group_rule();
#if !defined(_WIN32)
    const fs::path t = fs::path(temp_dir()) / ("basalt-build-paths-" + std::to_string((long long) ::getpid()));
    fs::create_directories(t);
    check_record_beside_program(t);
    check_run_trust(t);
    scratch_that_cannot_be_made(t);
    std::error_code ec;
    fs::remove_all(t, ec);
#endif
    return failures ? 1 : 0;
}
