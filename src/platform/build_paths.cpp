// src/platform/build_paths.cpp - where a program finds the folder it was installed in or built from: install_root, and the record of its own build beside it (basalt-build.paths). See
// include/basalt/platform/file.hpp.
#include "basalt/platform/file.hpp"

#include "basalt/log.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <set>
#include <string>
#include <system_error>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <grp.h>      // getgrgid_r
#include <pwd.h>      // getpwuid_r
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace basalt::platform {

std::string install_root_for(const std::string& exe, const std::string& source_root) {
    std::string dir = exe;
    for (int up = 0; up < 2; ++up) {   // the executable's name, then its directory
        const size_t cut = dir.find_last_of("/\\");
        if (cut == std::string::npos || cut == 0) return std::string();
        dir.resize(cut);
    }
    // pyproject.toml is at the top of a checkout and of an unpacked release, never in a build directory
    uint64_t size = 0;
    const auto holds_tree = [&size](const std::string& d) { return file_size(d + "/pyproject.toml", size); };
    if (source_root.empty() || holds_tree(dir) || !holds_tree(source_root)) return dir;
    return source_root;
}

BuildPaths parse_build_paths(const std::string& text) {
    BuildPaths out;
    size_t at = 0;
    while (at < text.size()) {
        size_t end = text.find('\n', at);
        if (end == std::string::npos) end = text.size();
        std::string line = text.substr(at, end - at);
        at = end + 1;
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (line.compare(0, 12, "source_root=") == 0) out.source_root = line.substr(12);
        else if (line.compare(0, 5, "venv=") == 0) out.venv = line.substr(5);
        else if (line.compare(0, 8, "bin_dir=") == 0) out.bin_dir = line.substr(8);
    }
    return out;
}

const char* build_paths_refusal(bool regular, uint32_t owner, uint32_t mode, uint32_t program_owner) {
    if (!regular) return "not a regular file";
    if (owner != 0 && owner != program_owner) return "owned by another user";
    if ((mode & 0022) != 0) return "writable by group or others";
    return nullptr;
}

namespace {
// The text of the record at `path` when it may be believed, else false. POSIX: the file is opened without following a link, and what is checked is the
// OPENED file (fstat on the descriptor), not the path before it was opened: a regular file, owned by root or by `program_owner`, not writable by group or others.
// Windows has no owner or mode to check here: the file is read as it is. `why` is empty when there is no record, and else says why one that is there is not believed.
bool read_build_paths_record(const std::string& path, uint32_t program_owner, std::string& text, std::string& why) {
    why.clear();
#if defined(_WIN32)
    (void) program_owner;
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    text.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return true;
#else
    // O_NONBLOCK: opening a named pipe for reading waits for a writer, and whoever can write in the folder could stop every start with one; here it opens at once and
    // the check below refuses it (a regular file is not affected)
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) {
        if (errno == ELOOP || errno == EMLINK) why = "a link";   // O_NOFOLLOW on a link: ELOOP, or EMLINK on FreeBSD
        else if (errno != ENOENT && errno != ENOTDIR) why = "cannot be opened";
        return false;
    }
    struct stat st{};
    bool ok = false;
    if (::fstat(fd, &st) != 0) {
        why = "cannot be examined";
    } else if (const char* refusal = build_paths_refusal(S_ISREG(st.st_mode), (uint32_t) st.st_uid, (uint32_t) (st.st_mode & 07777), program_owner)) {
        why = refusal;
    } else {
        ok = true;
        char buf[4096];
        text.clear();
        for (ssize_t n; (n = ::read(fd, buf, sizeof buf)) > 0 && text.size() < (1u << 16);) text.append(buf, (size_t) n);
    }
    ::close(fd);
    return ok;
#endif
}

// One line per record and per process, however often the program asks (install_root() and python_interpreter() both do). The file's name is fixed; the
// folder's path is the only variable part, and a control character in it (a folder name can hold any byte but '/') becomes '?'.
void report_refused_record(const std::filesystem::path& dir, const std::string& why) {
    static std::mutex mu;
    static std::set<std::string> told;
    std::string folder = dir.string();
    for (char& c : folder)
        if ((unsigned char) c < 0x20 || (unsigned char) c == 0x7f) c = '?';
    {
        std::lock_guard<std::mutex> lock(mu);
        if (!told.insert(folder + "\n" + why).second) return;   // a record that is refused for another reason than before is said again
    }
    basalt::log::warn("basalt platform", "%s/basalt-build.paths is not used: %s", folder.c_str(), why.c_str());
}

// The owner of the program file `real` (0 where there is none to ask)
uint32_t program_owner_of(const std::filesystem::path& real, bool& ok) {
    ok = true;
#if !defined(_WIN32)
    struct stat ps{};
    if (::stat(real.c_str(), &ps) != 0) ok = false;
    return (uint32_t) ps.st_uid;
#else
    (void) real;
    return 0;
#endif
}

// Whether the folder a record was written for is the folder the program is in: the same folder, a link to it or the real one alike
bool names_folder(const std::string& recorded, const std::filesystem::path& own) {
    std::error_code ec;
    return !recorded.empty() && std::filesystem::equivalent(std::filesystem::path(recorded), own, ec) && !ec;
}

// One line per condition and process, as above, for a path the record names; a control character in the path becomes '?'.
void tell_once(const std::string& text) {
    static std::mutex mu;
    static std::set<std::string> told;
    std::string line = text;
    for (char& c : line)
        if ((unsigned char) c < 0x20 || (unsigned char) c == 0x7f) c = '?';
    {
        std::lock_guard<std::mutex> lock(mu);
        if (!told.insert(line).second) return;
    }
    basalt::log::warn("basalt platform", "%s", line.c_str());
}

// How far what `path` names (a link followed) may be believed to hold what is meant: its owner and mode. A path that is not there is not this check's
// business (the caller already looks for it). Windows has no owner or mode to check here.
RunTrust path_trust(const std::string& path, uint32_t program_owner, const char*& why) {
    why = nullptr;
#if defined(_WIN32)
    (void) path;
    (void) program_owner;
    return RunTrust::trusted;
#else
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) return RunTrust::trusted;
    const RunTrust t = run_trust((uint32_t) st.st_uid, (uint32_t) (st.st_mode & 07777), program_owner, &why);
    if (t != RunTrust::group_writable || !only_owner_in_group((uint32_t) st.st_uid, (uint32_t) st.st_gid)) return t;
    why = nullptr;   // the group is the owner's own: nobody else can write there
    return RunTrust::trusted;
#endif
}

// The source folder of the record: kept when nobody else decides what is in it. A folder of another user, or one that anyone can write, is dropped and
// the line says what to do; one the group can write is kept and said once, since the group's members then decide what runs from it.
void vet_source(BuildPaths& r, uint32_t program_owner) {
    if (r.source_root.empty()) return;
    const char* why = nullptr;
    switch (path_trust(r.source_root, program_owner, why)) {
        case RunTrust::trusted: return;
        case RunTrust::group_writable:
            tell_once("basalt-build.paths: the source folder " + r.source_root + " is " + why + ": whoever is in that group decides what runs from it");
            return;
        case RunTrust::refused:
            tell_once("basalt-build.paths: the source folder " + r.source_root + " is not used: it is " + why +
                      "; build as the account that runs the program, or keep the program's files beside it");
            r.source_root.clear();
            return;
    }
}

// The environment of the record: its interpreter is run, so the environment, its bin folder and the interpreter (a link followed) are all looked at.
// The folders may be group-writable (said once, as for the source folder); the interpreter must not be.
void vet_venv(BuildPaths& r, uint32_t program_owner) {
    if (r.venv.empty()) return;
    const std::string python = r.venv + "/bin/python";
    const std::string parts[3] = {r.venv, r.venv + "/bin", python};
    for (int i = 0; i < 3; ++i) {
        const char* why = nullptr;
        RunTrust t = path_trust(parts[i], program_owner, why);
        if (t == RunTrust::group_writable && i < 2) {
            tell_once("basalt-build.paths: the Python environment folder " + parts[i] + " is " + why + ": whoever is in that group decides what runs from it");
            continue;
        }
        if (t == RunTrust::trusted) continue;
        tell_once("basalt-build.paths: the Python environment " + r.venv + " is not used: " + parts[i] + " is " + why + "; make it with the account that runs the program");
        r.venv.clear();
        return;
    }
}
}  // namespace

bool is_private_group(const std::string& user, uint32_t user_gid, const std::string& group, uint32_t gid, const std::vector<std::string>& members) {
    if (user.empty() || user != group || user_gid != gid) return false;
    return std::all_of(members.begin(), members.end(), [&](const std::string& m) { return m == user; });
}

bool only_owner_in_group(uint32_t owner, uint32_t gid) {
#if defined(_WIN32)
    (void) owner;
    (void) gid;
    return false;
#else
    constexpr size_t kEntryBytes = 64 * 1024;   // one entry with its names; a group too long for it has many members
    std::vector<char> user_text(kEntryBytes), group_text(kEntryBytes);
    struct passwd user{}, *found_user = nullptr;
    struct group grp{}, *found_group = nullptr;
    if (::getpwuid_r((uid_t) owner, &user, user_text.data(), user_text.size(), &found_user) != 0 || found_user == nullptr) return false;
    if (::getgrgid_r((gid_t) gid, &grp, group_text.data(), group_text.size(), &found_group) != 0 || found_group == nullptr) return false;
    std::vector<std::string> members;
    for (char** m = grp.gr_mem; m != nullptr && *m != nullptr; ++m) members.emplace_back(*m);
    return is_private_group(user.pw_name, (uint32_t) user.pw_gid, grp.gr_name, gid, members);
#endif
}

RunTrust run_trust(uint32_t owner, uint32_t mode, uint32_t program_owner, const char** why) {
    const auto say = [why](const char* text) {
        if (why != nullptr) *why = text;
    };
    if (owner != 0 && owner != program_owner) {
        say("owned by another user");
        return RunTrust::refused;
    }
    if ((mode & 0002) != 0) {
        say("writable by everyone");
        return RunTrust::refused;
    }
    if ((mode & 0020) != 0) {
        say("writable by its group");
        return RunTrust::group_writable;
    }
    say(nullptr);
    return RunTrust::trusted;
}

BuildPaths build_paths_for(const std::string& exe) {
    // the program file itself, not a link to it: its folder and its owner are those of the real file
    std::error_code ec;
    const std::filesystem::path real = std::filesystem::canonical(std::filesystem::path(exe), ec);
    if (ec) return {};
    bool owner_known = false;
    const uint32_t program_owner = program_owner_of(real, owner_known);
    if (!owner_known) return {};
    const std::filesystem::path own = real.parent_path();
    std::string text;
    std::string why;
    if (!read_build_paths_record((own / "basalt-build.paths").string(), program_owner, text, why)) {
        if (!why.empty()) report_refused_record(own, why);
        return {};
    }
    BuildPaths record = parse_build_paths(text);
    if (!names_folder(record.bin_dir, own)) {
        report_refused_record(own, "written for another folder");
        return {};
    }
    vet_source(record, program_owner);   // nothing is run from a folder somebody else decides the content of
    vet_venv(record, program_owner);
    return record;
}

std::string install_root() {
    const std::string exe = module_path();
    return install_root_for(exe, build_paths_for(exe).source_root);
}

}  // namespace basalt::platform
