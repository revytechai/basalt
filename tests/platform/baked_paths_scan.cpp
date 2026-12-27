// tests/platform/baked_paths_scan.cpp - looks for whole folder paths inside files, the way `strings` would show them: a program, an archive's
// member or an installed file must hold no path of the machine that built it (tests/cmake/baked_paths_test.cmake runs it).
//
//   baked_paths_scan --path /a/source --path /a/build ... -- FILE...
//
// A path is found when the bytes of it stand at a place where no longer path name can run into it: not preceded by a letter, a digit, '_', '-', '.'
// or '/' (so /x/a/source is another path), and not followed by a letter, a digit, '_', '-', '.' or '/' (so /a/sourced and /a/source.old are other
// paths): it may be followed by '/', a zero byte or the end of the file, and by any character that cannot continue a path name (a space, a quote,
// a colon, a closing bracket), which is how a path ends in a message. Each finding names the file, the path and the offset. Exit 0 when there is
// none, 1 when there is one, 2 when a file cannot be read or the arguments are wrong.
#include <cctype>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {
bool path_char(unsigned char c) { return std::isalnum(c) != 0 || c == '_' || c == '-' || c == '.' || c == '/'; }

// the findings of `needle` in `data` (a whole file's bytes), by offset
std::vector<size_t> find_paths(const std::string& data, const std::string& needle) {
    std::vector<size_t> found;
    for (size_t at = data.find(needle); at != std::string::npos; at = data.find(needle, at + 1)) {
        const size_t end = at + needle.size();
        const bool before = at == 0 || !path_char((unsigned char) data[at - 1]);
        // a path ends where no longer path name can run into it: '/', a zero byte or the end of the file, and every character
        // that cannot continue a path name (a space, a quote, a colon, a closing bracket)
        const bool after = end == data.size() || data[end] == '/' || !path_char((unsigned char) data[end]);
        if (before && after) found.push_back(at);
    }
    return found;
}
}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> paths;
    std::vector<std::string> files;
    bool in_files = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (in_files) files.push_back(a);
        else if (a == "--") in_files = true;
        else if (a == "--path" && i + 1 < argc) paths.push_back(argv[++i]);
        else {
            std::fprintf(stderr, "baked_paths_scan: unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (paths.empty() || files.empty()) {
        std::fprintf(stderr, "usage: baked_paths_scan --path P [--path P ...] -- FILE...\n");
        return 2;
    }
    int rc = 0;
    for (const std::string& file : files) {
        std::ifstream in(file, std::ios::binary);
        if (!in) {
            std::fprintf(stderr, "baked_paths_scan: cannot read %s\n", file.c_str());
            return 2;
        }
        const std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        for (const std::string& p : paths) {
            if (p.empty()) continue;
            for (size_t at : find_paths(data, p)) {
                std::printf("%s holds the path %s at offset %zu\n", file.c_str(), p.c_str(), at);
                rc = 1;
            }
        }
        if (rc == 0) std::printf("%s: no path found\n", file.c_str());
    }
    return rc;
}
