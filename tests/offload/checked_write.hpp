// tests/offload/checked_write.hpp - a file written by a test tool, and whether it could be written.
#pragma once

#include <fstream>
#include <functional>
#include <string>

// A file written and checked: the stream's state after the write says whether it went. A file that could not be written is a failure, not a file.
inline bool write_checked(const std::string& file, const std::function<void(std::ofstream&)>& put, std::string& why) {
    std::ofstream f(file, std::ios::binary);
    if (!f) { why = file + ": cannot be written"; return false; }
    put(f);
    f.flush();
    if (!f) { why = file + ": the write failed"; return false; }
    return true;
}
