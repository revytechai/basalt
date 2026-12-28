// tests/offload/temp_dir.hpp - a folder of a test's own in the system's temporary folder, removed with the object.
#pragma once

#include "basalt/platform/clock.hpp"
#include "basalt/platform/system.hpp"

#include <filesystem>
#include <string>

namespace synth {

struct TempDir {
    std::filesystem::path path;
    /// The name holds the process number and the clock, and the folder is this object's only because this call made it: two processes that read the same clock value, or two objects of one process,
    /// never share one (each removes its folder at the end, under the other's files). `clock` is for the test of that.
    explicit TempDir(long long clock = std::chrono::steady_clock::now().time_since_epoch().count()) {
        const std::string name = "basalt-pack-reader-test-" + std::to_string((long long) basalt::platform::process_id()) + "-" + std::to_string(clock);
        path = std::filesystem::temp_directory_path() / name;
        for (int n = 1; !std::filesystem::create_directory(path); ++n) path = std::filesystem::temp_directory_path() / (name + "-" + std::to_string(n));
    }
    ~TempDir() { std::error_code ignored; std::filesystem::remove_all(path, ignored); }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

}  // namespace synth
