// tests/offload/temp_dir_test.cpp - no two tests share a temporary folder (temp_dir.hpp), even when they read the same clock value.
//   temp_dir_test          two folders of one process at one clock value
//   temp_dir_test first    makes its folder, prints it, and waits for the other process to be done; its file must still be there and its folder its own
//   temp_dir_test second   reads the first's folder from its input, makes and removes its own at the same clock value, then says it is done
// temp_dir_run.cmake starts the last two at once, the output of the first into the second.
#include "temp_dir.hpp"

#include <cstdio>
#include <fstream>
#include <iostream>
#include <thread>

namespace fs = std::filesystem;

namespace {

constexpr long long kClock = 123456789;
constexpr const char *kMine = "mine", *kDone = "done";

int fail(const std::string& what) {
    std::fprintf(stderr, "FAIL temp_dir_test: %s\n", what.c_str());
    return 1;
}

int one_process() {
    fs::path a_path, b_path;
    {
        synth::TempDir a(kClock);
        a_path = a.path;
        std::ofstream(a.path / kMine) << "a";
        {
            synth::TempDir b(kClock);
            b_path = b.path;
            if (a.path == b.path) return fail("two folders of one process have one name: " + a.path.string());
        }
        if (!fs::exists(a.path / kMine)) return fail("the second folder's end took the first one's file");
    }
    if (fs::exists(a_path) || fs::exists(b_path)) return fail("a folder is left behind");
    std::printf("temp_dir_test: two folders of one process at one clock value are two\n");
    return 0;
}

int first() {
    synth::TempDir dir(kClock);
    std::ofstream(dir.path / kMine) << "first";
    std::cout << dir.path.string() << std::endl;
    for (int i = 0; i < 600; ++i) {   // 30 s at most
        if (!fs::exists(dir.path / kMine)) return fail("the other process removed this one's file");
        if (fs::exists(dir.path / kDone)) return 0;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return fail("the other process did not say that it is done");
}

int second() {
    std::string line;
    if (!std::getline(std::cin, line) || line.empty()) return fail("the first process named no folder");
    const fs::path theirs = line;
    bool shared = false;
    {
        synth::TempDir dir(kClock);
        shared = dir.path == theirs;
    }
    if (shared) return fail("both processes have the folder " + theirs.string());
    if (!fs::exists(theirs / kMine)) return fail("the first process's file is gone");
    std::ofstream(theirs / kDone) << "second";
    std::printf("temp_dir_test: two processes at one clock value have two folders\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    return mode == "first" ? first() : mode == "second" ? second() : one_process();
}
