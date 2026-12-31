// tests/program/doctor_test.cpp - what `basalt doctor` says about a machine it is handed (no GPU, no driver needed).
#include "doctor.hpp"

#include <cstdio>
#include <functional>
#include <string>
#include <vector>

using namespace basalt::program::cli;

namespace {
bool has(const std::string& text, const char* part) { return text.find(part) != std::string::npos; }

using Check = std::function<void(bool, const char*)>;
using Findings = std::vector<Finding>;

Findings cuda(bool driver, bool gpu, bool cublas) {
    return {{driver, "D", false, "driver"}, {gpu, "G", false, "gpu"}, {cublas, "C", false, "cublas"}, {false, "R", false, "ram"}};
}
int problems(const Findings& f) {
    int n = 0;
    for (const Finding& x : f) n += x.problem;
    return n;
}
const std::vector<BackendState> runs = {{"vulkan", true, "Radeon", ""}}, not_run = {{"vulkan", false, "", "no driver found"}, {"hip", false, "", "not compiled in"}};

// which backend can run, not whether CUDA can
void a_cuda_problem_and_a_backend_that_runs(const Check& check) {
    std::vector<Finding> f = cuda(false, false, false);
    check(!needs_other_backends(f, "") && !needs_other_backends(f, "auto"), "CUDA fine: no other backend is probed");
    check(needs_other_backends(f, "vulkan") && !needs_other_backends(f, "cuda"), "a forced backend is asked, CUDA is not another one");
    judge_backends(f, "", runs);
    check(f.size() == 4 && problems(f) == 0 && !f[0].warn, "CUDA fine: its findings stay as they are");
    // hidden cards, a broken driver, no cuBLAS: each alone, with a backend that runs
    for (int which = 0; which < 3; ++which) {
        f = cuda(which == 0, which == 1, which == 2);
        check(needs_other_backends(f, ""), "a CUDA problem: the other backends are asked");
        judge_backends(f, "auto", runs);
        check(problems(f) == 0 && f[(size_t) which].warn && has(f[(size_t) which].text, "CUDA") && f.back().id == "backend" && !f.back().problem &&
                  has(f.back().text, "vulkan") && has(f.back().text, "Radeon"),
              "a CUDA problem and a Vulkan card: a warning, and the backend that runs is named");
    }
}

void which_backend_is_named(const Check& check) {
    Findings f;
    f = cuda(false, true, false);
    judge_backends(f, "", {{"vulkan", true, "llvmpipe", "", true}});
    check(problems(f) == 0 && f.back().warn && has(f.back().text, "llvmpipe") && has(f.back().text, "very slow"), "a backend on the CPU only: allowed, with a warning");
    judge_backends(f = cuda(false, true, false), "", {{"vulkan", true, "llvmpipe", "", true}, {"hip", true, "Radeon", ""}});
    check(has(f.back().text, "Radeon") && !f.back().warn, "a card is named before a CPU implementation");
    f = cuda(true, true, true);
    judge_backends(f, "", not_run);
    check(problems(f) == 5 && has(f[4].text, "vulkan: no driver found") && has(f[5].text, "hip: not compiled in"), "no backend runs: every reason is a problem");
    f = cuda(true, false, false);
    judge_backends(f, "cuda", runs);
    check(f.size() == 4 && f[0].problem, "--backend cuda: CUDA's problem stays, whatever else runs");
    f = cuda(true, true, false);
    judge_backends(f, "vulkan", runs);
    check(problems(f) == 0 && f.back().id == "backend", "--backend vulkan: CUDA's problems do not stop it");
    f = cuda(false, false, false);
    judge_backends(f, "vulkan", {not_run[0]});
    check(problems(f) == 1 && has(f.back().text, "vulkan: no driver found"), "--backend vulkan that cannot run: a problem, though CUDA could");
}

void a_backend_that_fails(const Check& check) {
    Findings f;
    // a card is listed and fails its probe, a CPU device beside it: the driver's own error is the problem, and the CPU device is not offered as a way out
    f = cuda(false, false, false);
    judge_backends(f, "vulkan", {{"vulkan", false, "", "open: vkCreateDevice: VK_ERROR_INITIALIZATION_FAILED", false}});
    check(problems(f) == 1 && f.back().problem && has(f.back().text, "vulkan: open: vkCreateDevice: VK_ERROR_INITIALIZATION_FAILED") && !has(f.back().text, "very slow") && !has(f.back().text, "CPU"),
          "a listed card that fails its probe: the driver's error is a problem, not 'very slow'");
    f = {{false, "backend vulkan", false, "backend"}, {false, "R", false, "ram"}};
    judge_backends(f, "vulkan", runs);
    check(f.size() == 2, "a build without CUDA has judged its backend itself");
    check(backend_asked({"--port", "1", "--backend", "vulkan"}) == "vulkan" && backend_asked({"--backend=cuda"}) == "cuda" && backend_asked({"--port", "1"}).empty() &&
              backend_asked({"--backend"}).empty(), "the backend the command line asks for");
}
}  // namespace

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char* what) {
        std::printf("%-70s %s\n", what, ok ? "ok" : "FAIL");
        failures += !ok;
    };

    {
        const Finding f = check_driver(0, "", 13);
        check(f.problem && has(f.text, "no NVIDIA driver") && has(f.text, "nvidia.com/drivers"), "no driver: a problem with the fix");
    }
    {
        const Finding f = check_driver(12080, "570.86.10", 13);
        check(f.problem && has(f.text, "570.86.10") && has(f.text, "CUDA 12.8") && has(f.text, "580 or newer"),
              "a CUDA 12.8 driver: too old, named with its version and the fix");
    }
    {
        const Finding f = check_driver(13030, "610.57.04", 13);
        check(!f.problem && has(f.text, "610.57.04") && has(f.text, "CUDA 13.3"), "a CUDA 13.3 driver: passes, named");
    }
    check(!check_driver(13000, "", 13).problem, "CUDA 13.0 exactly: passes");

    const DoctorCard b5090{0, "RTX 5090", 12, 0}, b4090{1, "RTX 4090", 8, 9}, spark{0, "GB10", 12, 1};
    {
        const Finding f = check_gpus({b5090, b4090}, true, 120);
        check(!f.problem && has(f.text, "GPU 0 RTX 5090 (12.0)") && has(f.text, "GPU 1 RTX 4090 (8.9)"),
              "a 12.0 card among others: passes, every card listed");
    }
    {
        const Finding f = check_gpus({b4090}, true, 120);
        check(f.problem && has(f.text, "compute capability 12.0") && has(f.text, "found GPU 1 RTX 4090 (8.9)"),
              "an Ada card alone: a problem naming what was found");
    }
    check(check_gpus({b5090}, true, 121).problem, "a 12.1 build refuses a 12.0 card");
    check(!check_gpus({spark}, true, 121).problem, "a 12.1 build takes the GB10");
    {
        const Finding f = check_gpus({}, true, 120);
        check(f.problem && has(f.text, "no GPU is visible"), "no card visible: a problem");
    }
    {
        const Finding f = check_gpus({}, false, 120);
        check(f.problem && has(f.text, "NVML"), "cards not listable: a problem naming the management library");
    }
    {
        const Finding f = check_gpus({DoctorCard{3, "", 0, 0}}, true, 120);
        check(f.problem && has(f.text, "compute capability unknown"), "a card of unknown capability is not taken");
    }

    a_cuda_problem_and_a_backend_that_runs(check);
    which_backend_is_named(check);
    a_backend_that_fails(check);

    {
        const Finding f = check_wsl("WSL2");
        check(!f.problem && f.warn && f.id == "wsl" && !f.text.empty(), "WSL2: a warning named wsl");
        check(check_wsl("Linux").text.empty() && check_wsl("Windows").text.empty(), "Linux and Windows: no line");
    }
    {
        const Finding f = check_video("FFmpeg 8 (libavformat 62.3.100)", "/usr/lib/libavformat.so.62", "");
        check(!f.problem && !f.warn && f.id == "video" && has(f.text, "FFmpeg 8") &&
              has(f.text, "from /usr/lib/libavformat.so.62"), "video loaded: passes, names the release and the library");
        const Finding no_path = check_video("FFmpeg 8 (libavformat 62.3.100)", "", "");
        check(!no_path.problem && !no_path.warn && !has(no_path.text, " from "), "video loaded without a path: passes");
        const Finding off = check_video("", "", "no FFmpeg libraries found (tried libavformat.so.62)");
        check(!off.problem && off.warn && off.id == "video" && has(off.text, "video input is off") &&
              has(off.text, "libavformat.so.62") && has(off.text, "shared FFmpeg 6, 7, 8 or 9 build") &&
              has(off.text, "docs/platforms.md#ffmpeg-for-video"), "video off: a warning with the reason and the fix");
        const Finding blank = check_video("", "", "");
        check(!blank.problem && blank.warn && has(blank.text, "did not load"), "video off with no reason: still a warning");
    }
    {
        const Finding f = check_ram(65536, 4096);
        check(!f.problem && f.warn && has(f.text, "64 GiB total") && has(f.text, "4 GiB available"), "low available RAM: a warning");
        check(!check_ram(65536, 40000).warn, "plenty of RAM: no warning");
        check(!check_ram(65536, 0).warn && has(check_ram(65536, 0).text, "unknown"), "RAM unreadable: no warning, says unknown");
    }
    {
        const Finding low = check_commit(10240, 16384);
        check(!low.problem && low.warn && low.id == "commit" && has(low.text, "10 GiB free") &&
                  has(low.text, "page file"),
              "low commit charge: a warning naming the page file");
        const Finding tight_for_vram = check_commit(24576, 32768);
        check(!tight_for_vram.problem && tight_for_vram.warn && tight_for_vram.id == "commit",
              "commit charge below 1.25x VRAM: a warning");
        const Finding ok = check_commit(65536, 32768);
        check(!ok.problem && !ok.warn && ok.id == "commit" && has(ok.text, "64 GiB free"),
              "plenty of commit charge: no warning");
    }
    {
        MachineReport r;
        r.driver_cuda = 13030;
        r.driver_name = "610.57.04";
        r.cards_known = true;
        r.cards = {{0, "RTX \"5090\"", 12, 0, 32607}, {1, "", 0, 0}};
        r.cublas_loaded = true;
        r.cublas_path = "C:\\cuda\\cublas64_13.dll";
        r.cublas_version = "13.0.2";
        r.ram_total_mib = 65536;
        r.findings = {check_driver(13030, "610.57.04", 13), check_ram(65536, 1024)};
        r.findings[0].id = "driver";
        r.findings[1].id = "ram";
        const std::string j = machine_json(r);
        check(has(j, "\"driver\":{\"name\":\"610.57.04\",\"cuda\":\"13.3\"}"), "json: the driver");
        check(has(j, "{\"index\":0,\"name\":\"RTX \\\"5090\\\"\",\"arch\":\"12.0\",\"vram_mib\":32607}"), "json: a card, quoted");
        check(has(j, "{\"index\":1,\"name\":null,\"arch\":null,\"vram_mib\":null}"), "json: an unknown card is nulls");
        check(has(j, "\"path\":\"C:\\\\cuda\\\\cublas64_13.dll\",\"version\":\"13.0.2\""), "json: cuBLAS with an escaped path");
        check(has(j, "\"ram\":{\"total_mib\":65536,\"available_mib\":null}"), "json: RAM, unknown as null");
        check(has(j, "{\"id\":\"driver\",\"status\":\"ok\"") && has(j, "{\"id\":\"ram\",\"status\":\"warn\""), "json: statuses");
        MachineReport none;
        none.queried = false;
        const std::string m = machine_json(none);
        check(has(m, "\"driver\":null,\"gpus\":null") && has(m, "\"cublas\":null"), "json: a machine not queried is nulls");
        MachineReport no_video;
        no_video.findings = {check_video("", "", "no FFmpeg libraries found")};
        check(has(machine_json(no_video), "{\"id\":\"video\",\"status\":\"warn\""), "json: video off is a warn check");
    }
    return failures != 0;
}
