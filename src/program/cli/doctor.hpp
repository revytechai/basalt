#pragma once

#include <string>
#include <vector>

namespace basalt::program::cli {

struct ServerArgs;

/// One finding of a check: a problem is an error line with its fix, the rest says what was found. `warn` marks a
/// finding that is no problem but worth a look; only the JSON report has any. `id` names the check in that report.
struct Finding {
    bool problem = false;
    std::string text;
    bool warn = false;
    std::string id = {};
};

/// The driver's CUDA version (cudaDriverGetVersion's 1000 * major + 10 * minor; 0 with no driver) against `need_major`,
/// the CUDA major this build's runtime is. `driver_name` is the driver's own version ("610.57.04"), empty when unknown.
Finding check_driver(int driver_cuda, const std::string& driver_name, int need_major);

/// The cards the process sees (`known` false when they could not be listed), against this build's compute capability.
struct DoctorCard {
    int number = -1;          ///< as nvidia-smi numbers it
    std::string name;
    int cc_major = 0, cc_minor = 0;
    unsigned long long vram_mib = 0;   ///< 0 when unknown
};
Finding check_gpus(const std::vector<DoctorCard>& cards, bool known, int build_cc);

/// What the machine has, for the JSON report (`basalt doctor --json`). Memory is in MiB; 0 is unknown.
struct MachineReport {
    bool queried = true;                ///< false when the checks skip the machine (the mock engine)
    int driver_cuda = 0;                ///< as check_driver reads it
    std::string driver_name;
    bool cards_known = false;
    std::vector<DoctorCard> cards;
    bool cublas_loaded = false;
    std::string cublas_path, cublas_version;
    unsigned long long ram_total_mib = 0, ram_available_mib = 0;
    std::vector<Finding> findings;      ///< each with its id
};

/// A warning when the RAM this process can get is below `kRamWarnMib`; no problem either way. 0 available = unknown.
constexpr unsigned long long kRamWarnMib = 8192;
Finding check_ram(unsigned long long total_mib, unsigned long long available_mib);

/// A warning when free commit charge (on OSes that charge allocations and GPU memory to a commit limit) is below
/// `kCommitWarnMib` or below 1.25x `vram_mib`; no problem either way.
constexpr unsigned long long kCommitWarnMib = 16384;
Finding check_commit(unsigned long long available_mib, unsigned long long vram_mib);

/// The WSL2 advisory: its guest kernel limits CUDA page-locked host memory far below the guest's RAM. An empty
/// `Finding` (no line) on any other host.
Finding check_wsl(const std::string& os_name);

/// Video input's FFmpeg libraries: `version` ("FFmpeg 8 (libavformat 62.3.100)") and `path`, empty when they did
/// not load (`why` then says why). Missing FFmpeg is a warning, not a problem: images and text work without it.
Finding check_video(const std::string& version, const std::string& path, const std::string& why);

/// A backend other than CUDA as this machine answers: whether it can run what is asked, on which device, or why not.
struct BackendState {
    std::string name;
    bool usable = false;
    std::string device;
    std::string why;
    bool cpu = false;   ///< the device is a CPU implementation of the API (lavapipe), not a card
};

/// The finding for a backend that runs: its device, `note` behind it, and a warning when the device is the CPU.
Finding running_backend(const BackendState& b, const std::string& note);
/// The backend `--backend` names in a command line; empty when it names none.
std::string backend_asked(const std::vector<std::string>& args);
/// The device `--device` names in a command line (a number, a UUID start or a PCI address); empty when it names none. Naming it is how a CPU implementation of the API is chosen on purpose.
std::string device_asked(const std::vector<std::string>& args);
/// Whether the other backends have to be asked: one is forced, or CUDA has a problem and is not forced itself.
bool needs_other_backends(const std::vector<Finding>& findings, const std::string& want);
/// The start needs one backend that runs, not CUDA. With one, CUDA's problems (`driver`, `gpu`, `cublas`) are warnings; with none
/// they stay, and each backend's reason is one more. `want` is --backend: with `cuda` nothing changes.
void judge_backends(std::vector<Finding>& findings, const std::string& want, const std::vector<BackendState>& others);

/// The report as one JSON object: {"driver", "gpus", "cuda", "ram", "checks"}; see docs/configuration/doctor-json.md.
std::string machine_json(const MachineReport& r);

/// The machine's report: what machine_findings() judges, with the facts behind it.
/// `device` is what `--device` named, if anything: a build without CUDA runs on the Vulkan device, and a CPU implementation of it only when it was named.
MachineReport machine_report(const std::string& device = {});

/// What the machine-side checks find: the driver, the GPUs, cuBLAS. Device queries only; no context is made.
std::vector<Finding> machine_findings(const std::string& device = {});

/// The checks of `basalt doctor`, as `basalt serve` also runs them: the machine's (unless the server runs its mock
/// engine), the paths `sa` could not resolve, then the Python half (serve/doctor.py) run by `sa.python` in `root`. Each
/// problem is one error line under `tag`; with `quiet` false each passing check says what it found. True when there
/// is no problem.
bool run_checks(const char* tag, const std::string& exe, const std::string& root, const ServerArgs& sa, bool quiet);

/// `basalt doctor [--config FILE | MODEL.basalt] [--python PY] [--json] [--models-dir DIR] [server args...]`: the checks,
/// every line printed; 1 when there is a problem, else 0. With --json nothing is logged and one JSON object is written to
/// standard output instead (docs/configuration/doctor-json.md); the exit code is the same.
int doctor_subcommand(int argc, char** argv);

/// `basalt config check FILE [--json] [--python PY]`: reads the --config file as the server does and names every setting it
/// would refuse (serve/config_check.py); 0 when the file is fine, 1 when it has errors, 2 when it could not be checked.
int config_subcommand(int argc, char** argv);

}  // namespace basalt::program::cli
