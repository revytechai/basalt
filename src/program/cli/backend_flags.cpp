// src/program/cli/backend_flags.cpp - see backend_flags.hpp.
#include "backend_flags.hpp"

#include <algorithm>
#include <cctype>

namespace basalt::program::cli {

namespace {

#define BASALT_VK_FLAG(name, cls, check, text) {name, FlagClass::cls, FlagCheck::check, text},
const std::vector<BackendFlag> kFlags = {
#include "backend_flags.inc"
};
#undef BASALT_VK_FLAG

std::string lower(std::string s) {
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

}  // namespace

const std::vector<BackendFlag>& backend_flags() { return kFlags; }

const BackendFlag* find_backend_flag(const std::string& flag) {
    for (const BackendFlag& f : kFlags)
        if (flag == f.flag) return &f;
    return nullptr;
}

StartFlagVerdict check_start_flags(const std::vector<std::string>& given, const std::string& kv, const std::string& gpu, const std::string& backend, const std::string& auto_reason) {
    StartFlagVerdict v;
    const std::string where = "the " + backend + " backend";
    const std::string via = auto_reason.empty() ? std::string() : "; --backend auto chose it because CUDA is " + auto_reason + ": give the flag where CUDA runs, or drop it";
    std::vector<std::string> seen;
    for (const std::string& flag : given) {
        if (std::find(seen.begin(), seen.end(), flag) != seen.end()) continue;
        seen.push_back(flag);
        const BackendFlag* f = find_backend_flag(flag);
        if (f == nullptr) {
            v.refusals.push_back(flag + ": no class for it on " + where + " (a flag added without saying what a start on another backend does with it)" + via);
            continue;
        }
        if (f->cls == FlagClass::Refused) {
            v.refusals.push_back(flag + ": not available on " + where + ": " + f->text + via);
        } else if (f->cls == FlagClass::Harmless) {
            v.notices.push_back(flag + ": ignored on " + where + ": " + f->text);
        } else if (f->check == FlagCheck::Kv && !kv.empty() && kv != "fp16" && kv != "int8") {
            v.refusals.push_back(flag + " " + kv + ": " + where + " runs the KV in fp16 and int8 only" + via);
        } else if (f->check == FlagCheck::Gpu && (gpu.find(',') != std::string::npos || lower(gpu) == "all")) {
            v.refusals.push_back(flag + " " + gpu + ": " + where + " runs one device (--device chooses it)" + via);
        }
    }
    return v;
}

}  // namespace basalt::program::cli
