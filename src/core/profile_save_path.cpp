// src/core/profile_save_path.cpp - where an expert profile may be saved. No CUDA: the CUDA-free program checks its command line with it too.
#include "basalt/core/expert_cache.hpp"

#include <filesystem>
#include <string>
#include <system_error>

namespace basalt::core {

bool check_profile_save_path(const std::string& path, const std::string& model, std::string& err) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::exists(model, ec)) {
        err = "--expert-profile-save cannot verify model file " + model;
        return false;
    }
    for (const auto& output : {path, path + ".tmp"}) {
        if (!fs::exists(output, ec) && !ec) continue;
        if (!ec && fs::equivalent(output, model, ec)) {
            err = "--expert-profile-save must not overwrite the model";
            return false;
        }
        if (ec) {
            err = "--expert-profile-save cannot verify " + output + ": " + ec.message();
            return false;
        }
    }
    return true;
}

}  // namespace basalt::core
