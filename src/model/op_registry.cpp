// src/model/op_registry.cpp - the table of the models that run on a backend other than CUDA (model/op_registry.hpp).
#include "basalt/model/op_registry.hpp"

#include <map>
#include <mutex>
#include <utility>

namespace basalt::model {

namespace {

std::mutex g_mu;
std::map<std::pair<std::string, std::string>, OpModelFactory>& table() {
    static std::map<std::pair<std::string, std::string>, OpModelFactory> t;
    return t;
}

}  // namespace

void register_op_model(const char* arch, const char* backend_name, OpModelFactory factory) {
    std::lock_guard<std::mutex> lock(g_mu);
    table()[{arch, backend_name}] = factory;
}

OpModelFactory find_op_model(const std::string& arch, const std::string& backend_name) {
    std::lock_guard<std::mutex> lock(g_mu);
    const auto it = table().find({arch, backend_name});
    return it == table().end() ? nullptr : it->second;
}

}  // namespace basalt::model
