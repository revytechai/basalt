// src/backend/registry.cpp - the backends this build contains.
#include "basalt/backend/registry.hpp"

#include "basalt/log.hpp"

namespace basalt::backend {

namespace {
std::vector<BackendEntry>& table() {
    static std::vector<BackendEntry> entries;
    return entries;
}
}  // namespace

void register_backend(BackendEntry e) {
    if (find_backend(e.name) != nullptr) {
        log::error("backend", "%s is registered twice; the first entry stays", e.name);
        return;
    }
    table().push_back(e);
}

const std::vector<BackendEntry>& backends() { return table(); }

const BackendEntry* find_backend(std::string_view name) {
    for (const BackendEntry& e : table())
        if (name == e.name) return &e;
    return nullptr;
}

void clear_backends() { table().clear(); }

}  // namespace basalt::backend
