// include/basalt/backend/registry.hpp - the backends this build contains, in registration order.
//
// cmake/backend/choice.cmake writes one line per enabled backend (builtin_backends.inc) and src/backend/builtin.cpp registers
// them, the way the models register. Adding a backend is a directory, a build option, a word in the list and a row in
// the policy table; the switch and --list-backends do not change.
#pragma once

#include "basalt/backend/backend.hpp"

#include <memory>
#include <string_view>
#include <vector>

namespace basalt::backend {

struct BackendEntry {
    const char* name;                              ///< the switch's word
    std::unique_ptr<Backend> (*make)();            ///< the constructor
};

/// Adds a backend; a name already registered is refused with a log::error line and the first entry stays.
void register_backend(BackendEntry e);
const std::vector<BackendEntry>& backends();
const BackendEntry* find_backend(std::string_view name);
/// Registers every backend this build contains (once; a second call adds nothing).
void register_builtin_backends();
/// Empties the registry; for tests.
void clear_backends();

}  // namespace basalt::backend
