// src/backend/builtin.cpp - the composition root of the backends: registers those this build contains.
#include "basalt/backend/registry.hpp"

// One BASALT_BUILT_BACKEND(<name>) line per backend in BASALT_BACKENDS, written by cmake/backend/choice.cmake. Each backend's
// constructor is basalt::backend::<name>_make(), declared here so the backend's own headers stay out of this file.
namespace basalt::backend {
#define BASALT_BUILT_BACKEND(name) std::unique_ptr<Backend> name##_make();
#include "builtin_backends.inc"
#undef BASALT_BUILT_BACKEND

void register_builtin_backends() {
#define BASALT_BUILT_BACKEND(name) \
    if (find_backend(#name) == nullptr) register_backend({#name, name##_make});
#include "builtin_backends.inc"
#undef BASALT_BUILT_BACKEND
}

}  // namespace basalt::backend
