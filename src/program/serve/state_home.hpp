// src/program/serve/state_home.hpp - where a session's running state lives, for the pool of its checkpoints (session_pool.cpp).
#pragma once

#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/model/adapter.hpp"

namespace basalt::program::serve {

/// One on another backend than CUDA gives its state as host bytes alone and says so (RunningState::host_only): no CUDA copy moves them, so no block is locked for one, no spare is held on the
/// card and CUDA is not asked for anything, for there may be no CUDA device. A CUDA session's regions may hold no byte at position 0 (rings that grow with the position): they do not tell.
struct StateHome {
    basalt::core::RunningState state;
    bool probed = false, on_host = false;
};

inline StateHome state_home(basalt::model::ModelSession& session) {
    StateHome h;
    h.probed = session.running_state(0, false, h.state).ok();
    h.on_host = h.probed && h.state.host_only;
    return h;
}

}  // namespace basalt::program::serve
