# The serving session of a model on a backend (model/op_session.hpp) and the start that makes it (model/op_start.hpp): one session for generate, serve, the bench and
# the quality suite. No CUDA header is needed. `model` is made later, by cmake/model_libs.cmake or, without CUDA, cmake/program_host.cmake.
add_library(op_start STATIC src/model/draft_pace.cpp src/model/draft_source.cpp src/model/op_registry.cpp src/model/op_session.cpp src/model/op_start.cpp)
target_include_directories(op_start PUBLIC ${BASALT_CMAKE_ROOT}/include)
target_link_libraries(op_start PUBLIC backend model PRIVATE warnings)   # model: peer_hooks.cpp and multi_gpu.cpp, which adapter.hpp's inline code refers to
