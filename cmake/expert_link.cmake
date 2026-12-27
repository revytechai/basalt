# cmake/expert_link.cmake - the link a remote expert peer talks over (basalt/core/expert_link.hpp): framing, credits,
# the in-process fake and TCP. No CUDA, so it is part of the host-only build too. The socket calls are in the platform
# layer (src/platform/socket.cpp).
find_package(Threads REQUIRED)
add_library(expert_link STATIC src/core/expert_link.cpp src/core/remote_peer.cpp src/core/worker_options.cpp src/core/expert_worker.cpp src/platform/socket.cpp)
target_include_directories(expert_link PUBLIC ${CMAKE_CURRENT_LIST_DIR}/../include)
target_link_libraries(expert_link PUBLIC Threads::Threads PRIVATE warnings)
if(BUILD_TESTING)
  # the ExpertPeer seam (basalt/core/expert_peer.hpp), driven through the interface
  add_executable(expert_peer_test tests/core/expert_peer_test.cpp)
  target_include_directories(expert_peer_test PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../include)
  target_link_libraries(expert_peer_test PRIVATE warnings)
  basalt_cpu_test(NAME expert_peer_test COMMAND expert_peer_test)
  # a remote peer over the link against the same peer in-process: rows bit-identical, worker loss reported
  add_executable(remote_peer_test tests/core/remote_peer_test.cpp)
  target_link_libraries(remote_peer_test PRIVATE expert_link warnings)
  basalt_cpu_test(NAME remote_peer_test COMMAND remote_peer_test)
  set_tests_properties(remote_peer_test PROPERTIES TIMEOUT 120)
  # kTcpLinkBuilt agrees with what platform/socket.cpp does (the flag the link tests branch on)
  add_executable(socket_link_built_test tests/platform/socket_link_built_test.cpp)
  target_link_libraries(socket_link_built_test PRIVATE expert_link warnings)
  basalt_cpu_test(NAME socket_link_built_test COMMAND socket_link_built_test)
  set_tests_properties(socket_link_built_test PROPERTIES TIMEOUT 30)
  # a worker's options: its listen address and the experts it holds
  add_executable(worker_options_test tests/core/worker_options_test.cpp)
  target_link_libraries(worker_options_test PRIVATE expert_link warnings)
  basalt_cpu_test(NAME worker_options_test COMMAND worker_options_test)
  # a worker and the main side's connection to it: the hello, then rows bit-identical over TCP
  add_executable(expert_worker_test tests/core/expert_worker_test.cpp)
  target_link_libraries(expert_worker_test PRIVATE expert_link warnings)
  basalt_cpu_test(NAME expert_worker_test COMMAND expert_worker_test)
  set_tests_properties(expert_worker_test PROPERTIES TIMEOUT 120)
  add_executable(expert_link_test tests/core/expert_link_test.cpp)
  target_link_libraries(expert_link_test PRIVATE expert_link warnings)
  basalt_cpu_test(NAME expert_link_test COMMAND expert_link_test)
  set_tests_properties(expert_link_test PROPERTIES TIMEOUT 120)
  # the seeded bug (the receiver skips its sequence check): this test passes only when the suite reports that very check
  # as failed, so an unrelated failure (a flaky port, a crash) does not turn it green. The damaged copy of expert_link.cpp
  # is made here, at configure time, in the build folder: the shipped source has no switch for it. If the check's text is
  # no longer the one below (it was reworded), the configure stops, so the proof cannot quietly stop proving.
  set(_seed_check [=[    if (h.seq != recv_seq_) {
        broken_ = true;   // its payload is still unread on the stream
        throw LinkError(Fail::protocol, "expert link: frame " + std::to_string(h.seq) + " arrived where " + std::to_string(recv_seq_) + " is due");
    }
]=])
  set(_seed_src ${CMAKE_CURRENT_LIST_DIR}/../src/core/expert_link.cpp)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_seed_src})
  file(READ ${_seed_src} _seed_text)
  string(FIND "${_seed_text}" "${_seed_check}" _seed_at)
  if(_seed_at EQUAL -1)
    message(FATAL_ERROR "expert_link_seedbug: the receiver's sequence check in src/core/expert_link.cpp is not the text cmake/expert_link.cmake removes; update both together")
  endif()
  string(REPLACE "${_seed_check}" "" _seed_text "${_seed_text}")
  file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/expert_link_seedbug/expert_link.cpp "${_seed_text}")
  add_library(expert_link_seedbug STATIC ${CMAKE_CURRENT_BINARY_DIR}/expert_link_seedbug/expert_link.cpp src/platform/socket.cpp)
  target_include_directories(expert_link_seedbug PUBLIC ${CMAKE_CURRENT_LIST_DIR}/../include)
  target_link_libraries(expert_link_seedbug PUBLIC Threads::Threads PRIVATE warnings)
  add_executable(expert_link_seedbug_test tests/core/expert_link_test.cpp)
  target_link_libraries(expert_link_seedbug_test PRIVATE expert_link_seedbug warnings)
  basalt_cpu_test(NAME expert_link_seedbug_test COMMAND expert_link_seedbug_test)
  set_tests_properties(expert_link_seedbug_test PROPERTIES
    PASS_REGULAR_EXPRESSION "sequence 5 where 0 is due is a protocol error +-> FAILED" TIMEOUT 120)
endif()
