# cmake/backend/interface.cmake - the interface a compute backend implements (include/basalt/backend/backend.hpp): the library every backend and the program link,
# and what is asserted of a table of operations. Host-only code, built in both builds.
add_library(backend STATIC src/backend/ops.cpp)
target_include_directories(backend PUBLIC ${BASALT_CMAKE_ROOT}/include PRIVATE ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(backend PUBLIC platform PRIVATE warnings)

if(BUILD_TESTING)
  foreach(_t ops_account_test)
    add_executable(${_t} tests/backend/${_t}.cpp)
    target_link_libraries(${_t} PRIVATE backend warnings)
    basalt_cpu_test(NAME ${_t} COMMAND ${_t})
    set_tests_properties(${_t} PROPERTIES TIMEOUT 30)
  endforeach()
endif()
