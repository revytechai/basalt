# cmake/backend/reference_ops.cmake - the reference computations the operation tests compare against (the RoPE table, the sampler).
target_sources(backend PRIVATE src/backend/rope_table.cpp src/backend/sampler_reference.cpp)

if(BUILD_TESTING)
  foreach(_t rope_table_test sampler_reference_test)
    add_executable(${_t} tests/backend/${_t}.cpp)
    target_link_libraries(${_t} PRIVATE backend warnings)
    basalt_cpu_test(NAME ${_t} COMMAND ${_t})
    set_tests_properties(${_t} PROPERTIES TIMEOUT 30)
  endforeach()
endif()
