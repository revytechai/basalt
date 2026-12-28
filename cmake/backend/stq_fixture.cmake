# cmake/backend/stq_fixture.cmake - the trellis fixture's tiles (tests/backend/stq_fixture_tiles.hpp), checked on their own.

if(BUILD_TESTING)
  foreach(_t stq_fixture_tiles_test)
    add_executable(${_t} tests/backend/${_t}.cpp)
    target_link_libraries(${_t} PRIVATE backend warnings)
    basalt_cpu_test(NAME ${_t} COMMAND ${_t})
    set_tests_properties(${_t} PROPERTIES TIMEOUT 30)
  endforeach()
endif()
