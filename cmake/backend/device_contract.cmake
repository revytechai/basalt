# cmake/backend/device_contract.cmake - what a Device promises, asserted on the recording device (tests/backend/recording_backend.hpp).

if(BUILD_TESTING)
  foreach(_t device_contract_test)
    add_executable(${_t} tests/backend/${_t}.cpp)
    target_link_libraries(${_t} PRIVATE backend warnings)
    basalt_cpu_test(NAME ${_t} COMMAND ${_t})
    set_tests_properties(${_t} PROPERTIES TIMEOUT 30)
  endforeach()
endif()
