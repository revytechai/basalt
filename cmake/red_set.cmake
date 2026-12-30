# cmake/red_set.cmake - the red set: the tests that stand for the rows of the Vulkan coverage matrix that are missing.
#
# There is no list of tests here. Every folder under tests/red/ holds a red.cmake with the program of its own red test,
# and this file finds those folders with a glob (with CONFIGURE_DEPENDS, so a folder that appears later is picked up) and
# includes each of them. Two agents who add a red test side by side touch only their own folder.
#
# The programs are not ctest tests: the normal suites stay green, and the set runs with its own target:
#
#   cmake --build BUILD --target red
#
# The target runs tools/red_set.py, which runs every entry five times: against the program as it is (it must fail with
# its code), against a fake that does it right (it must pass), against one that does it wrong (it must fail), against
# the lazy one (it must fail too: it takes the setting and does nothing about it) and once more against the program as
# it is with a neighbouring setting that works today (it must pass: the whole check is reached on the real path).
include_guard(GLOBAL)

set(BASALT_RED_DIR ${CMAKE_CURRENT_SOURCE_DIR}/tests/red)

# the folders that hold a red test: each of them has a red.cmake with its own program
file(GLOB BASALT_RED_CMAKES CONFIGURE_DEPENDS ${BASALT_RED_DIR}/*/*/red.cmake)
foreach(_red_cmake IN LISTS BASALT_RED_CMAKES)
  include(${_red_cmake})
endforeach()

# the programs the set runs: every folder's red.cmake adds its own
get_property(BASALT_RED_PROGRAMS GLOBAL PROPERTY BASALT_RED_PROGRAMS)
if(NOT BASALT_RED_PROGRAMS)
  message(WARNING "basalt: the red set has no program: the red target is NOT defined")
  return()
endif()

# the driver the red programs open: the lavapipe of this build, so the set needs no card
set(BASALT_RED_ENV "XDG_CACHE_HOME=${CMAKE_BINARY_DIR}/vulkan-test-xdg-cache")
if(BASALT_LAVAPIPE_ICD)
  list(APPEND BASALT_RED_ENV "VK_ICD_FILENAMES=${BASALT_LAVAPIPE_ICD}" "VK_DRIVER_FILES=${BASALT_LAVAPIPE_ICD}")
  # the driver's library only when it does not resolve without the path (as the vulkan tests do it)
  if(BASALT_LAVAPIPE_LIBRARY_PATH)
    file(READ "${BASALT_LAVAPIPE_ICD}" _lvp_json)
    string(JSON _lvp_lib ERROR_VARIABLE _lvp_err GET "${_lvp_json}" ICD library_path)
    if(NOT _lvp_err AND IS_ABSOLUTE "${_lvp_lib}" AND EXISTS "${_lvp_lib}")
      execute_process(COMMAND ${CMAKE_COMMAND} -E env --unset=LD_LIBRARY_PATH ldd "${_lvp_lib}"
                      OUTPUT_VARIABLE _lvp_ldd ERROR_VARIABLE _lvp_ldd_err RESULT_VARIABLE _lvp_ldd_rc)
      if("${_lvp_ldd}${_lvp_ldd_err}" MATCHES "not found")
        list(APPEND BASALT_RED_ENV "LD_LIBRARY_PATH=${BASALT_LAVAPIPE_LIBRARY_PATH}")
      endif()
    endif()
  endif()
endif()

# the target that runs the set: the runner reads the entries by their place and runs each of them five times
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
  add_custom_target(red
    COMMAND ${CMAKE_COMMAND} -E env ${BASALT_RED_ENV} ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/red_set.py
            --build-dir ${CMAKE_BINARY_DIR} --tests ${BASALT_RED_DIR}
    DEPENDS ${BASALT_RED_PROGRAMS}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    COMMENT "the red set: the tests that stand for the missing rows of the Vulkan coverage matrix"
    VERBATIM)
else()
  message(WARNING "basalt: no python3 interpreter was found: the red target is NOT defined, so the red set cannot run")
endif()
