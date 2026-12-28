# tests/cmake/vulkan_icds_test.cmake - which Vulkan driver each set of Vulkan tests runs on (cmake/vulkan_icds.cmake).
#
# The tests run once per kind of driver: the `vulkan-lavapipe` set on lavapipe, the `vulkan-gpu` set on the machine's own GPU
# drivers. A GPU set is never pointed at lavapipe, and a missing driver is an environment that makes the test skip (77) with the
# reason in BASALT_TEST_ICD_NOTE, never an empty run.
#
#   cmake -DSOURCE=<checkout> -DWORK=<scratch dir> -P tests/cmake/vulkan_icds_test.cmake
cmake_minimum_required(VERSION 3.24)
foreach(_var SOURCE WORK)
  if(NOT DEFINED ${_var} OR "${${_var}}" STREQUAL "")
    message(FATAL_ERROR "vulkan_icds_test: -D${_var}= is required")
  endif()
endforeach()
file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}")
include("${SOURCE}/cmake/vulkan_icds.cmake")

set(_fail 0)
function(expect what cond)
  cmake_language(EVAL CODE "
    if(${cond})
      message(STATUS \"ok: ${what}\")
    else()
      message(SEND_ERROR \"FAIL: ${what}\")
    endif()")
endfunction()
function(env_has out name)   # the value of NAME in an environment list, or the empty string
  set(_v "")
  foreach(_e IN LISTS ARGN)
    if(_e MATCHES "^${name}=(.*)$")
      set(_v "${CMAKE_MATCH_1}")
    endif()
  endforeach()
  set(${out} "${_v}" PARENT_SCOPE)
endfunction()
function(fake_icd dir name)
  file(MAKE_DIRECTORY "${dir}")
  file(WRITE "${dir}/${name}" "{\"file_format_version\":\"1.0.0\",\"ICD\":{\"library_path\":\"lib${name}.so\",\"api_version\":\"1.3.0\"}}")
endfunction()

# 1. a host with a GPU: the list has both labelled sets, and the GPU set's environment does not name lavapipe
set(_d1 "${WORK}/with-gpu")
fake_icd("${_d1}" nvidia_icd.json)
fake_icd("${_d1}" lvp_icd.x86_64.json)
fake_icd("${_d1}" radeon_icd.x86_64.json)
basalt_vulkan_icd_scan(DIRS "${_d1}" LAVAPIPE _lvp GPU _gpu)
expect("the lavapipe ICD is the lvp file" "\"${_lvp}\" STREQUAL \"${_d1}/lvp_icd.x86_64.json\"")
expect("the GPU ICDs are the other two, sorted" "\"${_gpu}\" STREQUAL \"${_d1}/nvidia_icd.json;${_d1}/radeon_icd.x86_64.json\"")
basalt_vulkan_icd_env(KIND gpu FILES ${_gpu} DIRS "${_d1}" OUT _env_gpu)
env_has(_icd_gpu VK_ICD_FILENAMES ${_env_gpu})
expect("the GPU set is given the GPU files" "\"${_icd_gpu}\" STREQUAL \"${_d1}/nvidia_icd.json:${_d1}/radeon_icd.x86_64.json\"")
expect("the GPU set does not name lavapipe" "NOT \"${_icd_gpu}\" MATCHES \"lvp_icd\"")
env_has(_expect_gpu BASALT_TEST_EXPECT_VULKAN_DEVICE ${_env_gpu})
expect("a GPU that is not there is a skip, not an expected device" "\"${_expect_gpu}\" STREQUAL \"\"")
basalt_vulkan_icd_env(KIND lavapipe FILES ${_lvp} DIRS "${_d1}" OUT _env_lvp)
env_has(_icd_lvp VK_ICD_FILENAMES ${_env_lvp})
expect("the lavapipe set is given the lvp file alone" "\"${_icd_lvp}\" STREQUAL \"${_d1}/lvp_icd.x86_64.json\"")
env_has(_expect_lvp BASALT_TEST_EXPECT_VULKAN_DEVICE ${_env_lvp})
expect("a lavapipe that was found must open" "\"${_expect_lvp}\" STREQUAL \"1\"")
expect("two labelled sets" "\"${BASALT_VULKAN_ICD_SETS}\" STREQUAL \"lavapipe;gpu\"")
expect("their labels" "\"${BASALT_VULKAN_ICD_LABEL_lavapipe}\" STREQUAL \"vulkan-lavapipe\" AND \"${BASALT_VULKAN_ICD_LABEL_gpu}\" STREQUAL \"vulkan-gpu\"")

# 2. a host without a GPU (CI): lavapipe runs, the GPU set is a skip that says why
set(_d2 "${WORK}/no-gpu")
fake_icd("${_d2}" lvp_icd.x86_64.json)
basalt_vulkan_icd_scan(DIRS "${_d2}" LAVAPIPE _lvp2 GPU _gpu2)
expect("no GPU ICD found" "\"${_gpu2}\" STREQUAL \"\"")
basalt_vulkan_icd_env(KIND gpu FILES ${_gpu2} DIRS "${_d2}" OUT _env2)
env_has(_icd2 VK_ICD_FILENAMES ${_env2})
env_has(_note2 BASALT_TEST_ICD_NOTE ${_env2})
expect("the GPU set cannot find lavapipe either" "\"${_icd2}\" STREQUAL \"/nonexistent\"")
expect("the skip names the reason" "\"${_note2}\" MATCHES \"no GPU Vulkan driver\" AND \"${_note2}\" MATCHES \"no-gpu\"")

# 3. a host with neither: both sets skip with a reason
set(_d3 "${WORK}/empty")
file(MAKE_DIRECTORY "${_d3}")
basalt_vulkan_icd_scan(DIRS "${_d3}" LAVAPIPE _lvp3 GPU _gpu3)
basalt_vulkan_icd_env(KIND lavapipe FILES ${_lvp3} DIRS "${_d3}" OUT _env3)
env_has(_note3 BASALT_TEST_ICD_NOTE ${_env3})
env_has(_expect3 BASALT_TEST_EXPECT_VULKAN_DEVICE ${_env3})
expect("no lavapipe: a skip with the reason" "\"${_note3}\" MATCHES \"no lavapipe Vulkan driver\" AND \"${_expect3}\" STREQUAL \"\"")

# 4. the user's list of GPU drivers beats the scan
basalt_vulkan_icd_scan(DIRS "${_d2}" LAVAPIPE _l4 GPU _g4 GPU_OVERRIDE "${WORK}/mine.json")
expect("an explicit GPU list is used as given" "\"${_g4}\" STREQUAL \"${WORK}/mine.json\"")
