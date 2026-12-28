# cmake/vulkan_icds.cmake - which Vulkan driver (ICD) each run of the Vulkan tests uses.
#
# Every Vulkan test is registered once per kind of driver, and ctest -L picks the kind:
#   vulkan-lavapipe  the test on lavapipe, the CPU driver: the correctness run that needs no GPU (CI, a host with none)
#   vulkan-gpu       the test on the machine's own GPU drivers (its non-lavapipe ICD files), named <test>_gpu
# A GPU set is never pointed at lavapipe, so on a host with a real GPU it runs on that GPU. A kind whose driver is not there is not
# left out: its entries run with no driver to find and BASALT_TEST_ICD_NOTE set, and the test skips (77) printing why.
# Which driver a run used is the first line the test prints ("device 0: ...").
set(BASALT_VULKAN_ICD_SETS lavapipe gpu)
set(BASALT_VULKAN_ICD_LABEL_lavapipe vulkan-lavapipe)
set(BASALT_VULKAN_ICD_LABEL_gpu vulkan-gpu)
set(BASALT_VULKAN_ICD_SUFFIX_lavapipe "")
set(BASALT_VULKAN_ICD_SUFFIX_gpu "_gpu")

# basalt_vulkan_icd_scan(DIRS <dirs...> LAVAPIPE <var> GPU <var> [GPU_OVERRIDE <files...>])
# The ICD files of the directories: the lavapipe one (lvp_icd*.json) and the GPU ones (every other, software rasterisers apart),
# sorted. GPU_OVERRIDE, when given, is the GPU list as it stands.
function(basalt_vulkan_icd_scan)
  cmake_parse_arguments(_s "" "LAVAPIPE;GPU" "DIRS;GPU_OVERRIDE" ${ARGN})
  set(_lvp "")
  set(_gpu "")
  foreach(_d IN LISTS _s_DIRS)
    file(GLOB _files "${_d}/*.json")
    list(SORT _files)
    foreach(_f IN LISTS _files)
      get_filename_component(_n "${_f}" NAME)
      if(_n MATCHES "^(lvp|lavapipe)")
        if(_lvp STREQUAL "")
          set(_lvp "${_f}")
        endif()
      elseif(NOT _n MATCHES "(llvmpipe|swrast)")
        list(APPEND _gpu "${_f}")
      endif()
    endforeach()
  endforeach()
  if(_s_GPU_OVERRIDE)
    set(_gpu "${_s_GPU_OVERRIDE}")
  endif()
  set(${_s_LAVAPIPE} "${_lvp}" PARENT_SCOPE)
  set(${_s_GPU} "${_gpu}" PARENT_SCOPE)
endfunction()

# basalt_vulkan_icd_env(KIND lavapipe|gpu FILES <files...> DIRS <dirs searched> OUT <var>)
# The ENVIRONMENT entries of a test of that kind. With files: VK_ICD_FILENAMES names exactly them (a GPU set never names lavapipe);
# a lavapipe that was found must open (BASALT_TEST_EXPECT_VULKAN_DEVICE), a GPU that was found may be absent in the machine, so
# that is a skip. With none: VK_ICD_FILENAMES names a file that is not there and BASALT_TEST_ICD_NOTE says what was not found.
function(basalt_vulkan_icd_env)
  cmake_parse_arguments(_e "" "KIND;OUT" "FILES;DIRS" ${ARGN})
  set(_env "")
  if(_e_FILES)
    list(JOIN _e_FILES ":" _joined)
    list(APPEND _env "VK_ICD_FILENAMES=${_joined}")
    if(_e_KIND STREQUAL "lavapipe")
      list(APPEND _env "BASALT_TEST_EXPECT_VULKAN_DEVICE=1")
    endif()
  else()
    if(_e_KIND STREQUAL "lavapipe")
      set(_what "no lavapipe Vulkan driver")
    else()
      set(_what "no GPU Vulkan driver")
    endif()
    list(JOIN _e_DIRS ", " _where)
    list(APPEND _env "VK_ICD_FILENAMES=/nonexistent" "BASALT_TEST_ICD_NOTE=${_what} found (looked in ${_where})")
  endif()
  set(${_e_OUT} "${_env}" PARENT_SCOPE)
endfunction()
