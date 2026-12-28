# the Vulkan backend: its sources, and each shader compiled to SPIR-V and embedded as words (cmake/embed_spv.cmake)
if("vulkan" IN_LIST BASALT_BACKENDS)
  include(${CMAKE_CURRENT_LIST_DIR}/../vulkan_backend.cmake)
endif()
