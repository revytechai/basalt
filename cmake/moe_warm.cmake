# cmake/moe_warm.cmake - the selectable warm-tier formats of the generic MoE expert cache (2823): header-only, any model.
if(BUILD_TESTING)
  add_executable(moe_warm_format_test src/moe/warm_format_test.cpp)
  target_include_directories(moe_warm_format_test PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../src ${CMAKE_CURRENT_LIST_DIR}/../include)
  target_link_libraries(moe_warm_format_test PRIVATE warnings)
  basalt_cpu_test(NAME moe_warm_format_test COMMAND moe_warm_format_test)
  set_tests_properties(moe_warm_format_test PROPERTIES TIMEOUT 60)
endif()
