# tests/program/no_cuda_serve_feed.cmake - the client side of the engine's serve protocol for no_cuda_real_pack_test: writes one request,
# keeps the pipe open until the reply has ended (a closed pipe cancels the request), then asks the engine to end.
# Run as: cmake -DREQUEST=<line> -DOUT=<the engine's output file> -P no_cuda_serve_feed.cmake | basalt --serve ... > OUT
execute_process(COMMAND "${CMAKE_COMMAND}" -E echo "${REQUEST}")
foreach(_i RANGE 1500)
  execute_process(COMMAND "${CMAKE_COMMAND}" -E sleep 1)
  if(EXISTS "${OUT}")
    file(STRINGS "${OUT}" _done REGEX "^(DONE|ERR) ")
    if(_done)
      break()
    endif()
  endif()
endforeach()
execute_process(COMMAND "${CMAKE_COMMAND}" -E echo "QUIT")
