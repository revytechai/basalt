# tests/cmake/own_work_dir.cmake - a directory of the test's own below the one its caller named: the caller's folder is never removed.
#
#   include(own_work_dir)
#   own_work_dir("${WORK}" "the_test" _dir)
#
# _dir is a directory of the test's own below WORK (WORK is made when it is not there): only that directory is removed and made, so whatever else the caller keeps in WORK stays where it
# is. The caller's folder is the caller's: a script that removes it takes a project with it when the path is wrong by one character.
function(own_work_dir parent name out)
  if(NOT EXISTS "${parent}")
    file(MAKE_DIRECTORY "${parent}")
  endif()
  set(_dir "${parent}/${name}")
  file(REMOVE_RECURSE "${_dir}")   # the directory of this test alone: nothing else below the caller's
  file(MAKE_DIRECTORY "${_dir}")
  set(${out} "${_dir}" PARENT_SCOPE)
endfunction()
