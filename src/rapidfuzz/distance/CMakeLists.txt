# create_cython_target(<name> [<source>])
# generates <name>.cxx from <source>.pyx (default: <name>.pyx). When a different source is
# given, it is compiled as the module <name>, e.g. to build it a second time with other compiler flags
function(create_cython_target _name)
  set(_source ${_name})
  set(_dependency_options MAIN_DEPENDENCY)
  set(_module_name_options "")
  if(ARGC GREATER 1)
    set(_source ${ARGV1})
    # a file can only be the MAIN_DEPENDENCY of a single custom command
    set(_dependency_options DEPENDS)
    set(_module_name_options "--module-name" "rapidfuzz.distance.${_name}")
  endif()

  if(EXISTS ${CMAKE_CURRENT_LIST_DIR}/${_name}.cxx)
    set(${_name}
        ${CMAKE_CURRENT_LIST_DIR}/${_name}.cxx
        PARENT_SCOPE)
  else()
    set(cython_linetrace_options "")
    if(RAPIDFUZZ_ENABLE_COVERAGE)
      set(cython_linetrace_options "-X" "linetrace=True")
    endif()

    add_custom_command(
      OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/${_name}.cxx"
      ${_dependency_options} "${CMAKE_CURRENT_LIST_DIR}/${_source}.pyx"
      VERBATIM
      COMMAND
        Python::Interpreter -m cython ${cython_linetrace_options} ${_module_name_options}
        "${CMAKE_CURRENT_LIST_DIR}/${_source}.pyx" --cplus -I
        "${CMAKE_CURRENT_LIST_DIR}/.." --output-file
        "${CMAKE_CURRENT_BINARY_DIR}/${_name}.cxx")

    set(${_name}
        ${CMAKE_CURRENT_BINARY_DIR}/${_name}.cxx
        PARENT_SCOPE)
  endif()
endfunction(create_cython_target)

function(rf_add_library name)
  if(CMAKE_VERSION VERSION_LESS 3.17)
    python_add_library(${name} MODULE ${ARGN})
    get_property(
      suffix
      TARGET ${name}
      PROPERTY SUFFIX)
    if(NOT suffix)
      set(suffix "${CMAKE_SHARED_MODULE_SUFFIX}")
    endif()
    set_property(TARGET ${name} PROPERTY SUFFIX ".${Python_SOABI}${suffix}")
  else()
    python_add_library(${name} MODULE WITH_SOABI ${ARGN})
  endif()

  if(RAPIDFUZZ_ENABLE_COVERAGE)
    target_compile_definitions(${name} PRIVATE CYTHON_TRACE_NOGIL=1)
  endif()
endfunction(rf_add_library)

create_cython_target(_initialize_cpp)
rf_add_library(_initialize_cpp ${_initialize_cpp})
target_compile_features(_initialize_cpp PUBLIC cxx_std_17)
target_include_directories(
  _initialize_cpp PRIVATE ${RF_BASE_DIR}/rapidfuzz
                          ${RF_BASE_DIR}/rapidfuzz/distance)
target_link_libraries(_initialize_cpp PRIVATE rapidfuzz::rapidfuzz)
install(TARGETS _initialize_cpp DESTINATION rapidfuzz/distance)

create_cython_target(metrics_cpp)
rf_add_library(metrics_cpp ${metrics_cpp})
target_compile_features(metrics_cpp PUBLIC cxx_std_17)
target_include_directories(
  metrics_cpp PRIVATE ${RF_BASE_DIR}/rapidfuzz
                      ${RF_BASE_DIR}/rapidfuzz/distance)
target_link_libraries(metrics_cpp PRIVATE rapidfuzz::rapidfuzz)
install(TARGETS metrics_cpp DESTINATION rapidfuzz/distance)

if(RAPIDFUZZ_ARCH_X64)
  # on macOs this generates illegal instructions
  # https://github.com/rapidfuzz/RapidFuzz/issues/383
  if(NOT APPLE)
    create_cython_target(metrics_cpp_x86_64_v3 metrics_cpp)
    rf_add_library(metrics_cpp_x86_64_v3 ${metrics_cpp_x86_64_v3})
    target_compile_features(metrics_cpp_x86_64_v3 PUBLIC cxx_std_17)

    rf_set_x86_64_v3_flags(metrics_cpp_x86_64_v3)

    target_include_directories(
      metrics_cpp_x86_64_v3 PRIVATE ${RF_BASE_DIR}/rapidfuzz
                               ${RF_BASE_DIR}/rapidfuzz/distance)
    target_link_libraries(metrics_cpp_x86_64_v3 PRIVATE rapidfuzz::rapidfuzz)
    install(TARGETS metrics_cpp_x86_64_v3 DESTINATION rapidfuzz/distance)
  endif()
endif()
