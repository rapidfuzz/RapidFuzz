cmake_minimum_required(VERSION 3.15...3.30)
project(rapidfuzz_custom_scorer_example LANGUAGES C)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)

# The C-API is a single header, rapidfuzz.h, installed next to the rapidfuzz package.
# Pass -DRAPIDFUZZ_INCLUDE_DIR=<dir containing rapidfuzz.h> to build against another copy,
# e.g. a RapidFuzz source checkout (<checkout>/src/rapidfuzz).
if(NOT RAPIDFUZZ_INCLUDE_DIR)
  # find_spec locates the package without importing it, so this works even when the C++ extension
  # of the installed rapidfuzz is not loadable
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -c
            "import importlib.util, os; print(os.path.dirname(importlib.util.find_spec('rapidfuzz').origin))"
    OUTPUT_VARIABLE _rapidfuzz_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
  set(RAPIDFUZZ_INCLUDE_DIR "${_rapidfuzz_dir}")
endif()

if(NOT EXISTS "${RAPIDFUZZ_INCLUDE_DIR}/rapidfuzz.h")
  message(FATAL_ERROR "rapidfuzz.h not found in '${RAPIDFUZZ_INCLUDE_DIR}'. Install a RapidFuzz version "
                      "that ships the header, or set -DRAPIDFUZZ_INCLUDE_DIR=<directory with rapidfuzz.h>")
endif()
message(STATUS "Using rapidfuzz.h from ${RAPIDFUZZ_INCLUDE_DIR}")

Python_add_library(prefix_scorer MODULE WITH_SOABI src/prefix_scorer.c)
target_compile_features(prefix_scorer PRIVATE c_std_99)
target_include_directories(prefix_scorer PRIVATE "${RAPIDFUZZ_INCLUDE_DIR}")
if(MSVC)
  target_compile_options(prefix_scorer PRIVATE /W4)
else()
  # no -pedantic: CPython's module slots store function pointers as void*, which ISO C forbids
  target_compile_options(prefix_scorer PRIVATE -Wall -Wextra)
endif()

# scikit-build-core installs into the root of the wheel with this destination
install(TARGETS prefix_scorer LIBRARY DESTINATION .)
