cmake_minimum_required(VERSION 3.15...3.30)
project(rapidfuzz_custom_scorer_example LANGUAGES CXX)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)

# The C-API is the header rapidfuzz.h, installed next to the rapidfuzz package.
# Pass -DRAPIDFUZZ_INCLUDE_DIR=<dir containing rapidfuzz.h> to build against another copy,
# e.g. a RapidFuzz source checkout (<checkout>/src/rapidfuzz).
if(NOT RAPIDFUZZ_INCLUDE_DIR)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import rapidfuzz; print(rapidfuzz.get_include())"
    OUTPUT_VARIABLE RAPIDFUZZ_INCLUDE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
endif()

if(NOT EXISTS "${RAPIDFUZZ_INCLUDE_DIR}/rapidfuzz.h")
  message(FATAL_ERROR "rapidfuzz.h not found in '${RAPIDFUZZ_INCLUDE_DIR}'. Install a RapidFuzz version "
                      "that ships the header, or set -DRAPIDFUZZ_INCLUDE_DIR=<directory with rapidfuzz.h>")
endif()
message(STATUS "Using rapidfuzz.h from ${RAPIDFUZZ_INCLUDE_DIR}")

pybind11_add_module(prefix_scorer src/prefix_scorer.cpp)
target_compile_features(prefix_scorer PRIVATE cxx_std_17)
target_include_directories(prefix_scorer PRIVATE "${RAPIDFUZZ_INCLUDE_DIR}")
if(MSVC)
  target_compile_options(prefix_scorer PRIVATE /W4)
else()
  target_compile_options(prefix_scorer PRIVATE -Wall -Wextra)
endif()

# scikit-build-core installs into the root of the wheel with this destination
install(TARGETS prefix_scorer LIBRARY DESTINATION .)
