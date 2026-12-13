#!/bin/sh
curdir="${0%/*}/../src/rapidfuzz"

linetrace_flag=""
if [ "$1" = "--linetrace" ]; then
  linetrace_flag="-X linetrace=True"
  echo "Line tracing enabled"
fi

# generate_cython <name> [<source> <module name>]
# generates <name>.cxx from <source>.pyx (default: <name>.pyx). A different source is compiled
# as the module <module name>
generate_cython()
{
  name="$1"
  source="${2:-$1}"
  module_name_flag=""
  if [ -n "$3" ]; then
    module_name_flag="--module-name $3"
  fi
  # shellcheck disable=SC2086 # the flags are intentionally unquoted so they expand to no args when empty
  python -m cython -I "$curdir" --cplus $linetrace_flag $module_name_flag "$curdir"/"$source".pyx -o "$curdir"/"$name".cxx || exit 1
  echo "Generated $curdir/$name.cxx"
}

generate_cython fuzz_cpp
generate_cython fuzz_cpp_x86_64_v3 fuzz_cpp rapidfuzz.fuzz_cpp_x86_64_v3
generate_cython process_cpp_impl
generate_cython utils_cpp
generate_cython _feature_detector_cpp

generate_cython distance/_initialize_cpp
generate_cython distance/metrics_cpp
generate_cython distance/metrics_cpp_x86_64_v3 distance/metrics_cpp rapidfuzz.distance.metrics_cpp_x86_64_v3
