# Custom scorer in C++

A scorer (normalized prefix similarity) implemented in C++ (with pybind11) against the RapidFuzz C-API (`rapidfuzz.h`). It
works as the `scorer` of `rapidfuzz.process.extract`, `extractOne`, `cdist`, ... and is then called without
the interpreter in between and without holding the GIL.

```
CMakeLists.txt                  finds rapidfuzz.h and builds the extension module
pyproject.toml                  builds a wheel with scikit-build-core
src/prefix_scorer.cpp           the scorer and the Python module
tests/test_prefix_scorer.py     minimal test, run in CI
```

```sh
pip install rapidfuzz scikit-build-core pybind11 numpy pytest
pip install --no-build-isolation .
pytest tests
```

To build against a source checkout instead, point CMake to
the directory containing the header:

```sh
CMAKE_ARGS="-DRAPIDFUZZ_INCLUDE_DIR=/path/to/RapidFuzz/src/rapidfuzz" pip install --no-build-isolation .
```

The full explanation is in the [documentation](https://rapidfuzz.github.io/RapidFuzz/guides/custom_scorer.html)
(`docs/guides/custom_scorer.rst`).
