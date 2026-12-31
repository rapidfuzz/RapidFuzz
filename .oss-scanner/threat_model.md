# Threat model: RapidFuzz (Python package)

RapidFuzz is a Python library for fuzzy string matching (`rapidfuzz.fuzz`, `rapidfuzz.process`,
`rapidfuzz.distance`, `rapidfuzz.utils`). It has a C++ extension (Cython in `src/rapidfuzz/*.pyx`,
algorithms in the `extern/rapidfuzz-cpp` submodule) and a pure Python fallback (`*_py.py`).
Applications typically pass untrusted strings and lists of strings.

## In scope
- Memory-safety bugs in the extension or the Cython glue (out-of-bounds access, use-after-free,
  reference counting errors, buffer protocol / array handling), reachable from Python.
- Interpreter crashes, hangs, or memory use disproportionate to the input.
- Incorrect results: wrong scores, distances or editops, `score_cutoff` / `score_hint` handling,
  or the C++ and pure Python implementations disagreeing. Correctness is a core guarantee here, so
  these are valid reports even without a security impact. The `*_py.py` fallback is a useful oracle
  for valid input; the differences listed in `docs/guides/python_fallback.rst` are intended.
- Inputs: strings and sequences of any hashable elements, numpy / buffer-protocol arrays,
  custom processors and scorers, `process.extract` / `extractOne` / `cdist` / `cpdist` arguments
  including `workers`, `dtype`, `score_cutoff`, and weights.

## Supporting code
- `tests/` and `tools/` show how the library is exercised; reuse them to build reproducers.
- The core C++ algorithms live in `extern/rapidfuzz-cpp`, which is also scanned on its own. Findings
  there are in scope, but are best reported with a reproducer through the Python API.

## Out of scope
- `docs/`, `bench/`, and bugs in the tests themselves.
- Documented quadratic cost on large inputs; API misuse (e.g. scorers that raise or return invalid values).
- Differences documented in `docs/guides/python_fallback.rst`: `score_hint` changing which of several
  optimal `editops` / `opcodes` is returned, the Unicode version used by the processors, and how
  invalid arguments are rejected.
- Scorers wrapped without being registered (e.g. `functools.partial` of a distance) being treated by
  `process` like any other Python callable, i.e. as a similarity.
- `process` functions holding all `choices` in memory.
