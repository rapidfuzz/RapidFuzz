Writing a custom scorer
=======================

:mod:`rapidfuzz.process` accepts any callable as ``scorer``, but calling a Python function for every comparison is
slow and cannot run in parallel because of the GIL. A scorer that also provides RapidFuzz's C-API avoids both: the
query is converted once, the comparisons run without the GIL, and ``workers`` can spread them over several threads.

The example in
`examples/custom_scorer <https://github.com/rapidfuzz/RapidFuzz/tree/main/examples/custom_scorer>`__
is a complete scorer in a single C++ file, which uses pybind11 for the Python module. It returns the length of the common prefix of two strings relative to the
longer one, as a score between 0 and 100.

The C-API is a plain C interface, so a scorer does not have to be written in C++ or with pybind11. Any language that
can build a Python extension and reproduce the layout of the structs in ``rapidfuzz.h`` works, e.g. C (the header is
valid C99), Cython (see below) or Rust.

Scorers written in Python
-------------------------

A Python function does not need the C-API, but :mod:`rapidfuzz.process` has to know what its scores mean. Without
a description it is treated as a similarity between 0 and 100, so a distance would return the worst matches.
:func:`rapidfuzz.process.make_scorer` adds this description:

.. code-block:: pycon

   >>> from rapidfuzz import process
   >>> def length_difference(s1, s2, *, score_cutoff=None):
   ...     return abs(len(s1) - len(s2))
   >>> scorer = process.make_scorer(
   ...     length_difference, optimal_score=0, worst_score=2**63 - 1, result_type=int, symmetric=True
   ... )
   >>> process.extractOne("a", ["aaaa", "a", "aa"], scorer=scorer)
   ('a', 0, 1)

It can be used as a decorator as well:

.. code-block:: pycon

   >>> @process.make_scorer(optimal_score=1.0, worst_score=0.0)
   ... def same_name(s1, s2, *, score_cutoff=None):
   ...     return float(s1.casefold() == s2.casefold())
   >>> process.extractOne("anna", ["Bob", "Anna"], scorer=same_name)
   ('Anna', 1.0, 1)

Compiled scorers
----------------

The rest of this guide describes scorers using the C-API.

.. code-block:: pycon

   >>> from rapidfuzz import process
   >>> from prefix_scorer import prefix_similarity
   >>> process.extractOne("appl", ["banana", "application", "apple"], scorer=prefix_similarity)
   ('apple', 80.0, 2)
   >>> process.extractOne(
   ...     "APPL",
   ...     ["banana", "apple"],
   ...     scorer=prefix_similarity,
   ...     scorer_kwargs={"ignore_case": True},
   ... )
   ('apple', 80.0, 1)

Building
--------

The C-API is the header ``rapidfuzz.h``, installed next to the :mod:`rapidfuzz` package. It only needs ``Python.h``.
The extension does not link against RapidFuzz, so nothing of RapidFuzz has to be compiled.
It works with every RapidFuzz release that uses the same ``SCORER_STRUCT_VERSION`` (defined in the header and stored
in the struct, see below). The version only changes when the C-API changes in an incompatible way. A scorer built
for another version is rejected by :func:`~rapidfuzz.process.make_native_scorer`, so the extension fails to import with a
clear error until it is rebuilt against a newer header.

The example's ``CMakeLists.txt`` finds the header with :func:`rapidfuzz.get_include`, or through
``-DRAPIDFUZZ_INCLUDE_DIR=<directory containing rapidfuzz.h>``, e.g. to use a source checkout. Since the header comes
from the installed RapidFuzz, build without build isolation:

.. code-block:: sh

   pip install rapidfuzz scikit-build-core pybind11 numpy pytest
   pip install --no-build-isolation ./examples/custom_scorer
   pytest examples/custom_scorer/tests

The scorer
----------

A scorer is an ``RF_Scorer`` struct. The example only fills in three members, since the others are optional:

.. literalinclude:: ../../examples/custom_scorer/src/prefix_scorer.cpp
   :language: cpp
   :start-at: static RF_Scorer scorer
   :end-at: }();

``kwargs_init``
   Converts the ``scorer_kwargs`` dict into a C structure, which is passed to the other functions as ``RF_Kwargs``.
   It holds the GIL and sets a Python exception on failure. It is optional: without it, RapidFuzz rejects any
   ``scorer_kwargs``.

``uncached_scorer_func``
   Compares two strings in a single call.

``scorer_flags``
   Describes the scorer: the type of the result (``RF_SCORER_FLAG_RESULT_F64``, ``RESULT_I64`` or ``RESULT_SIZE_T``),
   the best and the worst score, and whether it is symmetric. The best and the worst score tell RapidFuzz whether
   a higher score is better, and when it can stop searching. A scorer whose flags depend on the keyword arguments
   provides a ``get_scorer_flags`` function instead, which holds the GIL and sets a Python exception on failure.

``scorer_func_init``
   Creates a scorer for one query, which is then compared with many choices, e.g. by ``extract`` and ``cdist``. It is
   optional: without it, RapidFuzz keeps a copy of the query and calls ``uncached_scorer_func`` for every choice.
   Provide it to precompute data for the query, e.g. to speed up the comparisons. The ``RF_String`` passed in is only
   valid during the call, so a copy has to be made. The ``RF_InitHints`` are promises about the later calls: they never
   pass a ``score_cutoff`` that is looser than ``hints->score_cutoff``, and never compare with a string longer than
   ``hints->longest_other`` (unless it is -1). A scorer can use them to choose a faster implementation, and can ignore
   them.

Strings are passed as ``RF_String``: a view on memory with a character type (8 to 64 bit) and a length.
Scores below ``score_cutoff`` should be reported as the worst score. A scorer that can stop early once it knows
the cutoff is not reached becomes faster that way.

Threads and errors
^^^^^^^^^^^^^^^^^^

All functions except ``kwargs_init`` and ``get_scorer_flags`` can be called on worker threads that do not hold the
GIL, so they must not use the Python C-API. This also means they cannot raise Python exceptions. To report a failure, return ``false`` and fill the ``RF_Error``. A thread that holds the GIL later calls its ``raise_error`` to raise the
exception. The example cannot fail, so it ignores the ``RF_Error``.

``RF_ScorerFunc::release_context`` can run without the GIL as well. Memory it releases should therefore not come
from ``PyMem_*``, but from ``malloc`` or ``new``.

Making it callable from Python
------------------------------

:func:`rapidfuzz.process.make_native_scorer` turns the capsule of an ``RF_Scorer`` into a callable, which the module only has
to export:

.. literalinclude:: ../../examples/custom_scorer/src/prefix_scorer.cpp
   :language: cpp
   :start-at: PYBIND11_MODULE

The capsule has to have no name, and does not own the struct, which has to stay valid. Nothing else has to be
registered, since the struct describes the scorer. The returned scorer works with all functions of
:mod:`rapidfuzz.process`. When the C++ implementation of RapidFuzz is not available, it is called using
:mod:`ctypes`, which is slower and requires CPython.

It can be called directly, e.g. ``prefix_similarity("appl", "apple", score_cutoff=50, ignore_case=True)``.
Besides ``score_cutoff`` and ``score_hint`` its keyword arguments are passed to ``kwargs_init``, like the
``scorer_kwargs`` of the process functions. There is no ``processor`` argument, since the process functions apply
their own.

The scorer has the attributes :mod:`rapidfuzz.process` looks for:

``_RF_Scorer``
   The capsule. The functions in :mod:`rapidfuzz.process` use the C-API behind it.

``_RF_OriginalScorer``
   Refers to the scorer itself. It shows that the scorer was not wrapped, e.g. by :func:`functools.partial`, since the
   capsule would not describe what a wrapper does. A wrapped scorer still works, but is called through Python.

``_RF_ScorerPy``
   The scorer flags for the pure Python implementation of :mod:`rapidfuzz.process` (see :doc:`python_fallback`),
   which calls the scorer through Python. They are read from ``scorer_flags`` or ``get_scorer_flags``, so a scorer with a different score
   range, e.g. a distance, is handled correctly there as well.

Writing the scorer in Cython
----------------------------

RapidFuzz's own scorers are written in Cython, and the declarations of the C-API are installed as
``rapidfuzz/__init__.pxd``. A Cython extension can use them with ``from rapidfuzz cimport RF_Scorer, ...`` as long as
RapidFuzz is installed at build time. The functions called through the C-API (except ``kwargs_init``) run without the
GIL, so they have to be ``noexcept nogil``. ``kwargs_init`` can raise exceptions when it is declared ``except False``.
The scorer of the example looks like this:

.. code-block:: cython

   from libc.stdlib cimport calloc, free
   from libcpp cimport bool
   from rapidfuzz cimport RF_Kwargs, RF_Scorer, SCORER_STRUCT_VERSION
   from rapidfuzz.process import make_native_scorer
   from cpython.pycapsule cimport PyCapsule_New

   cdef bool kwargs_init(RF_Kwargs* self, dict kwargs) except False:
       for key in kwargs:
           if key != "ignore_case":
               raise TypeError(f"Got unexpected keyword argument: {key!r}")
       cdef bool* ignore_case = <bool*>calloc(1, sizeof(bool))
       if not ignore_case:
           raise MemoryError
       ignore_case[0] = kwargs.get("ignore_case", False)
       self.context = ignore_case
       self.release_context = free
       return True

   cdef RF_Scorer scorer
   scorer.version = SCORER_STRUCT_VERSION
   scorer.kwargs_init = kwargs_init
   scorer.uncached_scorer_func.f64 = uncached_scorer  # a noexcept nogil function
   # ... scorer.scorer_flags as in the C++ example
   prefix_similarity = make_native_scorer(PyCapsule_New(&scorer, NULL, NULL), name="prefix_similarity")
