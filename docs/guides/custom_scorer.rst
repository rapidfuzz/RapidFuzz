Writing a custom scorer in C
============================

:mod:`rapidfuzz.process` accepts any callable as ``scorer``, but calling a Python function for every comparison is
slow and cannot run in parallel because of the GIL. A scorer that also provides RapidFuzz's C-API avoids both: the
query is converted once, the comparisons run without the GIL, and ``workers`` can spread them over several threads.

The example in
`examples/custom_scorer <https://github.com/rapidfuzz/RapidFuzz/tree/main/examples/custom_scorer>`__
is a complete scorer in a single C file. It returns the length of the common prefix of two strings relative to the
longer one, as a score between 0 and 100.

The C-API is a plain C interface, so a scorer does not have to be written in C. Any language that can build a Python
extension and reproduce the layout of the structs in ``rapidfuzz.h`` works, e.g. C++ (the header can be included as
it is), Cython (RapidFuzz's own scorers are written this way) or Rust.

.. code-block:: pycon

   >>> from rapidfuzz import process
   >>> from prefix_scorer import prefix_similarity
   >>> process.extractOne("appl", ["banana", "application", "apple"], scorer=prefix_similarity)
   ('apple', 80.0, 2)
   >>> process.extractOne("APPL", ["banana", "apple"], scorer=prefix_similarity, scorer_kwargs={"ignore_case": True})
   ('apple', 80.0, 1)

Building
--------

The C-API is the header ``rapidfuzz.h``, installed next to the :mod:`rapidfuzz` package. It is valid C99 and only
needs ``Python.h``. The extension does not link against RapidFuzz, so nothing of RapidFuzz has to be compiled.
It works with every RapidFuzz release that uses the same ``SCORER_STRUCT_VERSION`` (defined in the header and stored
in the struct, see below). The version only changes when the C-API changes in an incompatible way. A scorer built
for another version is rejected by :func:`~rapidfuzz.process.make_scorer`, so the extension fails to import with a
clear error until it is rebuilt against a newer header.

The example's ``CMakeLists.txt`` finds the header with :func:`rapidfuzz.get_include`, or through
``-DRAPIDFUZZ_INCLUDE_DIR=<directory containing rapidfuzz.h>``, e.g. to use a source checkout. Since the header comes
from the installed RapidFuzz, build without build isolation:

.. code-block:: sh

   pip install rapidfuzz scikit-build-core pytest
   pip install --no-build-isolation ./examples/custom_scorer
   pytest examples/custom_scorer/tests

The scorer
----------

A scorer is a static ``RF_Scorer`` struct. The example only fills in three members, since the others are optional:

.. literalinclude:: ../../examples/custom_scorer/src/prefix_scorer.c
   :language: c
   :start-at: /* The scorer description has to outlive
   :end-at: };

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
   valid during the call, so a copy has to be made.

Strings are passed as ``RF_String``: a view on memory with a character type (8 to 64 bit) and a length.
Scores below ``score_cutoff`` should be reported as the worst score. A scorer that can stop early once it knows
the cutoff is not reached becomes faster that way.

Threads and errors
^^^^^^^^^^^^^^^^^^

All functions except ``kwargs_init`` and ``get_scorer_flags`` can be called on worker threads that do not hold the
GIL, so they must not use the Python C-API. This also means they cannot raise Python exceptions. To report a failure,
return ``false`` and fill the ``RF_Error``. A thread that holds the GIL later calls its ``raise_error`` to raise the
exception. The example cannot fail, so it ignores the ``RF_Error``.

Destructors like ``RF_ScorerFunc::dtor`` can run without the GIL as well. Memory that they release should therefore
not come from ``PyMem_*``, but from ``malloc`` or ``new``.

Making it callable from Python
------------------------------

:func:`rapidfuzz.process.make_scorer` turns the capsule of an ``RF_Scorer`` into a callable, which the module only has
to export:

.. literalinclude:: ../../examples/custom_scorer/src/prefix_scorer.c
   :language: c
   :start-at: capsule = PyCapsule_New(
   :end-at: scorer = PyObject_Call(

The capsule has to have no name, and does not own the struct, which has to stay valid. The module imports
``rapidfuzz.process`` when it is initialized, so it needs the C++ implementation of RapidFuzz: without it
``make_scorer`` raises an ``ImportError``. The returned scorer needs nothing else to work with
:mod:`rapidfuzz.process`.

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
