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
for another version is detected by RapidFuzz and called as a plain Python function, so it still gives correct results,
but loses the speed benefits until it is rebuilt against a newer header.

The example's ``CMakeLists.txt`` finds the header through the installed :mod:`rapidfuzz`, or through
``-DRAPIDFUZZ_INCLUDE_DIR=<directory containing rapidfuzz.h>``, e.g. to use a source checkout. Since the header comes
from the installed RapidFuzz, build without build isolation:

.. code-block:: sh

   pip install rapidfuzz scikit-build-core pytest
   pip install --no-build-isolation ./examples/custom_scorer
   pytest examples/custom_scorer/tests

The scorer
----------

A scorer is a static ``RF_Scorer`` struct with four function pointers:

.. literalinclude:: ../../examples/custom_scorer/src/prefix_scorer.c
   :language: c
   :start-at: /* The scorer description has to outlive
   :end-at: };

``kwargs_init``
   Converts the ``scorer_kwargs`` dict into a C structure, which is passed to the other functions as ``RF_Kwargs``.
   It holds the GIL and sets a Python exception on failure. It is optional: without it, RapidFuzz rejects any
   ``scorer_kwargs``.

``get_scorer_flags``
   Describes the scorer: the type of the result (``RF_SCORER_FLAG_RESULT_F64``, ``RESULT_I64`` or ``RESULT_SIZE_T``),
   the best and the worst score, and whether it is symmetric. The best and the worst score tell RapidFuzz whether
   a higher score is better, and when it can stop searching.

``scorer_func_init``
   Creates a scorer for one query, which is then compared with many choices, e.g. by ``extract`` and ``cdist``.
   The ``RF_String`` passed in is only valid during the call, so the example copies the query.

``uncached_scorer_func``
   Compares two strings in a single call, e.g. for :func:`rapidfuzz.process.cpdist`.

Strings are passed as ``RF_String``: a view on memory with a character type (8 to 64 bit) and a length.
Scores below ``score_cutoff`` should be reported as the worst score. A scorer that can stop early once it knows
the cutoff is not reached becomes faster that way.

Threads and errors
^^^^^^^^^^^^^^^^^^

Except for ``kwargs_init`` and ``get_scorer_flags``, the functions can run on worker threads without the GIL. They
must not use the Python C-API, which is why the example uses ``malloc`` and ``free`` and not ``PyMem_*``. They cannot
raise exceptions either: they return ``false`` and fill the ``RF_Error``, and a thread holding the GIL later calls its
``raise_error`` to create the exception.

Making it callable from Python
------------------------------

:mod:`rapidfuzz.process` recognizes a scorer by two attributes:

``_RF_Scorer``
   A ``PyCapsule`` without a name that points to the ``RF_Scorer`` struct.

``_RF_OriginalScorer``
   Refers to the scorer itself. It shows that the scorer was not wrapped, e.g. by :func:`functools.partial`, since the
   capsule would not describe what a wrapper does. A wrapped scorer still works, but is called through Python.

A function defined in C cannot have attributes, so the example defines a small callable type and exports one instance
of it. It provides both attributes, ``__name__``, and a ``__call__`` for direct calls:
``prefix_similarity(s1, s2, *, score_cutoff=None, ignore_case=False)``.

If the capsule is missing or its struct version is not the one of the installed RapidFuzz, the scorer is just called
as a Python function. The pure Python implementation of :mod:`rapidfuzz.process` (see :doc:`python_fallback`) does
the same, and assumes scores between 0 and 100. A scorer with a different range, e.g. a distance, can describe it with
an optional ``_RF_ScorerPy`` attribute: a dict with a ``get_scorer_flags`` function that returns the same information
as ``get_scorer_flags`` above.

