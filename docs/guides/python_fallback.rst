Pure Python fallback differences
================================

Every algorithm in RapidFuzz exists twice: as a C++ extension and as a pure Python fallback that is used when the
extension is not available. For valid input, both are meant to behave the same. The differences are listed below.

Checking and selecting the implementation
-----------------------------------------

The environment variable ``RAPIDFUZZ_IMPLEMENTATION`` selects the implementation when :mod:`rapidfuzz` is imported.
Set it to ``cpp`` to fail with an ``ImportError`` when the extension is missing, or to ``python`` to force the
fallback, e.g. to reproduce a result on a platform that uses it.

.. code-block:: sh

   RAPIDFUZZ_IMPLEMENTATION=python python my_script.py

Unicode data in processors
--------------------------

:func:`rapidfuzz.utils.default_process` and :func:`rapidfuzz.utils.default_process_with_marks` need to know which
characters are alphanumeric, which are marks, and how to lowercase them.

* The C++ implementation uses a Unicode database that is bundled with RapidFuzz (currently Unicode 18.0.0).
  Results do not depend on the interpreter.
* The Python fallback uses :mod:`re`, :meth:`str.lower` and :mod:`unicodedata`, so it uses the Unicode version
  shipped with the running interpreter (see :data:`unicodedata.unidata_version`).

Both agree for every character assigned in both versions. A character that is unassigned in the interpreter's Unicode
version is treated as punctuation by the fallback and replaced by a space, while the C++ implementation keeps it
if the bundled database knows it as a letter or digit:

.. code-block:: pycon

   >>> import unicodedata
   >>> unicodedata.unidata_version  # Python 3.15
   '17.0.0'
   >>> utils.default_process("a\u0558b")  # U+0558 was added in Unicode 18
   'a\u0558b'
   >>> # the pure Python fallback returns 'a b' instead

The bundled database is updated with RapidFuzz releases, while the interpreter's changes with Python releases, so the
set of affected characters changes over time. If results must be reproducible across both implementations, pass your
own ``processor`` built on a fixed Unicode version, or normalize the input before it reaches RapidFuzz.

Pickling
--------

Pickles can be loaded with either implementation: all public objects are pickled by their public name (e.g.
``rapidfuzz.fuzz.ratio``), so the implementation available when loading is used. ``process.Matcher`` is recreated
from its arguments, so its ``scorer`` and ``processor`` must be available too.
The ``processor`` runs again while a ``Matcher`` is loaded, so it must not depend on state which is restored after the
``Matcher``, e.g. attributes of the object holding it.

Edit operations with a score_hint
---------------------------------

Scores, editops, opcodes and result types are identical in both implementations. The one exception is ``score_hint``:
when there are several optimal alignments, passing it can change which ``editops`` and ``opcodes`` the C++ extension
returns for long strings. The distance stays the same.

.. _fallback-invalid-input:

Invalid arguments
-----------------

Argument validation is implemented separately in the two implementations. Invalid calls can raise different
exceptions or messages, or raise in only one of them. Do not rely on this behaviour; pass only documented argument
types and ranges.
