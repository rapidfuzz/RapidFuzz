Sequences of hashables
======================

All scorers accept any ``Sequence[Hashable]``, not only ``str`` and ``bytes``. A string is compared
character by character, every other sequence element by element. ``bytes`` are treated as Latin-1 text,
so data in a different encoding such as UTF-8 should be decoded before it is passed in.

Elements are compared by their hash
-----------------------------------

The elements are not compared with ``==``. Each element is converted to a 64 bit key, and two elements
are equal when their keys are equal. Apart from the cases below this key is ``hash(element)``, which
has the following consequences:

* Values that are equal in Python match, independent of their type and of the container they are in.
  ``[1, 2, -1]``, ``[1.0, 2.0, -1.0]``, ``[numpy.int64(1), numpy.int64(2), numpy.int64(-1)]``,
  ``array("q", [1, 2, -1])`` and ``array("d", [1.0, 2.0, -1.0])`` are all equal. This includes
  negative numbers and arrays with a signed or unsigned type.
* A ``str`` of length one is converted to its code point, so a list of characters is equal to the string
  (and to the list of its code points).
* ``hash(-1) == hash(-2)`` in CPython. They are still different here, and so is everything that is equal
  to ``-1``.
* Different elements with the same hash are treated as equal. The hash of an integer is its value modulo
  ``2**61 - 1``, so e.g. ``0`` and ``2**61 - 1`` are equal. The hashes of other types such as
  ``str`` with more than one character only collide by chance, and change between interpreter runs
  (see ``PYTHONHASHSEED``).
* Objects that are equal but have a different hash, are not equal. Custom types should follow the
  Python rule that equal objects have the same hash.
* The elements of arrays of type ``u`` and ``w`` are characters, the other numeric types are
  hashed as described above. The result for ``nan`` is not defined.
