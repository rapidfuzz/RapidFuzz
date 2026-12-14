|header-image| |header-image-dark|
=================

RapidFuzz is a Python library for comparing strings and finding the closest matches in large collections.

Many metrics
------------
Levenshtein, Damerau-Levenshtein, OSA, Indel, LCSseq, Hamming, Jaro and Jaro-Winkler, plus fuzzy ratios.
Edit operations (editops / opcodes) show exactly how two strings differ.

Fast
----
A C++ core with algorithmic optimizations and SIMD. The batch functions in ``rapidfuzz.process`` compare one string,
or many, against whole lists of choices, with optional multithreading.

Easy to use
-----------
RapidFuzz's high level syntax makes it accessible and productive for programmers
from any background or experience level.

Compatible
----------
RapidFuzz provides a pure python fallback for every algorithm. This ensures that the library works on platforms
where compiling a C extension is not possible.

Open source
-----------
Distributed under a :ref:`MIT License <my-license-label>`, RapidFuzz is developed and maintained `publicly on GitHub <https://github.com/rapidfuzz/RapidFuzz>`_.


.. toctree::
   :hidden:

   Installation

.. toctree::
   :caption: User Guide
   :hidden:

   guides/index

.. toctree::
   :caption: API Reference
   :hidden:

   reference/index

.. toctree::
   :caption: Development
   :hidden:

   Contributing/index
   changelog_link
   License
   References
   GitHub Repository <https://github.com/rapidfuzz/RapidFuzz>

.. |header-image| image:: img/Logo.svg
   :class: only-light
   :alt: RapidFuzz
.. |header-image-dark| image:: img/LogoDark.svg
   :class: only-dark
   :alt: RapidFuzz
