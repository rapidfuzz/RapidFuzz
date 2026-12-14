rapidfuzz.fuzz
==============

ratio
-----
.. autofunction:: rapidfuzz.fuzz.ratio

partial_ratio
-------------
.. autofunction:: rapidfuzz.fuzz.partial_ratio

partial_ratio_alignment
-----------------------
.. autofunction:: rapidfuzz.fuzz.partial_ratio_alignment

token_set_ratio
---------------
.. autofunction:: rapidfuzz.fuzz.token_set_ratio

partial_token_set_ratio
-----------------------
.. autofunction:: rapidfuzz.fuzz.partial_token_set_ratio

token_sort_ratio
----------------
.. autofunction:: rapidfuzz.fuzz.token_sort_ratio

partial_token_sort_ratio
------------------------
.. autofunction:: rapidfuzz.fuzz.partial_token_sort_ratio

token_ratio
-----------
.. autofunction:: rapidfuzz.fuzz.token_ratio

partial_token_ratio
-------------------
.. autofunction:: rapidfuzz.fuzz.partial_token_ratio

WRatio
------
.. autofunction:: rapidfuzz.fuzz.WRatio

QRatio
------
.. autofunction:: rapidfuzz.fuzz.QRatio

Implementation Notes
--------------------
``ratio`` is the normalized `Indel similarity <distance/Indel.html>`__, so it uses all optimizations
described there. The other scorers are built on top of it.

partial_ratio
~~~~~~~~~~~~~
``partial_ratio`` compares the shorter string with every window of the longer string that has the length of the
shorter one, as well as with the prefixes and suffixes of the longer string that are shorter than that.
A naive implementation calculates the ratio for each of these candidates, which grows cubically with the length
of the strings.

- Semi-local LCS: the candidates are all substrings of the longer string, so they can be looked up in a
  semi-local LCS (seaweed combing, :cite:t:`2008:tiskin`), which is calculated once in ``O(NM)`` time and
  ``O(N + M)`` memory. It is used for needles of a sufficient length (depending on the SIMD support
  and the length of the haystack), since the bit-parallel search below is faster for short needles.

- Bit-parallel search: otherwise the Indel distance of the candidates is calculated with the bit-parallel
  implementation. The distance of neighboring windows differs by at most 2, so ranges of windows
  that can not improve on the best result found so far are skipped, and the ranges are examined
  by repeated bisection. The prefixes and suffixes are only evaluated when their first/last character
  occurs in the shorter string, and always with the current best score as ``score_cutoff``.

Both approaches visit the candidates in the same order, so they return the same alignment.

The following chart shows the runtime of a single ``partial_ratio`` call for random strings of different lengths.
For a fixed length of the shorter string (the needle) the runtime grows linearly with the length of the longer string.

.. image:: img/partial_ratio.svg
