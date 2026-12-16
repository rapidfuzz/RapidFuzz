Levenshtein
-----------

.. automodule:: rapidfuzz.distance.Levenshtein

The Levenshtein (edit) distance is a string metric to measure the
difference between two strings/sequences s1 and s2.
It's defined as the minimum number of insertions, deletions or
substitutions required to transform s1 into s2.

This implementation supports the usage of different weights for
Insertion/Deletion/Substitution. The uniform Levenshtein distance refers to ``weights=(1,1,1)``
and the Indel distance refers to ``weights=(1,1,2)``. All other weights are referred to
as generic Levenshtein distance.

Functions
^^^^^^^^^

distance
~~~~~~~~
.. autofunction:: rapidfuzz.distance.Levenshtein.distance

normalized_distance
~~~~~~~~~~~~~~~~~~~
.. autofunction:: rapidfuzz.distance.Levenshtein.normalized_distance

similarity
~~~~~~~~~~
.. autofunction:: rapidfuzz.distance.Levenshtein.similarity

normalized_similarity
~~~~~~~~~~~~~~~~~~~~~
.. autofunction:: rapidfuzz.distance.Levenshtein.normalized_similarity

editops
~~~~~~~
.. autofunction:: rapidfuzz.distance.Levenshtein.editops

opcodes
~~~~~~~
.. autofunction:: rapidfuzz.distance.Levenshtein.opcodes


Performance
^^^^^^^^^^^
Since the Levenshtein module uses different implementations based on the weights
used, this leads to different performance characteristics. The following sections
show the performance for the different possible weights.

Uniform
~~~~~~~
The following image shows a benchmark of the uniform Levenshtein distance in
multiple Python libraries. All of them are implemented either in C/C++ or Cython.
The graph shows, that python-Levenshtein is the only library with a time
complexity of ``O(NM)``, while all other libraries have a time complexity of
``O([N/64]M)``. Especially for long strings RapidFuzz is a lot faster than
all the other tested libraries.

.. image:: img/uniform_levenshtein.svg
    :align: center


Indel
~~~~~
The following image shows a benchmark of the Indel distance in RapidFuzz
and python-Levenshtein. Similar to the normal Levenshtein distance
python-Levenshtein uses an implementation with a time complexity of ``O(NM)``,
while RapidFuzz has a time complexity of ``O([N/64]M)``.

.. image:: img/indel_levenshtein.svg
    :align: center

Implementation Notes
^^^^^^^^^^^^^^^^^^^^
Depending on the used input parameters, different optimized implementation are used
to improve the performance. These implementations are described in the following
sections.

Uniform
~~~~~~~
The implementation for the uniform Levenshtein distance has a worst-case
performance of ``O([N/64]M)``. It uses the following optimized implementations:

- If ``score_cutoff`` is 0 the distance can be calculated using a direct comparison,
  since no difference between the strings is allowed. The time complexity of
  this algorithm is ``O(N)``.

- If ``score_cutoff`` is smaller than the length difference of the two strings the
  result can be returned directly, since at least this many insertions/deletions are required.

- A common prefix/suffix of the two compared strings does not affect
  the Levenshtein distance, so the affix is removed before calculating the
  distance.

- If ``score_cutoff`` is ≤ 3 the mbleven algorithm is used. This algorithm
  checks all possible edit operations that are possible under
  the threshold ``score_cutoff``. The time complexity of this algorithm is ``O(N)``.

- If the length of the shorter string is ≤ 64 after removing the common affix
  Hyyrös' algorithm is used, which calculates the Levenshtein distance in
  parallel. The algorithm is described by :cite:t:`2003:hyrroe`. The time complexity of this
  algorithm is ``O(N)``.

- If the band that has to be calculated is at most 64 wide (``2 * score_cutoff + 1 <= 64``)
  only the diagonal band, that can still lead to a distance of at most ``score_cutoff`` is
  calculated (Ukkonen band, :cite:t:`1985:ukkonen`). Since this fits into a single machine word
  the time complexity of this algorithm is ``O(M)``.

- If the strings are long (at least 256 characters), stored as contiguous arrays of the same character type and
  ``score_cutoff`` is small compared to their length (about 0.7% of the longer string for 1 byte characters and
  1.25% for wider characters), the diagonal transition algorithm of :cite:t:`1989:landauvishkin` is used
  (equivalent to the wavefront algorithm :cite:t:`2021:wfa`). For every number of edits it stores the furthest point
  that can be reached on each diagonal and follows matching characters directly. A forward search from the start and
  a reverse search from the end are advanced alternately until they meet, which halves the number of diagonals that
  have to be searched :cite:`2023:biwfa`. The time complexity of this algorithm is ``O(N + score_cutoff²)`` when the
  differences are spread out and ``O(N * score_cutoff)`` in the worst case.

- Otherwise a blockwise implementation of Hyyrös' algorithm is used, which calculates
  the Levenshtein distance in parallel (64 characters at a time).
  The algorithm is described by :cite:t:`2003:hyrroe`. Only the blocks inside of the Ukkonen band
  :cite:`1985:ukkonen` are calculated, which depends on ``score_cutoff``.
  The time complexity of this algorithm is ``O([min(N, score_cutoff)/64]M)``.

- The width of the band is based on ``score_cutoff`` (which never exceeds the length of the longer string).
  When a ``score_hint`` is passed that is smaller than ``score_cutoff``, the calculation starts with a band for
  a distance of ``score_hint`` (at least 31) and doubles the band until the resulting distance fits into it.
  For similar strings the runtime is then proportional to the actual distance, since the total work of the
  repeated passes stays within a constant factor of the last one. Without a ``score_hint`` no
  repeated passes are done.

- ``process.cdist``/``process.extract`` (see `process <../process.html>`__) calculate the distance of multiple strings in parallel
  using SIMD instructions (SSE2, AVX2, NEON), when the strings are short enough (up to 64 characters).
  This is supported for uniform weights (e.g. ``(1,1,1)`` or ``(2,2,2)``) and for weights where a replacement
  is at least the sum of an insertion and a deletion (e.g. ``(1,1,2)``).
  For longer strings the blockwise algorithm is used in parallel for multiple strings, which is supported for uniform
  weights only. It is fastest when the strings have a similar length.

Indel
~~~~~
The Indel distance is available as a stand alone implementation. Further details
can be found in `here <Indel.html>`__.


Generic
~~~~~~~
- If the weight of insertions and deletions is 0, the distance is always 0.

- If the weight of a replacement is at least the sum of the weights of an insertion and a deletion,
  a replacement is never used. In this case the distance only depends on the length of the longest
  common subsequence (LCS), which is calculated using a bit-parallel algorithm (see `LCSseq <LCSseq.html>`__):
  ``delete_weight * (len(s1) - LCS) + insert_weight * (len(s2) - LCS)``.
  For ``weights=(1,1,2)`` this is the Indel distance.

- Other weights are calculated using the algorithm by Wagner and Fischer :cite:t:`1974:WagFisch`.
  It has a time complexity of ``O(N * M)`` and a memory usage of ``O(N)``.
  When a ``score_cutoff`` is given, only the diagonal band that can still lead to a distance of at most
  ``score_cutoff`` is calculated (Ukkonen band, :cite:t:`1985:ukkonen`). Since every insertion or deletion
  moves the alignment path to a different diagonal and costs at least the corresponding weight, the width of
  the band is roughly ``score_cutoff / (insert_weight + delete_weight)`` diagonals on each side. This reduces
  the time complexity to ``O(N * score_cutoff / (insert_weight + delete_weight))``.

Editops / Opcodes
~~~~~~~~~~~~~~~~~
The alignment is recovered from the bit-vectors of Hyyrös' algorithm. When this matrix
would become large (more than 1 MiB) Hirschberg's algorithm :cite:`1975:hirschberg` is used, which splits the
second string in the middle, finds the best crossing point in the first string, and solves the two halves recursively. This reduces the memory usage
from ``O(NM/64)`` to ``O(N)``, while the time complexity stays the same.
The Ukkonen band is used for these calculations as well. When a ``score_hint`` is passed that is
small compared to the length of the strings, the distance is calculated first, so only the band
required for it has to be calculated for the alignment.
