Longest Common Subsequence
--------------------------

Functions
^^^^^^^^^

distance
~~~~~~~~
.. autofunction:: rapidfuzz.distance.LCSseq.distance

normalized_distance
~~~~~~~~~~~~~~~~~~~
.. autofunction:: rapidfuzz.distance.LCSseq.normalized_distance

similarity
~~~~~~~~~~
.. autofunction:: rapidfuzz.distance.LCSseq.similarity

normalized_similarity
~~~~~~~~~~~~~~~~~~~~~
.. autofunction:: rapidfuzz.distance.LCSseq.normalized_similarity

editops
~~~~~~~
.. autofunction:: rapidfuzz.distance.LCSseq.editops

opcodes
~~~~~~~
.. autofunction:: rapidfuzz.distance.LCSseq.opcodes

Implementation Notes
^^^^^^^^^^^^^^^^^^^^
The worst-case performance is ``O([N/64]M)``. Depending on the used input parameters,
different optimized implementations are used:

- If the ``score_cutoff`` only allows strings that are identical (or, for strings of the same
  length, differ by a single character) the similarity can be calculated using a direct comparison.
  The time complexity of this algorithm is ``O(N)``.

- If the ``score_cutoff`` is larger than the length of one of the strings, or the allowed number of
  insertions/deletions is smaller than the length difference, the result can be returned directly.

- A common prefix/suffix of the two compared strings is part of the LCS, so the affix is removed
  before calculating the similarity.

- If at most 4 insertions/deletions are allowed by ``score_cutoff`` the mbleven algorithm is used.
  This algorithm checks all possible edit operations that are possible under the threshold.
  The time complexity of this algorithm is ``O(N)``.

- If the length of the shorter string is ≤ 64 after removing the common affix
  Hyyrös' LCS algorithm is used, which calculates the LCS in parallel. The algorithm is described by
  :cite:t:`2004:hyrroe`. The time complexity of this algorithm is ``O(N)``.

- If the strings are long (at least 256 characters), stored as contiguous arrays of the same character type and the
  number of insertions/deletions allowed by ``score_cutoff`` is small compared to their length (about 2.5% of the
  longer string for 1 byte characters and 4% for wider characters), the O(ND) algorithm of :cite:t:`1986:myers` is used.
  For every number of insertions/deletions it stores the furthest point that can be reached on each diagonal and
  follows matching characters directly. A forward search from the start and a reverse search from the end are
  advanced alternately until they overlap, which halves the number of diagonals that have to be searched.
  The time complexity of this algorithm is ``O(N + D²)`` when the differences are spread out and ``O(N * D)`` in the worst
  case, where ``D`` is the number of insertions/deletions.

- Otherwise a blockwise implementation of this algorithm is used (64 characters at a time).
  When ``score_cutoff`` is large only the blocks inside of the Ukkonen band :cite:`1985:ukkonen` are calculated.
  The time complexity of this algorithm is ``O([N/64]M)``.

- ``process.cdist``/``process.extract`` (see `process <../process.html>`__) calculate the similarity of multiple strings in parallel
  using SIMD instructions (SSE2, AVX2, NEON), when the strings are short enough (up to 64 characters).

Editops / Opcodes
~~~~~~~~~~~~~~~~~
The alignment is calculated using Hirschberg's algorithm :cite:`1975:hirschberg` on top of the
bit-parallel LCS. This reduces the memory usage from ``O(NM/64)`` to ``O(N)``. A ``score_hint`` that is small
compared to the length of the strings is used to restrict the calculation to an Ukkonen band.
