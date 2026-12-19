Damerau Levenshtein
-------------------

Functions
^^^^^^^^^

distance
~~~~~~~~
.. autofunction:: rapidfuzz.distance.DamerauLevenshtein.distance

normalized_distance
~~~~~~~~~~~~~~~~~~~
.. autofunction:: rapidfuzz.distance.DamerauLevenshtein.normalized_distance

similarity
~~~~~~~~~~
.. autofunction:: rapidfuzz.distance.DamerauLevenshtein.similarity

normalized_similarity
~~~~~~~~~~~~~~~~~~~~~
.. autofunction:: rapidfuzz.distance.DamerauLevenshtein.normalized_similarity

editops
~~~~~~~
.. autofunction:: rapidfuzz.distance.DamerauLevenshtein.editops

opcodes
~~~~~~~
.. autofunction:: rapidfuzz.distance.DamerauLevenshtein.opcodes

Performance
^^^^^^^^^^^
The following image shows a benchmark of the Damerau Levenshtein distance in
RapidFuzz and jellyfish. jellyfish has a time complexity of ``O(NM)`` and a memory usage of ``O(NM)``.
RapidFuzz only requires ``O(N)`` memory and has a time complexity of ``O([N/64]M)``.

.. image:: img/damerau_levenshtein.svg
    :align: center

Implementation Notes
^^^^^^^^^^^^^^^^^^^^
- If ``score_cutoff`` is smaller than the length difference of the two strings the result
  can be returned directly.

- A common prefix/suffix of the two compared strings does not affect the distance,
  so the affix is removed before calculating the distance.

- The distance is calculated with a bit-parallel algorithm, which extends the algorithm of Hyyroe
  for the OSA distance :cite:`2003:hyrroe` to transpositions with insertions / deletions in between.
  The algorithm is described by :cite:t:`2026:vesalainen`.
  It processes 64 characters of the shorter string at a time, so the time complexity is ``O([N/64]M)``.

- If ``score_cutoff`` is small compared to the length of the strings the algorithm by Zhao and Sahni
  :cite:t:`2020:zhaosahni` is used instead. It has a time complexity of ``O(score_cutoff * M)`` and a memory usage
  of ``O(N + M)``. Only the cells of the matrix inside of an Ukkonen band :cite:`1985:ukkonen` are calculated
  and the matrix is stored using 16, 32 or 64 bit integers depending on the length of the strings.

- When many strings of up to 64 characters are compared (e.g. in :func:`rapidfuzz.process.cdist` or
  :func:`rapidfuzz.process.extract`) several strings are processed in parallel using SIMD instructions
  (SSE2, AVX2, NEON).

Editops / Opcodes
~~~~~~~~~~~~~~~~~
The alignment is calculated using the LS_TRACE2 variant of the algorithm :cite:`2020:zhaosahni`.
It is a divide and conquer approach similar to Hirschberg's algorithm :cite:`1975:hirschberg`,
which splits the second string in the middle. Transpositions crossing the split are handled separately.
The memory usage is linear.
