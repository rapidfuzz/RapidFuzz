Jaro
----

Functions
^^^^^^^^^

distance
~~~~~~~~
.. autofunction:: rapidfuzz.distance.Jaro.distance

normalized_distance
~~~~~~~~~~~~~~~~~~~
.. autofunction:: rapidfuzz.distance.Jaro.normalized_distance

similarity
~~~~~~~~~~
.. autofunction:: rapidfuzz.distance.Jaro.similarity

normalized_similarity
~~~~~~~~~~~~~~~~~~~~~
.. autofunction:: rapidfuzz.distance.Jaro.normalized_similarity

Performance
^^^^^^^^^^^
The following image shows a benchmark of the Jaro similarity in RapidFuzz
and jellyfish. Jellyfish uses an implementation with a time complexity of ``O(NM)``,
while RapidFuzz has a time complexity of ``O([N/64]M)``.

.. image:: img/jaro.svg
    :align: center

Implementation Notes
^^^^^^^^^^^^^^^^^^^^
The Jaro similarity :cite:`1989:jaro` is calculated with a worst-case performance of ``O([N/64]M)``.

- If the length difference of the two strings makes it impossible to reach ``score_cutoff``, the
  result is returned directly.

- A common prefix of the two strings is always matching and never causes transpositions,
  so it is removed before calculating the similarity.

- The characters of the two strings that match within the allowed distance are flagged using bit-parallel
  operations on a bit mask of every character of the first string. Strings of up to 64 characters
  only require a single machine word, longer strings use a blockwise implementation.

- After flagging the characters, the number of matches is compared with ``score_cutoff``. This
  allows to skip the counting of transpositions when the similarity can not reach ``score_cutoff`` anymore.

- ``process.cdist``/``process.extract`` (see `process <../process.html>`__) calculate the similarity of multiple strings in parallel
  using SIMD instructions (SSE2, AVX2, NEON), when the strings are short enough (up to 64 characters).
