Optimal String Alignment (OSA)
------------------------------

Functions
^^^^^^^^^

distance
~~~~~~~~
.. autofunction:: rapidfuzz.distance.OSA.distance

normalized_distance
~~~~~~~~~~~~~~~~~~~
.. autofunction:: rapidfuzz.distance.OSA.normalized_distance

similarity
~~~~~~~~~~
.. autofunction:: rapidfuzz.distance.OSA.similarity

normalized_similarity
~~~~~~~~~~~~~~~~~~~~~
.. autofunction:: rapidfuzz.distance.OSA.normalized_similarity

Performance
^^^^^^^^^^^
The following image shows a benchmark of the optimal string alignment (OSA) distance in
RapidFuzz and pyxdameraulevenshtein. Both implementations have a memory usage
of ``O(N)``. However pyxdameraulevenshtein has a time complexity of ``O(NM)``,
while rapidfuzz has a time complexity of ``O([N/64]M)``.

.. image:: img/osa.svg
    :align: center

Implementation Notes
^^^^^^^^^^^^^^^^^^^^
The implementation has a worst-case performance of ``O([N/64]M)`` and a memory usage of ``O(N)``.

- A common prefix/suffix of the two compared strings does not affect the distance,
  so the affix is removed before calculating the distance.

- If the length of the shorter string is < 64 after removing the common affix
  the extension of Hyyrös' algorithm for transpositions is used, which calculates the distance
  in parallel. The algorithm is described by :cite:t:`2003:hyrroe`.
  The time complexity of this algorithm is ``O(N)``.

- Otherwise a blockwise implementation of this algorithm is used (64 characters at a time).

- ``process.cdist``/``process.extract`` (see `process <../process.html>`__) calculate the distance of multiple strings in parallel
  using SIMD instructions (SSE2, AVX2, NEON), when the strings are short enough (up to 64 characters).
