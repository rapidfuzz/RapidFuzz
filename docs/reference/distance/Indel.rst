Indel
-----

Functions
^^^^^^^^^

distance
~~~~~~~~
.. autofunction:: rapidfuzz.distance.Indel.distance

normalized_distance
~~~~~~~~~~~~~~~~~~~
.. autofunction:: rapidfuzz.distance.Indel.normalized_distance

similarity
~~~~~~~~~~
.. autofunction:: rapidfuzz.distance.Indel.similarity

normalized_similarity
~~~~~~~~~~~~~~~~~~~~~
.. autofunction:: rapidfuzz.distance.Indel.normalized_similarity

editops
~~~~~~~
.. autofunction:: rapidfuzz.distance.Indel.editops

opcodes
~~~~~~~
.. autofunction:: rapidfuzz.distance.Indel.opcodes

Performance
^^^^^^^^^^^
The following image shows a benchmark of the Indel distance in RapidFuzz
and python-Levenshtein. Similar to the normal Levenshtein distance
python-Levenshtein uses an implementation with a time complexity of ``O(NM)``,
while RapidFuzz has a time complexity of ``O([score_cutoff/64]M)`` (and never worse than ``O([N/64]M)``).

.. image:: img/indel_levenshtein.svg
    :align: center

Implementation Notes
^^^^^^^^^^^^^^^^^^^^
The Indel distance is ``len(s1) + len(s2) - 2 * LCS(s1, s2)``. It is calculated using the
implementation of the longest common subsequence, with ``score_cutoff`` and ``score_hint`` converted to
the corresponding LCS values. All optimizations are described in the notes of `LCSseq <LCSseq.html>`__.
The worst-case performance is ``O([N/64]M)``.
