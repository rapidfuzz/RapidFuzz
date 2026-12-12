Smith-Waterman
--------------

Functions
^^^^^^^^^

distance
~~~~~~~~
.. autofunction:: rapidfuzz.distance.SmithWaterman.distance

normalized_distance
~~~~~~~~~~~~~~~~~~~
.. autofunction:: rapidfuzz.distance.SmithWaterman.normalized_distance

similarity
~~~~~~~~~~
.. autofunction:: rapidfuzz.distance.SmithWaterman.similarity

normalized_similarity
~~~~~~~~~~~~~~~~~~~~~
.. autofunction:: rapidfuzz.distance.SmithWaterman.normalized_similarity

alignment
~~~~~~~~~
.. autofunction:: rapidfuzz.distance.SmithWaterman.alignment


Implementation Notes
^^^^^^^^^^^^^^^^^^^^
The score is calculated with the algorithm described by :cite:t:`1981:smithwaterman`, with gap costs that
are linear in the length of the gap. The time complexity is ``O(NM)``. Only one row of the matrix is stored,
so the memory usage is ``O(N)``, where ``N`` is the length of ``s1``.

``alignment`` stores for each cell of this row where the alignment that ends there starts, so it does not
require a traceback and its memory usage is ``O(N)`` as well.
