Hamming
-------

Functions
^^^^^^^^^

distance
~~~~~~~~
.. autofunction:: rapidfuzz.distance.Hamming.distance

normalized_distance
~~~~~~~~~~~~~~~~~~~
.. autofunction:: rapidfuzz.distance.Hamming.normalized_distance

similarity
~~~~~~~~~~
.. autofunction:: rapidfuzz.distance.Hamming.similarity

normalized_similarity
~~~~~~~~~~~~~~~~~~~~~
.. autofunction:: rapidfuzz.distance.Hamming.normalized_similarity

editops
~~~~~~~
.. autofunction:: rapidfuzz.distance.Hamming.editops

opcodes
~~~~~~~
.. autofunction:: rapidfuzz.distance.Hamming.opcodes

Implementation Notes
^^^^^^^^^^^^^^^^^^^^
The Hamming distance is calculated by comparing the two sequences character by character
with a time complexity of ``O(N)``. Only the common length is compared. When ``pad`` is enabled, the remaining characters of the longer
sequence are counted as mismatches, otherwise sequences of different length raise an exception.
