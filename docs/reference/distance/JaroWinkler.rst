JaroWinkler
-----------

Functions
^^^^^^^^^

distance
~~~~~~~~
.. autofunction:: rapidfuzz.distance.JaroWinkler.distance

normalized_distance
~~~~~~~~~~~~~~~~~~~
.. autofunction:: rapidfuzz.distance.JaroWinkler.normalized_distance

similarity
~~~~~~~~~~
.. autofunction:: rapidfuzz.distance.JaroWinkler.similarity

normalized_similarity
~~~~~~~~~~~~~~~~~~~~~
.. autofunction:: rapidfuzz.distance.JaroWinkler.normalized_similarity

Performance
^^^^^^^^^^^
The following image shows a benchmark of the Jaro-Winkler similarity in RapidFuzz
and jellyfish. Jellyfish uses an implementation with a time complexity of ``O(NM)``,
while RapidFuzz has a time complexity of ``O([N/64]M)``.

.. image:: img/jaro_winkler.svg
    :align: center


Implementation Notes
^^^^^^^^^^^^^^^^^^^^
The Jaro-Winkler similarity is calculated on top of the `Jaro similarity <Jaro.html>`__ and
therefore uses the same optimizations.

- The common prefix (up to 4 characters) is determined first. Together with the ``prefix_weight``
  this allows to convert ``score_cutoff`` into a ``score_cutoff`` for the Jaro similarity. Since the prefix bonus is
  only applied for a Jaro similarity above 0.7, the cutoff for the Jaro similarity is never below 0.7.
  This allows the Jaro similarity to exit early more often.
