rapidfuzz.process
=================

.. note::
   :func:`~rapidfuzz.process.cdist`, :func:`~rapidfuzz.process.cpdist` and
   :class:`~rapidfuzz.process.Matcher` require ``numpy`` to be installed.

cdist
----------
.. autofunction:: rapidfuzz.process.cdist

cpdist
----------
.. autofunction:: rapidfuzz.process.cpdist

extract
-------
.. autofunction:: rapidfuzz.process.extract

extract_iter
------------
.. autofunction:: rapidfuzz.process.extract_iter

extractOne
----------
.. autofunction:: rapidfuzz.process.extractOne

make_scorer
-----------
.. autofunction:: rapidfuzz.process.make_scorer

make_native_scorer
------------------
.. autofunction:: rapidfuzz.process.make_native_scorer

Matcher
-------
.. autoclass:: rapidfuzz.process.Matcher
   :members: all, topk, within, best, choices, keys

.. autoclass:: rapidfuzz.process.TopKResult
   :members: indices, scores

.. autoclass:: rapidfuzz.process.WithinResult
   :members: indptr, indices, scores, matches, query_indices
