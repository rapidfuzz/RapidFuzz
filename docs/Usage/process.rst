rapidfuzz.process
=================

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

Matcher
-------
.. autoclass:: rapidfuzz.process.Matcher
   :members: all, topk, within, best, choices, keys

.. autoclass:: rapidfuzz.process_py.TopKResult
   :members: indices, scores

.. autoclass:: rapidfuzz.process_py.WithinResult
   :members: indptr, indices, scores, matches, query_indices
