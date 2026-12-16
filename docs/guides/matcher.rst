Matching many strings with Matcher
==================================

:class:`~rapidfuzz.process.Matcher` compares many queries with a fixed collection of choices. It requires ``numpy``.
This page explains when to use it, when to use :func:`~rapidfuzz.process.extractOne` instead, and how to read its
results.
See :doc:`../reference/process` for the API reference.

Use :func:`~rapidfuzz.process.extractOne` for a one-off lookup of a single query. Use ``Matcher`` as soon as you have
several queries, or run queries against the same choices repeatedly, since the choices are then preprocessed only once.
Each section below starts with a self-contained example.

Which method to use
-------------------

.. list-table::
   :header-rows: 1
   :widths: 35 30 35

   * - You want
     - Use
     - Result
   * - the score of every query/choice pair
     - ``Matcher.all``
     - dense matrix of shape ``(queries, choices)``
   * - the best match of each query (all choices tied for best)
     - ``Matcher.best(queries)``
     - sparse result, see `Finding all matches above a threshold`_
   * - the k best matches of each query
     - ``Matcher.topk(queries, k)``
     - ``indices`` and ``scores``, each of shape ``(queries, k)``
   * - every match that is good enough
     - ``Matcher.within(queries, score_cutoff=...)``
     - sparse result, same format as ``best``
   * - the best match of a single query, once
     - ``process.extractOne``
     - tuple of ``(choice, score, index)``

Finding the best match
----------------------

.. code-block:: pycon

   >>> from rapidfuzz import process, fuzz, utils
   >>> choices = ["Atlanta Falcons", "New York Jets", "New York Giants", "Dallas Cowboys"]
   >>> matcher = process.Matcher(choices, fuzz.WRatio, processor=utils.default_process)
   >>> queries = ["cowboys", "new york"]
   >>> result = matcher.best(queries)
   >>> [
   ...     (queries[q], matcher.choices[c], float(s))
   ...     for q, c, s in zip(result.query_indices, result.indices, result.scores)
   ... ]
   [('cowboys', 'Dallas Cowboys', 90.0), ('new york', 'New York Jets', 90.0), ('new york', 'New York Giants', 90.0)]

``result.query_indices`` tells which query each match belongs to. Here "new york" is equally similar to two choices, so
it appears twice, whereas ``topk(k=1)`` would return only one of them. See below for how to read the result.

Finding the k best matches
--------------------------

.. code-block:: pycon

   >>> from rapidfuzz import process
   >>> from rapidfuzz.distance import Levenshtein
   >>> matcher = process.Matcher(
   ...     ["apple", "apply", "ape", "banana", "bananas"], Levenshtein.distance
   ... )
   >>> len(matcher)  # the number of choices
   5
   >>> indices, scores = matcher.topk(["appel", "banan"], k=2)
   >>> indices
   array([[0, 1],
          [3, 4]])
   >>> scores
   array([[2, 2],
          [1, 2]], dtype=uint64)

Row ``i`` holds the matches of query ``i``, best first. Matches with the same score are ordered by their index.

When fewer than ``k`` choices match, the remaining entries have the index ``-1`` and the worst possible score: the
largest value of the dtype for distances, ``0`` for similarities. This happens with a ``score_cutoff`` and with ``None``
choices, which never match. Note that ``-1`` would select the last choice when used as an index, so check for it:

.. code-block:: pycon

   >>> indices, scores = matcher.topk(["appel", "banan"], k=2, score_cutoff=1)
   >>> indices
   array([[-1, -1],
          [ 3, -1]])
   >>> valid = indices[0] != -1  # the valid matches of the first query

Finding all matches above a threshold
-------------------------------------

``best`` and ``within`` return a :class:`~rapidfuzz.process.WithinResult`, a sparse matrix in CSR format, since the
number of matches differs per query:

.. code-block:: pycon

   >>> from rapidfuzz import process
   >>> from rapidfuzz.distance import Levenshtein
   >>> matcher = process.Matcher(
   ...     ["apple", "apply", "ape", "banana", "bananas"], Levenshtein.distance
   ... )
   >>> result = matcher.within(["appel", "banan"], score_cutoff=2)
   >>> [
   ...     (int(q), matcher.choices[c], int(s))
   ...     for q, c, s in zip(result.query_indices, result.indices, result.scores)
   ... ]
   [(0, 'apple', 2), (0, 'apply', 2), (0, 'ape', 2), (1, 'banana', 1), (1, 'bananas', 2)]
   >>> indices, scores = result.matches(1)  # the matches of a single query

The matches of query ``i`` are ``indices[indptr[i]:indptr[i + 1]]``. The result can be converted into a scipy matrix with
``scipy.sparse.csr_array((scores, indices, indptr), shape=(len(queries), len(matcher)))``.

``best`` works like ``within`` with the best score of each query as threshold.

Cutoffs depend on the scorer
----------------------------

``score_cutoff`` is the maximum distance for distances such as ``Levenshtein.distance`` and the minimum similarity for
similarities such as ``fuzz.ratio``. Without a cutoff ``best`` returns every choice for a query that is not similar to
anything, since they all share the worst score. Set a cutoff when that is not what you want.

Deduplicating a list
--------------------

When no queries are given, the choices are compared with themselves. ``exclude_self=True`` stops a string from matching
itself:

.. code-block:: pycon

   >>> from rapidfuzz import process, fuzz
   >>> names = ["john smith", "jon smith", "jane doe", "jane do", "bob"]
   >>> matcher = process.Matcher(names, fuzz.ratio)
   >>> result = matcher.within(score_cutoff=85, exclude_self=True)
   >>> [(names[q], names[c]) for q, c in zip(result.query_indices, result.indices)]
   [('john smith', 'jon smith'), ('jon smith', 'john smith'), ('jane doe', 'jane do'), ('jane do', 'jane doe')]

Mappings and keys
-----------------

When the choices are a ``dict`` or a ``pandas.Series``, the returned indices refer to ``matcher.choices`` (the values)
and ``matcher.keys`` holds the corresponding keys:

.. code-block:: pycon

   >>> from rapidfuzz import process
   >>> from rapidfuzz.distance import Levenshtein
   >>> matcher = process.Matcher({"a": "apple", "b": "ape"}, Levenshtein.distance)
   >>> indices, _ = matcher.topk(["appel"], k=1)
   >>> [matcher.keys[i] for i in indices[0]]
   ['a']

Preprocessing, dtypes and parallelism
-------------------------------------

* ``processor`` is applied to the choices once in the constructor and to the queries on every call.
* ``Matcher.all`` accepts ``dtype`` and ``score_multiplier`` to reduce memory usage.
* ``workers=-1`` uses all CPU cores. It only has an effect for the scorers included in RapidFuzz, since only these run
  without the GIL.

Memory and speed
----------------

``Matcher.all`` allocates a ``len(queries) x len(choices)`` matrix, so its memory grows with the product of both.
``topk``, ``within`` and ``best`` only keep the matches, and a ``score_cutoff`` lets the scorers skip most comparisons, so
they scale to collections where a full matrix does not fit into memory. For nearest neighbour search and deduplication
prefer them over ``all``, and use ``all`` when you need every score, e.g. for clustering or as input to another algorithm.

The choices are preprocessed once when the ``Matcher`` is created. Create it once and call it with as many batches of
queries as needed.
