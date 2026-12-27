Getting details about matches
=============================

The functions in :mod:`rapidfuzz.process` return which choices match and how good the matches are, but not why. To find
out where two strings match or how they differ, pass the matches you are interested in to a second function. This way
the additional information is only computed for the matches you keep, not for every choice.

Which function to use depends on the scorer used for matching:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Scorer
     - Details
   * - ``fuzz.partial_ratio``
     - ``fuzz.partial_ratio_alignment``
   * - ``SmithWaterman``
     - ``SmithWaterman.alignment``
   * - ``fuzz.ratio``
     - ``Indel.editops`` / ``Indel.opcodes``
   * - ``DamerauLevenshtein``, ``Hamming``, ``Indel``, ``LCSseq``, ``Levenshtein``, ``OSA``
     - ``editops`` / ``opcodes`` of the same metric

Other scorers, such as ``fuzz.WRatio`` or the token based ratios, have no matching function. The results of the
functions above do not explain their scores.

Finding the matching substring
------------------------------

:func:`~rapidfuzz.fuzz.partial_ratio_alignment` returns the positions of the matching part in both strings. ``src_start``
and ``src_end`` refer to the first string, ``dest_start`` and ``dest_end`` to the second one:

.. code-block:: pycon

   >>> from rapidfuzz import process, fuzz
   >>> choices = ["a needle in a haystack", "another needle", "unrelated"]
   >>> queries = ["needle"]
   >>> matcher = process.Matcher(choices, fuzz.partial_ratio)
   >>> result = matcher.within(queries, score_cutoff=90)
   >>> for q, c in zip(result.query_indices, result.indices):
   ...     choice = matcher.choices[c]
   ...     alignment = fuzz.partial_ratio_alignment(queries[q], choice)
   ...     print(choice[alignment.dest_start : alignment.dest_end])
   needle
   needle

:func:`~rapidfuzz.distance.SmithWaterman.alignment` is used the same way:

.. code-block:: pycon

   >>> from rapidfuzz import process
   >>> from rapidfuzz.distance import SmithWaterman
   >>> choices = ["the nev york mets vs atlanta", "boston red sox"]
   >>> queries = ["new york mets"]
   >>> matcher = process.Matcher(choices, SmithWaterman.similarity)
   >>> result = matcher.best(queries)
   >>> for q, c in zip(result.query_indices, result.indices):
   ...     choice = matcher.choices[c]
   ...     alignment = SmithWaterman.alignment(queries[q], choice)
   ...     print(choice[alignment.dest_start : alignment.dest_end])
   nev york mets

Finding the differences
-----------------------

``editops`` returns the operations which turn the first string into the second one. There are often multiple sequences
of operations with the same cost. Only one of them is returned:

.. code-block:: pycon

   >>> from rapidfuzz import process
   >>> from rapidfuzz.distance import Levenshtein
   >>> choices = ["levenshtein", "hamming", "jaro"]
   >>> queries = ["lewenstein"]
   >>> matcher = process.Matcher(choices, Levenshtein.distance)
   >>> indices, _ = matcher.topk(queries, k=1)
   >>> choice = matcher.choices[indices[0, 0]]
   >>> for op in Levenshtein.editops(queries[0], choice):
   ...     print(op.tag, op.src_pos, op.dest_pos)
   replace 2 2
   insert 6 6

``opcodes`` describes the same differences as ranges, including the unchanged parts:

.. code-block:: pycon

   >>> for op in Levenshtein.opcodes(queries[0], choice):
   ...     print(op.tag, repr(queries[0][op.src_start : op.src_end]), repr(choice[op.dest_start : op.dest_end]))
   equal 'le' 'le'
   replace 'w' 'v'
   equal 'ens' 'ens'
   insert '' 'h'
   equal 'tein' 'tein'

Preprocessing
-------------

All positions refer to the strings which were compared. A ``processor`` can change the length of a string, so positions
in a processed string can not in general be used to slice the original one. When you use a processor, preprocess the
strings yourself and slice the processed ones:

.. code-block:: pycon

   >>> from rapidfuzz import fuzz, utils
   >>> query = utils.default_process("Needle!")
   >>> choice = utils.default_process("--A NEEDLE in a haystack")
   >>> alignment = fuzz.partial_ratio_alignment(query, choice)
   >>> choice[alignment.dest_start : alignment.dest_end]
   'needle'
