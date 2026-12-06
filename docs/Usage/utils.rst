rapidfuzz.utils
===============

default_process
---------------
.. autofunction:: rapidfuzz.utils.default_process

Matching romanized text
-----------------------

Pass a romanization function as the ``processor`` argument to
``fuzz.ratio`` to compare a name with its pronunciation. RapidFuzz applies
the function to both strings. Different names can have the same reading,
so a score of 100 does not guarantee that the names identify the same person
or place. A converter can also choose the wrong reading for a name.
Install the optional package for the language you want to match.

For Mandarin Chinese, ``python -m pip install pypinyin`` installs the converter.
Its default toneless pinyin matches 北京 with its romanized spelling.

.. code-block:: pycon

   >>> from pypinyin import lazy_pinyin
   >>> from rapidfuzz import fuzz
   >>> def mandarin(text):
   ...     return "".join(lazy_pinyin(text)).casefold()
   >>> fuzz.ratio("北京", "Beijing", processor=mandarin)
   100.0

For Japanese, install the converter with ``python -m pip install pykakasi``.
Its ``hepburn`` field renders 東京 as ``toukyou``, so the common English
spelling Tokyo gives a lower score.

.. code-block:: pycon

   >>> from pykakasi import kakasi
   >>> from rapidfuzz import fuzz
   >>> converter = kakasi()
   >>> def japanese(text):
   ...     return "".join(part["hepburn"] for part in converter.convert(text)).casefold()
   >>> fuzz.ratio("東京", "Toukyou", processor=japanese)
   100.0
   >>> round(fuzz.ratio("東京", "Tokyo", processor=japanese), 1)
   83.3
