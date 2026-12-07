rapidfuzz.utils
===============

default_process
---------------
.. autofunction:: rapidfuzz.utils.default_process

Unicode normalization
---------------------
Visually identical strings can use different Unicode representations. For
example, ``"caf\u00e9"`` contains a single character for the accented letter,
while ``"cafe\u0301"`` uses an ``e`` followed by a combining acute accent.
RapidFuzz does not normalize strings automatically. Use
:func:`unicodedata.normalize` with ``processor`` to normalize strings before
comparing them:

.. code-block:: pycon

    >>> from functools import partial
    >>> from unicodedata import normalize
    >>> from rapidfuzz import fuzz, process
    >>> from rapidfuzz.distance import Levenshtein
    >>> composed = "caf\u00e9"
    >>> decomposed = "cafe\u0301"
    >>> nfc = partial(normalize, "NFC")
    >>> round(fuzz.ratio(composed, decomposed), 2)
    66.67
    >>> fuzz.ratio(composed, decomposed, processor=nfc)
    100.0
    >>> Levenshtein.distance(composed, decomposed, processor=nfc)
    0
    >>> match = process.extractOne(composed, [decomposed], processor=nfc)
    >>> match[0] == decomposed, match[1], match[2]
    (True, 100.0, 0)

NFC makes canonically equivalent strings equal while preserving accents.
NFKC additionally folds compatibility distinctions, such as ``"①"`` into
``"1"``. Choose the normalization form according to the distinctions your
application needs to preserve.

When combining normalization with ``default_process``, normalize first:

.. code-block:: pycon

    >>> from rapidfuzz import utils
    >>> def normalize_and_process(value):
    ...     return utils.default_process(nfc(value))
    ...
    >>> fuzz.ratio(composed, decomposed, processor=normalize_and_process)
    100.0

``default_process`` can remove combining marks, so normalize first to
compose accents where possible before filtering. Search results contain
the original choices. Edit and alignment positions obtained with a
processor refer to the processed strings, whose lengths and positions can
differ from the originals.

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
