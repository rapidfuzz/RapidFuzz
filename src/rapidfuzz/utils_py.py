# SPDX-License-Identifier: MIT
# Copyright (C) 2022 Max Bachmann

from __future__ import annotations

import re
from unicodedata import category

from rapidfuzz._utils import set_public_module

_alnum_regex = re.compile(r"(?ui)[\W_]")


def default_process(sentence: str | bytes) -> str:
    """
    This function preprocesses a string by:

    * removing all non alphanumeric characters

    * trimming whitespaces

    * converting all characters to lower case

    Parameters
    ----------
    sentence : str | bytes
        String to preprocess. Bytes are interpreted as Latin-1.

    Returns
    -------
    processed_string : str
        processed string
    """
    if isinstance(sentence, bytes):
        sentence = sentence.decode("latin-1")
    elif not isinstance(sentence, str):
        msg = "sentence must be a String"
        raise TypeError(msg)

    string_out = _alnum_regex.sub(" ", sentence)
    return string_out.strip().lower()


def default_process_with_marks(sentence: str) -> str:
    """
    Preprocess text while preserving Unicode marks, including vowel signs.

    This function preprocesses a string by:

    * removing all non alphanumeric characters, except Unicode marks
      (Mn, Mc and Me)

    * keeping zero-width joiners and non-joiners when both adjacent
      characters are letters or marks

    * trimming whitespaces

    * converting all characters to lower case

    Parameters
    ----------
    sentence : str
        String to preprocess

    Returns
    -------
    processed_string : str
        Processed string

    Examples
    --------
    >>> from rapidfuzz import process, utils
    >>> process.extract(
    ...     "කුරුණෑගල",
    ...     ["කොළඹ", "කුරුණෑගල"],
    ...     processor=utils.default_process_with_marks,
    ...     score_cutoff=80,
    ... )
    [('කුරුණෑගල', 100.0, 1)]
    """
    if not isinstance(sentence, str):
        msg = "sentence must be a string"
        raise TypeError(msg)

    processed = []
    for index, char in enumerate(sentence):
        keep = char.isalnum() or category(char).startswith("M")
        if not keep and char in "\u200c\u200d" and 0 < index < len(sentence) - 1:
            neighbors = (sentence[index - 1], sentence[index + 1])
            keep = all(neighbor.isalpha() or category(neighbor).startswith("M") for neighbor in neighbors)
        processed.append(char if keep else " ")

    return "".join(processed).strip().lower()


set_public_module(default_process, default_process_with_marks)
