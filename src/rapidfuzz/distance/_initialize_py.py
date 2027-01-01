# SPDX-License-Identifier: MIT
# Copyright (C) 2022 Max Bachmann
from __future__ import annotations

import operator

from rapidfuzz._utils import rebuild, set_public_module


def _to_op_list(ops):
    if ops is None:
        return []

    ops_len = len(ops)
    op_list = list(ops)
    if len(op_list) != ops_len:
        msg = "Expected list of 3-tuples, or a list of 5-tuples"
        raise TypeError(msg)

    return op_list


def _is_opcode_list(ops):
    for op in ops:
        length = len(op)
        if length == 3 or isinstance(op, Editop):
            return False
        if length != 5:
            msg = "Expected list of 3-tuples, or a list of 5-tuples"
            raise TypeError(msg)
        if isinstance(op, Opcode) or op[0] != "transpose" or op[3] == 0:
            return True

    return False


def _to_size(value):
    """
    convert to a non negative int, like the conversion to size_t in the C++ implementation
    """
    value = operator.index(value)
    if value < 0:
        msg = "can't convert negative int to unsigned"
        raise OverflowError(msg)
    return value


def _list_to_editops(
    ops,
    src_len,
    dest_len,
):
    if not ops:
        return []

    if _is_opcode_list(ops):
        return Opcodes(ops, src_len, dest_len).as_editops()._editops

    blocks = []
    last_transpose_src_end = None
    for op in ops:
        if len(op) not in {3, 5}:
            msg = "Expected list of 3-tuples, or a list of 5-tuples"
            raise TypeError(msg)

        edit_type, src_pos, dest_pos = op[:3]
        if edit_type not in {"equal", "replace", "insert", "delete", "transpose"}:
            msg = "Invalid Edit Type"
            raise ValueError(msg)
        # only transpose has 5 elements
        if (len(op) == 5) != (edit_type == "transpose"):
            msg = "Expected list of 3-tuples, or a list of 5-tuples"
            raise TypeError(msg)

        if src_pos > src_len or dest_pos > dest_len:
            msg = "List of edit operations invalid"
            raise ValueError(msg)

        if edit_type == "transpose":
            src_pos2, dest_pos2 = op[3:]
            if src_pos2 <= src_pos or dest_pos2 <= dest_pos or src_pos2 >= src_len or dest_pos2 >= dest_len:
                msg = "List of edit operations invalid"
                raise ValueError(msg)
            # transpositions can not overlap
            if last_transpose_src_end is not None and src_pos <= last_transpose_src_end:
                msg = "List of edit operations invalid"
                raise ValueError(msg)
            last_transpose_src_end = src_pos2
            blocks.append(Editop(edit_type, src_pos, dest_pos, src_pos2, dest_pos2))
            continue

        if src_pos == src_len and edit_type != "insert":
            msg = "List of edit operations invalid"
            raise ValueError(msg)
        if dest_pos == dest_len and edit_type != "delete":
            msg = "List of edit operations invalid"
            raise ValueError(msg)

        # keep operations are not relevant in editops
        if edit_type == "equal":
            continue

        blocks.append(Editop(edit_type, src_pos, dest_pos))

    # validate order of editops
    for i in range(len(blocks) - 1):
        if blocks[i + 1].src_pos < blocks[i].src_pos or blocks[i + 1].dest_pos < blocks[i].dest_pos:
            msg = "List of edit operations out of order"
            raise ValueError(msg)
        if blocks[i + 1].src_pos == blocks[i].src_pos and blocks[i + 1].dest_pos == blocks[i].dest_pos:
            msg = "Duplicated edit operation"
            raise ValueError(msg)

    return blocks


def _list_to_opcodes(
    ops,
    src_len,
    dest_len,
):
    if not ops or not _is_opcode_list(ops):
        return Editops(ops, src_len, dest_len).as_opcodes()._opcodes

    blocks = []
    for op in ops:
        if len(op) != 5:
            msg = "Expected list of 3-tuples, or a list of 5-tuples"
            raise TypeError(msg)
        edit_type, src_start, src_end, dest_start, dest_end = op
        if edit_type not in {"equal", "replace", "insert", "delete", "transpose"}:
            msg = "Invalid Edit Type"
            raise ValueError(msg)

        if src_end > src_len or dest_end > dest_len:
            msg = "List of edit operations invalid"
            raise ValueError(msg)
        if src_end < src_start or dest_end < dest_start:
            msg = "List of edit operations invalid"
            raise ValueError(msg)

        if edit_type == "equal" and src_start == src_end and dest_start == dest_end:
            msg = "List of edit operations invalid"
            raise ValueError(msg)
        if edit_type == "replace" and (src_end - src_start != dest_end - dest_start or src_start == src_end):
            msg = "List of edit operations invalid"
            raise ValueError(msg)
        if edit_type == "insert" and (src_start != src_end or dest_start == dest_end):
            msg = "List of edit operations invalid"
            raise ValueError(msg)
        if edit_type == "delete" and (src_start == src_end or dest_start != dest_end):
            msg = "List of edit operations invalid"
            raise ValueError(msg)
        if edit_type == "transpose":
            # both ranges contain at least the two transposed characters and only one of them
            # contains characters in between
            if src_end - src_start < 2 or dest_end - dest_start < 2:
                msg = "List of edit operations invalid"
                raise ValueError(msg)
            if src_end - src_start > 2 and dest_end - dest_start > 2:
                msg = "List of edit operations invalid"
                raise ValueError(msg)

        # merge similar adjacent blocks. Transpositions are never merged
        if (
            blocks
            and edit_type != "transpose"
            and blocks[-1].tag == edit_type
            and blocks[-1].src_end == src_start
            and blocks[-1].dest_end == dest_start
        ):
            blocks[-1].src_end = src_end
            blocks[-1].dest_end = dest_end
            continue

        blocks.append(Opcode(edit_type, src_start, src_end, dest_start, dest_end))

    # check if edit operations span the complete string
    if blocks[0].src_start != 0 or blocks[0].dest_start != 0:
        msg = "List of edit operations does not start at position 0"
        raise ValueError(msg)
    if blocks[-1].src_end != src_len or blocks[-1].dest_end != dest_len:
        msg = "List of edit operations does not end at the string ends"
        raise ValueError(msg)
    for i in range(len(blocks) - 1):
        if blocks[i + 1].src_start != blocks[i].src_end or blocks[i + 1].dest_start != blocks[i].dest_end:
            msg = "List of edit operations is not continuous"
            raise ValueError(msg)

    return blocks


class MatchingBlock:
    """
    Triple describing matching subsequences
    """

    def __init__(self, a, b, size):
        self.a = a
        self.b = b
        self.size = size

    def __reduce__(self):
        return (rebuild, ("rapidfuzz.distance", "MatchingBlock", (self.a, self.b, self.size)))

    def __len__(self):
        return 3

    def __eq__(self, other):
        try:
            if len(other) != 3:
                return False

            return bool(other[0] == self.a and other[1] == self.b and other[2] == self.size)
        except TypeError:
            return False

    def __getitem__(self, i):
        if i in {0, -3}:
            return self.a
        if i in {1, -2}:
            return self.b
        if i in {2, -1}:
            return self.size

        msg = "MatchingBlock index out of range"
        raise IndexError(msg)

    def __iter__(self):
        for i in range(3):
            yield self[i]

    def __repr__(self):
        return f"MatchingBlock(a={self.a}, b={self.b}, size={self.size})"


class Editop:
    """
    Tuple like object describing an edit operation.
    It is in the form (tag, src_pos, dest_pos). Only 'transpose' has two additional
    elements, so it is in the form (tag, src_pos, dest_pos, src_pos2, dest_pos2).

    The tags are strings, with these meanings:

    +-------------+-------------------------------------------------------+
    | tag         | explanation                                           |
    +=============+=======================================================+
    | 'replace'   | src[src_pos] should be replaced by dest[dest_pos]     |
    +-------------+-------------------------------------------------------+
    | 'delete'    | src[src_pos] should be deleted                        |
    +-------------+-------------------------------------------------------+
    | 'insert'    | dest[dest_pos] should be inserted at src[src_pos]     |
    +-------------+-------------------------------------------------------+
    | 'transpose' | src[src_pos] and src[src_pos2] exchange their places, |
    |             | so they end up at dest[dest_pos2] and dest[dest_pos]. |
    |             | Characters between them are deleted (delete with      |
    |             | dest_pos + 1) or inserted (insert with src_pos2)      |
    +-------------+-------------------------------------------------------+
    """

    def __init__(self, tag, src_pos, dest_pos, src_pos2=None, dest_pos2=None):
        if tag == "transpose":
            if src_pos2 is None or dest_pos2 is None:
                msg = "'transpose' requires src_pos2 and dest_pos2"
                raise TypeError(msg)
        elif src_pos2 is not None or dest_pos2 is not None:
            msg = "src_pos2 and dest_pos2 are only valid for 'transpose'"
            raise TypeError(msg)

        self.tag = tag
        self.src_pos = _to_size(src_pos)
        self.dest_pos = _to_size(dest_pos)
        self.src_pos2 = _to_size(src_pos2) if tag == "transpose" else 0
        self.dest_pos2 = _to_size(dest_pos2) if tag == "transpose" else 0

    def _values(self):
        if self.tag == "transpose":
            return (self.tag, self.src_pos, self.dest_pos, self.src_pos2, self.dest_pos2)
        return (self.tag, self.src_pos, self.dest_pos)

    def __len__(self):
        return 5 if self.tag == "transpose" else 3

    def __eq__(self, other):
        try:
            return self._values() == tuple(other)
        except TypeError:
            return False

    def __getitem__(self, i):
        return self._values()[i]

    def __iter__(self):
        return iter(self._values())

    def __reduce__(self):
        return (rebuild, ("rapidfuzz.distance", "Editop", tuple(self)))

    def __repr__(self):
        if self.tag == "transpose":
            return (
                f"Editop(tag={self.tag!r}, src_pos={self.src_pos}, dest_pos={self.dest_pos}, "
                f"src_pos2={self.src_pos2}, dest_pos2={self.dest_pos2})"
            )
        return f"Editop(tag={self.tag!r}, src_pos={self.src_pos}, dest_pos={self.dest_pos})"

    def _copy(self):
        if self.tag == "transpose":
            return Editop(self.tag, self.src_pos, self.dest_pos, self.src_pos2, self.dest_pos2)
        return Editop(self.tag, self.src_pos, self.dest_pos)


class Editops:
    """
    List like object of Editops describing how to turn s1 into s2.
    """

    def __init__(
        self,
        editops=None,
        src_len=0,
        dest_len=0,
    ):
        src_len = _to_size(src_len)
        dest_len = _to_size(dest_len)
        self._src_len = src_len
        self._dest_len = dest_len
        self._editops = _list_to_editops(_to_op_list(editops), src_len, dest_len)

    @classmethod
    def from_opcodes(cls, opcodes):
        """
        Create Editops from Opcodes

        Parameters
        ----------
        opcodes : Opcodes
            opcodes to convert to editops

        Returns
        -------
        editops : Editops
            Opcodes converted to Editops
        """
        return opcodes.as_editops()

    def as_opcodes(self):
        """
        Convert to Opcodes

        Returns
        -------
        opcodes : Opcodes
            Editops converted to Opcodes
        """
        x = Opcodes.__new__(Opcodes)
        x._src_len = self._src_len
        x._dest_len = self._dest_len
        blocks = []
        src_pos = 0
        dest_pos = 0
        i = 0
        while i < len(self._editops):
            if src_pos < self._editops[i].src_pos or dest_pos < self._editops[i].dest_pos:
                blocks.append(
                    Opcode(
                        "equal",
                        src_pos,
                        self._editops[i].src_pos,
                        dest_pos,
                        self._editops[i].dest_pos,
                    )
                )
                src_pos = self._editops[i].src_pos
                dest_pos = self._editops[i].dest_pos

            if self._editops[i].tag == "transpose":
                op = self._editops[i]
                if op.src_pos2 <= op.src_pos or op.dest_pos2 <= op.dest_pos:
                    msg = "invalid transpose operation"
                    raise ValueError(msg)

                deletes = op.src_pos2 - op.src_pos - 1
                inserts = op.dest_pos2 - op.dest_pos - 1
                if deletes != 0 and inserts != 0:
                    msg = "invalid transpose operation"
                    raise ValueError(msg)

                # opcodes describe the transposed range as one block, so all characters between the
                # transposed ones have to be deleted / inserted by the following operations
                if i + deletes + inserts >= len(self._editops):
                    msg = "transpose operation without its deletes / inserts"
                    raise ValueError(msg)
                for j in range(1, deletes + 1):
                    other = self._editops[i + j]
                    if other.tag != "delete" or other.src_pos != op.src_pos + j or other.dest_pos != op.dest_pos + 1:
                        msg = "transpose operation without its deletes"
                        raise ValueError(msg)
                for j in range(1, inserts + 1):
                    other = self._editops[i + j]
                    if other.tag != "insert" or other.src_pos != op.src_pos2 or other.dest_pos != op.dest_pos + j:
                        msg = "transpose operation without its inserts"
                        raise ValueError(msg)

                blocks.append(Opcode("transpose", op.src_pos, op.src_pos2 + 1, op.dest_pos, op.dest_pos2 + 1))
                src_pos = op.src_pos2 + 1
                dest_pos = op.dest_pos2 + 1
                i += 1 + deletes + inserts
                continue

            # editops always move forward. Otherwise the loop below would not consume the operation
            if src_pos != self._editops[i].src_pos or dest_pos != self._editops[i].dest_pos:
                msg = "List of edit operations invalid"
                raise ValueError(msg)

            src_begin = src_pos
            dest_begin = dest_pos
            tag = self._editops[i].tag
            while (
                i < len(self._editops)
                and self._editops[i].tag == tag
                and src_pos == self._editops[i].src_pos
                and dest_pos == self._editops[i].dest_pos
            ):
                if tag == "replace":
                    src_pos += 1
                    dest_pos += 1
                elif tag == "insert":
                    dest_pos += 1
                elif tag == "delete":
                    src_pos += 1

                i += 1

            blocks.append(Opcode(tag, src_begin, src_pos, dest_begin, dest_pos))

        if src_pos < self.src_len or dest_pos < self.dest_len:
            blocks.append(Opcode("equal", src_pos, self.src_len, dest_pos, self.dest_len))

        x._opcodes = blocks
        return x

    def as_matching_blocks(self):
        """
        Convert to matching blocks

        Returns
        -------
        matching blocks : list[MatchingBlock]
            Editops converted to matching blocks
        """
        blocks = []
        src_pos = 0
        dest_pos = 0
        skip_src_end = 0
        skip_dest_end = 0
        for op in self:
            # in-between deletes / inserts of a transposition are covered by it
            if op.tag != "transpose" and op.src_pos < skip_src_end and op.dest_pos < skip_dest_end:
                continue
            if src_pos < op.src_pos or dest_pos < op.dest_pos:
                length = min(op.src_pos - src_pos, op.dest_pos - dest_pos)
                if length > 0:
                    blocks.append(MatchingBlock(src_pos, dest_pos, length))
                src_pos = op.src_pos
                dest_pos = op.dest_pos

            if op.tag == "replace":
                src_pos += 1
                dest_pos += 1
            elif op.tag == "delete":
                src_pos += 1
            elif op.tag == "insert":
                dest_pos += 1
            elif op.tag == "transpose":
                src_pos = op.src_pos2 + 1
                dest_pos = op.dest_pos2 + 1
                skip_src_end = src_pos
                skip_dest_end = dest_pos

        if src_pos < self.src_len or dest_pos < self.dest_len:
            length = min(self.src_len - src_pos, self.dest_len - dest_pos)
            if length > 0:
                blocks.append(MatchingBlock(src_pos, dest_pos, length))

        blocks.append(MatchingBlock(self.src_len, self.dest_len, 0))
        return blocks

    def __reduce__(self):
        return (rebuild, ("rapidfuzz.distance", "Editops", (self.as_list(), self.src_len, self.dest_len)))

    def as_list(self):
        """
        Convert Editops to a list of tuples.

        This is the equivalent of ``[x for x in editops]``
        """
        return [tuple(op) for op in self._editops]

    def copy(self):
        """
        performs copy of Editops
        """
        x = Editops.__new__(Editops)
        x._src_len = self._src_len
        x._dest_len = self._dest_len
        x._editops = [op._copy() for op in self._editops]
        return x

    def inverse(self):
        """
        Invert Editops, so it describes how to transform the destination string to
        the source string.

        Returns
        -------
        editops : Editops
            inverted Editops

        Examples
        --------
        >>> from rapidfuzz.distance import Levenshtein
        >>> Levenshtein.editops('spam', 'park').as_list()
        [('delete', 0, 0), ('insert', 3, 2), ('replace', 3, 3)]

        >>> Levenshtein.editops('spam', 'park').inverse().as_list()
        [('insert', 0, 0), ('delete', 2, 3), ('replace', 3, 3)]
        """
        blocks = []
        for op in self:
            tag = op.tag
            if tag == "delete":
                tag = "insert"
            elif tag == "insert":
                tag = "delete"

            if tag == "transpose":
                blocks.append(Editop(tag, op.dest_pos, op.src_pos, op.dest_pos2, op.src_pos2))
            else:
                blocks.append(Editop(tag, op.dest_pos, op.src_pos))

        x = Editops.__new__(Editops)
        x._src_len = self.dest_len
        x._dest_len = self.src_len
        x._editops = blocks
        return x

    def remove_subsequence(self, subsequence):
        """
        remove a subsequence

        Parameters
        ----------
        subsequence : Editops
            subsequence to remove (has to be a subset of editops)

        Returns
        -------
        sequence : Editops
            a copy of the editops without the subsequence
        """
        result = Editops.__new__(Editops)
        result._dest_len = self._dest_len

        if len(subsequence) > len(self):
            msg = "subsequence is not a subsequence"
            raise ValueError(msg)

        result._editops = [None] * (len(self) - len(subsequence))

        # offset to correct removed edit operation
        offset = 0
        op_pos = 0
        result_pos = 0

        # A Transpose that is kept has to be corrected for the removed operations up to its second
        # position. The ones before it are part of offset, but the Delete / Insert operations between
        # the transposed characters follow it in the sequence, so they have to be looked up.
        # sub_index is the first operation of the subsequence, which was not removed yet.
        def add_kept(op, sub_index):
            nonlocal result_pos
            if op.tag == "transpose":
                offset2 = offset
                for k in range(sub_index, len(subsequence)):
                    sub_op = subsequence[k]
                    if sub_op.src_pos > op.src_pos2:
                        break
                    if sub_op.tag == "insert":
                        offset2 += 1
                    elif sub_op.tag == "delete" and sub_op.src_pos < op.src_pos2:
                        offset2 -= 1
                result._editops[result_pos] = Editop(
                    op.tag, op.src_pos + offset, op.dest_pos, op.src_pos2 + offset2, op.dest_pos2
                )
            else:
                result._editops[result_pos] = Editop(op.tag, op.src_pos + offset, op.dest_pos)
            result_pos += 1

        sub_index = 0
        for sop in subsequence:
            while op_pos != len(self) and sop != self._editops[op_pos]:
                if result_pos >= len(result._editops):
                    msg = "subsequence is not a subsequence"
                    raise ValueError(msg)

                add_kept(self._editops[op_pos], sub_index)
                op_pos += 1

            # element of subsequence not part of the sequence
            if op_pos == len(self):
                msg = "subsequence is not a subsequence"
                raise ValueError(msg)

            if sop.tag == "insert":
                offset += 1
            elif sop.tag == "delete":
                offset -= 1

            op_pos += 1
            sub_index += 1

        # add remaining elements
        while op_pos != len(self):
            add_kept(self._editops[op_pos], sub_index)
            op_pos += 1

        # the remaining operations start from the string after applying the subsequence
        result._src_len = self._src_len + offset
        return result

    def apply(self, source_string, destination_string):
        """
        apply editops to source_string

        Parameters
        ----------
        source_string : str | bytes
            string to apply editops to
        destination_string : str | bytes
            string to use for replacements / insertions into source_string

        Returns
        -------
        mod_string : str
            modified source_string

        """
        if not isinstance(source_string, (str, bytes)) or not isinstance(destination_string, (str, bytes)):
            msg = "expected strings or bytes object"
            raise TypeError(msg)
        if isinstance(source_string, bytes):
            source_string = bytes.decode(source_string, "latin-1")
        if isinstance(destination_string, bytes):
            destination_string = bytes.decode(destination_string, "latin-1")

        res = []
        src_pos = 0

        # A Transpose exchanges the characters at pending_src1 and pending_src2 of the source string. The
        # character from pending_src2 is written when the Transpose is reached. The one from pending_src1
        # is written once the source position pending_src2 is reached, so the characters between them are
        # handled by their own operations (or are just copied if they were removed from the editops).
        pending = False
        pending_src1 = 0
        pending_src2 = 0

        def skip_source():
            nonlocal pending, src_pos
            if src_pos >= len(source_string):
                msg = "editops do not fit the source string"
                raise IndexError(msg)
            if pending and src_pos == pending_src2:
                pending = False
            src_pos += 1

        def copy_source():
            pos = pending_src1 if pending and src_pos == pending_src2 else src_pos
            res.append(source_string[pos])
            skip_source()

        for op in self._editops:
            # matches between last and current editop
            if src_pos < op.src_pos and op.src_pos > len(source_string):
                msg = "editops do not fit the source string"
                raise IndexError(msg)
            while src_pos < op.src_pos:
                copy_source()

            if op.tag in {"replace", "insert"}:
                if op.dest_pos >= len(destination_string):
                    msg = "editops do not fit the destination string"
                    raise IndexError(msg)
                res.append(destination_string[op.dest_pos])
                if op.tag == "replace":
                    skip_source()
            elif op.tag == "delete":
                skip_source()
            elif op.tag == "transpose":
                if op.src_pos2 <= op.src_pos or op.src_pos2 >= len(source_string):
                    msg = "editops do not fit the source string"
                    raise IndexError(msg)
                if pending or src_pos != op.src_pos:
                    msg = "editops are not sorted or transpositions overlap"
                    raise ValueError(msg)
                res.append(source_string[op.src_pos2])
                pending = True
                pending_src1 = op.src_pos
                pending_src2 = op.src_pos2
                src_pos += 1

        # matches after the last editop
        while src_pos < len(source_string):
            copy_source()

        return "".join(res)

    @property
    def src_len(self):
        return self._src_len

    @src_len.setter
    def src_len(self, value):
        self._src_len = value

    @property
    def dest_len(self):
        return self._dest_len

    @dest_len.setter
    def dest_len(self, value):
        self._dest_len = value

    def __eq__(self, other):
        if not isinstance(other, Editops):
            return False

        return self.dest_len == other.dest_len and self.src_len == other.src_len and self._editops == other._editops

    def __len__(self):
        return len(self._editops)

    def __delitem__(self, key):
        del self._editops[key]

    def __getitem__(self, key):
        if isinstance(key, int):
            op = self._editops[key]
            return op._copy()

        start, stop, step = key.indices(len(self._editops))
        if step < 0:
            msg = "step sizes below 0 lead to an invalid order of editops"
            raise ValueError(msg)

        x = Editops.__new__(Editops)
        x._src_len = self._src_len
        x._dest_len = self._dest_len
        x._editops = [op._copy() for op in self._editops[start:stop:step]]
        return x

    def __iter__(self):
        for op in self._editops:
            yield op._copy()

    def __repr__(self):
        return (
            "Editops([" + ", ".join(repr(op) for op in self) + f"], src_len={self.src_len}, dest_len={self.dest_len})"
        )


class Opcode:
    """
    Tuple like object describing an edit operation.
    It is in the form (tag, src_start, src_end, dest_start, dest_end)

    The tags are strings, with these meanings:

    +-------------+-----------------------------------------------------------------+
    | tag         | explanation                                                     |
    +=============+=================================================================+
    | 'replace'   | src[src_start:src_end] should be                                |
    |             | replaced by dest[dest_start:dest_end]                           |
    +-------------+-----------------------------------------------------------------+
    | 'delete'    | src[src_start:src_end] should be deleted.                       |
    |             | Note that dest_start==dest_end in this case.                    |
    +-------------+-----------------------------------------------------------------+
    | 'insert'    | dest[dest_start:dest_end] should be inserted                    |
    |             | at src[src_start:src_start].                                    |
    |             | Note that src_start==src_end in this case.                      |
    +-------------+-----------------------------------------------------------------+
    | 'equal'     | src[src_start:src_end] == dest[dest_start:dest_end]             |
    +-------------+-----------------------------------------------------------------+
    | 'transpose' | the first and last character of src[src_start:src_end]          |
    |             | exchange their places, so it becomes dest[dest_start:dest_end]. |
    |             | Characters in between are deleted ("axb" -> "ba") or            |
    |             | inserted ("ab" -> "bxa"), so at most one of the two             |
    |             | ranges is longer than 2.                                        |
    +-------------+-----------------------------------------------------------------+

    Note
    ----
    Opcode is compatible with the tuples returned by difflib's SequenceMatcher to make them
    interoperable
    """

    def __init__(self, tag, src_start, src_end, dest_start, dest_end):
        self.tag = tag
        self.src_start = _to_size(src_start)
        self.src_end = _to_size(src_end)
        self.dest_start = _to_size(dest_start)
        self.dest_end = _to_size(dest_end)

    def __len__(self):
        return 5

    def __eq__(self, other):
        try:
            if len(other) != 5:
                return False

            return bool(
                other[0] == self.tag
                and other[1] == self.src_start
                and other[2] == self.src_end
                and other[3] == self.dest_start
                and other[4] == self.dest_end
            )
        except TypeError:
            return False

    def __getitem__(self, i):
        if i in {0, -5}:
            return self.tag
        if i in {1, -4}:
            return self.src_start
        if i in {2, -3}:
            return self.src_end
        if i in {3, -2}:
            return self.dest_start
        if i in {4, -1}:
            return self.dest_end

        msg = "Opcode index out of range"
        raise IndexError(msg)

    def __iter__(self):
        for i in range(5):
            yield self[i]

    def __reduce__(self):
        return (rebuild, ("rapidfuzz.distance", "Opcode", tuple(self)))

    def __repr__(self):
        return (
            f"Opcode(tag={self.tag!r}, src_start={self.src_start}, src_end={self.src_end}, "
            f"dest_start={self.dest_start}, dest_end={self.dest_end})"
        )


class Opcodes:
    """
    List like object of Opcodes describing how to turn s1 into s2.
    The first Opcode has src_start == dest_start == 0, and remaining tuples
    have src_start == the src_end from the tuple preceding it,
    and likewise for dest_start == the previous dest_end.
    """

    def __init__(
        self,
        opcodes=None,
        src_len=0,
        dest_len=0,
    ):
        src_len = _to_size(src_len)
        dest_len = _to_size(dest_len)
        self._src_len = src_len
        self._dest_len = dest_len
        self._opcodes = _list_to_opcodes(_to_op_list(opcodes), src_len, dest_len)

    @classmethod
    def from_editops(cls, editops):
        """
        Create Opcodes from Editops

        Parameters
        ----------
        editops : Editops
            editops to convert to opcodes

        Returns
        -------
        opcodes : Opcodes
            Editops converted to Opcodes
        """
        return editops.as_opcodes()

    def as_editops(self):
        """
        Convert Opcodes to Editops

        Returns
        -------
        editops : Editops
            Opcodes converted to Editops
        """
        x = Editops.__new__(Editops)
        x._src_len = self._src_len
        x._dest_len = self._dest_len
        blocks = []
        for op in self:
            if op.tag == "replace":
                for j in range(op.src_end - op.src_start):
                    blocks.append(Editop("replace", op.src_start + j, op.dest_start + j))
            elif op.tag == "insert":
                for j in range(op.dest_end - op.dest_start):
                    blocks.append(Editop("insert", op.src_start, op.dest_start + j))
            elif op.tag == "delete":
                for j in range(op.src_end - op.src_start):
                    blocks.append(Editop("delete", op.src_start + j, op.dest_start))
            elif op.tag == "transpose":
                src_count = op.src_end - op.src_start
                dest_count = op.dest_end - op.dest_start
                if src_count < 2 or dest_count < 2 or (src_count > 2 and dest_count > 2):
                    msg = "invalid transpose opcode"
                    raise ValueError(msg)

                blocks.append(Editop("transpose", op.src_start, op.dest_start, op.src_end - 1, op.dest_end - 1))
                # characters between the transposed ones are deleted / inserted
                for j in range(1, src_count - 1):
                    blocks.append(Editop("delete", op.src_start + j, op.dest_start + 1))
                for j in range(1, dest_count - 1):
                    blocks.append(Editop("insert", op.src_end - 1, op.dest_start + j))

        x._editops = blocks
        return x

    def as_matching_blocks(self):
        """
        Convert to matching blocks

        Returns
        -------
        matching blocks : list[MatchingBlock]
            Opcodes converted to matching blocks
        """
        blocks = []
        for op in self:
            if op.tag == "equal":
                length = min(op.src_end - op.src_start, op.dest_end - op.dest_start)
                if length > 0:
                    blocks.append(MatchingBlock(op.src_start, op.dest_start, length))

        blocks.append(MatchingBlock(self.src_len, self.dest_len, 0))
        return blocks

    def __reduce__(self):
        return (rebuild, ("rapidfuzz.distance", "Opcodes", (self.as_list(), self.src_len, self.dest_len)))

    def as_list(self):
        """
        Convert Opcodes to a list of tuples, which is compatible
        with the opcodes of difflibs SequenceMatcher.

        This is the equivalent of ``[x for x in opcodes]``
        """
        return [tuple(op) for op in self._opcodes]

    def copy(self):
        """
        performs copy of Opcodes
        """
        x = Opcodes.__new__(Opcodes)
        x._src_len = self._src_len
        x._dest_len = self._dest_len
        x._opcodes = [Opcode(op.tag, op.src_start, op.src_end, op.dest_start, op.dest_end) for op in self._opcodes]
        return x

    def inverse(self):
        """
        Invert Opcodes, so it describes how to transform the destination string to
        the source string.

        Returns
        -------
        opcodes : Opcodes
            inverted Opcodes

        Examples
        --------
        >>> from rapidfuzz.distance import Levenshtein
        >>> Levenshtein.opcodes('spam', 'park').as_list()
        [('delete', 0, 1, 0, 0), ('equal', 1, 3, 0, 2), ('insert', 3, 3, 2, 3), ('replace', 3, 4, 3, 4)]

        >>> Levenshtein.opcodes('spam', 'park').inverse().as_list()
        [('insert', 0, 0, 0, 1), ('equal', 0, 2, 1, 3), ('delete', 2, 3, 3, 3), ('replace', 3, 4, 3, 4)]
        """
        blocks = []
        for op in self:
            tag = op.tag
            if tag == "delete":
                tag = "insert"
            elif tag == "insert":
                tag = "delete"

            blocks.append(Opcode(tag, op.dest_start, op.dest_end, op.src_start, op.src_end))

        x = Opcodes.__new__(Opcodes)
        x._src_len = self.dest_len
        x._dest_len = self.src_len
        x._opcodes = blocks
        return x

    def apply(self, source_string, destination_string):
        """
        apply opcodes to source_string

        Parameters
        ----------
        source_string : str | bytes
            string to apply opcodes to
        destination_string : str | bytes
            string to use for replacements / insertions into source_string

        Returns
        -------
        mod_string : str
            modified source_string

        """
        if not isinstance(source_string, (str, bytes)) or not isinstance(destination_string, (str, bytes)):
            msg = "expected strings or bytes object"
            raise TypeError(msg)
        if isinstance(source_string, bytes):
            source_string = bytes.decode(source_string, "latin-1")
        if isinstance(destination_string, bytes):
            destination_string = bytes.decode(destination_string, "latin-1")

        res_str = ""

        for op in self._opcodes:
            if op.src_end > len(source_string):
                msg = "opcodes do not fit the source string"
                raise IndexError(msg)

            if op.tag == "equal":
                res_str += source_string[op.src_start : op.src_end]
            elif op.tag in {"replace", "insert", "transpose"}:
                if op.dest_end > len(destination_string):
                    msg = "opcodes do not fit the destination string"
                    raise IndexError(msg)
                res_str += destination_string[op.dest_start : op.dest_end]

        return res_str

    @property
    def src_len(self):
        return self._src_len

    @src_len.setter
    def src_len(self, value):
        self._src_len = value

    @property
    def dest_len(self):
        return self._dest_len

    @dest_len.setter
    def dest_len(self, value):
        self._dest_len = value

    def __eq__(self, other):
        if not isinstance(other, Opcodes):
            return False

        return self.dest_len == other.dest_len and self.src_len == other.src_len and self._opcodes == other._opcodes

    def __len__(self):
        return len(self._opcodes)

    def __getitem__(self, key):
        if isinstance(key, int):
            op = self._opcodes[key]
            return Opcode(op.tag, op.src_start, op.src_end, op.dest_start, op.dest_end)

        msg = "Expected index"
        raise TypeError(msg)

    def __iter__(self):
        for op in self._opcodes:
            yield Opcode(op.tag, op.src_start, op.src_end, op.dest_start, op.dest_end)

    def __repr__(self):
        return (
            "Opcodes([" + ", ".join(repr(op) for op in self) + f"], src_len={self.src_len}, dest_len={self.dest_len})"
        )


class ScoreAlignment:
    """
    Tuple like object describing the position of the compared strings in
    src and dest.

    It indicates that the score has been calculated between
    src[src_start:src_end] and dest[dest_start:dest_end]
    """

    def __init__(
        self,
        score,
        src_start,
        src_end,
        dest_start,
        dest_end,
    ):
        self.score = score
        self.src_start = src_start
        self.src_end = src_end
        self.dest_start = dest_start
        self.dest_end = dest_end

    def __len__(self):
        return 5

    def __eq__(self, other):
        try:
            if len(other) != 5:
                return False

            return bool(
                other[0] == self.score
                and other[1] == self.src_start
                and other[2] == self.src_end
                and other[3] == self.dest_start
                and other[4] == self.dest_end
            )
        except TypeError:
            return False

    def __getitem__(self, i):
        if i in {0, -5}:
            return self.score
        if i in {1, -4}:
            return self.src_start
        if i in {2, -3}:
            return self.src_end
        if i in {3, -2}:
            return self.dest_start
        if i in {4, -1}:
            return self.dest_end

        msg = "Opcode index out of range"
        raise IndexError(msg)

    def __iter__(self):
        for i in range(5):
            yield self[i]

    def __reduce__(self):
        return (rebuild, ("rapidfuzz.distance", "ScoreAlignment", tuple(self)))

    def __repr__(self):
        return (
            f"ScoreAlignment(score={self.score}, src_start={self.src_start}, "
            f"src_end={self.src_end}, dest_start={self.dest_start}, dest_end={self.dest_end})"
        )


set_public_module(Editop, Editops, MatchingBlock, Opcode, Opcodes, ScoreAlignment)
