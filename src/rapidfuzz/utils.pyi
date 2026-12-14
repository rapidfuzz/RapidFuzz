# SPDX-License-Identifier: MIT
# Copyright (C) 2022 Max Bachmann

from __future__ import annotations

def default_process(sentence: str | bytes) -> str: ...
def default_process_with_marks(sentence: str) -> str: ...
