# SPDX-License-Identifier: MIT
# Copyright (C) 2022 Max Bachmann
from __future__ import annotations

__all__ = ["X86_64_V3", "supports"]

try:
    from rapidfuzz._feature_detector_cpp import X86_64_V3, supports
except ImportError:
    X86_64_V3 = 1

    def supports(features: int) -> bool:
        _ = features
        return False
