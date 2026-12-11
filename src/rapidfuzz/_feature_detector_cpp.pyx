#cython: freethreading_compatible = True

from libc.stdint cimport uint32_t

cdef extern from "FeatureDetector/CpuInfo.hpp":
    cdef int CPU_FEATURE_X86_64_V3

    cdef cppclass CpuInfo:
        @staticmethod
        bint supports(uint32_t features)

X86_64_V3 = CPU_FEATURE_X86_64_V3

def supports(uint32_t features):
    return CpuInfo.supports(features)
