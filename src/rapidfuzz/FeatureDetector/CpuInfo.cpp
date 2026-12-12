//  Dependencies
#include "CpuInfo.hpp"
#include <string.h>

#if defined(_WIN32) && (defined(_MSC_VER) || defined(__clang__))
#include <intrin.h>

__forceinline void cpuid(int32_t out[4], int32_t eax, int32_t ecx)
{
    __cpuidex(out, eax, ecx);
}

__forceinline uint64_t xgetbv(unsigned int x)
{
    return _xgetbv(x);
}
#elif defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>

inline void cpuid(int32_t out[4], int32_t eax, int32_t ecx)
{
    __cpuid_count(eax, ecx, out[0], out[1], out[2], out[3]);
}

inline uint64_t xgetbv(unsigned int index)
{
    uint32_t eax, edx;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(index));
    return ((uint64_t)edx << 32) | eax;
}
#endif

bool CpuInfo::detect_OS_AVX()
{
    bool avxSupported = false;
    int cpuInfo[4];
    cpuid(cpuInfo, 1, 0);

    bool osUsesXSAVE_XRSTORE = (cpuInfo[2] & (1 << 27)) != 0;
    bool cpuAVXSuport = (cpuInfo[2] & (1 << 28)) != 0;
    if (osUsesXSAVE_XRSTORE && cpuAVXSuport) {
        uint64_t xcrFeatureMask = xgetbv(0);
        avxSupported = (xcrFeatureMask & 0x6) == 0x6;
    }

    return avxSupported;
}

CpuInfo::CpuInfo() : supportedFeatures(0)
{
    int regs[4];
    cpuid(regs, 0, 0);

    int maxLeaf = regs[0];
    if (maxLeaf < 7) return;

    // leaf 1
    cpuid(regs, 1, 0);
    const uint32_t ecx1 = (uint32_t)regs[2];
    const bool sse3 = (ecx1 & (1u << 0)) != 0;
    const bool ssse3 = (ecx1 & (1u << 9)) != 0;
    const bool fma = (ecx1 & (1u << 12)) != 0;
    const bool sse4_1 = (ecx1 & (1u << 19)) != 0;
    const bool sse4_2 = (ecx1 & (1u << 20)) != 0;
    const bool movbe = (ecx1 & (1u << 22)) != 0;
    const bool popcnt = (ecx1 & (1u << 23)) != 0;
    const bool f16c = (ecx1 & (1u << 29)) != 0;

    // leaf 7: AVX2 / BMI1 / BMI2
    cpuid(regs, 7, 0);
    const uint32_t ebx7 = (uint32_t)regs[1];
    const bool bmi1 = (ebx7 & (1u << 3)) != 0;
    const bool avx2 = (ebx7 & (1u << 5)) != 0;
    const bool bmi2 = (ebx7 & (1u << 8)) != 0;

    // extended leaf 0x80000001: LZCNT (ABM)
    bool lzcnt = false;
    cpuid(regs, (int)0x80000000, 0);
    if ((uint32_t)regs[0] >= 0x80000001u) {
        cpuid(regs, (int)0x80000001, 0);
        lzcnt = (regs[2] & (1 << 5)) != 0;
    }

    // AVX state has to be enabled by the OS as well (also checks the AVX bit)
    if (detect_OS_AVX() && sse3 && ssse3 && sse4_1 && sse4_2 && popcnt && fma && movbe && f16c &&
        avx2 && bmi1 && bmi2 && lzcnt)
        supportedFeatures |= CPU_FEATURE_X86_64_V3;
}
