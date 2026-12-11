#pragma once

#include <stdint.h>

#define CPU_FEATURE_X86_64_V3 (1 << 0)

struct CpuInfo {
private:
    CpuInfo();

    static const CpuInfo& instance()
    {
        static CpuInfo instance;
        return instance;
    }

public:
    static bool supports(uint32_t features)
    {
        return (instance().supportedFeatures & features) == features;
    }

private:
    static bool detect_OS_AVX();
    uint32_t supportedFeatures;
};
