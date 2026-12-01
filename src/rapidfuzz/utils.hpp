/* SPDX-License-Identifier: MIT */
/* Copyright © 2020-present Max Bachmann */

#pragma once
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cwctype>
#include <limits>
#include <stdint.h>
#include <vector>

uint32_t unicode_process_char(uint32_t ch);
uint32_t unicode_case_flags(uint32_t ch);

constexpr uint32_t CAPITAL_SIGMA = 0x03A3;
constexpr uint32_t SMALL_SIGMA = 0x03C3;
constexpr uint32_t SMALL_FINAL_SIGMA = 0x03C2;
constexpr uint32_t CAPITAL_I_WITH_DOT_ABOVE = 0x0130;
constexpr uint32_t UNICODE_CASED = 0x01;
constexpr uint32_t UNICODE_CASE_IGNORABLE = 0x02;

template <typename CharT>
bool is_final_sigma(const std::vector<CharT>& str, size_t start, size_t end, size_t pos)
{
    ptrdiff_t j;
    uint32_t flags = 0;
    for (j = static_cast<ptrdiff_t>(pos) - 1; j >= static_cast<ptrdiff_t>(start); j--) {
        flags = unicode_case_flags(static_cast<uint32_t>(str[static_cast<size_t>(j)]));
        if (!(flags & UNICODE_CASE_IGNORABLE)) break;
    }

    bool final_sigma = j >= static_cast<ptrdiff_t>(start) && (flags & UNICODE_CASED);
    if (final_sigma) {
        for (j = static_cast<ptrdiff_t>(pos) + 1; j < static_cast<ptrdiff_t>(end); j++) {
            flags = unicode_case_flags(static_cast<uint32_t>(str[static_cast<size_t>(j)]));
            if (!(flags & UNICODE_CASE_IGNORABLE)) break;
        }
        final_sigma = j == static_cast<ptrdiff_t>(end) || !(flags & UNICODE_CASED);
    }
    return final_sigma;
}

/**
 * @brief removes any non alphanumeric characters, trim whitespaces from
 * beginning/end and lowercase the string.
 *
 * @tparam CharT char type of the string
 *
 * @param s string to process
 *
 * @return returns the processed string
 */
template <typename CharT>
std::vector<CharT> default_process_copy(const CharT* str_, int64_t len_)
{
    /* mapping converting
     * - non alphanumeric characters to whitespace (32)
     * - alphanumeric characters to lowercase
     *
     * generated using
     * `[ord(chr(x).lower()) if chr(x).isalnum() else 0x20 for x in range(256)]`
     * in Python3.9
     */
    static const int extended_ascii_mapping[256] = {
        32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,
        32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,
        32,  32,  32,  32,  32,  32,  32,  32,  48,  49,  50,  51,  52,  53,  54,  55,  56,  57,  32,  32,
        32,  32,  32,  32,  32,  97,  98,  99,  100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,
        112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 32,  32,  32,  32,  32,  32,  97,  98,  99,
        100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119,
        120, 121, 122, 32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,
        32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  32,
        32,  32,  32,  32,  32,  32,  32,  32,  32,  32,  170, 32,  32,  32,  32,  32,  32,  32,  178, 179,
        32,  181, 32,  32,  32,  185, 186, 32,  188, 189, 190, 32,  224, 225, 226, 227, 228, 229, 230, 231,
        232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 32,  248, 249, 250, 251,
        252, 253, 254, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239,
        240, 241, 242, 243, 244, 245, 246, 32,  248, 249, 250, 251, 252, 253, 254, 255};

    std::vector<CharT> str(str_, str_ + len_);
    size_t expansion_count = 0;
    bool has_capital_sigma = false;
    for (auto& ch : str) {
        uint32_t uch = static_cast<uint32_t>(ch);
        if (uch < 256)
            ch = static_cast<CharT>(extended_ascii_mapping[uch]);
        else {
            ch = static_cast<CharT>(unicode_process_char(uch));
            if (uch == CAPITAL_SIGMA)
                has_capital_sigma = true;
            else if (uch == CAPITAL_I_WITH_DOT_ABOVE)
                expansion_count++;
        }
    }

    size_t start = 0;
    size_t end = str.size();
    while (start < end && str[start] == ' ')
        start++;
    while (end > start && str[end - 1] == ' ')
        end--;

    auto lowercase_sigma_at = [&](size_t i) -> CharT {
        return static_cast<CharT>(is_final_sigma(str, start, end, i) ? SMALL_FINAL_SIGMA : SMALL_SIGMA);
    };

    if (expansion_count == 0) {
        if (has_capital_sigma) {
            for (size_t i = start; i < end; i++) {
                if (static_cast<uint32_t>(str_[i]) == CAPITAL_SIGMA) str[i] = lowercase_sigma_at(i);
            }
        }

        if (start != 0)
            std::copy(str.begin() + static_cast<ptrdiff_t>(start), str.begin() + static_cast<ptrdiff_t>(end),
                      str.begin());
        str.resize(end - start);
        return str;
    }

    std::vector<CharT> result;
    result.reserve(end - start + expansion_count);
    for (size_t i = start; i < end; i++) {
        uint32_t original_ch = static_cast<uint32_t>(str_[i]);
        if (original_ch == CAPITAL_I_WITH_DOT_ABOVE) {
            result.push_back(static_cast<CharT>('i'));
            result.push_back(static_cast<CharT>(0x0307));
        }
        else if (original_ch == CAPITAL_SIGMA) {
            result.push_back(lowercase_sigma_at(i));
        }
        else {
            result.push_back(str[i]);
        }
    }
    return result;
}
