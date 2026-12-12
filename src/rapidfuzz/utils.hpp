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

uint32_t UnicodeDefaultProcess(uint32_t ch);
uint32_t UnicodeDefaultProcessWithMarks(uint32_t ch);
bool UnicodeIsAlphaOrMark(uint32_t ch);
uint32_t UnicodeCaseFlags(uint32_t ch);

constexpr uint32_t CAPITAL_SIGMA = 0x03A3;
constexpr uint32_t SMALL_SIGMA = 0x03C3;
constexpr uint32_t SMALL_FINAL_SIGMA = 0x03C2;
constexpr uint32_t CAPITAL_I_WITH_DOT_ABOVE = 0x0130;
constexpr uint32_t UNICODE_CASED = 0x01;
constexpr uint32_t UNICODE_CASE_IGNORABLE = 0x02;

namespace detail {

static inline int extended_ascii_default_process(uint32_t ch)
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

    return extended_ascii_mapping[ch];
}

template <typename CharT>
bool is_final_sigma(const CharT* str, int64_t len, int64_t pos)
{
    int64_t j;
    uint32_t flags = 0;
    for (j = pos - 1; j >= 0; j--) {
        flags = UnicodeCaseFlags(static_cast<uint32_t>(str[j]));
        if (!(flags & UNICODE_CASE_IGNORABLE)) break;
    }

    bool final_sigma = j >= 0 && (flags & UNICODE_CASED);
    if (final_sigma) {
        for (j = pos + 1; j < len; j++) {
            flags = UnicodeCaseFlags(static_cast<uint32_t>(str[j]));
            if (!(flags & UNICODE_CASE_IGNORABLE)) break;
        }
        final_sigma = j == len || !(flags & UNICODE_CASED);
    }
    return final_sigma;
}

/* Maps a single character >= 256. Capital sigma and U+0130 are kept as markers, since they
 * depend on their context / change the length of the string and are resolved in finish_in_place. */
template <typename CharT, typename Func>
static inline CharT map_wide(uint32_t ch, Func unicode_process, bool& has_capital_sigma, size_t& expansions)
{
    if (ch == CAPITAL_SIGMA) {
        has_capital_sigma = true;
        return static_cast<CharT>(ch);
    }
    if (ch == CAPITAL_I_WITH_DOT_ABOVE) {
        expansions++;
        return static_cast<CharT>(ch);
    }
    return static_cast<CharT>(unicode_process(ch));
}

/* resolves final sigmas and strips whitespaces from the beginning/end in place.
 * Returns the new length. U+0130 markers are left in the string. */
template <typename CharT>
int64_t finish_in_place(CharT* str, int64_t len, bool has_capital_sigma)
{
    if (has_capital_sigma) {
        for (int64_t i = 0; i < len; i++) {
            if (static_cast<uint32_t>(str[i]) == CAPITAL_SIGMA)
                str[i] = static_cast<CharT>(is_final_sigma(str, len, i) ? SMALL_FINAL_SIGMA : SMALL_SIGMA);
        }
    }

    while (len > 0 && str[len - 1] == ' ')
        len--;

    int64_t prefix = 0;
    while (len > 0 && str[prefix] == ' ') {
        len--;
        prefix++;
    }

    if (prefix != 0) std::copy(str + prefix, str + prefix + len, str);

    return len;
}

/* U+0130 is lowercased to two characters (i and U+0307). Expands the markers in place, str has to
 * have space for len + expansions characters. Works from the back, so no character is overwritten
 * before it was moved. */
template <typename CharT>
void expand_dotted_i(CharT* str, int64_t len, size_t expansions)
{
    int64_t out = len + static_cast<int64_t>(expansions);
    /* once all markers are expanded, the remaining prefix is already at its final position */
    for (int64_t i = len - 1; expansions != 0; i--) {
        if (static_cast<uint32_t>(str[i]) == CAPITAL_I_WITH_DOT_ABOVE) {
            str[--out] = static_cast<CharT>(0x0307);
            str[--out] = static_cast<CharT>('i');
            expansions--;
        }
        else
            str[--out] = str[i];
    }
}

} // namespace detail

/**
 * @brief removes any non alphanumeric characters, trim whitespaces from
 * beginning/end and lowercase the string.
 *
 * The string is processed in place. Since U+0130 is lowercased to two characters it can not be
 * expanded without more space. Instead it is kept in the string and the number of occurrences is
 * returned in expansions. When it is not 0 the caller has to make space for expansions additional
 * characters and call detail::expand_dotted_i.
 *
 * @tparam CharT char type of the string
 *
 * @param str string to process
 * @param len length of the string
 * @param expansions number of U+0130 characters in the processed string
 *
 * @return returns the length of the processed string
 */
template <typename CharT>
int64_t default_process(CharT* str, int64_t len, size_t& expansions)
{
    expansions = 0;
    bool has_capital_sigma = false;
    for (int64_t i = 0; i < len; i++) {
        uint32_t ch = static_cast<uint32_t>(str[i]);
        if (ch < 256)
            str[i] = static_cast<CharT>(detail::extended_ascii_default_process(ch));
        else
            str[i] = detail::map_wide<CharT>(ch, UnicodeDefaultProcess, has_capital_sigma, expansions);
    }

    int64_t new_len = detail::finish_in_place(str, len, has_capital_sigma);
    return new_len;
}

template <typename CharT>
std::vector<CharT> default_process_copy(const CharT* str_, int64_t len_)
{
    std::vector<CharT> str(str_, str_ + len_);
    size_t expansions;
    int64_t len = default_process(str.data(), static_cast<int64_t>(str.size()), expansions);
    str.resize(static_cast<size_t>(len) + expansions);
    if (expansions != 0) detail::expand_dotted_i(str.data(), len, expansions);
    return str;
}

/**
 * @brief same as default_process, but keeps Unicode marks (general category Mn, Mc and Me)
 * and keeps zero width (non-)joiners when both neighbours are letters or marks.
 */
template <typename CharT>
int64_t default_process_with_marks(CharT* str, int64_t len, size_t& expansions)
{
    expansions = 0;
    bool has_capital_sigma = false;
    /* original value of str[i - 1], since it is already processed when str[i] is visited */
    CharT prev = 0;
    for (int64_t i = 0; i < len; ++i) {
        const CharT ch = str[i];
        const uint32_t uch = static_cast<uint32_t>(ch);
        CharT res;
        if (uch < 256)
            res = static_cast<CharT>(detail::extended_ascii_default_process(uch));
        else if (uch == 0x200C || uch == 0x200D) {
            /* zero width non-joiner / zero width joiner */
            const bool keep = i > 0 && i + 1 < len && UnicodeIsAlphaOrMark(static_cast<uint32_t>(prev)) &&
                              UnicodeIsAlphaOrMark(static_cast<uint32_t>(str[i + 1]));
            res = keep ? ch : static_cast<CharT>(' ');
        }
        else
            res = detail::map_wide<CharT>(uch, UnicodeDefaultProcessWithMarks, has_capital_sigma, expansions);

        prev = ch;
        str[i] = res;
    }

    return detail::finish_in_place(str, len, has_capital_sigma);
}

template <typename CharT>
std::vector<CharT> default_process_with_marks_copy(const CharT* str_, int64_t len_)
{
    std::vector<CharT> str(str_, str_ + len_);
    size_t expansions;
    int64_t len = default_process_with_marks(str.data(), static_cast<int64_t>(str.size()), expansions);
    str.resize(static_cast<size_t>(len) + expansions);
    if (expansions != 0) detail::expand_dotted_i(str.data(), len, expansions);
    return str;
}
