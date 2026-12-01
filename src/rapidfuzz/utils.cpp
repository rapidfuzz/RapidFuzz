#include "utils.hpp"

#include <Python.h>

#define ALPHA_MASK 0x01
#define DECIMAL_MASK 0x02
#define DIGIT_MASK 0x04
#define LOWER_MASK 0x08
#define LINEBREAK_MASK 0x10
#define SPACE_MASK 0x20
#define TITLE_MASK 0x40
#define UPPER_MASK 0x80
#define XID_START_MASK 0x100
#define XID_CONTINUE_MASK 0x200
#define PRINTABLE_MASK 0x400
#define NUMERIC_MASK 0x800
#define CASE_IGNORABLE_MASK 0x1000
#define CASED_MASK 0x2000
#define EXTENDED_CASE_MASK 0x4000

constexpr static bool is_alnum(const unsigned short flags)
{
    return ((flags & ALPHA_MASK) || (flags & DECIMAL_MASK) || (flags & DIGIT_MASK) || (flags & NUMERIC_MASK));
}

typedef struct {
    /*
       These are either deltas to the character or offsets in
       _PyUnicode_ExtendedCase.
    */
    const int upper;
    const int lower;
    const int title;
    /* Note if more flag space is needed, decimal and digit could be unified. */
    const unsigned char decimal;
    const unsigned char digit;
    const unsigned short flags;
} _PyUnicode_TypeRecord;

#include "unicodetype_db.h"

namespace {
/* Modifier letter ranges from Unicode 16.0. They are only needed for characters
 * missing from the vendored Unicode table. */
constexpr uint32_t modifier_letter_ranges[][2] = {
    {0x2B0, 0x2C1},     {0x2C6, 0x2D1},     {0x2E0, 0x2E4},     {0x2EC, 0x2EC},     {0x2EE, 0x2EE},
    {0x374, 0x374},     {0x37A, 0x37A},     {0x559, 0x559},     {0x640, 0x640},     {0x6E5, 0x6E6},
    {0x7F4, 0x7F5},     {0x7FA, 0x7FA},     {0x81A, 0x81A},     {0x824, 0x824},     {0x828, 0x828},
    {0x8C9, 0x8C9},     {0x971, 0x971},     {0xE46, 0xE46},     {0xEC6, 0xEC6},     {0x10FC, 0x10FC},
    {0x17D7, 0x17D7},   {0x1843, 0x1843},   {0x1AA7, 0x1AA7},   {0x1C78, 0x1C7D},   {0x1D2C, 0x1D6A},
    {0x1D78, 0x1D78},   {0x1D9B, 0x1DBF},   {0x2071, 0x2071},   {0x207F, 0x207F},   {0x2090, 0x209C},
    {0x2C7C, 0x2C7D},   {0x2D6F, 0x2D6F},   {0x2E2F, 0x2E2F},   {0x3005, 0x3005},   {0x3031, 0x3035},
    {0x303B, 0x303B},   {0x309D, 0x309E},   {0x30FC, 0x30FE},   {0xA015, 0xA015},   {0xA4F8, 0xA4FD},
    {0xA60C, 0xA60C},   {0xA67F, 0xA67F},   {0xA69C, 0xA69D},   {0xA717, 0xA71F},   {0xA770, 0xA770},
    {0xA788, 0xA788},   {0xA7F2, 0xA7F4},   {0xA7F8, 0xA7F9},   {0xA9CF, 0xA9CF},   {0xA9E6, 0xA9E6},
    {0xAA70, 0xAA70},   {0xAADD, 0xAADD},   {0xAAF3, 0xAAF4},   {0xAB5C, 0xAB5F},   {0xAB69, 0xAB69},
    {0xFF70, 0xFF70},   {0xFF9E, 0xFF9F},   {0x10780, 0x10785}, {0x10787, 0x107B0}, {0x107B2, 0x107BA},
    {0x10D4E, 0x10D4E}, {0x10D6F, 0x10D6F}, {0x16B40, 0x16B43}, {0x16D40, 0x16D42}, {0x16D6B, 0x16D6C},
    {0x16F93, 0x16F9F}, {0x16FE0, 0x16FE1}, {0x16FE3, 0x16FE3}, {0x1AFF0, 0x1AFF3}, {0x1AFF5, 0x1AFFB},
    {0x1AFFD, 0x1AFFE}, {0x1E030, 0x1E06D}, {0x1E137, 0x1E13D}, {0x1E4EB, 0x1E4EB}, {0x1E94B, 0x1E94B},
};
} // namespace

static inline const _PyUnicode_TypeRecord* gettyperecord(uint32_t code)
{
    unsigned int index;
    if (code >= 0x110000)
        index = 0;
    else {
        index = index1[(code >> SHIFT)];
        index = index2[(index << SHIFT) + (code & ((1 << SHIFT) - 1))];
    }

    return &_PyUnicode_TypeRecords[index];
}

static inline bool is_modifier_letter(uint32_t ch)
{
    size_t first = 0;
    size_t last = sizeof(modifier_letter_ranges) / sizeof(modifier_letter_ranges[0]);
    while (first < last) {
        size_t mid = first + (last - first) / 2;
        if (ch < modifier_letter_ranges[mid][0])
            last = mid;
        else if (ch > modifier_letter_ranges[mid][1])
            first = mid + 1;
        else
            return true;
    }
    return false;
}

/* Entries already present in the vendored Unicode table are stable. Use the
 * Unicode database of the Python runtime for characters added after it. */
uint32_t unicode_process_char(uint32_t ch)
{
    const _PyUnicode_TypeRecord* ctype = gettyperecord(ch);
    if (ctype->flags != 0) {
        if (!is_alnum(ctype->flags)) return ' ';
        if (ctype->flags & EXTENDED_CASE_MASK) return _PyUnicode_ExtendedCase[ctype->lower & 0xFFFF];
        return ch + static_cast<uint32_t>(ctype->lower);
    }

    if (!Py_UNICODE_ISALNUM(ch)) return ' ';
    return Py_UNICODE_TOLOWER(ch);
}

uint32_t unicode_case_flags(uint32_t ch)
{
    uint32_t result = 0;
    const _PyUnicode_TypeRecord* ctype = gettyperecord(ch);
    if (ctype->flags != 0) {
        if (ctype->flags & CASED_MASK) result |= UNICODE_CASED;
        if (ctype->flags & CASE_IGNORABLE_MASK) result |= UNICODE_CASE_IGNORABLE;
        return result;
    }

    if (Py_UNICODE_ISLOWER(ch) || Py_UNICODE_ISUPPER(ch) || Py_UNICODE_ISTITLE(ch)) result |= UNICODE_CASED;

    /* Non-alphanumeric characters have already been replaced by spaces at this point.
     * Modifier letters are therefore the only case-ignorable characters which can remain. */
    if (is_modifier_letter(ch)) result |= UNICODE_CASE_IGNORABLE;
    return result;
}
