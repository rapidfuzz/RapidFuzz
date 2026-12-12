#include "utils.hpp"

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
#define MARK_MASK 0x8000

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

typedef uint32_t Py_UCS4;

#include "unicodetype_db.h"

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

constexpr static bool is_mark(const unsigned short flags)
{
    return flags & MARK_MASK;
}

static inline uint32_t to_lower(uint32_t ch, const _PyUnicode_TypeRecord* ctype)
{
    /* capital sigma (final sigma) and U+0130 (the only extended lowercase case) are handled
     * in default_process_copy / default_process_with_marks_copy. Here only the first
     * character of the extended case is used. */
    if (ctype->flags & EXTENDED_CASE_MASK) return _PyUnicode_ExtendedCase[ctype->lower & 0xFFFF];
    return ch + static_cast<uint32_t>(ctype->lower);
}

uint32_t UnicodeDefaultProcess(uint32_t ch)
{
    const _PyUnicode_TypeRecord* ctype = gettyperecord(ch);

    /* non alphanumeric characters are replaced with whitespaces */
    if (!is_alnum(ctype->flags)) return ' ';

    return to_lower(ch, ctype);
}

uint32_t UnicodeDefaultProcessWithMarks(uint32_t ch)
{
    const _PyUnicode_TypeRecord* ctype = gettyperecord(ch);

    /* characters that are neither alphanumeric nor marks are replaced with whitespaces */
    if (!is_alnum(ctype->flags) && !is_mark(ctype->flags)) return ' ';

    return to_lower(ch, ctype);
}

bool UnicodeIsAlphaOrMark(uint32_t ch)
{
    const unsigned short flags = gettyperecord(ch)->flags;
    return (flags & ALPHA_MASK) || is_mark(flags);
}

uint32_t UnicodeCaseFlags(uint32_t ch)
{
    const unsigned short flags = gettyperecord(ch)->flags;
    uint32_t result = 0;
    if (flags & CASED_MASK) result |= UNICODE_CASED;
    if (flags & CASE_IGNORABLE_MASK) result |= UNICODE_CASE_IGNORABLE;
    return result;
}
