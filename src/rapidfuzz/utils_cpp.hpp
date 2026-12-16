#pragma once
#include "cpp_common.hpp"
#include "utils.hpp"

static inline PyObject* default_process_impl(PyObject* sentence)
{
    RF_String c_sentence = convert_string(sentence);

    switch (c_sentence.kind) {
    case RF_UINT8:
    {
        auto proc_str = default_process_copy(static_cast<uint8_t*>(c_sentence.data), c_sentence.length);
        return PyUnicode_FromKindAndData(PyUnicode_1BYTE_KIND, proc_str.data(), (Py_ssize_t)proc_str.size());
    }
    case RF_UINT16:
    {
        auto proc_str = default_process_copy(static_cast<uint16_t*>(c_sentence.data), c_sentence.length);
        return PyUnicode_FromKindAndData(PyUnicode_2BYTE_KIND, proc_str.data(), (Py_ssize_t)proc_str.size());
    }
    case RF_UINT32:
    {
        auto proc_str = default_process_copy(static_cast<uint32_t*>(c_sentence.data), c_sentence.length);
        return PyUnicode_FromKindAndData(PyUnicode_4BYTE_KIND, proc_str.data(), (Py_ssize_t)proc_str.size());
    }
    // ToDo: for now do not process these elements should be done in some way in the future
    default: return sentence;
    }
}

template <typename CharT>
RF_String default_process_func_impl(RF_String sentence)
{
    CharT* str = static_cast<CharT*>(sentence.data);
    int64_t length = sentence.length;

    if (!sentence.release_context) {
        CharT* temp_str = (CharT*)malloc(std::max<int64_t>(length, 1) * sizeof(CharT));
        if (temp_str == NULL) {
            throw std::bad_alloc();
        }
        std::copy(str, str + length, temp_str);
        str = temp_str;
    }

    size_t expansions;
    length = default_process(str, length, expansions);

    if (expansions != 0) {
        /* U+0130 is lowercased to two characters, so the string has to grow */
        const size_t new_size = (static_cast<size_t>(length) + expansions) * sizeof(CharT);
        CharT* new_str;
        if (sentence.release_context) {
            /* the buffer is owned by someone else, so it must be released by its release_context and not be
             * realloced */
            new_str = (CharT*)malloc(new_size);
            /* on failure the caller still owns the buffer and releases it, so do not release it here */
            if (new_str != NULL) {
                std::copy(str, str + length, new_str);
                sentence.release_context(sentence.context);
            }
        }
        else {
            /* str is a temporary copy */
            new_str = (CharT*)realloc(str, new_size);
            if (new_str == NULL) free(str);
        }
        if (new_str == NULL) throw std::bad_alloc();
        str = new_str;
        detail::expand_dotted_i(str, length, expansions);
        length += static_cast<int64_t>(expansions);
    }

    sentence.release_context = free;
    sentence.context = str;
    sentence.data = str;
    sentence.kind = sentence.kind;
    sentence.length = length;

    return sentence;
}

RF_String default_process_func(RF_String sentence)
{
    switch (sentence.kind) {
#define X_ENUM(KIND, TYPE)                                                                                   \
    case KIND: return default_process_func_impl<TYPE>(std::move(sentence));
        LIST_OF_CASES()
    default: throw std::logic_error("Reached end of control flow in default_process_func");
#undef X_ENUM
    }
}

static inline PyObject* default_process_with_marks_impl(PyObject* sentence)
{
    RF_String c_sentence = convert_string(sentence);

    switch (c_sentence.kind) {
    case RF_UINT8:
    {
        auto proc_str =
            default_process_with_marks_copy(static_cast<uint8_t*>(c_sentence.data), c_sentence.length);
        return PyUnicode_FromKindAndData(PyUnicode_1BYTE_KIND, proc_str.data(), (Py_ssize_t)proc_str.size());
    }
    case RF_UINT16:
    {
        auto proc_str =
            default_process_with_marks_copy(static_cast<uint16_t*>(c_sentence.data), c_sentence.length);
        return PyUnicode_FromKindAndData(PyUnicode_2BYTE_KIND, proc_str.data(), (Py_ssize_t)proc_str.size());
    }
    case RF_UINT32:
    {
        auto proc_str =
            default_process_with_marks_copy(static_cast<uint32_t*>(c_sentence.data), c_sentence.length);
        return PyUnicode_FromKindAndData(PyUnicode_4BYTE_KIND, proc_str.data(), (Py_ssize_t)proc_str.size());
    }
    default: throw std::logic_error("Reached end of control flow in default_process_with_marks_impl");
    }
}

template <typename CharT>
RF_String default_process_with_marks_func_impl(RF_String sentence)
{
    CharT* str = static_cast<CharT*>(sentence.data);
    int64_t length = sentence.length;

    if (!sentence.release_context) {
        CharT* temp_str = (CharT*)malloc(std::max<int64_t>(length, 1) * sizeof(CharT));
        if (temp_str == NULL) {
            throw std::bad_alloc();
        }
        std::copy(str, str + length, temp_str);
        str = temp_str;
    }

    size_t expansions;
    length = default_process_with_marks(str, length, expansions);

    if (expansions != 0) {
        /* U+0130 is lowercased to two characters, so the string has to grow */
        const size_t new_size = (static_cast<size_t>(length) + expansions) * sizeof(CharT);
        CharT* new_str;
        if (sentence.release_context) {
            /* the buffer is owned by someone else, so it must be released by its release_context and not be
             * realloced */
            new_str = (CharT*)malloc(new_size);
            /* on failure the caller still owns the buffer and releases it, so do not release it here */
            if (new_str != NULL) {
                std::copy(str, str + length, new_str);
                sentence.release_context(sentence.context);
            }
        }
        else {
            /* str is a temporary copy */
            new_str = (CharT*)realloc(str, new_size);
            if (new_str == NULL) free(str);
        }
        if (new_str == NULL) throw std::bad_alloc();
        str = new_str;
        detail::expand_dotted_i(str, length, expansions);
        length += static_cast<int64_t>(expansions);
    }

    sentence.release_context = free;
    sentence.context = str;
    sentence.data = str;
    sentence.length = length;

    return sentence;
}

RF_String default_process_with_marks_func(RF_String sentence)
{
    switch (sentence.kind) {
#define X_ENUM(KIND, TYPE)                                                                                   \
    case KIND: return default_process_with_marks_func_impl<TYPE>(std::move(sentence));
        LIST_OF_CASES()
    default: throw std::logic_error("Reached end of control flow in default_process_with_marks_func");
#undef X_ENUM
    }
}

/* GIL free versions used through RF_Preprocessor::preprocess_raw. They receive a borrowed view
 * into a Python string, so the processing always happens on a copy. */
template <RF_String (*ProcessFunc)(RF_String)>
static inline bool preprocess_raw_impl(const RF_String* str, RF_String* out) noexcept
{
    try {
        RF_String view = *str;
        /* without a release_context the process functions work on a copy of the data */
        view.release_context = nullptr;
        view.context = nullptr;
        *out = ProcessFunc(view);
        return true;
    }
    catch (...) {
        return false;
    }
}

static inline bool default_process_raw(const RF_String* str, RF_String* out) noexcept
{
    return preprocess_raw_impl<default_process_func>(str, out);
}

static inline bool default_process_with_marks_raw(const RF_String* str, RF_String* out) noexcept
{
    return preprocess_raw_impl<default_process_with_marks_func>(str, out);
}
