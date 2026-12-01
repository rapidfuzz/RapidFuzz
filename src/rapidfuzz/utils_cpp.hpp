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
    auto proc_str = default_process_copy(static_cast<CharT*>(sentence.data), sentence.length);
    size_t alloc_size = std::max(proc_str.size(), static_cast<size_t>(1)) * sizeof(CharT);
    CharT* str = static_cast<CharT*>(malloc(alloc_size));
    if (str == NULL) {
        if (sentence.dtor) sentence.dtor(&sentence);
        throw std::bad_alloc();
    }

    std::copy(proc_str.begin(), proc_str.end(), str);
    if (sentence.dtor) sentence.dtor(&sentence);

    sentence.dtor = default_string_deinit;
    sentence.data = str;
    sentence.kind = sentence.kind;
    sentence.length = static_cast<int64_t>(proc_str.size());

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
