#cython: freethreading_compatible = True

from cpp_common cimport (
    CreateProcessorContext,
    SetProcessorAttrs,
    conv_sequence,
)
from libcpp cimport bool

from rapidfuzz cimport RF_Preprocessor, RF_String

from array import array

from . import utils_py


cdef extern from "utils_cpp.hpp":
    object default_process_impl(object) except + nogil
    void validate_string(object py_str, const char* err) except +
    RF_String default_process_func(RF_String sentence) except +
    object default_process_with_marks_impl(object) except + nogil
    RF_String default_process_with_marks_func(RF_String sentence) except +
    bool default_process_raw(const RF_String*, RF_String*) noexcept nogil
    bool default_process_with_marks_raw(const RF_String*, RF_String*) noexcept nogil

def default_process(sentence):
    validate_string(sentence, "sentence must be a String")
    return default_process_impl(sentence)


cdef bool default_process_capi(sentence, RF_String* str_) except False:
    validate_string(sentence, "sentence must be a String")
    proc_str = conv_sequence(sentence)
    try:
        proc_str = default_process_func(proc_str)
    except:
        if proc_str.release_context:
            proc_str.release_context(proc_str.context)
        raise

    str_[0] = proc_str
    return True

cdef RF_Preprocessor DefaultProcessContext = CreateProcessorContext(default_process_capi, default_process_raw)
SetProcessorAttrs(default_process, utils_py.default_process, &DefaultProcessContext)


def default_process_with_marks(sentence):
    if not isinstance(sentence, str):
        raise TypeError("sentence must be a string")
    return default_process_with_marks_impl(sentence)


cdef bool default_process_with_marks_capi(sentence, RF_String* str_) except False:
    if not isinstance(sentence, str):
        raise TypeError("sentence must be a string")
    proc_str = conv_sequence(sentence)
    try:
        proc_str = default_process_with_marks_func(proc_str)
    except:
        if proc_str.release_context:
            proc_str.release_context(proc_str.context)
        raise

    str_[0] = proc_str
    return True

cdef RF_Preprocessor DefaultProcessWithMarksContext = CreateProcessorContext(default_process_with_marks_capi, default_process_with_marks_raw)
SetProcessorAttrs(default_process_with_marks, utils_py.default_process_with_marks, &DefaultProcessWithMarksContext)
