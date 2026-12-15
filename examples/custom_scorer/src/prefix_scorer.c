/*
 * Example: a custom scorer for RapidFuzz written in C against its C-API (rapidfuzz.h).
 *
 * The scorer is a "normalized prefix similarity": the length of the common prefix of two strings, divided by
 * the length of the longer string, scaled to [0, 100]. It supports one keyword argument, `ignore_case`.
 *
 * A scorer registered through the C-API is used by rapidfuzz.process.* without going through the Python
 * interpreter for every comparison: the query is converted once, and the comparisons run without the GIL and
 * can be spread over several threads (`workers=`).
 *
 * What a scorer has to provide (see RF_Scorer in rapidfuzz.h):
 *
 *   kwargs_init           parse the `scorer_kwargs` dict into a C structure (holds the GIL). Optional
 *   get_scorer_flags      describe the result type, best/worst score, ... (holds the GIL)
 *   scorer_func_init      build a scorer for one query, which is then compared to many choices
 *   uncached_scorer_func  compare two strings in one call
 *
 * Everything except kwargs_init and get_scorer_flags can run on threads without the GIL. These functions
 * therefore must not touch the Python C-API and report failures through RF_Error instead of raising. For the
 * same reason memory is managed with malloc/free and not PyMem_*, since destructors can run without the GIL.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <rapidfuzz.h>

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------------------------------------------------------------
 * Errors
 * ------------------------------------------------------------------------------------------------------- */

/* The only error our scorer can run into on a worker thread is running out of memory. RF_Error::raise_error
 * is called later by a thread which holds the GIL, and turns it into a Python exception. */
static void error_raise(const RF_Error* error)
{
    (void)error;
    PyErr_NoMemory();
}

static bool set_no_memory(RF_Error* error)
{
    error->dtor = NULL; /* optional, there is nothing to release */
    error->raise_error = error_raise;
    error->info = NULL;
    return false;
}

/* ---------------------------------------------------------------------------------------------------------
 * Keyword arguments
 * ------------------------------------------------------------------------------------------------------- */

typedef struct {
    bool ignore_case;
} Options;

static void kwargs_dtor(RF_Kwargs* self)
{
    free(self->context);
    self->context = NULL;
}

/* Called with the GIL held, with the `scorer_kwargs` passed to the process function. On failure a Python
 * exception has to be set. */
static bool kwargs_init(RF_Kwargs* self, PyObject* kwargs)
{
    Options* options = (Options*)calloc(1, sizeof(Options));
    if (!options) {
        PyErr_NoMemory();
        return false;
    }

    PyObject* key;
    PyObject* value;
    Py_ssize_t pos = 0;
    while (PyDict_Next(kwargs, &pos, &key, &value)) {
        if (PyUnicode_Check(key) && PyUnicode_CompareWithASCIIString(key, "ignore_case") == 0) {
            int truth = PyObject_IsTrue(value);
            if (truth < 0) {
                free(options);
                return false;
            }
            options->ignore_case = truth != 0;
        }
        else {
            PyErr_Format(PyExc_TypeError, "Got unexpected keyword argument: %R", key);
            free(options);
            return false;
        }
    }

    self->context = options;
    self->dtor = kwargs_dtor;
    return true;
}

/* ---------------------------------------------------------------------------------------------------------
 * The algorithm
 * ------------------------------------------------------------------------------------------------------- */

/* RF_String stores 8, 16, 32 or 64 bit characters. load() reads one of them as uint64_t. This keeps the
 * example short; a performance critical scorer could handle each character type in its own loop. */
static inline uint64_t load(const RF_String* str, int64_t i)
{
    switch (str->kind) {
    case RF_UINT8: return ((const uint8_t*)str->data)[i];
    case RF_UINT16: return ((const uint16_t*)str->data)[i];
    case RF_UINT32: return ((const uint32_t*)str->data)[i];
    case RF_UINT64:
    default: return ((const uint64_t*)str->data)[i];
    }
}

static size_t char_size(RF_StringType kind)
{
    switch (kind) {
    case RF_UINT8: return 1;
    case RF_UINT16: return 2;
    case RF_UINT32: return 4;
    case RF_UINT64:
    default: return 8;
    }
}

/* ASCII only case folding, to keep the example short */
static inline uint64_t fold(uint64_t c, bool ignore_case)
{
    return (ignore_case && c >= 'A' && c <= 'Z') ? c + ('a' - 'A') : c;
}

static double prefix_similarity(const RF_String* s1, const RF_String* s2, bool ignore_case,
                                double score_cutoff)
{
    int64_t maximum = s1->length > s2->length ? s1->length : s2->length;
    if (maximum == 0) return 100.0;

    int64_t shortest = s1->length < s2->length ? s1->length : s2->length;
    int64_t prefix = 0;
    while (prefix < shortest && fold(load(s1, prefix), ignore_case) == fold(load(s2, prefix), ignore_case))
        ++prefix;

    double score = 100.0 * (double)prefix / (double)maximum;
    /* by convention scores below score_cutoff are reported as the worst score */
    return score >= score_cutoff ? score : 0.0;
}

/* ---------------------------------------------------------------------------------------------------------
 * Scorer: cached version. The query is preprocessed once and compared with many choices.
 * ------------------------------------------------------------------------------------------------------- */

typedef struct {
    /* the RF_String passed to scorer_func_init is only valid during that call, so the query is copied */
    RF_String query;
    bool ignore_case;
} CachedScorer;

static void scorer_func_dtor(RF_ScorerFunc* self)
{
    CachedScorer* cached = (CachedScorer*)self->context;
    free(cached->query.data);
    free(cached);
    self->context = NULL;
}

static bool scorer_func_call(const RF_ScorerFunc* self, const RF_String* str, int64_t str_count,
                             double score_cutoff, double score_hint, double* result, RF_Error* error)
{
    /* RF_SCORER_FLAG_MULTI_STRING_CALL is not set, so str_count is always 1 */
    (void)str_count;
    (void)score_hint;
    (void)error;
    const CachedScorer* cached = (const CachedScorer*)self->context;
    *result = prefix_similarity(&cached->query, str, cached->ignore_case, score_cutoff);
    return true;
}

static bool scorer_func_init(RF_ScorerFunc* self, const RF_Kwargs* kwargs, int64_t str_count,
                             const RF_String* strings, RF_Error* error)
{
    /* RF_SCORER_FLAG_MULTI_STRING_INIT is not set, so str_count is always 1 */
    (void)str_count;
    const Options* options = (const Options*)kwargs->context;

    CachedScorer* cached = (CachedScorer*)calloc(1, sizeof(CachedScorer));
    if (!cached) return set_no_memory(error);

    size_t bytes = (size_t)strings[0].length * char_size(strings[0].kind);
    void* data = malloc(bytes ? bytes : 1);
    if (!data) {
        free(cached);
        return set_no_memory(error);
    }
    memcpy(data, strings[0].data, bytes);

    cached->query.kind = strings[0].kind;
    cached->query.data = data;
    cached->query.length = strings[0].length;
    cached->ignore_case = options->ignore_case;

    self->context = cached;
    self->dtor = scorer_func_dtor;
    self->call.f64 = scorer_func_call;
    return true;
}

/* ---------------------------------------------------------------------------------------------------------
 * Scorer: uncached version, used for a single comparison e.g. by process.cpdist and the Python level call
 * ------------------------------------------------------------------------------------------------------- */

static bool uncached_scorer_call(const RF_String* str1, const RF_String* str2, const RF_Kwargs* kwargs,
                                 double score_cutoff, double score_hint, double* result, RF_Error* error)
{
    (void)score_hint;
    (void)error;
    const Options* options = (const Options*)kwargs->context;
    *result = prefix_similarity(str1, str2, options->ignore_case, score_cutoff);
    return true;
}

/* ---------------------------------------------------------------------------------------------------------
 * Scorer flags
 * ------------------------------------------------------------------------------------------------------- */

static bool get_scorer_flags(const RF_Kwargs* kwargs, RF_ScorerFlags* flags)
{
    /* our flags don't depend on kwargs but e.g. the worst score could depend on weights */
    (void)kwargs;
    flags->flags = RF_SCORER_FLAG_RESULT_F64 | RF_SCORER_FLAG_SYMMETRIC;
    flags->optimal_score.f64 = 100;
    flags->worst_score.f64 = 0;
    flags->multi_string_max_len = 0;
    flags->multi_string_batch_size = 0;
    return true;
}

/* The scorer description has to outlive every user of the capsule, so it has static storage duration */
static RF_Scorer prefix_scorer = {
    .version = SCORER_STRUCT_VERSION,
    .kwargs_init = kwargs_init,
    .get_scorer_flags = get_scorer_flags,
    .scorer_func_init = scorer_func_init,
    .uncached_scorer_func = {.call = {.f64 = uncached_scorer_call}},
};

/* ---------------------------------------------------------------------------------------------------------
 * Python module
 * ------------------------------------------------------------------------------------------------------- */

/* Convert a Python str to a (borrowed) RF_String. Strings in rapidfuzz are plain views on memory. A real
 * scorer would likely also accept bytes and sequences of hashables, see rapidfuzz.process for details. */
static bool to_rf_string(PyObject* obj, RF_String* out)
{
    if (!PyUnicode_Check(obj)) {
        PyErr_Format(PyExc_TypeError, "expected str, got %.200s", Py_TYPE(obj)->tp_name);
        return false;
    }

    switch (PyUnicode_KIND(obj)) {
    case PyUnicode_1BYTE_KIND: out->kind = RF_UINT8; break;
    case PyUnicode_2BYTE_KIND: out->kind = RF_UINT16; break;
    default: out->kind = RF_UINT32; break;
    }
    out->dtor = NULL;
    out->data = PyUnicode_DATA(obj);
    out->length = PyUnicode_GET_LENGTH(obj);
    out->context = NULL;
    return true;
}

/* ---------------------------------------------------------------------------------------------------------
 * The scorer object
 *
 * rapidfuzz.process recognizes a scorer by attributes of the callable it is given:
 *
 *   _RF_Scorer          capsule holding a pointer to the RF_Scorer struct. The capsule has to be unnamed
 *                       (NULL): rapidfuzz looks it up without a name
 *   _RF_OriginalScorer  refers to the scorer itself. It marks that the scorer was not wrapped afterwards
 *                       (e.g. by functools.partial), since a wrapper would no longer match the C-API
 *
 * A function defined in C can not have attributes, so the scorer is an instance of a small callable type.
 * ------------------------------------------------------------------------------------------------------- */

typedef struct {
    PyObject_HEAD PyObject* capsule; /* does not own the RF_Scorer, which is static */
} ScorerObject;

static void scorer_dealloc(PyObject* self)
{
    PyTypeObject* type = Py_TYPE(self);
    Py_XDECREF(((ScorerObject*)self)->capsule);
    type->tp_free(self);
    Py_DECREF(type); /* instances of heap types own a reference to their type */
}

/* prefix_similarity(s1, s2, *, score_cutoff=None, ignore_case=False) -> float
 * The processor of rapidfuzz.process is applied by the process functions, so it is not needed here. */
static PyObject* scorer_call(PyObject* self, PyObject* args, PyObject* kwargs)
{
    (void)self;
    static char* kwlist[] = {"s1", "s2", "score_cutoff", "ignore_case", NULL};
    PyObject *s1, *s2;
    PyObject* score_cutoff_obj = Py_None;
    int ignore_case = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|$Op:prefix_similarity", kwlist, &s1, &s2,
                                     &score_cutoff_obj, &ignore_case))
        return NULL;

    double score_cutoff = 0.0;
    if (score_cutoff_obj != Py_None) {
        score_cutoff = PyFloat_AsDouble(score_cutoff_obj);
        if (score_cutoff == -1.0 && PyErr_Occurred()) return NULL;
    }

    RF_String str1, str2;
    if (!to_rf_string(s1, &str1) || !to_rf_string(s2, &str2)) return NULL;

    Options options = {ignore_case != 0};
    RF_Kwargs kwargs_c = {NULL, &options};

    double result;
    RF_Error error;
    if (!prefix_scorer.uncached_scorer_func.call.f64(&str1, &str2, &kwargs_c, score_cutoff, score_cutoff,
                                                     &result, &error))
    {
        error.raise_error(&error);
        if (error.dtor) error.dtor(&error);
        return NULL;
    }
    return PyFloat_FromDouble(result);
}

static PyObject* scorer_get_capsule(PyObject* self, void* closure)
{
    (void)closure;
    return Py_NewRef(((ScorerObject*)self)->capsule);
}

static PyObject* scorer_get_self(PyObject* self, void* closure)
{
    (void)closure;
    return Py_NewRef(self);
}

static PyObject* scorer_get_name(PyObject* self, void* closure)
{
    (void)self;
    (void)closure;
    return PyUnicode_FromString("prefix_similarity");
}

static PyGetSetDef scorer_getset[] = {
    {"_RF_Scorer", scorer_get_capsule, NULL, NULL, NULL},
    {"_RF_OriginalScorer", scorer_get_self, NULL, NULL, NULL},
    {"__name__", scorer_get_name, NULL, NULL, NULL},
    {"__qualname__", scorer_get_name, NULL, NULL, NULL},
    {NULL, NULL, NULL, NULL, NULL},
};

static PyType_Slot scorer_type_slots[] = {
    {Py_tp_doc, (void*)"prefix_similarity(s1, s2, *, score_cutoff=None, ignore_case=False)\n--\n\n"
                       "Length of the common prefix of s1 and s2 relative to the longer string, as a score\n"
                       "in [0, 100]. Scores lower than score_cutoff are reported as 0."},
    {Py_tp_dealloc, (void*)scorer_dealloc},
    {Py_tp_call, (void*)scorer_call},
    {Py_tp_getset, (void*)scorer_getset},
    {0, NULL},
};

static PyType_Spec scorer_type_spec = {
    "prefix_scorer.PrefixScorer",
    sizeof(ScorerObject),
    0,
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    scorer_type_slots,
};

static int module_exec(PyObject* module)
{
    PyObject* type = PyType_FromSpec(&scorer_type_spec);
    if (!type) return -1;

    ScorerObject* scorer = PyObject_New(ScorerObject, (PyTypeObject*)type);
    Py_DECREF(type); /* the instance owns a reference now */
    if (!scorer) return -1;

    scorer->capsule = PyCapsule_New(&prefix_scorer, NULL, NULL);
    if (!scorer->capsule) {
        Py_DECREF(scorer);
        return -1;
    }

    int status = PyModule_AddObjectRef(module, "prefix_similarity", (PyObject*)scorer);
    Py_DECREF(scorer);
    return status;
}

static PyModuleDef_Slot slots[] = {
    {Py_mod_exec, (void*)module_exec},
#ifdef Py_mod_multiple_interpreters
    {Py_mod_multiple_interpreters, Py_MOD_PER_INTERPRETER_GIL_SUPPORTED},
#endif
#ifdef Py_GIL_DISABLED
    /* the module has no global mutable state */
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#endif
    {0, NULL},
};

static PyModuleDef module_def = {
    PyModuleDef_HEAD_INIT, "prefix_scorer", NULL, 0, NULL, slots, NULL, NULL, NULL,
};

PyMODINIT_FUNC PyInit_prefix_scorer(void)
{
    return PyModuleDef_Init(&module_def);
}
