// Example of a custom RapidFuzz scorer using the C-API (rapidfuzz.h): the length of the common prefix of two
// strings relative to the longer one, as a score in [0, 100]. See docs/guides/custom_scorer.rst
#include <pybind11/pybind11.h>

#include <rapidfuzz.h>

#include <algorithm>
#include <memory>
#include <string>

namespace py = pybind11;

struct Options {
    bool ignore_case = false;
};

// parses the scorer_kwargs. Holds the GIL, but exceptions must not leave this function
static bool kwargs_init(RF_Kwargs* self, PyObject* kwargs)
{
    try {
        auto options = std::make_unique<Options>();
        for (auto item : py::reinterpret_borrow<py::dict>(kwargs)) {
            if (!item.first.equal(py::str("ignore_case")))
                throw py::type_error("Got unexpected keyword argument: " + std::string(py::repr(item.first)));
            options->ignore_case = item.second.cast<bool>();
        }

        self->context = options.release();
        self->release_context = [](void* context) {
            delete static_cast<Options*>(context);
        };
        return true;
    }
    catch (py::error_already_set& e) {
        e.restore();
        return false;
    }
    catch (py::builtin_exception& e) {
        e.set_error();
        return false;
    }
}

// strings have 8, 16, 32 or 64 bit characters
static uint64_t load(const RF_String& str, int64_t i)
{
    switch (str.kind) {
    case RF_UINT8: return static_cast<const uint8_t*>(str.data)[i];
    case RF_UINT16: return static_cast<const uint16_t*>(str.data)[i];
    case RF_UINT32: return static_cast<const uint32_t*>(str.data)[i];
    default: return static_cast<const uint64_t*>(str.data)[i];
    }
}

// runs without the GIL, so no Python objects. Failures are reported through `error`, this one can not fail
static bool uncached_scorer(const RF_String* s1, const RF_String* s2, const RF_Kwargs* kwargs,
                            double score_cutoff, double /*score_hint*/, double* result, RF_Error* /*error*/)
{
    bool ignore_case = static_cast<const Options*>(kwargs->context)->ignore_case;
    auto fold = [&](uint64_t c) {
        return ignore_case && c >= 'A' && c <= 'Z' ? c + 32 : c;
    };
    int64_t maximum = std::max(s1->length, s2->length);
    int64_t shortest = std::min(s1->length, s2->length);
    double score = 100.0;

    if (maximum) {
        int64_t prefix = 0;
        while (prefix < shortest && fold(load(*s1, prefix)) == fold(load(*s2, prefix)))
            ++prefix;
        score = 100.0 * static_cast<double>(prefix) / static_cast<double>(maximum);
    }

    *result = score >= score_cutoff ? score : 0.0;
    return true;
}

static RF_Scorer scorer = [] {
    RF_Scorer s{};
    s.version = SCORER_STRUCT_VERSION;
    s.kwargs_init = kwargs_init;
    s.scorer_flags.flags = RF_SCORER_FLAG_RESULT_F64 | RF_SCORER_FLAG_SYMMETRIC;
    s.scorer_flags.optimal_score.f64 = 100;
    s.scorer_flags.worst_score.f64 = 0;
    s.uncached_scorer_func.f64 = uncached_scorer;
    return s;
}();

PYBIND11_MODULE(prefix_scorer, m)
{
    using namespace pybind11::literals;
    m.attr("prefix_similarity") = py::module_::import("rapidfuzz.process").attr("make_native_scorer")(
        py::capsule(&scorer),
        "name"_a = "prefix_similarity",
        "doc"_a = "prefix_similarity(s1, s2, *, score_cutoff=None, ignore_case=False)\n\n"
                  "Length of the common prefix of s1 and s2 relative to the longer string, as a score\n"
                  "in [0, 100]. Scores lower than score_cutoff are reported as 0.");
}
