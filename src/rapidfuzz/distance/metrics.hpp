#pragma once
#include "cpp_common.hpp"
#include <algorithm>
#include <cmath>

/* Levenshtein */
static inline size_t levenshtein_distance_func(const RF_String& str1, const RF_String& str2, size_t insertion,
                                               size_t deletion, size_t substitution, size_t score_cutoff,
                                               size_t score_hint)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::levenshtein_distance(s1, s2, {insertion, deletion, substitution}, score_cutoff,
                                        score_hint);
    });
}

#ifdef RAPIDFUZZ_MULTI_SCORERS
/* weights supported by rf::experimental::MultiLevenshteinShort */
static inline bool LevenshteinMultiWeightSupport(const rf::LevenshteinWeightTable& weights)
{
    bool uniform = weights.insert_cost == weights.delete_cost && weights.insert_cost == weights.replace_cost;
    bool no_replace = weights.replace_cost >= weights.insert_cost + weights.delete_cost;
    return uniform || no_replace;
}

/* weights supported by rf::experimental::MultiLevenshteinLong/SmallBand */
static inline bool LevenshteinMultiLongWeightSupport(const rf::LevenshteinWeightTable& weights)
{
    return weights.insert_cost == weights.delete_cost && weights.insert_cost == weights.replace_cost;
}

static constexpr int64_t levenshtein_band_max_cutoff[3] = {3, 7, 15};
static constexpr int64_t levenshtein_band_min_len[3] = {8, 16, 32};

static inline int levenshtein_band_tier(const rf::LevenshteinWeightTable& weights, size_t score_cutoff)
{
    size_t cost = weights.insert_cost;
    if (!LevenshteinMultiLongWeightSupport(weights) || cost == 0 ||
        cost > static_cast<size_t>(INT64_MAX / 15))
        return -1;

    for (int i = 0; i < 3; ++i)
        if (score_cutoff <= static_cast<size_t>(levenshtein_band_max_cutoff[i]) * cost) return i;
    return -1;
}

enum LevenshteinScoreKind {
    LEVENSHTEIN_DISTANCE,
    LEVENSHTEIN_SIMILARITY,
    LEVENSHTEIN_NORMALIZED_DISTANCE,
    LEVENSHTEIN_NORMALIZED_SIMILARITY
};

static inline size_t levenshtein_normalized_distance_bound(double score_cutoff, size_t maximum)
{
    if (score_cutoff < 0.0) return 0;
    if (score_cutoff >= 1.0) return maximum;
    return std::min(maximum, static_cast<size_t>(score_cutoff * static_cast<double>(maximum)) + 1);
}

static inline size_t levenshtein_normalized_similarity_bound(double score_cutoff, size_t maximum)
{
    if (score_cutoff <= 0.0) return maximum;
    if (score_cutoff > 1.0) return 0;
    return std::min(maximum, static_cast<size_t>((1.0 - score_cutoff) * static_cast<double>(maximum)) + 1);
}

template <int Kind>
static inline size_t levenshtein_hint_dist_cutoff(const rf::LevenshteinWeightTable& weights,
                                                  int64_t longest_len, const RF_InitHints* hints)
{
    if constexpr (Kind == LEVENSHTEIN_DISTANCE) {
        return hints->score_cutoff.sizet;
    }
    else {
        if (hints->longest_other < 0 || longest_len < 0) return SIZE_MAX;
        /* the small band implementations only support uniform weights, which is checked by the tier */
        size_t maximum =
            std::max(static_cast<size_t>(longest_len), static_cast<size_t>(hints->longest_other)) *
            weights.insert_cost;
        if constexpr (Kind == LEVENSHTEIN_SIMILARITY) {
            size_t cutoff = hints->score_cutoff.sizet;
            return (maximum > cutoff) ? maximum - cutoff : 0;
        }
        else {
            double cutoff = hints->score_cutoff.f64;
            if (std::isnan(cutoff)) return SIZE_MAX;
            if constexpr (Kind == LEVENSHTEIN_NORMALIZED_DISTANCE)
                return levenshtein_normalized_distance_bound(cutoff, maximum);
            else
                return levenshtein_normalized_similarity_bound(cutoff, maximum);
        }
    }
}

template <int Kind>
static inline int64_t LevenshteinMultiCount(const RF_Kwargs* kwargs, int64_t count, int64_t longest_len,
                                            const RF_InitHints* hints)
{
    const rf::LevenshteinWeightTable& weights = *static_cast<rf::LevenshteinWeightTable*>(kwargs->context);
    int tier =
        levenshtein_band_tier(weights, levenshtein_hint_dist_cutoff<Kind>(weights, longest_len, hints));
    if (tier >= 0 && longest_len > levenshtein_band_min_len[tier])
        return multi_count_full_groups(count, levenshtein_band_min_len[tier]);

    return multi_count_long(kwargs, count, longest_len, hints);
}

template <int Kind>
static inline void LevenshteinSetBandFlagsKind(const RF_Kwargs*, RF_ScorerFlags* scorer_flags)
{
    scorer_flags->multi_string.multi_count = LevenshteinMultiCount<Kind>;
}

template <int Kind>
static inline int levenshtein_init_tier(const rf::LevenshteinWeightTable& weights, int64_t str_count,
                                        const RF_String* str, const RF_InitHints* hints)
{
    int64_t longest_len = multi_string_longest_len(str_count, str);
    int tier =
        levenshtein_band_tier(weights, levenshtein_hint_dist_cutoff<Kind>(weights, longest_len, hints));
    if (tier < 0) return -1;

    int64_t shortest_len = std::min_element(str, str + str_count, [](const RF_String& a, const RF_String& b) {
                               return a.length < b.length;
                           })->length;
    return (shortest_len > levenshtein_band_min_len[tier]) ? tier : -1;
}

template <typename F>
static inline bool levenshtein_band_dispatch(int tier, F&& f)
{
    switch (tier) {
    case 0: return f(std::integral_constant<int, 3>{});
    case 1: return f(std::integral_constant<int, 7>{});
    default: return f(std::integral_constant<int, 15>{});
    }
}

static inline void LevenshteinSetBandFlags(const RF_Kwargs* kwargs, RF_ScorerFlags* scorer_flags)
{
    LevenshteinSetBandFlagsKind<LEVENSHTEIN_DISTANCE>(kwargs, scorer_flags);
}
static inline void LevenshteinSetBandFlagsSimilarity(const RF_Kwargs* kwargs, RF_ScorerFlags* scorer_flags)
{
    LevenshteinSetBandFlagsKind<LEVENSHTEIN_SIMILARITY>(kwargs, scorer_flags);
}
static inline void LevenshteinSetBandFlagsNormalizedDistance(const RF_Kwargs* kwargs,
                                                             RF_ScorerFlags* scorer_flags)
{
    LevenshteinSetBandFlagsKind<LEVENSHTEIN_NORMALIZED_DISTANCE>(kwargs, scorer_flags);
}
static inline void LevenshteinSetBandFlagsNormalizedSimilarity(const RF_Kwargs* kwargs,
                                                               RF_ScorerFlags* scorer_flags)
{
    LevenshteinSetBandFlagsKind<LEVENSHTEIN_NORMALIZED_SIMILARITY>(kwargs, scorer_flags);
}
#else
static inline void LevenshteinSetBandFlags(const RF_Kwargs*, RF_ScorerFlags*)
{}
static inline void LevenshteinSetBandFlagsSimilarity(const RF_Kwargs*, RF_ScorerFlags*)
{}
static inline void LevenshteinSetBandFlagsNormalizedDistance(const RF_Kwargs*, RF_ScorerFlags*)
{}
static inline void LevenshteinSetBandFlagsNormalizedSimilarity(const RF_Kwargs*, RF_ScorerFlags*)
{}
#endif

static inline bool LevenshteinDistanceInit(RF_ScorerFunc* self, const RF_Kwargs* kwargs, int64_t str_count,
                                           const RF_String* str, [[maybe_unused]] const RF_InitHints* hints,
                                           RF_Error* error)
{
    rf::LevenshteinWeightTable weights = *static_cast<rf::LevenshteinWeightTable*>(kwargs->context);

#ifdef RAPIDFUZZ_MULTI_SCORERS
    if (LevenshteinMultiWeightSupport(weights)) {
        if (str_count != 1) {
            int tier = levenshtein_init_tier<LEVENSHTEIN_DISTANCE>(weights, str_count, str, hints);
            if (tier >= 0)
                return levenshtein_band_dispatch(tier, [&](auto band) {
                    return multi_long_distance_init<
                        rf::experimental::MultiLevenshteinSmallBand<decltype(band)::value>, size_t>(
                        self, error, str_count, str, weights);
                });

            if (LevenshteinMultiLongWeightSupport(weights) &&
                multi_string_longest_len(str_count, str) > multi_string_max_len)
                return multi_long_distance_init<rf::experimental::MultiLevenshteinLong, size_t>(
                    self, error, str_count, str, weights);

            return multi_distance_init<rf::experimental::MultiLevenshteinShort, size_t>(
                self, error, str_count, str, weights);
        }
    }
#endif

    return distance_init<rf::CachedLevenshtein, size_t>(self, error, str_count, str, weights);
}
static inline RF_UncachedScorerFunc UncachedLevenshteinDistanceFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.sizet = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs* kwargs,
                      size_t score_cutoff, size_t score_hint, size_t* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            rf::LevenshteinWeightTable weights = *static_cast<rf::LevenshteinWeightTable*>(kwargs->context);
            *result = levenshtein_distance_func(*str1, *str2, weights.insert_cost, weights.delete_cost,
                                                weights.replace_cost, score_cutoff, score_hint);
        });
    };
    return scorer;
}
static inline bool LevenshteinMultiStringSupport(const RF_Kwargs* kwargs)
{
    [[maybe_unused]] rf::LevenshteinWeightTable weights =
        *static_cast<rf::LevenshteinWeightTable*>(kwargs->context);

#ifdef RAPIDFUZZ_MULTI_SCORERS
    if (LevenshteinMultiWeightSupport(weights)) return true;
#endif
    return false;
}

static inline bool LevenshteinMultiStringLongSupport(const RF_Kwargs* kwargs)
{
    [[maybe_unused]] rf::LevenshteinWeightTable weights =
        *static_cast<rf::LevenshteinWeightTable*>(kwargs->context);

#ifdef RAPIDFUZZ_MULTI_SCORERS
    if (LevenshteinMultiLongWeightSupport(weights)) return true;
#endif
    return false;
}

static inline double levenshtein_normalized_distance_func(const RF_String& str1, const RF_String& str2,
                                                          size_t insertion, size_t deletion,
                                                          size_t substitution, double score_cutoff,
                                                          double score_hint)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::levenshtein_normalized_distance(s1, s2, {insertion, deletion, substitution}, score_cutoff,
                                                   score_hint);
    });
}
static inline bool LevenshteinNormalizedDistanceInit(RF_ScorerFunc* self, const RF_Kwargs* kwargs,
                                                     int64_t str_count, const RF_String* str,
                                                     [[maybe_unused]] const RF_InitHints* hints,
                                                     RF_Error* error)
{
    rf::LevenshteinWeightTable weights = *static_cast<rf::LevenshteinWeightTable*>(kwargs->context);

#ifdef RAPIDFUZZ_MULTI_SCORERS
    if (LevenshteinMultiWeightSupport(weights)) {
        if (str_count != 1) {
            int tier = levenshtein_init_tier<LEVENSHTEIN_NORMALIZED_DISTANCE>(weights, str_count, str, hints);
            if (tier >= 0)
                return levenshtein_band_dispatch(tier, [&](auto band) {
                    return multi_long_normalized_distance_init<
                        rf::experimental::MultiLevenshteinSmallBand<decltype(band)::value>, double>(
                        self, error, str_count, str, weights);
                });

            if (LevenshteinMultiLongWeightSupport(weights) &&
                multi_string_longest_len(str_count, str) > multi_string_max_len)
                return multi_long_normalized_distance_init<rf::experimental::MultiLevenshteinLong, double>(
                    self, error, str_count, str, weights);

            return multi_normalized_distance_init<rf::experimental::MultiLevenshteinShort, double>(
                self, error, str_count, str, weights);
        }
    }
#endif

    return normalized_distance_init<rf::CachedLevenshtein, double>(self, error, str_count, str, weights);
}
static inline RF_UncachedScorerFunc UncachedLevenshteinNormalizedDistanceFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.f64 = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs* kwargs,
                    double score_cutoff, double score_hint, double* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            rf::LevenshteinWeightTable weights = *static_cast<rf::LevenshteinWeightTable*>(kwargs->context);
            *result =
                levenshtein_normalized_distance_func(*str1, *str2, weights.insert_cost, weights.delete_cost,
                                                     weights.replace_cost, score_cutoff, score_hint);
        });
    };
    return scorer;
}

static inline size_t levenshtein_similarity_func(const RF_String& str1, const RF_String& str2,
                                                 size_t insertion, size_t deletion, size_t substitution,
                                                 size_t score_cutoff, size_t score_hint)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::levenshtein_similarity(s1, s2, {insertion, deletion, substitution}, score_cutoff,
                                          score_hint);
    });
}

static inline bool LevenshteinSimilarityInit(RF_ScorerFunc* self, const RF_Kwargs* kwargs, int64_t str_count,
                                             const RF_String* str, [[maybe_unused]] const RF_InitHints* hints,
                                             RF_Error* error)
{
    rf::LevenshteinWeightTable weights = *static_cast<rf::LevenshteinWeightTable*>(kwargs->context);

#ifdef RAPIDFUZZ_MULTI_SCORERS
    if (LevenshteinMultiWeightSupport(weights)) {
        if (str_count != 1) {
            int tier = levenshtein_init_tier<LEVENSHTEIN_SIMILARITY>(weights, str_count, str, hints);
            if (tier >= 0)
                return levenshtein_band_dispatch(tier, [&](auto band) {
                    return multi_long_similarity_init<
                        rf::experimental::MultiLevenshteinSmallBand<decltype(band)::value>, size_t>(
                        self, error, str_count, str, weights);
                });

            if (LevenshteinMultiLongWeightSupport(weights) &&
                multi_string_longest_len(str_count, str) > multi_string_max_len)
                return multi_long_similarity_init<rf::experimental::MultiLevenshteinLong, size_t>(
                    self, error, str_count, str, weights);

            return multi_similarity_init<rf::experimental::MultiLevenshteinShort, size_t>(
                self, error, str_count, str, weights);
        }
    }
#endif

    return similarity_init<rf::CachedLevenshtein, size_t>(self, error, str_count, str, weights);
}

static inline RF_UncachedScorerFunc UncachedLevenshteinSimilarityFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.sizet = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs* kwargs,
                      size_t score_cutoff, size_t score_hint, size_t* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            rf::LevenshteinWeightTable weights = *static_cast<rf::LevenshteinWeightTable*>(kwargs->context);
            *result = levenshtein_similarity_func(*str1, *str2, weights.insert_cost, weights.delete_cost,
                                                  weights.replace_cost, score_cutoff, score_hint);
        });
    };
    return scorer;
}

static inline double levenshtein_normalized_similarity_func(const RF_String& str1, const RF_String& str2,
                                                            size_t insertion, size_t deletion,
                                                            size_t substitution, double score_cutoff,
                                                            double score_hint)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::levenshtein_normalized_similarity(s1, s2, {insertion, deletion, substitution},
                                                     score_cutoff, score_hint);
    });
}
static inline bool LevenshteinNormalizedSimilarityInit(RF_ScorerFunc* self, const RF_Kwargs* kwargs,
                                                       int64_t str_count, const RF_String* str,
                                                       [[maybe_unused]] const RF_InitHints* hints,
                                                       RF_Error* error)
{
    rf::LevenshteinWeightTable weights = *static_cast<rf::LevenshteinWeightTable*>(kwargs->context);

#ifdef RAPIDFUZZ_MULTI_SCORERS
    if (LevenshteinMultiWeightSupport(weights)) {
        if (str_count != 1) {
            int tier =
                levenshtein_init_tier<LEVENSHTEIN_NORMALIZED_SIMILARITY>(weights, str_count, str, hints);
            if (tier >= 0)
                return levenshtein_band_dispatch(tier, [&](auto band) {
                    return multi_long_normalized_similarity_init<
                        rf::experimental::MultiLevenshteinSmallBand<decltype(band)::value>, double>(
                        self, error, str_count, str, weights);
                });

            if (LevenshteinMultiLongWeightSupport(weights) &&
                multi_string_longest_len(str_count, str) > multi_string_max_len)
                return multi_long_normalized_similarity_init<rf::experimental::MultiLevenshteinLong, double>(
                    self, error, str_count, str, weights);

            return multi_normalized_similarity_init<rf::experimental::MultiLevenshteinShort, double>(
                self, error, str_count, str, weights);
        }
    }
#endif

    return normalized_similarity_init<rf::CachedLevenshtein, double>(self, error, str_count, str, weights);
}
static inline RF_UncachedScorerFunc UncachedLevenshteinNormalizedSimilarityFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.f64 = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs* kwargs,
                    double score_cutoff, double score_hint, double* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            rf::LevenshteinWeightTable weights = *static_cast<rf::LevenshteinWeightTable*>(kwargs->context);
            *result =
                levenshtein_normalized_similarity_func(*str1, *str2, weights.insert_cost, weights.delete_cost,
                                                       weights.replace_cost, score_cutoff, score_hint);
        });
    };
    return scorer;
}

/* Damerau Levenshtein */
static inline size_t damerau_levenshtein_distance_func(const RF_String& str1, const RF_String& str2,
                                                       size_t score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::damerau_levenshtein_distance(s1, s2, score_cutoff);
    });
}

static inline RF_UncachedScorerFunc UncachedDamerauLevenshteinDistanceFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.sizet = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs*, size_t score_cutoff,
                      size_t, size_t* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            *result = damerau_levenshtein_distance_func(*str1, *str2, score_cutoff);
        });
    };
    return scorer;
}

static inline bool DamerauLevenshteinDistanceInit(RF_ScorerFunc* self, const RF_Kwargs*, int64_t str_count,
                                                  const RF_String* str, const RF_InitHints*, RF_Error* error)
{
#ifdef RAPIDFUZZ_MULTI_SCORERS
    if (str_count != 1) {
        if (multi_string_longest_len(str_count, str) > multi_string_max_len)
            return multi_long_distance_init<rf::experimental::MultiDamerauLevenshteinLong, size_t>(
                self, error, str_count, str);
        return multi_distance_init<rf::experimental::MultiDamerauLevenshteinShort, size_t>(self, error,
                                                                                           str_count, str);
    }
#endif

    return distance_init<rf::CachedDamerauLevenshtein, size_t>(self, error, str_count, str);
}

static inline bool DamerauLevenshteinMultiStringSupport(const RF_Kwargs*)
{
#ifdef RAPIDFUZZ_MULTI_SCORERS
    return true;
#else
    return false;
#endif
}

static inline bool DamerauLevenshteinMultiStringLongSupport(const RF_Kwargs*)
{
#ifdef RAPIDFUZZ_MULTI_SCORERS
    return true;
#else
    return false;
#endif
}

static inline double damerau_levenshtein_normalized_distance_func(const RF_String& str1,
                                                                  const RF_String& str2, double score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::damerau_levenshtein_normalized_distance(s1, s2, score_cutoff);
    });
}
static inline bool DamerauLevenshteinNormalizedDistanceInit(RF_ScorerFunc* self, const RF_Kwargs*,
                                                            int64_t str_count, const RF_String* str,
                                                            const RF_InitHints*, RF_Error* error)
{
#ifdef RAPIDFUZZ_MULTI_SCORERS
    if (str_count != 1) {
        if (multi_string_longest_len(str_count, str) > multi_string_max_len)
            return multi_long_normalized_distance_init<rf::experimental::MultiDamerauLevenshteinLong, double>(
                self, error, str_count, str);
        return multi_normalized_distance_init<rf::experimental::MultiDamerauLevenshteinShort, double>(
            self, error, str_count, str);
    }
#endif

    return normalized_distance_init<rf::CachedDamerauLevenshtein, double>(self, error, str_count, str);
}
static inline RF_UncachedScorerFunc UncachedDamerauLevenshteinNormalizedDistanceFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.f64 = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs*, double score_cutoff,
                    double, double* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            *result = damerau_levenshtein_normalized_distance_func(*str1, *str2, score_cutoff);
        });
    };
    return scorer;
}

static inline size_t damerau_levenshtein_similarity_func(const RF_String& str1, const RF_String& str2,
                                                         size_t score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::damerau_levenshtein_similarity(s1, s2, score_cutoff);
    });
}

static inline bool DamerauLevenshteinSimilarityInit(RF_ScorerFunc* self, const RF_Kwargs*, int64_t str_count,
                                                    const RF_String* str, const RF_InitHints*,
                                                    RF_Error* error)
{
#ifdef RAPIDFUZZ_MULTI_SCORERS
    if (str_count != 1) {
        if (multi_string_longest_len(str_count, str) > multi_string_max_len)
            return multi_long_similarity_init<rf::experimental::MultiDamerauLevenshteinLong, size_t>(
                self, error, str_count, str);
        return multi_similarity_init<rf::experimental::MultiDamerauLevenshteinShort, size_t>(self, error,
                                                                                             str_count, str);
    }
#endif

    return similarity_init<rf::CachedDamerauLevenshtein, size_t>(self, error, str_count, str);
}

static inline RF_UncachedScorerFunc UncachedDamerauLevenshteinSimilarityFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.sizet = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs*, size_t score_cutoff,
                      size_t, size_t* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            *result = damerau_levenshtein_similarity_func(*str1, *str2, score_cutoff);
        });
    };
    return scorer;
}

static inline double damerau_levenshtein_normalized_similarity_func(const RF_String& str1,
                                                                    const RF_String& str2,
                                                                    double score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::damerau_levenshtein_normalized_similarity(s1, s2, score_cutoff);
    });
}
static inline bool DamerauLevenshteinNormalizedSimilarityInit(RF_ScorerFunc* self, const RF_Kwargs*,
                                                              int64_t str_count, const RF_String* str,
                                                              const RF_InitHints*, RF_Error* error)
{
#ifdef RAPIDFUZZ_MULTI_SCORERS
    if (str_count != 1) {
        if (multi_string_longest_len(str_count, str) > multi_string_max_len)
            return multi_long_normalized_similarity_init<rf::experimental::MultiDamerauLevenshteinLong,
                                                         double>(self, error, str_count, str);
        return multi_normalized_similarity_init<rf::experimental::MultiDamerauLevenshteinShort, double>(
            self, error, str_count, str);
    }
#endif

    return normalized_similarity_init<rf::CachedDamerauLevenshtein, double>(self, error, str_count, str);
}

static inline RF_UncachedScorerFunc UncachedDamerauLevenshteinNormalizedSimilarityFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.f64 = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs*, double score_cutoff,
                    double, double* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            *result = damerau_levenshtein_normalized_similarity_func(*str1, *str2, score_cutoff);
        });
    };
    return scorer;
}

/* Hamming */
static inline size_t hamming_distance_func(const RF_String& str1, const RF_String& str2, bool pad,
                                           size_t score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::hamming_distance(s1, s2, pad, score_cutoff);
    });
}
static inline bool HammingDistanceInit(RF_ScorerFunc* self, const RF_Kwargs* kwargs, int64_t str_count,
                                       const RF_String* str, const RF_InitHints*, RF_Error* error)
{
    bool pad = *static_cast<bool*>(kwargs->context);

    return distance_init<rf::CachedHamming, size_t>(self, error, str_count, str, pad);
}

static inline RF_UncachedScorerFunc UncachedHammingDistanceFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.sizet = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs* kwargs,
                      size_t score_cutoff, size_t, size_t* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            bool pad = *static_cast<bool*>(kwargs->context);
            *result = hamming_distance_func(*str1, *str2, pad, score_cutoff);
        });
    };
    return scorer;
}

static inline double hamming_normalized_distance_func(const RF_String& str1, const RF_String& str2, bool pad,
                                                      double score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::hamming_normalized_distance(s1, s2, pad, score_cutoff);
    });
}
static inline bool HammingNormalizedDistanceInit(RF_ScorerFunc* self, const RF_Kwargs* kwargs,
                                                 int64_t str_count, const RF_String* str, const RF_InitHints*,
                                                 RF_Error* error)
{
    bool pad = *static_cast<bool*>(kwargs->context);

    return normalized_distance_init<rf::CachedHamming, double>(self, error, str_count, str, pad);
}

static inline RF_UncachedScorerFunc UncachedHammingNormalizedDistanceFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.f64 = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs* kwargs,
                    double score_cutoff, double, double* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            bool pad = *static_cast<bool*>(kwargs->context);
            *result = hamming_normalized_distance_func(*str1, *str2, pad, score_cutoff);
        });
    };
    return scorer;
}

static inline size_t hamming_similarity_func(const RF_String& str1, const RF_String& str2, bool pad,
                                             size_t score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::hamming_similarity(s1, s2, pad, score_cutoff);
    });
}
static inline bool HammingSimilarityInit(RF_ScorerFunc* self, const RF_Kwargs* kwargs, int64_t str_count,
                                         const RF_String* str, const RF_InitHints*, RF_Error* error)
{
    bool pad = *static_cast<bool*>(kwargs->context);

    return similarity_init<rf::CachedHamming, size_t>(self, error, str_count, str, pad);
}

static inline RF_UncachedScorerFunc UncachedHammingSimilarityFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.sizet = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs* kwargs,
                      size_t score_cutoff, size_t, size_t* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            bool pad = *static_cast<bool*>(kwargs->context);
            *result = hamming_similarity_func(*str1, *str2, pad, score_cutoff);
        });
    };
    return scorer;
}

static inline double hamming_normalized_similarity_func(const RF_String& str1, const RF_String& str2,
                                                        bool pad, double score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::hamming_normalized_similarity(s1, s2, pad, score_cutoff);
    });
}
static inline bool HammingNormalizedSimilarityInit(RF_ScorerFunc* self, const RF_Kwargs* kwargs,
                                                   int64_t str_count, const RF_String* str,
                                                   const RF_InitHints*, RF_Error* error)
{
    bool pad = *static_cast<bool*>(kwargs->context);

    return normalized_similarity_init<rf::CachedHamming, double>(self, error, str_count, str, pad);
}

static inline RF_UncachedScorerFunc UncachedHammingNormalizedSimilarityFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.f64 = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs* kwargs,
                    double score_cutoff, double, double* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            bool pad = *static_cast<bool*>(kwargs->context);
            *result = hamming_normalized_similarity_func(*str1, *str2, pad, score_cutoff);
        });
    };
    return scorer;
}

/* Indel */
static inline size_t indel_distance_func(const RF_String& str1, const RF_String& str2, size_t score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::indel_distance(s1, s2, score_cutoff);
    });
}
static inline bool IndelDistanceInit(RF_ScorerFunc* self, const RF_Kwargs*, int64_t str_count,
                                     const RF_String* str, const RF_InitHints*, RF_Error* error)
{
#ifdef RAPIDFUZZ_MULTI_SCORERS
    if (str_count != 1)
        return multi_distance_init<rf::experimental::MultiIndelShort, size_t>(self, error, str_count, str);
#endif

    return distance_init<rf::CachedIndel, size_t>(self, error, str_count, str);
}
static inline bool IndelMultiStringSupport(const RF_Kwargs*)
{
#ifdef RAPIDFUZZ_MULTI_SCORERS
    return true;
#else
    return false;
#endif
}

static inline RF_UncachedScorerFunc UncachedIndelDistanceFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.sizet = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs*, size_t score_cutoff,
                      size_t, size_t* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            *result = indel_distance_func(*str1, *str2, score_cutoff);
        });
    };
    return scorer;
}

static inline double indel_normalized_distance_func(const RF_String& str1, const RF_String& str2,
                                                    double score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::indel_normalized_distance(s1, s2, score_cutoff);
    });
}
static inline bool IndelNormalizedDistanceInit(RF_ScorerFunc* self, const RF_Kwargs*, int64_t str_count,
                                               const RF_String* str, const RF_InitHints*, RF_Error* error)
{
#ifdef RAPIDFUZZ_MULTI_SCORERS
    if (str_count != 1)
        return multi_normalized_distance_init<rf::experimental::MultiIndelShort, double>(self, error,
                                                                                         str_count, str);
#endif

    return normalized_distance_init<rf::CachedIndel, double>(self, error, str_count, str);
}

static inline RF_UncachedScorerFunc UncachedIndelNormalizedDistanceFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.f64 = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs*, double score_cutoff,
                    double, double* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            *result = indel_normalized_distance_func(*str1, *str2, score_cutoff);
        });
    };
    return scorer;
}

static inline size_t indel_similarity_func(const RF_String& str1, const RF_String& str2, size_t score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::indel_similarity(s1, s2, score_cutoff);
    });
}
static inline bool IndelSimilarityInit(RF_ScorerFunc* self, const RF_Kwargs*, int64_t str_count,
                                       const RF_String* str, const RF_InitHints*, RF_Error* error)
{
#ifdef RAPIDFUZZ_MULTI_SCORERS
    if (str_count != 1)
        return multi_similarity_init<rf::experimental::MultiIndelShort, size_t>(self, error, str_count, str);
#endif

    return similarity_init<rf::CachedIndel, size_t>(self, error, str_count, str);
}

static inline RF_UncachedScorerFunc UncachedIndelSimilarityFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.sizet = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs*, size_t score_cutoff,
                      size_t, size_t* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            *result = indel_similarity_func(*str1, *str2, score_cutoff);
        });
    };
    return scorer;
}

static inline double indel_normalized_similarity_func(const RF_String& str1, const RF_String& str2,
                                                      double score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::indel_normalized_similarity(s1, s2, score_cutoff);
    });
}
static inline bool IndelNormalizedSimilarityInit(RF_ScorerFunc* self, const RF_Kwargs*, int64_t str_count,
                                                 const RF_String* str, const RF_InitHints*, RF_Error* error)
{
#ifdef RAPIDFUZZ_MULTI_SCORERS
    if (str_count != 1)
        return multi_normalized_similarity_init<rf::experimental::MultiIndelShort, double>(self, error,
                                                                                           str_count, str);
#endif

    return normalized_similarity_init<rf::CachedIndel, double>(self, error, str_count, str);
}

static inline RF_UncachedScorerFunc UncachedIndelNormalizedSimilarityFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.f64 = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs*, double score_cutoff,
                    double, double* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            *result = indel_normalized_similarity_func(*str1, *str2, score_cutoff);
        });
    };
    return scorer;
}

/* LCSseq */
static inline size_t lcs_seq_distance_func(const RF_String& str1, const RF_String& str2, size_t score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::lcs_seq_distance(s1, s2, score_cutoff);
    });
}
static inline bool LCSseqDistanceInit(RF_ScorerFunc* self, const RF_Kwargs*, int64_t str_count,
                                      const RF_String* str, const RF_InitHints*, RF_Error* error)
{
#ifdef RAPIDFUZZ_MULTI_SCORERS
    if (str_count != 1)
        return multi_distance_init<rf::experimental::MultiLCSseqShort, size_t>(self, error, str_count, str);
#endif

    return distance_init<rf::CachedLCSseq, size_t>(self, error, str_count, str);
}
static inline bool LCSseqMultiStringSupport(const RF_Kwargs*)
{
#ifdef RAPIDFUZZ_MULTI_SCORERS
    return true;
#else
    return false;
#endif
}

static inline RF_UncachedScorerFunc UncachedLCSseqDistanceFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.sizet = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs*, size_t score_cutoff,
                      size_t, size_t* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            *result = lcs_seq_distance_func(*str1, *str2, score_cutoff);
        });
    };
    return scorer;
}

static inline double lcs_seq_normalized_distance_func(const RF_String& str1, const RF_String& str2,
                                                      double score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::lcs_seq_normalized_distance(s1, s2, score_cutoff);
    });
}
static inline bool LCSseqNormalizedDistanceInit(RF_ScorerFunc* self, const RF_Kwargs*, int64_t str_count,
                                                const RF_String* str, const RF_InitHints*, RF_Error* error)
{
#ifdef RAPIDFUZZ_MULTI_SCORERS
    if (str_count != 1)
        return multi_normalized_distance_init<rf::experimental::MultiLCSseqShort, double>(self, error,
                                                                                          str_count, str);
#endif

    return normalized_distance_init<rf::CachedLCSseq, double>(self, error, str_count, str);
}

static inline RF_UncachedScorerFunc UncachedLCSseqNormalizedDistanceFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.f64 = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs*, double score_cutoff,
                    double, double* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            *result = lcs_seq_normalized_distance_func(*str1, *str2, score_cutoff);
        });
    };
    return scorer;
}

static inline size_t lcs_seq_similarity_func(const RF_String& str1, const RF_String& str2,
                                             size_t score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::lcs_seq_similarity(s1, s2, score_cutoff);
    });
}
static inline bool LCSseqSimilarityInit(RF_ScorerFunc* self, const RF_Kwargs*, int64_t str_count,
                                        const RF_String* str, const RF_InitHints*, RF_Error* error)
{
#ifdef RAPIDFUZZ_MULTI_SCORERS
    if (str_count != 1)
        return multi_similarity_init<rf::experimental::MultiLCSseqShort, size_t>(self, error, str_count, str);
#endif

    return similarity_init<rf::CachedLCSseq, size_t>(self, error, str_count, str);
}

static inline RF_UncachedScorerFunc UncachedLCSseqSimilarityFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.sizet = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs*, size_t score_cutoff,
                      size_t, size_t* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            *result = lcs_seq_similarity_func(*str1, *str2, score_cutoff);
        });
    };
    return scorer;
}

static inline double lcs_seq_normalized_similarity_func(const RF_String& str1, const RF_String& str2,
                                                        double score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::lcs_seq_normalized_similarity(s1, s2, score_cutoff);
    });
}
static inline bool LCSseqNormalizedSimilarityInit(RF_ScorerFunc* self, const RF_Kwargs*, int64_t str_count,
                                                  const RF_String* str, const RF_InitHints*, RF_Error* error)
{
#ifdef RAPIDFUZZ_MULTI_SCORERS
    if (str_count != 1)
        return multi_normalized_similarity_init<rf::experimental::MultiLCSseqShort, double>(self, error,
                                                                                            str_count, str);
#endif

    return normalized_similarity_init<rf::CachedLCSseq, double>(self, error, str_count, str);
}

static inline RF_UncachedScorerFunc UncachedLCSseqNormalizedSimilarityFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.f64 = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs*, double score_cutoff,
                    double, double* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            *result = lcs_seq_normalized_similarity_func(*str1, *str2, score_cutoff);
        });
    };
    return scorer;
}

static inline rf::Editops hamming_editops_func(const RF_String& str1, const RF_String& str2, bool pad)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::hamming_editops(s1, s2, pad);
    });
}

static inline rf::Editops levenshtein_editops_func(const RF_String& str1, const RF_String& str2,
                                                   size_t insertion, size_t deletion, size_t substitution,
                                                   size_t score_hint)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::levenshtein_editops(s1, s2, {insertion, deletion, substitution}, score_hint);
    });
}

static inline rf::Editops damerau_levenshtein_editops_func(const RF_String& str1, const RF_String& str2)
{
    return visitor(str1, str2, [](auto s1, auto s2) {
        return rf::damerau_levenshtein_editops(s1, s2);
    });
}

static inline rf::Editops indel_editops_func(const RF_String& str1, const RF_String& str2)
{
    return visitor(str1, str2, [](auto s1, auto s2) {
        return rf::indel_editops(s1, s2);
    });
}

static inline rf::Editops lcs_seq_editops_func(const RF_String& str1, const RF_String& str2)
{
    return visitor(str1, str2, [](auto s1, auto s2) {
        return rf::lcs_seq_editops(s1, s2);
    });
}

/* OSA */
static inline rf::Editops osa_editops_func(const RF_String& str1, const RF_String& str2, size_t score_hint)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::osa_editops(s1, s2, score_hint);
    });
}

static inline size_t osa_distance_func(const RF_String& str1, const RF_String& str2, size_t score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::osa_distance(s1, s2, score_cutoff);
    });
}

static inline bool OSADistanceInit(RF_ScorerFunc* self, const RF_Kwargs*, int64_t str_count,
                                   const RF_String* str, const RF_InitHints*, RF_Error* error)
{
#ifdef RAPIDFUZZ_MULTI_SCORERS
    if (str_count != 1) {
        if (multi_string_longest_len(str_count, str) > multi_string_max_len)
            return multi_long_distance_init<rf::experimental::MultiOSALong, size_t>(self, error, str_count,
                                                                                    str);
        return multi_distance_init<rf::experimental::MultiOSAShort, size_t>(self, error, str_count, str);
    }
#endif

    return distance_init<rf::CachedOSA, size_t>(self, error, str_count, str);
}

static inline RF_UncachedScorerFunc UncachedOSADistanceFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.sizet = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs*, size_t score_cutoff,
                      size_t, size_t* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            *result = osa_distance_func(*str1, *str2, score_cutoff);
        });
    };
    return scorer;
}

static inline bool OSAMultiStringSupport(const RF_Kwargs*)
{
#ifdef RAPIDFUZZ_MULTI_SCORERS
    return true;
#else
    return false;
#endif
}

static inline bool OSAMultiStringLongSupport(const RF_Kwargs*)
{
#ifdef RAPIDFUZZ_MULTI_SCORERS
    return true;
#else
    return false;
#endif
}

static inline double osa_normalized_distance_func(const RF_String& str1, const RF_String& str2,
                                                  double score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::osa_normalized_distance(s1, s2, score_cutoff);
    });
}
static inline bool OSANormalizedDistanceInit(RF_ScorerFunc* self, const RF_Kwargs*, int64_t str_count,
                                             const RF_String* str, const RF_InitHints*, RF_Error* error)
{
#ifdef RAPIDFUZZ_MULTI_SCORERS
    if (str_count != 1) {
        if (multi_string_longest_len(str_count, str) > multi_string_max_len)
            return multi_long_normalized_distance_init<rf::experimental::MultiOSALong, double>(
                self, error, str_count, str);
        return multi_normalized_distance_init<rf::experimental::MultiOSAShort, double>(self, error, str_count,
                                                                                       str);
    }
#endif

    return normalized_distance_init<rf::CachedOSA, double>(self, error, str_count, str);
}

static inline RF_UncachedScorerFunc UncachedOSANormalizedDistanceFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.f64 = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs*, double score_cutoff,
                    double, double* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            *result = osa_normalized_distance_func(*str1, *str2, score_cutoff);
        });
    };
    return scorer;
}

static inline size_t osa_similarity_func(const RF_String& str1, const RF_String& str2, size_t score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::osa_similarity(s1, s2, score_cutoff);
    });
}

static inline bool OSASimilarityInit(RF_ScorerFunc* self, const RF_Kwargs*, int64_t str_count,
                                     const RF_String* str, const RF_InitHints*, RF_Error* error)
{
#ifdef RAPIDFUZZ_MULTI_SCORERS
    if (str_count != 1) {
        if (multi_string_longest_len(str_count, str) > multi_string_max_len)
            return multi_long_similarity_init<rf::experimental::MultiOSALong, size_t>(self, error, str_count,
                                                                                      str);
        return multi_similarity_init<rf::experimental::MultiOSAShort, size_t>(self, error, str_count, str);
    }
#endif

    return similarity_init<rf::CachedOSA, size_t>(self, error, str_count, str);
}

static inline RF_UncachedScorerFunc UncachedOSASimilarityFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.sizet = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs*, size_t score_cutoff,
                      size_t, size_t* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            *result = osa_similarity_func(*str1, *str2, score_cutoff);
        });
    };
    return scorer;
}

static inline double osa_normalized_similarity_func(const RF_String& str1, const RF_String& str2,
                                                    double score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::osa_normalized_similarity(s1, s2, score_cutoff);
    });
}
static inline bool OSANormalizedSimilarityInit(RF_ScorerFunc* self, const RF_Kwargs*, int64_t str_count,
                                               const RF_String* str, const RF_InitHints*, RF_Error* error)
{
#ifdef RAPIDFUZZ_MULTI_SCORERS
    if (str_count != 1) {
        if (multi_string_longest_len(str_count, str) > multi_string_max_len)
            return multi_long_normalized_similarity_init<rf::experimental::MultiOSALong, double>(
                self, error, str_count, str);
        return multi_normalized_similarity_init<rf::experimental::MultiOSAShort, double>(self, error,
                                                                                         str_count, str);
    }
#endif

    return normalized_similarity_init<rf::CachedOSA, double>(self, error, str_count, str);
}

static inline RF_UncachedScorerFunc UncachedOSANormalizedSimilarityFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.f64 = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs*, double score_cutoff,
                    double, double* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            *result = osa_normalized_similarity_func(*str1, *str2, score_cutoff);
        });
    };
    return scorer;
}

/* Jaro */
static inline double jaro_distance_func(const RF_String& str1, const RF_String& str2, double score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::jaro_distance(s1, s2, score_cutoff);
    });
}
static inline bool JaroDistanceInit(RF_ScorerFunc* self, const RF_Kwargs*, int64_t str_count,
                                    const RF_String* str, const RF_InitHints*, RF_Error* error)
{
#ifdef RAPIDFUZZ_MULTI_SCORERS
    if (str_count != 1)
        return multi_distance_init<rf::experimental::MultiJaroShort, double>(self, error, str_count, str);
#endif

    return distance_init<rf::CachedJaro, double>(self, error, str_count, str);
}

static inline RF_UncachedScorerFunc UncachedJaroDistanceFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.f64 = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs*, double score_cutoff,
                    double, double* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            *result = jaro_distance_func(*str1, *str2, score_cutoff);
        });
    };
    return scorer;
}

static inline double jaro_normalized_distance_func(const RF_String& str1, const RF_String& str2,
                                                   double score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::jaro_normalized_distance(s1, s2, score_cutoff);
    });
}
static inline bool JaroNormalizedDistanceInit(RF_ScorerFunc* self, const RF_Kwargs*, int64_t str_count,
                                              const RF_String* str, const RF_InitHints*, RF_Error* error)
{
#ifdef RAPIDFUZZ_MULTI_SCORERS
    if (str_count != 1)
        return multi_normalized_distance_init<rf::experimental::MultiJaroShort, double>(self, error,
                                                                                        str_count, str);
#endif

    return normalized_distance_init<rf::CachedJaro, double>(self, error, str_count, str);
}

static inline RF_UncachedScorerFunc UncachedJaroNormalizedDistanceFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.f64 = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs*, double score_cutoff,
                    double, double* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            *result = jaro_normalized_distance_func(*str1, *str2, score_cutoff);
        });
    };
    return scorer;
}

static inline double jaro_similarity_func(const RF_String& str1, const RF_String& str2, double score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::jaro_similarity(s1, s2, score_cutoff);
    });
}
static inline bool JaroSimilarityInit(RF_ScorerFunc* self, const RF_Kwargs*, int64_t str_count,
                                      const RF_String* str, const RF_InitHints*, RF_Error* error)
{
#ifdef RAPIDFUZZ_MULTI_SCORERS
    if (str_count != 1)
        return multi_similarity_init<rf::experimental::MultiJaroShort, double>(self, error, str_count, str);
#endif

    return similarity_init<rf::CachedJaro, double>(self, error, str_count, str);
}

static inline RF_UncachedScorerFunc UncachedJaroSimilarityFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.f64 = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs*, double score_cutoff,
                    double, double* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            *result = jaro_similarity_func(*str1, *str2, score_cutoff);
        });
    };
    return scorer;
}

static inline double jaro_normalized_similarity_func(const RF_String& str1, const RF_String& str2,
                                                     double score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::jaro_similarity(s1, s2, score_cutoff);
    });
}
static inline bool JaroNormalizedSimilarityInit(RF_ScorerFunc* self, const RF_Kwargs*, int64_t str_count,
                                                const RF_String* str, const RF_InitHints*, RF_Error* error)
{
#ifdef RAPIDFUZZ_MULTI_SCORERS
    if (str_count != 1)
        return multi_normalized_similarity_init<rf::experimental::MultiJaroShort, double>(self, error,
                                                                                          str_count, str);
#endif

    return normalized_similarity_init<rf::CachedJaro, double>(self, error, str_count, str);
}

static inline RF_UncachedScorerFunc UncachedJaroNormalizedSimilarityFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.f64 = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs*, double score_cutoff,
                    double, double* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            *result = jaro_normalized_similarity_func(*str1, *str2, score_cutoff);
        });
    };
    return scorer;
}

static inline bool JaroMultiStringSupport(const RF_Kwargs*)
{
#ifdef RAPIDFUZZ_MULTI_SCORERS
    return true;
#else
    return false;
#endif
}

/* JaroWinkler */
static inline double jaro_winkler_distance_func(const RF_String& str1, const RF_String& str2,
                                                double prefix_weight, double score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::jaro_winkler_distance(s1, s2, prefix_weight, score_cutoff);
    });
}
static inline bool JaroWinklerDistanceInit(RF_ScorerFunc* self, const RF_Kwargs* kwargs, int64_t str_count,
                                           const RF_String* str, const RF_InitHints*, RF_Error* error)
{
    double prefix_weight = *static_cast<double*>(kwargs->context);

#ifdef RAPIDFUZZ_MULTI_SCORERS
    if (str_count != 1)
        return multi_distance_init<rf::experimental::MultiJaroWinklerShort, double>(self, error, str_count,
                                                                                    str, prefix_weight);
#endif

    return distance_init<rf::CachedJaroWinkler, double>(self, error, str_count, str, prefix_weight);
}

static inline RF_UncachedScorerFunc UncachedJaroWinklerDistanceFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.f64 = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs* kwargs,
                    double score_cutoff, double, double* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            double prefix_weight = *static_cast<double*>(kwargs->context);
            *result = jaro_winkler_distance_func(*str1, *str2, prefix_weight, score_cutoff);
        });
    };
    return scorer;
}

static inline double jaro_winkler_normalized_distance_func(const RF_String& str1, const RF_String& str2,
                                                           double prefix_weight, double score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::jaro_winkler_normalized_distance(s1, s2, prefix_weight, score_cutoff);
    });
}
static inline bool JaroWinklerNormalizedDistanceInit(RF_ScorerFunc* self, const RF_Kwargs* kwargs,
                                                     int64_t str_count, const RF_String* str,
                                                     const RF_InitHints*, RF_Error* error)
{
    double prefix_weight = *static_cast<double*>(kwargs->context);

#ifdef RAPIDFUZZ_MULTI_SCORERS
    if (str_count != 1)
        return multi_normalized_distance_init<rf::experimental::MultiJaroWinklerShort, double>(
            self, error, str_count, str, prefix_weight);
#endif

    return normalized_distance_init<rf::CachedJaroWinkler, double>(self, error, str_count, str,
                                                                   prefix_weight);
}

static inline RF_UncachedScorerFunc UncachedJaroWinklerNormalizedDistanceFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.f64 = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs* kwargs,
                    double score_cutoff, double, double* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            double prefix_weight = *static_cast<double*>(kwargs->context);
            *result = jaro_winkler_normalized_distance_func(*str1, *str2, prefix_weight, score_cutoff);
        });
    };
    return scorer;
}

static inline double jaro_winkler_similarity_func(const RF_String& str1, const RF_String& str2,
                                                  double prefix_weight, double score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::jaro_winkler_similarity(s1, s2, prefix_weight, score_cutoff);
    });
}
static inline bool JaroWinklerSimilarityInit(RF_ScorerFunc* self, const RF_Kwargs* kwargs, int64_t str_count,
                                             const RF_String* str, const RF_InitHints*, RF_Error* error)
{
    double prefix_weight = *static_cast<double*>(kwargs->context);

#ifdef RAPIDFUZZ_MULTI_SCORERS
    if (str_count != 1)
        return multi_similarity_init<rf::experimental::MultiJaroWinklerShort, double>(self, error, str_count,
                                                                                      str, prefix_weight);
#endif

    return similarity_init<rf::CachedJaroWinkler, double>(self, error, str_count, str, prefix_weight);
}

static inline RF_UncachedScorerFunc UncachedJaroWinklerSimilarityFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.f64 = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs* kwargs,
                    double score_cutoff, double, double* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            double prefix_weight = *static_cast<double*>(kwargs->context);
            *result = jaro_winkler_similarity_func(*str1, *str2, prefix_weight, score_cutoff);
        });
    };
    return scorer;
}

static inline double jaro_winkler_normalized_similarity_func(const RF_String& str1, const RF_String& str2,
                                                             double prefix_weight, double score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::jaro_winkler_similarity(s1, s2, prefix_weight, score_cutoff);
    });
}
static inline bool JaroWinklerNormalizedSimilarityInit(RF_ScorerFunc* self, const RF_Kwargs* kwargs,
                                                       int64_t str_count, const RF_String* str,
                                                       const RF_InitHints*, RF_Error* error)
{
    double prefix_weight = *static_cast<double*>(kwargs->context);

#ifdef RAPIDFUZZ_MULTI_SCORERS
    if (str_count != 1)
        return multi_normalized_similarity_init<rf::experimental::MultiJaroWinklerShort, double>(
            self, error, str_count, str, prefix_weight);
#endif

    return normalized_similarity_init<rf::CachedJaroWinkler, double>(self, error, str_count, str,
                                                                     prefix_weight);
}

static inline RF_UncachedScorerFunc UncachedJaroWinklerNormalizedSimilarityFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.f64 = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs* kwargs,
                    double score_cutoff, double, double* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            double prefix_weight = *static_cast<double*>(kwargs->context);
            *result = jaro_winkler_normalized_similarity_func(*str1, *str2, prefix_weight, score_cutoff);
        });
    };
    return scorer;
}

static inline bool JaroWinklerMultiStringSupport(const RF_Kwargs*)
{
#ifdef RAPIDFUZZ_MULTI_SCORERS
    return true;
#else
    return false;
#endif
}

/* Prefix */
static inline size_t prefix_distance_func(const RF_String& str1, const RF_String& str2, size_t score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::prefix_distance(s1, s2, score_cutoff);
    });
}
static inline bool PrefixDistanceInit(RF_ScorerFunc* self, const RF_Kwargs*, int64_t str_count,
                                      const RF_String* str, const RF_InitHints*, RF_Error* error)
{
    return distance_init<rf::CachedPrefix, size_t>(self, error, str_count, str);
}

static inline RF_UncachedScorerFunc UncachedPrefixDistanceFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.sizet = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs*, size_t score_cutoff,
                      size_t, size_t* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            *result = prefix_distance_func(*str1, *str2, score_cutoff);
        });
    };
    return scorer;
}

static inline double prefix_normalized_distance_func(const RF_String& str1, const RF_String& str2,
                                                     double score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::prefix_normalized_distance(s1, s2, score_cutoff);
    });
}
static inline bool PrefixNormalizedDistanceInit(RF_ScorerFunc* self, const RF_Kwargs*, int64_t str_count,
                                                const RF_String* str, const RF_InitHints*, RF_Error* error)
{
    return normalized_distance_init<rf::CachedPrefix, double>(self, error, str_count, str);
}

static inline RF_UncachedScorerFunc UncachedPrefixNormalizedDistanceFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.f64 = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs*, double score_cutoff,
                    double, double* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            *result = prefix_normalized_distance_func(*str1, *str2, score_cutoff);
        });
    };
    return scorer;
}

static inline size_t prefix_similarity_func(const RF_String& str1, const RF_String& str2, size_t score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::prefix_similarity(s1, s2, score_cutoff);
    });
}
static inline bool PrefixSimilarityInit(RF_ScorerFunc* self, const RF_Kwargs*, int64_t str_count,
                                        const RF_String* str, const RF_InitHints*, RF_Error* error)
{
    return similarity_init<rf::CachedPrefix, size_t>(self, error, str_count, str);
}

static inline RF_UncachedScorerFunc UncachedPrefixSimilarityFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.sizet = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs*, size_t score_cutoff,
                      size_t, size_t* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            *result = prefix_similarity_func(*str1, *str2, score_cutoff);
        });
    };
    return scorer;
}

static inline double prefix_normalized_similarity_func(const RF_String& str1, const RF_String& str2,
                                                       double score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::prefix_normalized_similarity(s1, s2, score_cutoff);
    });
}
static inline bool PrefixNormalizedSimilarityInit(RF_ScorerFunc* self, const RF_Kwargs*, int64_t str_count,
                                                  const RF_String* str, const RF_InitHints*, RF_Error* error)
{
    return normalized_similarity_init<rf::CachedPrefix, double>(self, error, str_count, str);
}

static inline RF_UncachedScorerFunc UncachedPrefixNormalizedSimilarityFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.f64 = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs*, double score_cutoff,
                    double, double* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            *result = prefix_normalized_similarity_func(*str1, *str2, score_cutoff);
        });
    };
    return scorer;
}

/* Postfix */
static inline size_t postfix_distance_func(const RF_String& str1, const RF_String& str2, size_t score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::postfix_distance(s1, s2, score_cutoff);
    });
}
static inline bool PostfixDistanceInit(RF_ScorerFunc* self, const RF_Kwargs*, int64_t str_count,
                                       const RF_String* str, const RF_InitHints*, RF_Error* error)
{
    return distance_init<rf::CachedPostfix, size_t>(self, error, str_count, str);
}

static inline RF_UncachedScorerFunc UncachedPostfixDistanceFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.sizet = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs*, size_t score_cutoff,
                      size_t, size_t* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            *result = postfix_distance_func(*str1, *str2, score_cutoff);
        });
    };
    return scorer;
}

static inline double postfix_normalized_distance_func(const RF_String& str1, const RF_String& str2,
                                                      double score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::postfix_normalized_distance(s1, s2, score_cutoff);
    });
}
static inline bool PostfixNormalizedDistanceInit(RF_ScorerFunc* self, const RF_Kwargs*, int64_t str_count,
                                                 const RF_String* str, const RF_InitHints*, RF_Error* error)
{
    return normalized_distance_init<rf::CachedPostfix, double>(self, error, str_count, str);
}

static inline RF_UncachedScorerFunc UncachedPostfixNormalizedDistanceFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.f64 = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs*, double score_cutoff,
                    double, double* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            *result = postfix_normalized_distance_func(*str1, *str2, score_cutoff);
        });
    };
    return scorer;
}

static inline size_t postfix_similarity_func(const RF_String& str1, const RF_String& str2,
                                             size_t score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::postfix_similarity(s1, s2, score_cutoff);
    });
}
static inline bool PostfixSimilarityInit(RF_ScorerFunc* self, const RF_Kwargs*, int64_t str_count,
                                         const RF_String* str, const RF_InitHints*, RF_Error* error)
{
    return similarity_init<rf::CachedPostfix, size_t>(self, error, str_count, str);
}

static inline RF_UncachedScorerFunc UncachedPostfixSimilarityFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.sizet = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs*, size_t score_cutoff,
                      size_t, size_t* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            *result = postfix_similarity_func(*str1, *str2, score_cutoff);
        });
    };
    return scorer;
}

static inline double postfix_normalized_similarity_func(const RF_String& str1, const RF_String& str2,
                                                        double score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::postfix_normalized_similarity(s1, s2, score_cutoff);
    });
}
static inline bool PostfixNormalizedSimilarityInit(RF_ScorerFunc* self, const RF_Kwargs*, int64_t str_count,
                                                   const RF_String* str, const RF_InitHints*, RF_Error* error)
{
    return normalized_similarity_init<rf::CachedPostfix, double>(self, error, str_count, str);
}

static inline RF_UncachedScorerFunc UncachedPostfixNormalizedSimilarityFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.f64 = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs*, double score_cutoff,
                    double, double* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            *result = postfix_normalized_similarity_func(*str1, *str2, score_cutoff);
        });
    };
    return scorer;
}

/* SmithWaterman */
static inline size_t smith_waterman_distance_func(const RF_String& str1, const RF_String& str2, int32_t match,
                                                  int32_t mismatch, int32_t gap, size_t score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::smith_waterman_distance(s1, s2, {match, mismatch, gap}, score_cutoff);
    });
}
static inline bool SmithWatermanDistanceInit(RF_ScorerFunc* self, const RF_Kwargs* kwargs, int64_t str_count,
                                             const RF_String* str, const RF_InitHints*, RF_Error* error)
{
    rf::SmithWatermanWeightTable weights = *static_cast<rf::SmithWatermanWeightTable*>(kwargs->context);
    return distance_init<rf::CachedSmithWaterman, size_t>(self, error, str_count, str, weights);
}

static inline RF_UncachedScorerFunc UncachedSmithWatermanDistanceFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.sizet = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs* kwargs,
                      size_t score_cutoff, size_t, size_t* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            rf::SmithWatermanWeightTable weights =
                *static_cast<rf::SmithWatermanWeightTable*>(kwargs->context);
            *result = smith_waterman_distance_func(*str1, *str2, weights.match, weights.mismatch, weights.gap,
                                                   score_cutoff);
        });
    };
    return scorer;
}

static inline double smith_waterman_normalized_distance_func(const RF_String& str1, const RF_String& str2,
                                                             int32_t match, int32_t mismatch, int32_t gap,
                                                             double score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::smith_waterman_normalized_distance(s1, s2, {match, mismatch, gap}, score_cutoff);
    });
}
static inline bool SmithWatermanNormalizedDistanceInit(RF_ScorerFunc* self, const RF_Kwargs* kwargs,
                                                       int64_t str_count, const RF_String* str,
                                                       const RF_InitHints*, RF_Error* error)
{
    rf::SmithWatermanWeightTable weights = *static_cast<rf::SmithWatermanWeightTable*>(kwargs->context);
    return normalized_distance_init<rf::CachedSmithWaterman, double>(self, error, str_count, str, weights);
}

static inline RF_UncachedScorerFunc UncachedSmithWatermanNormalizedDistanceFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.f64 = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs* kwargs,
                    double score_cutoff, double, double* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            rf::SmithWatermanWeightTable weights =
                *static_cast<rf::SmithWatermanWeightTable*>(kwargs->context);
            *result = smith_waterman_normalized_distance_func(*str1, *str2, weights.match, weights.mismatch,
                                                              weights.gap, score_cutoff);
        });
    };
    return scorer;
}

static inline size_t smith_waterman_similarity_func(const RF_String& str1, const RF_String& str2,
                                                    int32_t match, int32_t mismatch, int32_t gap,
                                                    size_t score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::smith_waterman_similarity(s1, s2, {match, mismatch, gap}, score_cutoff);
    });
}
static inline bool SmithWatermanSimilarityInit(RF_ScorerFunc* self, const RF_Kwargs* kwargs,
                                               int64_t str_count, const RF_String* str, const RF_InitHints*,
                                               RF_Error* error)
{
    rf::SmithWatermanWeightTable weights = *static_cast<rf::SmithWatermanWeightTable*>(kwargs->context);
    return similarity_init<rf::CachedSmithWaterman, size_t>(self, error, str_count, str, weights);
}

static inline RF_UncachedScorerFunc UncachedSmithWatermanSimilarityFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.sizet = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs* kwargs,
                      size_t score_cutoff, size_t, size_t* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            rf::SmithWatermanWeightTable weights =
                *static_cast<rf::SmithWatermanWeightTable*>(kwargs->context);
            *result = smith_waterman_similarity_func(*str1, *str2, weights.match, weights.mismatch,
                                                     weights.gap, score_cutoff);
        });
    };
    return scorer;
}

static inline double smith_waterman_normalized_similarity_func(const RF_String& str1, const RF_String& str2,
                                                               int32_t match, int32_t mismatch, int32_t gap,
                                                               double score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::smith_waterman_normalized_similarity(s1, s2, {match, mismatch, gap}, score_cutoff);
    });
}
static inline bool SmithWatermanNormalizedSimilarityInit(RF_ScorerFunc* self, const RF_Kwargs* kwargs,
                                                         int64_t str_count, const RF_String* str,
                                                         const RF_InitHints*, RF_Error* error)
{
    rf::SmithWatermanWeightTable weights = *static_cast<rf::SmithWatermanWeightTable*>(kwargs->context);
    return normalized_similarity_init<rf::CachedSmithWaterman, double>(self, error, str_count, str, weights);
}

static inline RF_UncachedScorerFunc UncachedSmithWatermanNormalizedSimilarityFuncInit()
{
    RF_UncachedScorerFunc scorer;
    scorer.f64 = [](const RF_String* str1, const RF_String* str2, const RF_Kwargs* kwargs,
                    double score_cutoff, double, double* result, RF_Error* error) {
        return PyExceptionHandler(error, [&] {
            rf::SmithWatermanWeightTable weights =
                *static_cast<rf::SmithWatermanWeightTable*>(kwargs->context);
            *result = smith_waterman_normalized_similarity_func(*str1, *str2, weights.match, weights.mismatch,
                                                                weights.gap, score_cutoff);
        });
    };
    return scorer;
}

static inline rf::ScoreAlignment<size_t> smith_waterman_alignment_func(const RF_String& str1,
                                                                       const RF_String& str2, int32_t match,
                                                                       int32_t mismatch, int32_t gap,
                                                                       size_t score_cutoff)
{
    return visitor(str1, str2, [&](auto s1, auto s2) {
        return rf::smith_waterman_alignment(s1, s2, {match, mismatch, gap}, score_cutoff);
    });
}
