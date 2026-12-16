<h1 align="center">
<img src="https://raw.githubusercontent.com/rapidfuzz/RapidFuzz/main/docs/img/Logo.svg?sanitize=true#gh-light-mode-only" alt="RapidFuzz" width="400">
<img src="https://raw.githubusercontent.com/rapidfuzz/RapidFuzz/main/docs/img/LogoDark.svg?sanitize=true#gh-dark-mode-only" alt="RapidFuzz" width="400">
</h1>
<h4 align="center">Fuzzy string matching and edit distances at C++ speed</h4>

<p align="center">
  <a href="https://github.com/rapidfuzz/RapidFuzz/actions">
    <img src="https://github.com/rapidfuzz/RapidFuzz/workflows/Test%20Build/badge.svg"
         alt="Continuous Integration">
  </a>
  <a href="https://pypi.org/project/rapidfuzz/">
    <img src="https://img.shields.io/pypi/v/rapidfuzz"
         alt="PyPI package version">
  </a>
  <a href="https://www.python.org">
    <img src="https://img.shields.io/pypi/pyversions/rapidfuzz"
         alt="Python versions">
  </a><br/>
  <a href="https://rapidfuzz.github.io/RapidFuzz">
    <img src="https://img.shields.io/badge/-documentation-blue"
         alt="Documentation">
  </a>
  <a href="https://github.com/sponsors/maxbachmann">
    <img src="https://img.shields.io/badge/sponsor-%E2%99%A5-ea4aaa?logo=github-sponsors"
         alt="Sponsor">
  </a>
</p>

<p align="center">
  <a href="#why-rapidfuzz">Why RapidFuzz</a> •
  <a href="#installation">Installation</a> •
  <a href="#quickstart">Quickstart</a> •
  <a href="#benchmark">Benchmark</a> •
  <a href="https://rapidfuzz.github.io/RapidFuzz">Documentation</a>
</p>

---

## Why RapidFuzz

RapidFuzz is a Python library for comparing strings and finding the closest matches in large collections.

- **Many metrics:** Levenshtein, Damerau-Levenshtein, OSA, Indel, LCSseq, Hamming, Jaro and Jaro-Winkler, plus fuzzy ratios
- **Edit operations:** extract editops / opcodes to see exactly how two strings differ
- **Built for batches:** compare one string, or many, against whole lists of choices, with optional multithreading
- **Fast:** C++ core with algorithmic optimizations and SIMD

## Installation

```bash
pip install rapidfuzz
```

or with conda:

```bash
conda install -c conda-forge rapidfuzz
```

Python 3.11 or later is required. Pre-built wheels are available for the common platforms. Installing from source requires a C++17 capable compiler:

```bash
git clone --recursive https://github.com/rapidfuzz/rapidfuzz.git
cd rapidfuzz
pip install .
```

## Quickstart

### Compare two strings

```pycon
>>> from rapidfuzz import fuzz
>>> from rapidfuzz.distance import Levenshtein
>>> fuzz.ratio("this is a test", "this is a test!")
96.55172413793103
>>> Levenshtein.distance("kitten", "sitting")
3
```

### Find the best match in a list

`process.Matcher` (requires `numpy`) preprocesses the choices once and answers any number of queries against them. Create it once and reuse it:

```pycon
>>> from rapidfuzz import process, fuzz, utils
>>> choices = ["Atlanta Falcons", "New York Jets", "New York Giants", "Dallas Cowboys"]
>>> matcher = process.Matcher(choices, fuzz.WRatio, processor=utils.default_process)
>>> queries = ["cowboys", "new york"]
>>> result = matcher.best(queries)
>>> [
...     (queries[q], matcher.choices[c], float(s))
...     for q, c, s in zip(result.query_indices, result.indices, result.scores)
... ]
[('cowboys', 'Dallas Cowboys', 90.0), ('new york', 'New York Jets', 90.0), ('new york', 'New York Giants', 90.0)]
```

`result.query_indices` tells you which query each match belongs to. A query can appear more than once: "new york" is equally close to two choices, so both are returned.

| You want | Use |
| --- | --- |
| The best match per query | `Matcher.best` |
| The k best matches per query | `Matcher.topk` |
| All matches above a threshold | `Matcher.within` |
| The score of every pair | `Matcher.all` |

See the [Matcher guide](https://rapidfuzz.github.io/RapidFuzz/guides/matcher.html) for cutoffs, deduplication, sparse results and parallelism. `Matcher.all` builds the full `queries x choices` matrix, so prefer the other methods unless you need every score.

### Preprocessing

Strings are compared as they are. Differences in case or punctuation change the score. Pass `processor=utils.default_process` to lower-case strings and strip non-alphanumeric characters before comparing. Use `utils.default_process_with_marks` instead for scripts where Unicode marks (e.g. vowel signs) are part of the word and must be kept:

```pycon
>>> fuzz.WRatio("this is a word", "THIS IS A WORD")
21.42857142857143
>>> fuzz.WRatio("this is a word", "THIS IS A WORD", processor=utils.default_process)
100.0
```

### Where to go next

| Module | Contents |
| --- | --- |
| [`rapidfuzz.fuzz`](https://rapidfuzz.github.io/RapidFuzz/reference/fuzz.html) | Fuzzy ratios (`ratio`, `partial_ratio`, `token_sort_ratio`, `WRatio`, ...) |
| [`rapidfuzz.distance`](https://rapidfuzz.github.io/RapidFuzz/reference/distance/index.html) | Edit distances, similarities and edit operations |
| [`rapidfuzz.process`](https://rapidfuzz.github.io/RapidFuzz/reference/process.html) | Matching against lists of choices: `Matcher`, `extractOne`, `cdist` and `cpdist` |
| [`rapidfuzz.utils`](https://rapidfuzz.github.io/RapidFuzz/reference/utils.html) | String preprocessing |


## Benchmark

Levenshtein distance between 1,000 queries and 100,000 strings (100 million comparisons), computed three ways:

- **One call per pair:** `Levenshtein.distance` called separately for every pair from Python. Already fast, since the scorer is optimized C++.
- **`Matcher.all`, one worker:** a single call for the whole batch. It avoids the per-call Python overhead and can use SIMD kernels. The time includes constructing the `Matcher`, i.e. preprocessing the choices.
- **`Matcher.all`, all cores:** the same with `workers=-1`, spreading the work over every CPU core.

<img src="https://raw.githubusercontent.com/rapidfuzz/RapidFuzz/main/docs/img/benchmark_readme.svg?sanitize=true" alt="Benchmark: Levenshtein distance with one call per pair, Matcher.all with one worker and Matcher.all with all cores">

Absolute numbers depend on string lengths, the metric and hardware. The chart is generated by [bench/benchmark_readme.py](bench/benchmark_readme.py), and benchmarks for the individual metrics are in the [documentation](https://rapidfuzz.github.io/RapidFuzz).

## Support the project

RapidFuzz is maintained in spare time. If it saves you time or runs in your production systems, sponsoring helps pay for bug fixes, reviews, releases and new features.

- [GitHub Sponsors](https://github.com/sponsors/maxbachmann) (monthly or one-time)
- [PayPal](https://www.paypal.com/donate/?hosted_button_id=VGWQBBD5CTWJU)

Companies that depend on RapidFuzz are especially welcome to sponsor.
