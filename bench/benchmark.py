"""
Benchmarks of the string metrics in ``rapidfuzz.distance`` compared to other libraries.

The runtime of a single comparison is measured for increasing string lengths and the result is
written directly to the SVG which is used in the documentation (``docs/reference/distance/img``).

The measurement settings are constants in this file, so all charts are always generated the same
way. To run all benchmarks with a reproducible environment use ``bench/run.py``.

Usage::

    python bench/benchmark.py list
    python bench/benchmark.py run                      # all benchmarks
    python bench/benchmark.py run jaro osa             # only some
    python bench/benchmark.py run osa --output /tmp    # write the SVGs somewhere else

Third party libraries which are not installed are skipped (see ``bench/requirements.txt``).
"""

from __future__ import annotations

import importlib
import math
import random
import string
import timeit
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import click
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------------------------
# settings: do not change them without regenerating all charts
# ----------------------------------------------------------------------------------------------
SEED = 18
# number of string pairs per length
COUNT = 300
STEP = 4
# the minimum runtime of a single measurement. The amount of calls per measurement is increased until
# this is reached, which reduces the noise for short running functions
MIN_RUNTIME = 0.05
REPEAT = 7
CHARACTERS = string.ascii_letters + string.digits + string.whitespace + string.punctuation

DOCS_IMG = Path(__file__).resolve().parent.parent / "docs" / "reference" / "distance" / "img"

Scorer = Callable[[str, str], object]


def _attr(module: str, name: str) -> Callable[[], Scorer]:
    """lazily import ``module.name``, so a missing library only skips its own line in the chart"""
    return lambda: getattr(importlib.import_module(module), name)


def _rapidfuzz(module: str, name: str = "distance") -> Callable[[], Scorer]:
    return _attr(f"rapidfuzz.distance.{module}", name)


def _edlib() -> Scorer:
    edlib = importlib.import_module("edlib")
    return edlib.align


@dataclass
class Benchmark:
    output: str  # file name of the SVG in the documentation
    title: str
    max_length: int
    # label -> function returning the scorer. The first one is the RapidFuzz implementation
    libraries: dict[str, Callable[[], Scorer]] = field(default_factory=dict)
    # slow libraries are only benchmarked up to this length (label -> length)
    library_max_length: dict[str, int] = field(default_factory=dict)


BENCHMARKS: dict[str, Benchmark] = {
    "jaro": Benchmark(
        "jaro.svg",
        "Performance comparison of the\nJaro similarity",
        256,
        {
            "RapidFuzz": _rapidfuzz("Jaro", "similarity"),
            "jellyfish": _attr("jellyfish", "jaro_similarity"),
        },
        {"jellyfish": 128},
    ),
    "jaro_winkler": Benchmark(
        "jaro_winkler.svg",
        "Performance comparison of the\nJaroWinkler similarity",
        256,
        {
            "RapidFuzz": _rapidfuzz("JaroWinkler", "similarity"),
            "jellyfish": _attr("jellyfish", "jaro_winkler_similarity"),
        },
        {"jellyfish": 128},
    ),
    "osa": Benchmark(
        "osa.svg",
        "Performance comparison of the\nOSA distance",
        256,
        {
            "RapidFuzz": _rapidfuzz("OSA"),
            "pyxdameraulevenshtein": _attr("pyxdameraulevenshtein", "damerau_levenshtein_distance"),
        },
        {"pyxdameraulevenshtein": 16},
    ),
    "damerau_levenshtein": Benchmark(
        "damerau_levenshtein.svg",
        "Performance comparison of the\nDamerauLevenshtein distance",
        256,
        {
            "RapidFuzz": _rapidfuzz("DamerauLevenshtein"),
            "jellyfish": _attr("jellyfish", "damerau_levenshtein_distance"),
        },
    ),
    "uniform_levenshtein": Benchmark(
        "uniform_levenshtein.svg",
        "Performance comparison of the\nuniform Levenshtein distance",
        512,
        {
            "RapidFuzz": _rapidfuzz("Levenshtein"),
            "polyleven": _attr("polyleven", "levenshtein"),
            "edlib": _edlib,
            "jellyfish": _attr("jellyfish", "levenshtein_distance"),
        },
        {"jellyfish": 128},
    ),
    "indel_levenshtein": Benchmark(
        "indel_levenshtein.svg",
        "Performance comparison of the\nIndel distance",
        512,
        {
            "RapidFuzz": _rapidfuzz("Indel"),
        },
    ),
}


def make_dataset(lengths: list[int]) -> list[list[tuple[str, str]]]:
    """random string pairs for each length. Identical for every run"""
    rng = random.Random(SEED)
    return [
        [("".join(rng.choices(CHARACTERS, k=length)), "".join(rng.choices(CHARACTERS, k=length))) for _ in range(COUNT)]
        for length in lengths
    ]


def measure(scorer: Scorer, pairs: list[tuple[str, str]]) -> float:
    """runtime of a single call in microseconds"""

    def func() -> None:
        for a, b in pairs:
            scorer(a, b)

    timer = timeit.Timer(func)
    number = 1
    while True:
        best = min(timer.repeat(repeat=REPEAT, number=number))
        if best >= MIN_RUNTIME:
            return best / number / len(pairs) * 1000 * 1000
        number = math.ceil(number * max(2, MIN_RUNTIME / max(best, 1e-9)))


def run_benchmark(bench: Benchmark) -> tuple[list[int], dict[str, list[float]]]:
    """returns the lengths and the runtimes per library. A library can have fewer results than lengths"""
    lengths = list(range(0, bench.max_length + 1, STEP))
    dataset = make_dataset(lengths)

    results: dict[str, list[float]] = {}
    for label, load in bench.libraries.items():
        try:
            scorer = load()
        except ImportError:
            if label == "RapidFuzz":
                raise
            print(f"  skipping {label}: not installed")
            continue

        print(f"  benchmarking {label}")
        max_length = bench.library_max_length.get(label, bench.max_length)
        results[label] = [
            measure(scorer, pairs) for length, pairs in zip(lengths, dataset, strict=True) if length <= max_length
        ]
    return lengths, results


def plot(bench: Benchmark, lengths: list[int], results: dict[str, list[float]], path: Path) -> None:
    fig, ax = plt.subplots()
    for label, runtimes in results.items():
        ax.plot(lengths[: len(runtimes)], runtimes, label=label)

    # "in different libraries" only makes sense when there is something to compare to
    ax.set_title(bench.title + (" in different libraries" if len(results) > 1 else ""))
    ax.set_xlabel("string length [in characters]")
    ax.set_ylabel("runtime [μs]")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.set_xticks(list(range(0, bench.max_length + 1, 64)))
    # about 10 gridlines, the matplotlib default (5-8) is too coarse for the tall charts
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=10))
    ax.legend()
    ax.grid()
    fig.tight_layout()
    # no date in the metadata and a fixed salt for the ids keep the diffs of regenerated charts small
    with mpl.rc_context({"svg.hashsalt": "rapidfuzz"}):
        fig.savefig(path, format="svg", metadata={"Date": None})
    plt.close(fig)


@click.group()
def cli() -> None:
    pass


@cli.command("list")
def list_benchmarks() -> None:
    """list the available benchmarks"""
    for name, bench in BENCHMARKS.items():
        print(f"{name:22} -> docs/reference/distance/img/{bench.output}")


@cli.command()
@click.argument("names", nargs=-1, type=click.Choice(list(BENCHMARKS)))
@click.option(
    "--output",
    type=click.Path(file_okay=False, path_type=Path),
    default=DOCS_IMG,
    show_default=True,
    help="directory the SVGs are written to",
)
def run(names: tuple[str, ...], output: Path) -> None:
    """run the given benchmarks (default: all) and update their SVGs"""
    output.mkdir(parents=True, exist_ok=True)
    for name in names or BENCHMARKS:
        bench = BENCHMARKS[name]
        print(f"{name}:")
        lengths, results = run_benchmark(bench)
        path = output / bench.output
        plot(bench, lengths, results, path)
        print(f"  saved {path}")


if __name__ == "__main__":
    cli()
