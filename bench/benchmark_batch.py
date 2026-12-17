"""
Benchmark of the batch APIs: the Levenshtein distance matrix between two lists of strings for
increasing string lengths.

Compared are ``process.cdist`` (single threaded and using all cores) and, when installed, the batched
Levenshtein engine of StringZilla (``pip install stringzilla stringzillas-cpus``), also single threaded
and using all cores. With ``stringzillas-cuda`` instead of ``stringzillas-cpus`` it also runs on the GPU. Every implementation computes the same full ``queries x choices`` matrix and the
results are verified to be identical.

The reported value is the runtime per string pair, so the charts are comparable with the ones of
``bench/benchmark.py`` which measure a single call.

Usage::

    python bench/benchmark_batch.py [--output docs/img/benchmark_batch.svg]
"""

from __future__ import annotations

import argparse
import gc
import math
import random
import string
import timeit
from collections.abc import Callable
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist

SEED = 18
# length -> (number of queries, number of choices). The batch shrinks for long strings, since the
# runtime of a single pair grows quadratically with the length
BATCH_SIZES = {
    4: (100, 2000),
    8: (100, 2000),
    16: (100, 2000),
    32: (100, 2000),
    64: (100, 2000),
    128: (100, 2000),
    256: (100, 2000),
    1024: (50, 200),
    4096: (32, 256),
    20000: (16, 64),
}
LENGTHS = list(BATCH_SIZES)
CHARACTERS = string.ascii_lowercase
MIN_RUNTIME = 0.1
REPEAT = 3


def make_strings(length: int, count: int, rng: random.Random) -> list[str]:
    return ["".join(rng.choices(CHARACTERS, k=length)) for _ in range(count)]


Engine = Callable[[], np.ndarray]


def engine_factories(queries: list[str], choices: list[str]) -> dict[str, Callable[[], Engine]]:
    """
    Factories creating the engine of every library. An engine is only created right before it is measured and
    released afterwards: the worker threads of a live StringZilla device scope compete with the threads of the
    other libraries, which makes their multithreaded runs up to 5x slower
    """
    factories: dict[str, Callable[[], Engine]] = {
        "RapidFuzz cdist\n1 worker": lambda: lambda: cdist(queries, choices, scorer=Levenshtein.distance, workers=1),
        "RapidFuzz cdist\nall cores": lambda: lambda: cdist(queries, choices, scorer=Levenshtein.distance, workers=-1),
    }
    try:
        import stringzilla as sz
        import stringzillas as szs
    except ImportError:
        print("skipping StringZilla: not installed (pip install stringzilla stringzillas-cpus)")
        return factories

    def stringzilla(**device: int) -> Engine:
        scope = szs.DeviceScope(**device)
        engine = szs.LevenshteinDistancesUTF8(capabilities=scope)

        # converting the input to sz.Strs is part of the call, like the preprocessing in cdist
        def func() -> np.ndarray:
            return engine(sz.Strs(queries), sz.Strs(choices), device=scope).astype(np.int64)

        return func

    factories["StringZilla\n1 core"] = lambda: stringzilla(cpu_cores=1)
    factories["StringZilla\nall cores"] = lambda: stringzilla(cpu_cores=0)
    # the GPU is only available with ``pip install stringzillas-cuda`` and a CUDA capable device
    if "cuda" in szs.__capabilities__:
        factories["StringZilla\nGPU"] = lambda: stringzilla(gpu_device=0)
    return factories


def measure(func: Callable[[], object], pairs: int) -> float:
    """runtime per string pair in nanoseconds"""
    timer = timeit.Timer(func)
    number = 1
    while True:
        best = min(timer.repeat(repeat=REPEAT, number=number))
        if best >= MIN_RUNTIME:
            return best / number / pairs * 1e9
        number = math.ceil(number * max(2, MIN_RUNTIME / max(best, 1e-9)))


def run() -> dict[str, list[float]]:
    rng = random.Random(SEED)
    results: dict[str, list[float]] = {}
    for length in LENGTHS:
        n_queries, n_choices = BATCH_SIZES[length]
        queries = make_strings(length, n_queries, rng)
        choices = make_strings(length, n_choices, rng)

        reference = None
        for label, make_engine in engine_factories(queries, choices).items():
            func = make_engine()
            result = np.asarray(func())
            if reference is None:
                reference = result
            elif not np.array_equal(result, reference):
                msg = f"{label!r} computed different distances for length {length}"
                raise RuntimeError(msg)
            results.setdefault(label, []).append(measure(func, n_queries * n_choices))
            # release the engine and its threads before the next one is measured
            del func
            gc.collect()
        print(
            f"length {length:>4}: " + ", ".join(f"{k.replace(chr(10), ' ')}={v[-1]:.1f}ns" for k, v in results.items())
        )
    return results


def plot(results: dict[str, list[float]], output: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    for label, runtimes in results.items():
        ax.plot(LENGTHS, runtimes, marker="o", label=label.replace("\n", " "))
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(LENGTHS)
    ax.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.set_xlabel("string length [in characters]")
    ax.set_ylabel("runtime per string pair [ns]")
    ax.set_title("Levenshtein distance matrix between two lists of strings\n(the lower the better)")
    ax.grid(which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    with mpl.rc_context({"svg.hashsalt": "rapidfuzz"}):
        fig.savefig(output, format="svg", metadata={"Date": None})
    plt.close(fig)
    print(f"saved {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent.parent / "docs" / "img" / "benchmark_batch.svg",
        help="path of the generated SVG",
    )
    args = parser.parse_args()
    plot(run(), args.output)


if __name__ == "__main__":
    main()
