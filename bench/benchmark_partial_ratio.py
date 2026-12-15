"""
Generates the runtime chart for ``fuzz.partial_ratio`` used in the documentation.

For a couple of needle lengths (length of the shorter string) it measures the runtime
for increasing lengths of the longer string.

Usage::

    python bench/benchmark_partial_ratio.py [--output docs/reference/img/partial_ratio.svg]
"""

from __future__ import annotations

import argparse
import random
import string
import timeit
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

from rapidfuzz import fuzz

SEED = 18
NEEDLE_LENGTHS = [64, 128, 256, 512]
STEP = 32
MAX_LENGTH = 2048
# number of random strings per length
COUNT = 1000
REPEATS = 10
PASSES = 2

CHARACTERS = string.ascii_letters + string.digits + string.whitespace + string.punctuation


def benchmark(needle: str, lengths: list[int], rng: random.Random) -> list[float]:
    """runtime of a single call in microseconds"""
    # use prefixes of the same strings for all lengths, so the results are comparable
    # between neighboring lengths
    base = ["".join(rng.choice(CHARACTERS) for _ in range(max(lengths))) for _ in range(COUNT)]
    results = [float("inf")] * len(lengths)
    # repeat the whole measurement and keep the best result of each length, so short
    # disturbances of the system do not show up as spikes
    for _ in range(PASSES):
        for i, length in enumerate(lengths):
            haystacks = [s[:length] for s in base]

            def func(haystacks=haystacks):
                for haystack in haystacks:
                    fuzz.partial_ratio(needle, haystack)

            runtime = min(timeit.repeat(func, number=1, repeat=REPEATS)) / COUNT
            results[i] = min(results[i], runtime * 1000 * 1000)
    return results


def run() -> dict[int, tuple[list[int], list[float]]]:
    rng = random.Random(SEED)
    results = {}
    for needle_length in NEEDLE_LENGTHS:
        needle = "".join(rng.choice(CHARACTERS) for _ in range(needle_length))
        # the case of two strings with the same length is a special case, so start with longer strings
        lengths = list(range(needle_length + STEP, MAX_LENGTH + 1, STEP))
        runtimes = benchmark(needle, lengths, rng)
        results[needle_length] = (lengths, runtimes)
        print(f"needle length {needle_length}: {runtimes[0]:.1f} µs -> {runtimes[-1]:.1f} µs")
    return results


def plot(results: dict[int, tuple[list[int], list[float]]], output: str) -> None:
    fig, ax = plt.subplots()
    for needle_length, (lengths, runtimes) in results.items():
        ax.plot(lengths, runtimes, label=f"needle length {needle_length}")

    ax.set_title("Performance comparison of the\npartial_ratio for different needle lengths")
    ax.set_xlabel("string length [in characters]")
    ax.set_ylabel("runtime [μs]")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.set_xticks(list(range(0, MAX_LENGTH + 1, 256)))
    ax.legend(loc="upper left")
    ax.grid()
    fig.tight_layout()
    fig.savefig(output, format="svg")
    print(f"saved {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--output",
        default=Path(__file__).parent.parent / "docs" / "reference" / "img" / "partial_ratio.svg",
        help="path of the generated SVG",
    )
    args = parser.parse_args()
    plot(run(), args.output)


if __name__ == "__main__":
    main()
