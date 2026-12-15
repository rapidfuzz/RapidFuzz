"""
Generates the headline benchmark chart used in the README.

It compares different ways of computing the Levenshtein distance between many
strings:

* calling the (C++ based) scorer once per string pair from Python
* ``process.Matcher.all`` single threaded
* ``process.Matcher.all`` using all cores

The ``Matcher`` is constructed inside the timed section, so its preprocessing cost is included.

Usage::

    python bench/benchmark_readme.py [--output docs/img/benchmark_readme.svg]
"""

from __future__ import annotations

import argparse
import os
import platform
import random
import string
from pathlib import Path
from timeit import repeat

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import Matcher

SEED = 18
N_CHOICES = 100_000
N_QUERIES = 1000
MIN_LENGTH = 5
MAX_LENGTH = 20
REPEATS = 3

COLORS = ["xkcd:coral", "#6495ED", "#2E5CB8"]


def generate_words(count: int) -> list[str]:
    rng = random.Random(SEED)
    return [
        "".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(MIN_LENGTH, MAX_LENGTH)))
        for _ in range(count)
    ]


def get_platform() -> str:
    cpu_count = os.cpu_count()
    return f"Python {platform.python_version()} on {platform.system()} ({platform.machine()}, {cpu_count} threads)"


def best_time(func) -> float:
    return min(repeat(func, number=1, repeat=REPEATS))


def run() -> tuple[list[str], list[float]]:
    words = generate_words(N_CHOICES)
    queries = words[:: len(words) // N_QUERIES][:N_QUERIES]
    total = len(words) * len(queries)

    distance = Levenshtein.distance

    def one_call_per_pair():
        for query in queries:
            for word in words:
                distance(query, word)

    def matcher_single():
        Matcher(words, distance).all(queries, workers=1)

    def matcher_all_cores():
        Matcher(words, distance).all(queries, workers=-1)

    benchmarks = [
        ("one call\nper pair", one_call_per_pair),
        ("Matcher.all\nworkers=1", matcher_single),
        ("Matcher.all\nworkers=-1", matcher_all_cores),
    ]

    labels = []
    throughput = []
    for label, func in benchmarks:
        sec = best_time(func)
        calls = total / sec
        labels.append(label)
        throughput.append(calls)
        print(f"{label.replace(chr(10), ' '):>40}: {calls:>16,.0f} pairs/s")

    return labels, throughput


def plot(labels: list[str], throughput: list[float], output: str) -> None:
    plt.rc("font", size=13)

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(labels, throughput, color=COLORS[: len(labels)], width=0.6)

    baseline = throughput[0]
    for bar, value in zip(bars, throughput, strict=True):
        ax.annotate(
            f"{value / baseline:,.0f}x" if value != baseline else "1x",
            xy=(bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    ax.set_ylabel("string pairs compared per second")
    ax.set_title(
        f"Levenshtein distance, {N_QUERIES} queries x {N_CHOICES:,} strings\n(the larger the better)",
        fontsize=15,
    )
    ax.get_yaxis().set_major_formatter(mpl.ticker.FuncFormatter(lambda x, _: format(int(x), ",")))
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(top=max(throughput) * 1.12)
    fig.text(
        0.99,
        0.005,
        f"{get_platform()}; random lowercase strings of length {MIN_LENGTH}-{MAX_LENGTH}",
        ha="right",
        va="bottom",
        fontsize=8,
        color="gray",
    )
    fig.tight_layout()
    fig.savefig(output, format="svg")
    print(f"saved {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--output",
        default=Path(__file__).parent.parent / "docs" / "img" / "benchmark_readme.svg",
        help="path of the generated SVG",
    )
    args = parser.parse_args()

    print("System:", get_platform())
    labels, throughput = run()
    plot(labels, throughput, args.output)


if __name__ == "__main__":
    main()
