"""
Updates the charts of the documentation in a reproducible environment.

Pick the charts to update; the measurement settings are constants in the benchmark files, so
updating a single chart later uses exactly the same parameters as updating all of them.

- pins the process to a single CPU, so the scheduler does not move it between cores
- fixes ``PYTHONHASHSEED`` and disables multithreaded numeric libraries
- warns about things that are known to make results noisy

Usage::

    python bench/run.py list
    python bench/run.py osa jaro          # update only these charts
    python bench/run.py all               # update everything
    python bench/run.py osa --cpu 3
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(BENCH_DIR))
from benchmark import BENCHMARKS  # noqa: E402

PARTIAL_RATIO = "partial_ratio"
# chart name -> command (relative to this directory) that updates the SVG in docs/
COMMANDS = {name: ["benchmark.py", "run", name] for name in BENCHMARKS}
COMMANDS[PARTIAL_RATIO] = ["benchmark_partial_ratio.py"]


def pin_cpu(cpu: int | None) -> None:
    if not hasattr(os, "sched_setaffinity"):
        print("warning: can not pin the CPU on this platform")
        return
    if cpu is None:
        cpu = max(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    print(f"pinned to CPU {cpu}")


def warn_about_environment() -> None:
    governor = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    if governor.exists() and governor.read_text().strip() != "performance":
        print(f"warning: CPU governor is '{governor.read_text().strip()}', 'performance' gives more stable results")
    if hasattr(os, "getloadavg") and os.getloadavg()[0] > 1.0:
        print(f"warning: system is under load (load average {os.getloadavg()[0]:.1f})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("charts", nargs="+", metavar="chart", help="'list', 'all' or names of charts")
    parser.add_argument("--cpu", type=int, help="CPU to pin to (default: the last available one)")
    args = parser.parse_args()

    if args.charts == ["list"]:
        print("\n".join(COMMANDS))
        return 0
    charts = list(COMMANDS) if args.charts == ["all"] else args.charts
    unknown = [c for c in charts if c not in COMMANDS]
    if unknown:
        parser.error(f"unknown chart(s) {unknown}, available: {', '.join(COMMANDS)}")

    pin_cpu(args.cpu)
    warn_about_environment()

    for chart in charts:
        print(f"\n== {chart}")
        command = [sys.executable, str(BENCH_DIR / COMMANDS[chart][0]), *COMMANDS[chart][1:]]
        if subprocess.run(command, check=False).returncode:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
