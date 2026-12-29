"""Draw the README charts from the saved results.

Run python -m benchmarks.charts after installing the charts extra.
"""

import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

RESULTS = Path(__file__).resolve().parent / "results"
OUTPUT = RESULTS.parents[1] / "docs" / "images"
TEXT, MUTED, GRID, BLUE = "#191919", "#666666", "#e4e4e4", "#257de0"

plt.rcdefaults()
plt.rcParams.update({
    "font.size": 10,
    "text.color": TEXT,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID,
    "xtick.color": MUTED,
    "ytick.color": TEXT,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    # Fixed identifiers keep the files identical when nothing has changed.
    "svg.hashsalt": "option-pricer",
})


def medians(session, target):
    """Return the median seconds for each version in a saved session."""
    results = json.loads((RESULTS / session / "results.json").read_text())["results"]
    return {row["version"]: row["median"] for row in results if row["target"] == target}


def save(figure, name):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    svg = io.StringIO()
    figure.savefig(svg, format="svg", metadata={"Date": None}, facecolor="white")
    plt.close(figure)
    # matplotlib ends some lines with a space, which Git warns about.
    text = "".join(line.rstrip() + "\n" for line in svg.getvalue().splitlines())
    (OUTPUT / name).write_text(text, encoding="utf-8", newline="\n")


def label(seconds):
    if seconds >= 60:
        return f"{seconds / 60:.0f} min"
    return f"{seconds * 1000:.0f} ms"


def time_to_target():
    plain = medians("baseline", 0.001)
    control = medians("numpy-control", 0.001)
    groups = [
        ("Plain Monte Carlo", False, [
            ("C++, 1 thread", plain["Plain C++"]),
            ("NumPy", plain["NumPy"]),
        ]),
        ("With the control variate", True, [
            ("C++, 1 thread", control["Control C++"]),
            ("NumPy", control["NumPy control"]),
            ("C++ with SIMD, 1 thread", control["SIMD C++ (1)"]),
            ("C++, 8 threads", control["Threaded C++ (8)"]),
            ("C++ with SIMD, 8 threads", control["SIMD C++ (8)"]),
        ]),
    ]
    figure, axes = plt.subplots(figsize=(8, 4.3), layout="constrained")
    positions, names, y = [], [], 0
    for title, measured, rows in groups:
        positions.append(y)
        names.append(title)
        for name, seconds in rows:
            y += 1
            positions.append(y)
            names.append(name)
            axes.plot(seconds, y, "o", markersize=9, color=BLUE, markeredgewidth=1.8,
                      markerfacecolor=BLUE if measured else "white")
            note = "" if measured else " (estimated)"
            axes.annotate(label(seconds) + note, (seconds, y), xytext=(10, 0),
                          textcoords="offset points", va="center")
        y += 1.5
    axes.set_xscale("log")
    axes.set_xlim(0.02, 9000)
    axes.xaxis.set_major_locator(FixedLocator([0.1, 1, 10, 100, 1000]))
    axes.xaxis.set_minor_locator(NullLocator())
    axes.set_xticklabels(["0.1 s", "1 s", "10 s", "100 s", "1,000 s"])
    axes.set_yticks(positions, names)
    headings = {title for title, _, _ in groups}
    for tick in axes.get_yticklabels():
        if tick.get_text() in headings:
            tick.set_fontweight("bold")
    axes.set_ylim(y - 0.8, -0.6)
    axes.tick_params(length=0)
    axes.grid(axis="x", color=GRID, linewidth=0.8)
    axes.spines["left"].set_visible(False)
    axes.set_xlabel("Time for a target of ±0.001 (each step is 10 times longer)")
    save(figure, "time-to-target.svg")


def thread_scaling():
    seconds = medians("threads", 0.0001)
    threads = [1, 2, 4, 8]
    speedups = [seconds["Threaded C++ (1)"] / seconds[f"Threaded C++ ({n})"] for n in threads]
    figure, axes = plt.subplots(figsize=(5.6, 3.6), layout="constrained")
    axes.plot(threads, threads, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)))
    axes.annotate("Perfect scaling", (6, 6), xytext=(-8, 6), textcoords="offset points",
                  ha="right", color=MUTED)
    axes.plot(threads, speedups, "o-", color=BLUE, linewidth=2, markersize=8)
    for n, speedup in zip(threads[1:], speedups[1:]):
        axes.annotate(f"{speedup:.1f}×", (n, speedup), xytext=(4, -16), textcoords="offset points")
    axes.set_xticks(threads)
    axes.set_yticks([0, 2, 4, 6, 8])
    axes.set_xlim(0.6, 8.8)
    axes.set_ylim(0, 8.6)
    axes.tick_params(length=0)
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    axes.spines["left"].set_visible(False)
    axes.set_xlabel("Threads")
    axes.set_ylabel("Speed-up over 1 thread")
    save(figure, "thread-scaling.svg")


if __name__ == "__main__":
    time_to_target()
    thread_scaling()
