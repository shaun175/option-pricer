"""Benchmark the SPEC.md arithmetic Asian call on one machine."""

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import statistics
import subprocess
import sys
import time

if __name__ == "__main__":
    # Set library limits before importing NumPy.
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np

from reference import vectorised
from reference.formulas import Option

ROOT = Path(__file__).resolve().parents[1]
OPTION = Option()
REFERENCE = 5.78182
TARGETS = (0.001, 0.0001)
PILOT = 4096
BATCHES = (256, 1024, 4096, 16384)
NUMPY, PLAIN, CONTROL = "NumPy", "Plain C++", "Control C++"
NUMPY_CONTROL = "NumPy control"
THREADED = {n: f"Threaded C++ ({n})" for n in (1, 2, 4, 8)}
SIMD = {n: f"SIMD C++ ({n})" for n in (1, 8)}
THREADS = {label: n for group in (THREADED, SIMD) for n, label in group.items()}
CONTROLS = (CONTROL, *THREADED.values())
SIMD_COMPARISON = (CONTROL, THREADED[1], THREADED[8], *SIMD.values())
NUMPY_COMPARISON = (CONTROL, NUMPY_CONTROL, THREADED[8], *SIMD.values())
ALL_CONTROLS = (CONTROL, *THREADS)
WITH_PILOT = (*ALL_CONTROLS, NUMPY_CONTROL)
DEFAULT_VERSIONS = ("numpy", "plain", "control")


def check_build(build):
    cache = build / "CMakeCache.txt"
    if not cache.is_file():
        raise ValueError("Missing CMakeCache.txt. Configure a Release build first.")
    values = dict(re.findall(r"^(\w+):\w+=(.*)$", cache.read_text(), re.MULTILINE))
    source = values.get("CMAKE_HOME_DIRECTORY")
    if not source or Path(source).resolve() != ROOT:
        raise ValueError("CMake build directory belongs to a different or unknown source folder.")
    if values.get("CMAKE_BUILD_TYPE") != "Release" or values.get("CMAKE_CONFIGURATION_TYPES"):
        raise ValueError("Expected a single-configuration CMake Release build.")
    return values


def build_info(build):
    check_build(build)
    subprocess.run(["cmake", "--build", build, "--target", "option_pricer"], check=True)
    cache = check_build(build)
    version = ".".join(cache[f"CMAKE_CACHE_{part}_VERSION"] for part in ("MAJOR", "MINOR", "PATCH"))
    compiler = (build / "CMakeFiles" / version / "CMakeCXXCompiler.cmake").read_text()
    fields = dict(re.findall(r'set\(CMAKE_CXX_COMPILER_(ID|VERSION) "([^"]+)"', compiler))

    # Read the actual target flags, excluding include paths and compiler paths.
    make_flags = build / "CMakeFiles/pricer.dir/flags.make"
    if make_flags.exists():
        make = make_flags.read_text()
        flags = re.search(r"^CXX_FLAGS = (.+)$", make, re.MULTILINE)
        extra = re.search(r"simd\.cpp\.o_OPTIONS = (.+)$", make, re.MULTILINE)
        simd_flags = flags[1] + " " + extra[1].replace(";", " ") if flags and extra else None
    else:
        ninja = (build / "build.ninja").read_text()

        def source_flags(source):
            return re.search(rf"^build .*?pricer.dir/.*?/{source}\.cpp\.o: .*\n(?:  .*\n)*?  FLAGS = (.+)$",
                             ninja, re.MULTILINE)

        flags = source_flags("simulation")
        vector = source_flags("simd")
        simd_flags = vector[1] if vector else None
    if not flags or not simd_flags:
        raise ValueError("Cannot determine the C++ flags. Configure with Unix Makefiles.")

    def safe_flags(options):
        return " ".join(arg if arg.startswith("-") and not re.search(r"[/\\~]|^-D.*=", arg)
                        else "<redacted>" for arg in shlex.split(options))

    return {
        "compiler": f"{fields['ID']} {fields['VERSION']}",
        "build_type": cache["CMAKE_BUILD_TYPE"],
        "flags": safe_flags(flags[1]),
        "simd_flags": safe_flags(simd_flags),
    }


def environment(build):
    info = build_info(build)
    cpu = Path("/proc/cpuinfo").read_text()
    model = re.search(r"^model name\s*:\s*(.+)$", cpu, re.MULTILINE)
    release = platform.release().lower()
    git = ["git", "-C", ROOT]
    status = subprocess.check_output(git + ["status", "--porcelain", "--untracked-files=all"],
                                     text=True)
    return {
        **info,
        "processor": model[1] if model else platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "wsl": "microsoft" in release or "wsl" in release,
        "commit": subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip(),
        # Count Git status codes without collecting potentially personal file names.
        "uncommitted_changes": dict(Counter(line[:2] for line in status.splitlines())),
    }


def simulate(build, version, paths, seed, batch):
    if version == NUMPY:
        start = time.perf_counter()
        result = vectorised.simulate(OPTION, paths=paths, seed=seed, batch_size=batch)
        seconds = time.perf_counter() - start
        return dict(asdict(result), seconds=seconds, batch_size=batch)
    if version == NUMPY_CONTROL:
        start = time.perf_counter()
        result = vectorised.simulate_control_variate(
            OPTION, paths=paths, seed=seed, pilot_paths=PILOT, batch_size=batch)
        seconds = time.perf_counter() - start
        return dict(asdict(result), seconds=seconds, batch_size=batch)

    if version in THREADS:
        method = "simd" if version in SIMD.values() else "threaded"
    else:
        method = {PLAIN: "plain", CONTROL: "control"}[version]
    args = [build / "option_pricer", "--method", method, "--paths", str(paths), "--seed", str(seed)]
    if version in ALL_CONTROLS:
        args.extend(["--pilot-paths", str(PILOT)])
    if version in THREADS:
        args.extend(["--threads", str(THREADS[version])])
    output = subprocess.check_output(args, text=True)
    fields = dict(line.split(": ", 1) for line in output.splitlines())
    if int(fields["Paths"]) != paths or (
        version in ALL_CONTROLS and int(fields["Pilot paths"]) != PILOT
    ):
        raise ValueError("Unexpected C++ path count.")
    if version in THREADS and int(fields["Threads"]) != THREADS[version]:
        raise ValueError("Unexpected C++ thread count.")
    se = float(fields["Standard error"])
    result = dict(paths=paths, price=float(fields["Price"]), standard_error=se,
                  half_width=1.96 * se, seconds=float(fields["Time (seconds)"]))
    if version in ALL_CONTROLS:
        result.update(pilot_paths=PILOT, b=float(fields["b"]))
    return result


def required_paths(calibration, target):
    # At a fixed payoff variance the half-width falls as 1 / sqrt(main paths).
    return math.ceil(calibration["paths"] * (calibration["half_width"] / target) ** 2)


def stats(times, scale=1):
    q1, median, q3 = statistics.quantiles(times, n=4, method="inclusive")
    return dict(median=median * scale, q1=q1 * scale, q3=q3 * scale)


def save(folder, data):
    # Keep the last complete JSON snapshot readable even if a write is interrupted.
    temp = folder / "results.tmp"
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(folder / "results.json")


def compare_batches(run, quick, version):
    trials = {batch: [] for batch in BATCHES}
    for batch in BATCHES:
        run("batch warm-up", version, 16_384 if quick else 65_536, 50, batch)
    for i in range(3):
        for batch in BATCHES[i:] + BATCHES[:i]:
            trial = run("batch trial", version, 16_384 if quick else 262_144, 51 + i, batch)
            trials[batch].append(trial["seconds"])
    medians = {size: statistics.median(times) for size, times in trials.items()}
    best = min(medians, key=medians.get)
    return medians, best


def schedule(baselines, controls):
    selected = {version for version, _ in controls}
    simd = not selected.isdisjoint(SIMD.values())
    if simd or len(controls) == len(CONTROLS) * len(TARGETS):
        if NUMPY_CONTROL in selected:
            group = NUMPY_COMPARISON
        elif simd:
            group = SIMD_COMPARISON
        else:
            group = CONTROLS
        comparison = [job for job in controls if job[0] in group]
        controls = [job for job in controls if job[0] not in group]
        # Williams design: each position and each ordered pair of neighbours
        # occurs once across the ten rows. Keep extra workloads outside it.
        order = (0, 1, 9, 2, 8, 3, 7, 4, 6, 5)
        for i in range(10):
            yield 100 + i, [comparison[(j + i) % 10] for j in order]
            if simd:
                # Four extra short rounds per row. A Williams design for five needs
                # each row and its reverse to balance both positions and neighbours.
                short = comparison[::2]
                for k in range(4 * i, 4 * i + 4):
                    row = [short[(j + k // 2) % 5] for j in (0, 1, 4, 2, 3)]
                    yield 110 + k, row[::-1] if k % 2 else row

    if baselines or controls:
        # Preserve the original interleaving for the baseline comparison.
        configs = baselines[:1] + controls[:1] + baselines[1:] + controls[1:]
        for i in range(10):
            yield 100 + i, configs
            split = max(1, len(configs) // 2)
            configs = configs[split:] + configs[:split]


def benchmark(build, folder, quick, metadata, versions=DEFAULT_VERSIONS):
    title = "Quick check — NOT A BENCHMARK" if quick else "Option pricer benchmark"
    baselines = [name for key, name in (("numpy", NUMPY), ("plain", PLAIN)) if key in versions]
    groups = {"control": (CONTROL,), "threaded": CONTROLS, "simd": SIMD_COMPARISON,
              "numpy-control": NUMPY_COMPARISON}
    wanted = {name for key in versions for name in groups.get(key, ())}
    controls = tuple(name for name in (CONTROL, NUMPY_CONTROL, *THREADS) if name in wanted)
    selected = [*baselines, *controls]
    metadata = dict(metadata, threads=sorted({THREADS.get(v, 1) for v in selected}))
    data = dict(title=title, quick=quick, status="incomplete", environment=metadata,
                versions=selected,
                option=asdict(OPTION), reference=REFERENCE, runs=[])
    folder.mkdir(parents=True)
    print(f"{title} — benchmark-results/{folder.name}", flush=True)
    summary = folder / "summary.md"
    summary.write_text(f"# {title}\n\n**INCOMPLETE**\n")
    save(folder, data)

    def run(phase, version, paths, seed, batch=None):
        print(f"{phase}: {version}, {paths:,} paths, seed {seed}", flush=True)
        record = simulate(build, version, paths, seed, batch)
        record.update(phase=phase, version=version, seed=seed, threads=THREADS.get(version, 1))
        numbers = ("price", "standard_error", "half_width", "seconds")
        if (not all(math.isfinite(record[k]) for k in numbers)
                or record["standard_error"] <= 0 or record["seconds"] <= 0):
            raise ValueError("Simulation returned unreliable statistics.")
        if abs(record["price"] - REFERENCE) > 4 * record["standard_error"]:
            record["warning"] = (f"WARNING: {version} {phase}, seed {seed}, price {record['price']:.9g} "
                                 f"is more than 4 standard errors from {REFERENCE}.")
            print(record["warning"], file=sys.stderr)
        data["runs"].append(record)
        save(folder, data)
        return record

    calibration = 16_384 if quick else 1_000_000
    base = 4096 if quick else 4_000_000
    best = None
    numpy_version = next((v for v in (NUMPY, NUMPY_CONTROL) if v in selected), None)
    if numpy_version:
        medians, best = compare_batches(run, quick, numpy_version)
        data.update(batch_medians=medians, batch_size=best)

    plain_counts, control_counts = [], []
    if baselines:
        version = PLAIN if PLAIN in baselines else NUMPY
        plain = run("calibration", version, calibration, 42, best)
        plain_counts = [base, base] if quick else [required_paths(plain, h) for h in TARGETS]
    if controls:
        control = run("calibration", CONTROL, calibration, 42)
        control_counts = ([2048, 8192] if quick else
                          [required_paths(control, h) for h in TARGETS])

    baseline_jobs = [(version, base) for version in baselines]
    control_jobs = [(version, n) for version in controls for n in control_counts]
    times = {job: [] for job in baseline_jobs + control_jobs}
    for version, paths in times:
        run("warm-up", version, min(paths, 500_000), 60, best)
    for seed, jobs in schedule(baseline_jobs, control_jobs):
        for version, paths in jobs:
            sample = run("timed", version, paths, seed, best)
            times[version, paths].append(sample["seconds"])

    checks = {}
    for version in baselines:
        longer = run("scaling check", version, 10 * base, 200, best)
        measured = stats(times[version, base])
        predicted = measured["median"] * 10
        checks[version] = dict(measured=measured, predicted=predicted, actual=longer["seconds"],
                               difference_pct=100 * (longer["seconds"] / predicted - 1))
    data["scaling_checks"] = checks
    data["results"] = results(times, base, plain_counts, control_counts, quick, selected)
    report = format_summary(data)
    summary.write_text(report)
    data["status"] = "complete"
    save(folder, data)
    print(report)


def results(times, base, plain_counts, control_counts, quick, selected):
    medians = {job: statistics.median(samples) for job, samples in times.items()}
    rows = []
    for i, h in enumerate(TARGETS):
        for version in selected:
            control = version in WITH_PILOT
            if quick and i > 0 and not control:
                continue
            paths = control_counts[i] if control else plain_counts[i]
            measured = paths if control else base
            median = medians[version, measured]
            if control:
                # Subtract medians to cancel the fixed pilot in the marginal cost.
                small, large = control_counts
                cost = (medians[version, large] - medians[version, small]) / (large - small)
            else:
                cost = median / base
            row = dict(version=version, threads=THREADS.get(version, 1),
                       target=None if quick else h, main_paths=paths, timed_paths=measured,
                       pilot_paths=PILOT if control else 0, seconds_per_path=cost,
                       runs=len(times[version, measured]), extrapolated=paths != measured,
                       **stats(times[version, measured], paths / measured))
            compared = {}
            if control and version != NUMPY_CONTROL:
                compared["speedup_vs_numpy_control"] = NUMPY_CONTROL
            if version in THREADS:
                compared["speedup_vs_control"] = CONTROL
                if version in SIMD.values():
                    compared["speedup_vs_threaded"] = THREADED[row["threads"]]
                else:
                    compared["speedup_vs_one_thread"] = THREADED[1]
            # Only compare configurations measured in this session.
            row.update((key, medians[baseline, paths] / median)
                       for key, baseline in compared.items() if (baseline, paths) in medians)
            rows.append(row)
    return rows


def format_summary(data):
    lines = [
        f"# {data['title']}", "",
        "Times in seconds. Control totals include the pilot.",
        ("Reduced path counts for checking the script only." if data["quick"] else
         "Main path counts for each 95% half-width target come from calibration."),
        "", "| Version | Target | Main paths | Pilot | Runs | µs/main path | Median | Q1–Q3 | Timing | vs NumPy control | vs control | vs threaded 1 | vs threaded (same thread count) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for row in data["results"]:
        label = "Extrapolated" if row["extrapolated"] else "Measured"
        ratios = " | ".join(f"{row[key]:.3f}×" if key in row else "—" for key in
                            ("speedup_vs_numpy_control", "speedup_vs_control",
                             "speedup_vs_one_thread", "speedup_vs_threaded"))
        lines.append(f"| {row['version']} | {row['target'] or '—'} | {row['main_paths']:,} "
                     f"| {row['pilot_paths']:,} | {row['runs']} | {row['seconds_per_path'] * 1e6:.4g} "
                     f"| {row['median']:.5g} | {row['q1']:.5g}–{row['q3']:.5g} | {label} | {ratios} |")
    if CONTROL in data["versions"]:
        lines.extend(["", "Control cost per main path is the slope between the two measured medians."])
    if any(version in THREADS for version in data["versions"]):
        lines.extend(["", "Speedups divide each baseline median by the row median "
                      "at the same path count. Values below 1× indicate a slowdown."])
    if "batch_size" in data:
        lines.extend(["", f"NumPy batch medians (s), selected **{data['batch_size']}**", ""])
        for batch, seconds in data["batch_medians"].items():
            lines.append(f"- {batch:,} — {seconds:.5g}")
    if data["scaling_checks"]:
        base = data["results"][0]["timed_paths"]
        lines.extend(["", f"Scaling checks from {base:,} to {10 * base:,} paths", ""])
    for version, check in data["scaling_checks"].items():
        sample = check["measured"]
        lines.append(f"- {version} — short median {sample['median']:.5g} s "
                     f"(Q1–Q3 {sample['q1']:.5g}–{sample['q3']:.5g} s), "
                     f"long run {check['actual']:.5g} s measured vs "
                     f"{check['predicted']:.5g} s extrapolated ({check['difference_pct']:+.2f}%)")
    lines.extend(["", "## Environment", ""])
    names = {"numpy": "NumPy", "wsl": "WSL", "commit": "Git commit"}
    for key, value in data["environment"].items():
        if key == "uncommitted_changes":
            value = f"`{value}`" if value else "clean"
        label = names.get(key, key.replace("_", " ").capitalize())
        lines.append(f"- {label} — {value}")
    for record in data["runs"]:
        if "warning" in record:
            lines.extend(["", f"**{record['warning']}**"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", required=True, type=Path)
    parser.add_argument("--quick", action="store_true", help="smoke test only")
    parser.add_argument("--versions", nargs="+", choices=(*DEFAULT_VERSIONS, "threaded", "simd", "numpy-control"),
                        default=DEFAULT_VERSIONS,
                        help="default: numpy plain control. threaded includes control and 1, 2, 4, 8 threads. "
                             "simd compares control, threaded and SIMD at 1 and 8 threads. "
                             "numpy-control compares NumPy and C++ using the same control variate")
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = ROOT / "benchmark-results" / stamp
    try:
        metadata = environment(args.build_dir)
        benchmark(args.build_dir, folder, args.quick, metadata, args.versions)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Benchmark stopped: {error}\n")


if __name__ == "__main__":
    main()
