import json
import subprocess

import pytest

from benchmarks import benchmark as bench


def test_required_paths_round_up_and_scale_with_inverse_square():
    calibration = {"paths": 1000, "half_width": 0.002}
    assert bench.required_paths(calibration, 0.001) == 4000
    assert bench.required_paths(calibration, 0.0001) == 400_000
    assert bench.required_paths(calibration, 0.003) == 445


def test_scaled_quartiles():
    assert bench.stats(range(1, 11), 10) == {"median": 55, "q1": 32.5, "q3": 77.5}


def test_control_uses_cpp_elapsed_time_and_main_error(monkeypatch, tmp_path):
    def output(args, text):
        assert args == [tmp_path / "option_pricer", "--method", "control", "--paths", "8000",
                        "--seed", "4", "--pilot-paths", "4096"]
        return ("Price: 5.78\nStandard error: 0.002\n95% range: [5.77, 5.79]\n"
                "Paths: 8000\nPilot paths: 4096\nb: 1.02\nTime (seconds): 3.5\n")

    monkeypatch.setattr(subprocess, "check_output", output)
    result = bench.simulate(tmp_path, bench.CONTROL, 8000, 4, None)
    assert result["seconds"] == 3.5
    assert result["half_width"] == pytest.approx(1.96 * 0.002)
    assert result["pilot_paths"] == 4096


def test_reject_wrong_build_before_running_cmake(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("must reject the build before invoking CMake")

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(ValueError, match="Release"):
        bench.build_info(tmp_path)
    cache = tmp_path / "CMakeCache.txt"
    cache.write_text(f"CMAKE_HOME_DIRECTORY:INTERNAL={bench.ROOT}\nCMAKE_BUILD_TYPE:STRING=Debug\n")
    with pytest.raises(ValueError, match="Release"):
        bench.build_info(tmp_path)
    cache.write_text(f"CMAKE_HOME_DIRECTORY:INTERNAL={tmp_path}\nCMAKE_BUILD_TYPE:STRING=Release\n")
    with pytest.raises(ValueError, match="source folder"):
        bench.build_info(tmp_path)


def test_failed_rebuild_stops_benchmark(tmp_path, monkeypatch):
    (tmp_path / "CMakeCache.txt").write_text(
        f"CMAKE_HOME_DIRECTORY:INTERNAL={bench.ROOT}\nCMAKE_BUILD_TYPE:STRING=Release\n")

    def fail(args, check):
        assert args == ["cmake", "--build", tmp_path, "--target", "option_pricer"]
        assert check
        raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        bench.build_info(tmp_path)


def synthetic_run(build, version, paths, seed, batch):
    # Synthetic fixed pilot cost plus a linear main cost. NumPy wins at batch 1024.
    if version == bench.CONTROL:
        seconds = 1 + paths * 3e-6
        width = 0.0005
    else:
        seconds = paths * (1e-6 if version == bench.NUMPY and batch == 1024 else 2e-6)
        width = 0.016
    if seed == 200:
        seconds *= 1.1
    return dict(paths=paths, seconds=seconds, half_width=width, standard_error=width / 1.96,
                price=bench.REFERENCE, batch_size=batch)


def test_full_schedule_and_estimates(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "simulate", synthetic_run)
    folder = tmp_path / "results"
    bench.benchmark(tmp_path, folder, False, {})
    data = json.loads((folder / "results.json").read_text())
    assert data["status"] == "complete"
    assert set(data["batch_medians"]) == {"256", "1024", "4096", "16384"}
    assert data["batch_size"] == 1024
    timed = [r for r in data["runs"] if r["phase"] == "timed"]
    assert len(timed) == 40
    for i in range(0, 40, 4):
        assert {r["version"] for r in timed[i:i+4]} == {bench.NUMPY, bench.PLAIN, bench.CONTROL}
    assert all(a["version"] != b["version"] for a, b in zip(timed, timed[1:]))
    for version in (bench.NUMPY, bench.PLAIN):
        assert [r["paths"] for r in timed if r["version"] == version] == [4_000_000] * 10
        checks = [r for r in data["runs"] if r["phase"] == "scaling check" and r["version"] == version]
        assert [r["paths"] for r in checks] == [40_000_000]
        assert data["scaling_checks"][version]["difference_pct"] == pytest.approx(10)

    rows = {(r["version"], r["target"]): r for r in data["results"]}
    for target, factor in [(0.001, 1), (0.0001, 100)]:
        numpy = rows[bench.NUMPY, target]
        plain = rows[bench.PLAIN, target]
        assert numpy["main_paths"] == plain["main_paths"] == 256_000_000 * factor
        assert numpy["extrapolated"] and plain["extrapolated"]
        assert numpy["median"] == 256 * factor
        assert plain["median"] == 512 * factor
        control = rows[bench.CONTROL, target]
        assert not control["extrapolated"]
        assert control["main_paths"] == control["timed_paths"] == 250_000 * factor
        assert control["median"] == 1 + 0.75 * factor
        assert control["seconds_per_path"] == pytest.approx(3e-6)


def test_interrupt_preserves_results_and_warnings(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "results"

    def interrupted(*args):
        data = json.loads((folder / "results.json").read_text())
        if len(data["runs"]) == 2:
            raise KeyboardInterrupt
        run = synthetic_run(*args)
        run["price"] += (5 if data["runs"] else 3) * run["standard_error"]
        return run

    monkeypatch.setattr(bench, "simulate", interrupted)
    with pytest.raises(KeyboardInterrupt):
        bench.benchmark(tmp_path, folder, True, {})
    data = json.loads((folder / "results.json").read_text())
    assert data["status"] == "incomplete" and "NOT A BENCHMARK" in data["title"]
    assert "INCOMPLETE" in (folder / "summary.md").read_text()
    first, second = data["runs"]
    assert "warning" not in first
    assert "4 standard errors" in second["warning"]
    assert second["warning"] in capsys.readouterr().err


def test_threaded_command_and_counts(monkeypatch, tmp_path):
    def output(args, text):
        assert args == [tmp_path / "option_pricer", "--method", "threaded", "--paths", "8000",
                        "--seed", "4", "--pilot-paths", "4096", "--threads", "8"]
        return ("Price: 5.78\nStandard error: 0.002\nPaths: 8000\nPilot paths: 4096\n"
                "b: 1.02\nThreads: 8\nTime (seconds): 3.5\n")

    monkeypatch.setattr(subprocess, "check_output", output)
    result = bench.simulate(tmp_path, bench.THREADED[8], 8000, 4, None)
    assert result["seconds"] == 3.5
    assert result["pilot_paths"] == 4096
    assert result["b"] == 1.02


def test_threaded_schedule_and_both_speedups(tmp_path, monkeypatch):
    # Include a one-thread overhead and an eight-thread slowdown relative to four.
    factors = {1: 1.1, 2: 0.6, 4: 0.35, 8: 0.4}

    def simulate(build, version, paths, seed, batch):
        assert version in bench.CONTROLS
        sample = synthetic_run(build, bench.CONTROL, paths, seed, batch)
        if version in bench.THREADS:
            sample["seconds"] *= factors[bench.THREADS[version]]
        return sample

    monkeypatch.setattr(bench, "simulate", simulate)
    folder = tmp_path / "results"
    bench.benchmark(tmp_path, folder, False, {}, ["threaded"])
    data = json.loads((folder / "results.json").read_text())
    assert data["environment"]["threads"] == [1, 2, 4, 8]
    assert "batch_size" not in data and not data["scaling_checks"]
    assert [run["version"] for run in data["runs"] if run["phase"] == "calibration"] == [bench.CONTROL]
    timed = [run for run in data["runs"] if run["phase"] == "timed"]
    assert len(timed) == 100
    jobs = {(v, n) for v in bench.CONTROLS for n in (250_000, 25_000_000)}
    rounds = []
    for i in range(10):
        samples = timed[i * 10:i * 10 + 10]
        assert {sample["seed"] for sample in samples} == {100 + i}
        row = [(sample["version"], sample["paths"]) for sample in samples]
        assert set(row) == jobs
        rounds.append(row)
    assert all(set(column) == jobs for column in zip(*rounds))
    neighbours = {pair for row in rounds for pair in zip(row, row[1:])}
    assert neighbours == {(a, b) for a in jobs for b in jobs if a != b}

    assert len(data["results"]) == 10
    for row in data["results"]:
        assert not row["extrapolated"]
        assert row["pilot_paths"] == 4096
        if row["version"] in bench.THREADS:
            factor = factors[row["threads"]]
            assert row["speedup_vs_control"] == pytest.approx(1 / factor)
            assert row["speedup_vs_one_thread"] == pytest.approx(factors[1] / factor)
    report = (folder / "summary.md").read_text()
    assert "0.909×" in report and "2.750×" in report


@pytest.mark.parametrize("versions", [("numpy",), ("plain",), ("control",),
                                      ("numpy", "plain", "control", "threaded")])
def test_only_selected_versions_run(tmp_path, monkeypatch, versions):
    monkeypatch.setattr(bench, "simulate", synthetic_run)
    folder = tmp_path / "results"
    bench.benchmark(tmp_path, folder, True, {}, versions)
    data = json.loads((folder / "results.json").read_text())
    expected = {name for key, name in zip(bench.DEFAULT_VERSIONS, (bench.NUMPY, bench.PLAIN, bench.CONTROL))
                if key in versions}
    if "threaded" in versions:
        expected.update(bench.CONTROLS)
    assert {run["version"] for run in data["runs"]} == expected
    assert {row["version"] for row in data["results"]} == expected
    assert ("batch_size" in data) == ("numpy" in versions)
    assert set(data["scaling_checks"]) == expected & {bench.NUMPY, bench.PLAIN}


def test_simd_command_and_thread_check(monkeypatch, tmp_path):
    def output(args, text):
        assert args == [tmp_path / "option_pricer", "--method", "simd", "--paths", "1025",
                        "--seed", "42", "--pilot-paths", "4096", "--threads", "8"]
        return ("Price: 5.78\nStandard error: 0.002\nPaths: 1025\nPilot paths: 4096\n"
                "b: 1.02\nThreads: 1\nTime (seconds): 0.03\n")

    monkeypatch.setattr(subprocess, "check_output", output)
    with pytest.raises(ValueError, match="thread count"):
        bench.simulate(tmp_path, bench.SIMD[8], 1025, 42, None)


def test_simd_comparison_counts_order_and_speedups(monkeypatch, tmp_path):
    factors = {bench.CONTROL: 1, bench.THREADED[1]: 1.1, bench.THREADED[8]: 0.2,
               bench.SIMD[1]: 0.25, bench.SIMD[8]: 0.04}

    def simulate(build, version, paths, seed, batch):
        sample = synthetic_run(build, bench.CONTROL, paths, seed, batch)
        sample["seconds"] *= factors[version]
        return sample

    monkeypatch.setattr(bench, "simulate", simulate)
    folder = tmp_path / "results"
    bench.benchmark(tmp_path, folder, False, {}, ["simd"])
    data = json.loads((folder / "results.json").read_text())
    assert data["environment"]["threads"] == [1, 8]
    assert data["versions"] == list(factors)
    assert [r["version"] for r in data["runs"] if r["phase"] == "calibration"] == [bench.CONTROL]
    timed = [r for r in data["runs"] if r["phase"] == "timed"]
    assert len(timed) == 300
    small, large = 250_000, 25_000_000
    rows = {(r["version"], r["target"]): r for r in data["results"]}
    for target, paths, count in [(0.001, small, 50), (0.0001, large, 10)]:
        for version, factor in factors.items():
            row = rows[version, target]
            assert row["runs"] == count
            assert row["main_paths"] == row["timed_paths"] == paths
            assert row["pilot_paths"] == 4096 and not row["extrapolated"]
            seeds = [r["seed"] for r in timed if r["version"] == version and r["paths"] == paths]
            assert sorted(seeds) == list(range(100, 100 + count))
            if version in bench.SIMD.values():
                assert row["speedup_vs_control"] == pytest.approx(1 / factor)
                same_threads = bench.THREADED[row["threads"]]
                assert row["speedup_vs_threaded"] == pytest.approx(factors[same_threads] / factor)

    jobs = {(v, n) for v in factors for n in (small, large)}
    rounds = [[(r["version"], r["paths"]) for r in timed if r["seed"] == seed]
              for seed in range(100, 110)]
    assert all(set(column) == jobs for column in zip(*rounds))
    neighbours = {pair for row in rounds for pair in zip(row, row[1:])}
    assert neighbours == {(a, b) for a in jobs for b in jobs if a != b}
    extra = [r["version"] for r in timed if r["seed"] >= 110]
    for i in range(5):
        assert all(extra[i::5].count(v) == 8 for v in factors)
    report = (folder / "summary.md").read_text()
    assert "25.000×" in report and "5.000×" in report


def test_numpy_control_comparison_uses_one_method_and_one_path_count(monkeypatch, tmp_path):
    factors = {bench.CONTROL: 1, bench.NUMPY_CONTROL: 0.8, bench.THREADED[8]: 0.2,
               bench.SIMD[1]: 0.25, bench.SIMD[8]: 0.05}

    def simulate(build, version, paths, seed, batch):
        assert (batch == 1024) or version != bench.NUMPY_CONTROL or seed < 60
        sample = synthetic_run(build, bench.CONTROL, paths, seed, batch)
        sample["seconds"] *= factors[version] * (1 if batch == 1024 or seed >= 60 else 2)
        return sample

    monkeypatch.setattr(bench, "simulate", simulate)
    folder = tmp_path / "results"
    bench.benchmark(tmp_path, folder, False, {}, ["numpy-control"])
    data = json.loads((folder / "results.json").read_text())
    assert data["versions"] == list(factors) and data["batch_size"] == 1024
    assert not data["scaling_checks"]
    timed = [r for r in data["runs"] if r["phase"] == "timed"]
    assert len(timed) == 300
    for target, paths, count in [(0.001, 250_000, 50), (0.0001, 25_000_000, 10)]:
        rows = {r["version"]: r for r in data["results"] if r["target"] == target}
        for version, factor in factors.items():
            row = rows[version]
            assert (row["runs"], row["main_paths"], row["pilot_paths"]) == (count, paths, 4096)
            assert not row["extrapolated"]
            if version == bench.NUMPY_CONTROL:
                assert "speedup_vs_numpy_control" not in row
            else:
                assert row["speedup_vs_numpy_control"] == pytest.approx(0.8 / factor)
        # Baselines that were not measured in this session are left out.
        assert "speedup_vs_one_thread" not in rows[bench.THREADED[8]]
        assert "speedup_vs_threaded" not in rows[bench.SIMD[1]]
        assert rows[bench.SIMD[8]]["speedup_vs_threaded"] == pytest.approx(4)
    assert "16.000×" in (folder / "summary.md").read_text()


@pytest.mark.parametrize("version, function", [
    (bench.NUMPY, "simulate"), (bench.NUMPY_CONTROL, "simulate_control_variate")])
def test_numpy_timer_covers_the_simulation(version, function, monkeypatch, tmp_path):
    clock = [100.0]
    original = getattr(bench.vectorised, function)

    def simulate(*args, **kwargs):
        assert kwargs["batch_size"] == 1024 and kwargs["paths"] == 2048 and kwargs["seed"] == 42
        clock[0] += 7
        return original(*args, **kwargs)

    monkeypatch.setattr(bench.vectorised, function, simulate)
    monkeypatch.setattr(bench.time, "perf_counter", lambda: clock[0])
    result = bench.simulate(tmp_path, version, 2048, 42, 1024)
    assert result["seconds"] == 7
    assert result["paths"] == 2048 and result["batch_size"] == 1024
    if version == bench.NUMPY_CONTROL:
        assert result["pilot_paths"] == bench.PILOT and result["b"] > 0


def test_extra_short_rounds_balance_positions_and_neighbours():
    jobs = [(version, n) for version in bench.SIMD_COMPARISON for n in (10, 1000)]
    extra = [[version for version, _ in row] for seed, row in bench.schedule([], jobs) if seed >= 110]
    assert len(extra) == 40
    for column in zip(*extra):
        assert all(column.count(version) == 8 for version in bench.SIMD_COMPARISON)
    neighbours = [pair for row in extra for pair in zip(row, row[1:])]
    assert len(set(neighbours)) == 20
    assert all(neighbours.count(pair) == 8 for pair in set(neighbours))


def test_combined_comparisons_keep_extra_thread_counts_separate():
    jobs = [(version, n) for version in bench.ALL_CONTROLS for n in (10, 1000)]
    rounds = list(bench.schedule([], jobs))
    assert len(rounds) == 60
    for _, timed in rounds[-10:]:
        assert {v for v, _ in timed} == {bench.THREADED[2], bench.THREADED[4]}


@pytest.mark.parametrize("generator", ["make", "ninja"])
def test_build_info_separates_simd_flags(generator, tmp_path, monkeypatch):
    (tmp_path / "CMakeCache.txt").write_text(
        f"CMAKE_HOME_DIRECTORY:INTERNAL={bench.ROOT}\nCMAKE_BUILD_TYPE:STRING=Release\n"
        "CMAKE_CACHE_MAJOR_VERSION:INTERNAL=3\nCMAKE_CACHE_MINOR_VERSION:INTERNAL=31\n"
        "CMAKE_CACHE_PATCH_VERSION:INTERNAL=6\n")
    files = tmp_path / "CMakeFiles"
    compiler = files / "3.31.6" / "CMakeCXXCompiler.cmake"
    compiler.parent.mkdir(parents=True)
    compiler.write_text('set(CMAKE_CXX_COMPILER_ID "GNU")\nset(CMAKE_CXX_COMPILER_VERSION "14.2")\n')
    if generator == "make":
        flags = files / "pricer.dir" / "flags.make"
        flags.parent.mkdir()
        flags.write_text("CXX_FLAGS = -O3 -DNDEBUG\n"
                         "# Custom options: CMakeFiles/pricer.dir/cpp/src/simd.cpp.o_OPTIONS = -mavx2;-mfma\n")
    else:
        (tmp_path / "build.ninja").write_text(
            "build CMakeFiles/pricer.dir/cpp/src/simulation.cpp.o: CXX_COMPILER simulation.cpp\n"
            "  FLAGS = -O3 -DNDEBUG\n"
            "build CMakeFiles/pricer.dir/cpp/src/simd.cpp.o: CXX_COMPILER simd.cpp\n"
            "  FLAGS = -O3 -DNDEBUG -mavx2 -mfma\n")
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: None)
    info = bench.build_info(tmp_path)
    assert info["flags"] == "-O3 -DNDEBUG"
    assert info["simd_flags"] == "-O3 -DNDEBUG -mavx2 -mfma"
