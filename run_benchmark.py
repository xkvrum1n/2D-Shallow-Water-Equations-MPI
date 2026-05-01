import os
import re
import subprocess
from datetime import datetime
from pathlib import Path


BASE = Path(__file__).resolve().parent
MPIEXEC = r"C:\Program Files\Microsoft MPI\Bin\mpiexec.exe"
OUTPUT_FILE = BASE / "benchmark_results.txt"
RUNS_PER_CONFIG = 3

BENCHMARK_RE = re.compile(
    r"BENCHMARK mode=(?P<mode>[01]) nx=(?P<nx>\d+) ny=(?P<ny>\d+) "
    r"steps=(?P<steps>\d+) compute_seconds=(?P<seconds>\d+(\.\d+)?)"
    r"(?:\s+threads=(?P<threads>\d+))?"
    r"(?:\s+processes=(?P<processes>\d+))?"
)


def run_process(cmd, extra_env=None):
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(
        cmd,
        cwd=BASE,
        env=env,
        capture_output=True,
        text=True,
    )
    output = (proc.stdout + "\n" + proc.stderr).strip()
    return proc.returncode, output


def parse_benchmark_output(name, output):
    match = BENCHMARK_RE.search(output)
    if not match:
        raise RuntimeError(f"{name}: cannot find BENCHMARK line in output:\n{output}")

    seconds = float(match.group("seconds"))
    nx = int(match.group("nx"))
    ny = int(match.group("ny"))
    steps = int(match.group("steps"))
    threads = match.group("threads")
    processes = match.group("processes")
    parallel_units = 1
    if threads:
        parallel_units = int(threads)
    if processes:
        parallel_units = int(processes)

    return {
        "name": name,
        "mode": int(match.group("mode")),
        "nx": nx,
        "ny": ny,
        "steps": steps,
        "compute_seconds": seconds,
        "threads": int(threads) if threads else None,
        "processes": int(processes) if processes else None,
        "parallel_units": parallel_units,
        "raw_output": output,
    }


def collect_results():
    configs = [("Serial", [str(BASE / "shallow_water_serial.exe")], None)]

    for threads in [1, 2, 4, 8, 16, 32]:
        configs.append((
            f"OpenMP {threads} threads",
            [str(BASE / "shallow_water_parallel_omp.exe")],
            {"OMP_NUM_THREADS": str(threads)},
        ))

    for processes in [1, 2, 4, 8, 16, 32]:
        configs.append((
            f"MPI {processes} processes",
            [MPIEXEC, "-n", str(processes), str(BASE / "shallow_water_distributed_mpi.exe")],
            None,
        ))

    results = []
    for name, cmd, env in configs:
        runs = []
        for _ in range(RUNS_PER_CONFIG):
            code, output = run_process(cmd, env)
            if code != 0:
                raise RuntimeError(f"{name}: process failed with code {code}\n{output}")
            runs.append(parse_benchmark_output(name, output))

        first = runs[0]
        compute_times = [item["compute_seconds"] for item in runs]
        results.append({
            "name": name,
            "mode": first["mode"],
            "nx": first["nx"],
            "ny": first["ny"],
            "steps": first["steps"],
            "threads": first["threads"],
            "processes": first["processes"],
            "parallel_units": first["parallel_units"],
            "runs": runs,
            "compute_times": compute_times,
            "average_seconds": sum(compute_times) / len(compute_times),
        })
    return results


def format_table(results):
    serial_time = next(item["average_seconds"] for item in results if item["name"] == "Serial")
    for item in results:
        item["speedup"] = serial_time / item["average_seconds"]
        item["efficiency"] = item["speedup"] / item["parallel_units"]

    name_width = max(len(item["name"]) for item in results)
    header = (
        f"{'Configuration'.ljust(name_width)} | {'Run 1'.rjust(10)} | {'Run 2'.rjust(10)} | "
        f"{'Run 3'.rjust(10)} | {'Average'.rjust(10)} | {'Speedup'.rjust(8)} | {'Efficiency'.rjust(10)}"
    )
    line = "-" * len(header)
    rows = [header, line]

    for item in results:
        run1, run2, run3 = item["compute_times"]
        rows.append(
            f"{item['name'].ljust(name_width)} | "
            f"{run1:>10.5f} | "
            f"{run2:>10.5f} | "
            f"{run3:>10.5f} | "
            f"{item['average_seconds']:>10.5f} | "
            f"{item['speedup']:>8.3f} | "
            f"{item['efficiency']:>10.3f}"
        )

    return "\n".join(rows), results


def build_report(results):
    table_text, enriched = format_table(results)
    fastest = min(enriched, key=lambda item: item["average_seconds"])
    nx = enriched[0]["nx"]
    ny = enriched[0]["ny"]
    steps = enriched[0]["steps"]
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = [
        "BENCHMARK RESULTS",
        "=================",
        "",
        f"Generated at: {timestamp}",
        f"Grid size: {nx} x {ny}",
        f"Time steps: {steps}",
        "Measurement scope: compute-only time, output file writing disabled in benchmark mode",
        "",
        table_text,
        "",
        "Automatic remarks",
        "-----------------",
        f"- Fastest configuration by average time: {fastest['name']} ({fastest['average_seconds']:.5f} s).",
        f"- Each configuration was executed {RUNS_PER_CONFIG} times.",
        "- OpenMP and MPI were tested at 1, 2, 4, 8, 16, and 32 parallel units.",
        "- Values above the machine's practical parallel capacity may show saturation or slowdown due to overhead.",
        "- Serial is used as the baseline for speedup and efficiency.",
        "- Efficiency = speedup / number of threads or MPI processes.",
        "- These results are intended for performance comparison and report inclusion.",
    ]

    return "\n".join(lines) + "\n"


def main():
    results = collect_results()
    report = build_report(results)
    OUTPUT_FILE.write_text(report, encoding="utf-8")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
