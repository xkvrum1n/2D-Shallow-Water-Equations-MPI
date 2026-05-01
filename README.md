# 2D Shallow Water Equation Simulation

This project simulates the `2D Shallow Water Equations` using the `MacCormack predictor-corrector` scheme, and includes 3 versions for comparison:

- `shallow_water_serial.cpp`: serial version
- `shallow_water_parallel_omp.cpp`: OpenMP version
- `shallow_water_distributed_mpi.cpp`: MPI version

The project also includes:

- `shallow_water_visualizer.py`: used to visualize simulation results
- `run_benchmark.py`: runs benchmarks and summarizes results
- `benchmark_results.txt`: file containing benchmark summaries

## 1. Current Modes

The project currently has 2 main usage modes:

### A. Simulation / output generation

Used to generate water surface output files over time for visualization.

### B. Benchmark mode

Used to measure `compute-only` performance between `Serial`, `OpenMP`, and `MPI`.

In benchmark mode:

- the grid size is increased to better show the benefits of parallelism
- output writing is disabled during timing
- the program prints `BENCHMARK ...` lines so the script can parse them

## 2. Current Configuration

Parameters are defined in `sim_params.h`.

In the current benchmark configuration:

- Grid: `800 x 800`
- Number of time steps: `600`
- Grid spacing: `dx = dy = 0.1`
- `CFL = 0.15`
- `BENCHMARK_MODE = true`
- `BENCHMARK_WRITE_OUTPUT = false`

If you want to switch back to output-generation mode, update the constants in `sim_params.h`.

## 3. Environment Setup

### Build C++

- `serial` and `OpenMP` require `g++`
- `MPI` requires:
  - `g++`
  - `mpiexec`
  - Microsoft MPI Runtime
  - Microsoft MPI SDK

### Python

If you want to visualize simulation results:

```powershell
pip install numpy matplotlib
```

## 4. Build the Programs

Run the following commands in the project directory.

### 4.1. Build the serial version

```powershell
g++ .\shallow_water_serial.cpp -O2 -o .\shallow_water_serial.exe
```

### 4.2. Build the OpenMP version

```powershell
g++ .\shallow_water_parallel_omp.cpp -O2 -fopenmp -o .\shallow_water_parallel_omp.exe
```

### 4.3. Build the MPI version

```powershell
g++ .\shallow_water_distributed_mpi.cpp -O2 -I"C:/Program Files (x86)/Microsoft SDKs/MPI/Include" -L"C:/Program Files (x86)/Microsoft SDKs/MPI/Lib/x64" -lmsmpi -o .\shallow_water_distributed_mpi.exe
```

## 5. Run Each Version

### 5.1. Run the serial version

```powershell
.\shallow_water_serial.exe
```

### 5.2. Run the OpenMP version

Example with 8 threads:

```powershell
$env:OMP_NUM_THREADS='8'
.\shallow_water_parallel_omp.exe
```

### 5.3. Run the MPI version

Example with 8 processes:

```powershell
mpiexec -n 8 .\shallow_water_distributed_mpi.exe
```

## 6. Run Benchmarks

The `run_benchmark.py` script will:

- run `Serial`
- run `OpenMP` with `1, 2, 4, 8, 16, 32 threads`
- run `MPI` with `1, 2, 4, 8, 16, 32 processes`
- run each configuration `3 times`
- compute `Average`, `Speedup`, and `Efficiency`
- save results to `benchmark_results.txt`

Run the benchmark:

```powershell
python .\run_benchmark.py
```

Output file:

- `benchmark_results.txt`

The file contains:

- execution time for each run
- average time for each configuration
- `speedup`
- `efficiency`
- some automatic observations

## 7. Meaning of Benchmark Results

`Speedup`:

- indicates how many times faster a parallel configuration is compared with `Serial`

`Efficiency`:

- indicates how effectively threads/processes are being used

The current results clearly show:

- `OpenMP` improves performance progressively, then reaches saturation
- `MPI` performs best around `8 processes`
- using too many threads/processes can reduce performance due to overhead

## 8. Visualize Simulation Results

Use this section only when the project is in output-writing mode.

Default:

```powershell
python .\shallow_water_visualizer.py
```

Or specify a particular file:

```powershell
python .\shallow_water_visualizer.py .\output_surface_serial.txt
python .\shallow_water_visualizer.py .\output_surface_omp.txt
python .\shallow_water_visualizer.py .\output_surface_mpi.txt
```

Notes:

- `shallow_water_visualizer.py` reads grid dimensions directly from the first line of the output file.
- If an old `output_surface_*.txt` file still contains `200 200`, the visualizer will still display a `200 x 200` grid even if `sim_params.h` has been changed to a different size.
- In the current benchmark configuration, `BENCHMARK_MODE = true` and `BENCHMARK_WRITE_OUTPUT = false`, so the program does not generate new output files for visualization.
- If you want to view the new grid, disable benchmark mode, enable output writing, rebuild, and rerun the program to generate new output files.

## 9. Notes

- In benchmark mode, output writing is disabled so the measurements reflect only computation cost.
- `OpenMP` uses `shared memory`, while `MPI` uses `distributed memory`.
- If you need to package the project for submission, keep:
  - source files `.cpp`, `.h`
  - `README.md`
  - report
  - slides
