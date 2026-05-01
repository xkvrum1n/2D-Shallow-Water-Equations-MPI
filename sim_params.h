#ifndef SIM_PARAMS_H
#define SIM_PARAMS_H

const double GRAVITY = 9.81;
const double MIN_HEIGHT = 1e-8;

const bool BENCHMARK_MODE = true;
const bool BENCHMARK_WRITE_OUTPUT = false;

const int GRID_NX = 800;
const int GRID_NY = 800;
const int TOTAL_STEPS = 600;
const int OUTPUT_INTERVAL = 32;

const double GRID_DX = 0.1;
const double GRID_DY = 0.1;
const double CFL_NUMBER = 0.15;

const char SERIAL_OUTPUT_FILE[] = "output_surface_serial.txt";
const char OMP_OUTPUT_FILE[] = "output_surface_omp.txt";
const char MPI_OUTPUT_FILE[] = "output_surface_mpi.txt";

#endif
