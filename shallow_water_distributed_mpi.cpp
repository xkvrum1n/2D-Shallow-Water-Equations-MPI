#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <vector>
#include "sim_params.h"

inline int idx(int i, int j, int ny) {
    return i * ny + j;
}

void initialize_field(std::vector<double>& height,
                      std::vector<double>& momentum_x,
                      std::vector<double>& momentum_y,
                      int local_rows, int ny,
                      int global_row_start, int global_nx) {
    for (int i = 1; i <= local_rows; ++i) {
        int global_i = global_row_start + (i - 1);
        for (int j = 0; j < ny; ++j) {
            int id = idx(i, j, ny);
            height[id] = 1.0;
            momentum_x[id] = 0.0;
            momentum_y[id] = 0.0;

            if (global_i > global_nx / 3 && global_i < (2 * global_nx) / 3 &&
                j > ny / 3 && j < (2 * ny) / 3) {
                height[id] = 2.5;
            }
        }
    }
}

void apply_boundary_conditions(std::vector<double>& height,
                               std::vector<double>& momentum_x,
                               std::vector<double>& momentum_y,
                               int local_rows, int ny,
                               int rank, int world_size) {
    for (int i = 0; i <= local_rows + 1; ++i) {
        int left = idx(i, 0, ny);
        int left_in = idx(i, 1, ny);
        int right = idx(i, ny - 1, ny);
        int right_in = idx(i, ny - 2, ny);

        height[left] = height[left_in];
        height[right] = height[right_in];
        momentum_x[left] = momentum_x[left_in];
        momentum_x[right] = momentum_x[right_in];
        momentum_y[left] = momentum_y[left_in];
        momentum_y[right] = momentum_y[right_in];
    }

    if (rank == 0) {
        for (int j = 0; j < ny; ++j) {
            int ghost = idx(0, j, ny);
            int inside = idx(1, j, ny);
            height[ghost] = height[inside];
            momentum_x[ghost] = momentum_x[inside];
            momentum_y[ghost] = momentum_y[inside];
        }
    }

    if (rank == world_size - 1) {
        for (int j = 0; j < ny; ++j) {
            int ghost = idx(local_rows + 1, j, ny);
            int inside = idx(local_rows, j, ny);
            height[ghost] = height[inside];
            momentum_x[ghost] = momentum_x[inside];
            momentum_y[ghost] = momentum_y[inside];
        }
    }
}

void exchange_ghost_rows(std::vector<double>& field,
                         int local_rows, int ny,
                         int rank, int world_size) {
    if (world_size == 1) {
        return;
    }

    MPI_Status status;

    // Send the first interior row upward and receive the top ghost row
    if (rank > 0) {
        MPI_Sendrecv(&field[idx(1, 0, ny)], ny, MPI_DOUBLE, rank - 1, 10,
                     &field[idx(0, 0, ny)], ny, MPI_DOUBLE, rank - 1, 20,
                     MPI_COMM_WORLD, &status);
    }

    // Send the last interior row downward and receive the bottom ghost row
    if (rank < world_size - 1) {
        MPI_Sendrecv(&field[idx(local_rows, 0, ny)], ny, MPI_DOUBLE, rank + 1, 20,
                     &field[idx(local_rows + 1, 0, ny)], ny, MPI_DOUBLE, rank + 1, 10,
                     MPI_COMM_WORLD, &status);
    }
}

void exchange_all_fields(std::vector<double>& height,
                         std::vector<double>& momentum_x,
                         std::vector<double>& momentum_y,
                         int local_rows, int ny,
                         int rank, int world_size) {
    exchange_ghost_rows(height, local_rows, ny, rank, world_size);
    exchange_ghost_rows(momentum_x, local_rows, ny, rank, world_size);
    exchange_ghost_rows(momentum_y, local_rows, ny, rank, world_size);
}

double estimate_dt(const std::vector<double>& height,
                   const std::vector<double>& momentum_x,
                   const std::vector<double>& momentum_y,
                   int local_rows, int ny,
                   double dx, double dy,
                   double cfl) {
    double local_max = 0.0;

    for (int i = 1; i <= local_rows; ++i) {
        for (int j = 0; j < ny; ++j) {
            int id = idx(i, j, ny);
            if (height[id] <= MIN_HEIGHT) {
                continue;
            }

            double speed_x = std::abs(momentum_x[id] / height[id]);
            double speed_y = std::abs(momentum_y[id] / height[id]);
            double wave = std::sqrt(GRAVITY * height[id]);
            local_max = std::max(local_max, std::max(speed_x + wave, speed_y + wave));
        }
    }

    double global_max = 0.0;
    MPI_Allreduce(&local_max, &global_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    if (global_max < MIN_HEIGHT) {
        return 0.001;
    }

    return cfl * std::min(dx, dy) / global_max;
}

void write_frame_mpi(std::ofstream& out,
                     const std::vector<double>& height,
                     int local_rows, int ny,
                     int global_nx,
                     int rank, int world_size) {
    std::vector<double> local_buffer(local_rows * ny);
    int pos = 0;
    for (int i = 1; i <= local_rows; ++i) {
        for (int j = 0; j < ny; ++j) {
            local_buffer[pos++] = height[idx(i, j, ny)];
        }
    }

    std::vector<int> counts;
    std::vector<int> displs;
    std::vector<double> global_buffer;

    if (rank == 0) {
        counts.resize(world_size);
        displs.resize(world_size);

        int base_rows = global_nx / world_size;
        int extra_rows = global_nx % world_size;
        int offset = 0;
        for (int r = 0; r < world_size; ++r) {
            int rows = base_rows + (r < extra_rows ? 1 : 0);
            counts[r] = rows * ny;
            displs[r] = offset;
            offset += counts[r];
        }

        global_buffer.resize(global_nx * ny);
    }

    MPI_Gatherv(local_buffer.data(), local_rows * ny, MPI_DOUBLE,
                rank == 0 ? global_buffer.data() : nullptr,
                rank == 0 ? counts.data() : nullptr,
                rank == 0 ? displs.data() : nullptr,
                MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        for (int i = 0; i < global_nx; ++i) {
            for (int j = 0; j < ny; ++j) {
                out << global_buffer[idx(i, j, ny)];
                if (j + 1 < ny) {
                    out << ' ';
                }
            }
            out << '\n';
        }
    }
}

int run_simulation(int rank, int world_size) {
    // Shared simulation parameters are defined in sim_params.h
    const int nx = GRID_NX;
    const int ny = GRID_NY;
    const int steps = TOTAL_STEPS;
    const int output_interval = OUTPUT_INTERVAL;
    const double dx = GRID_DX;
    const double dy = GRID_DY;
    const double cfl = CFL_NUMBER;
    const bool write_output = BENCHMARK_WRITE_OUTPUT;

    int base_rows = nx / world_size;
    int extra_rows = nx % world_size;
    int local_rows = base_rows + (rank < extra_rows ? 1 : 0);
    int global_row_start = rank * base_rows + std::min(rank, extra_rows);

    std::vector<double> height((local_rows + 2) * ny, 1.0);
    std::vector<double> momentum_x((local_rows + 2) * ny, 0.0);
    std::vector<double> momentum_y((local_rows + 2) * ny, 0.0);

    std::vector<double> temp_height((local_rows + 2) * ny, 1.0);
    std::vector<double> temp_mx((local_rows + 2) * ny, 0.0);
    std::vector<double> temp_my((local_rows + 2) * ny, 0.0);

    std::vector<double> next_height((local_rows + 2) * ny, 1.0);
    std::vector<double> next_mx((local_rows + 2) * ny, 0.0);
    std::vector<double> next_my((local_rows + 2) * ny, 0.0);

    initialize_field(height, momentum_x, momentum_y, local_rows, ny, global_row_start, nx);
    apply_boundary_conditions(height, momentum_x, momentum_y, local_rows, ny, rank, world_size);
    exchange_all_fields(height, momentum_x, momentum_y, local_rows, ny, rank, world_size);

    double dt = estimate_dt(height, momentum_x, momentum_y, local_rows, ny, dx, dy, cfl);

    std::ofstream out;
    if (write_output && rank == 0) {
        out.open(MPI_OUTPUT_FILE);
        if (!out.is_open()) {
            std::cerr << "Cannot create MPI output file.\n";
            return 1;
        }
        out << nx << ' ' << ny << '\n';
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double compute_start = MPI_Wtime();

    for (int step = 0; step < steps; ++step) {
        // Predictor step on each rank
        for (int i = 1; i <= local_rows; ++i) {
            for (int j = 1; j < ny - 1; ++j) {
                int center = idx(i, j, ny);
                int right = idx(i + 1, j, ny);
                int up = idx(i, j + 1, ny);

                double h = height[center];
                double hu = momentum_x[center];
                double hv = momentum_y[center];

                double hr = height[right];
                double hur = momentum_x[right];
                double hvr = momentum_y[right];

                double hu0 = height[up];
                double huu = momentum_x[up];
                double hvu = momentum_y[up];

                double u = (h > MIN_HEIGHT) ? hu / h : 0.0;
                double v = (h > MIN_HEIGHT) ? hv / h : 0.0;
                double ur = (hr > MIN_HEIGHT) ? hur / hr : 0.0;
                double vr = (hr > MIN_HEIGHT) ? hvr / hr : 0.0;
                double uu = (hu0 > MIN_HEIGHT) ? huu / hu0 : 0.0;
                double vu = (hu0 > MIN_HEIGHT) ? hvu / hu0 : 0.0;

                double fx_h = hu;
                double fx_hu = hu * u + 0.5 * GRAVITY * h * h;
                double fx_hv = hu * v;

                double fx_h_r = hur;
                double fx_hu_r = hur * ur + 0.5 * GRAVITY * hr * hr;
                double fx_hv_r = hur * vr;

                double fy_h = hv;
                double fy_hu = hu * v;
                double fy_hv = hv * v + 0.5 * GRAVITY * h * h;

                double fy_h_u = hvu;
                double fy_hu_u = huu * vu;
                double fy_hv_u = hvu * vu + 0.5 * GRAVITY * hu0 * hu0;

                temp_height[center] = h
                    - (dt / dx) * (fx_h_r - fx_h)
                    - (dt / dy) * (fy_h_u - fy_h);

                temp_mx[center] = hu
                    - (dt / dx) * (fx_hu_r - fx_hu)
                    - (dt / dy) * (fy_hu_u - fy_hu);

                temp_my[center] = hv
                    - (dt / dx) * (fx_hv_r - fx_hv)
                    - (dt / dy) * (fy_hv_u - fy_hv);
            }
        }

        apply_boundary_conditions(temp_height, temp_mx, temp_my, local_rows, ny, rank, world_size);
        exchange_all_fields(temp_height, temp_mx, temp_my, local_rows, ny, rank, world_size);

        // Corrector
        for (int i = 1; i <= local_rows; ++i) {
            for (int j = 1; j < ny - 1; ++j) {
                int center = idx(i, j, ny);
                int left = idx(i - 1, j, ny);
                int down = idx(i, j - 1, ny);

                double h = temp_height[center];
                double hu = temp_mx[center];
                double hv = temp_my[center];

                double hl = temp_height[left];
                double hul = temp_mx[left];
                double hvl = temp_my[left];

                double hd = temp_height[down];
                double hud = temp_mx[down];
                double hvd = temp_my[down];

                double u = (h > MIN_HEIGHT) ? hu / h : 0.0;
                double v = (h > MIN_HEIGHT) ? hv / h : 0.0;
                double ul = (hl > MIN_HEIGHT) ? hul / hl : 0.0;
                double vl = (hl > MIN_HEIGHT) ? hvl / hl : 0.0;
                double vd = (hd > MIN_HEIGHT) ? hvd / hd : 0.0;

                double fx_h = hu;
                double fx_hu = hu * u + 0.5 * GRAVITY * h * h;
                double fx_hv = hu * v;

                double fx_h_l = hul;
                double fx_hu_l = hul * ul + 0.5 * GRAVITY * hl * hl;
                double fx_hv_l = hul * vl;

                double fy_h = hv;
                double fy_hu = hu * v;
                double fy_hv = hv * v + 0.5 * GRAVITY * h * h;

                double fy_h_d = hvd;
                double fy_hu_d = hud * vd;
                double fy_hv_d = hvd * vd + 0.5 * GRAVITY * hd * hd;

                next_height[center] = 0.5 * (
                    height[center] + temp_height[center]
                    - (dt / dx) * (fx_h - fx_h_l)
                    - (dt / dy) * (fy_h - fy_h_d)
                );

                next_mx[center] = 0.5 * (
                    momentum_x[center] + temp_mx[center]
                    - (dt / dx) * (fx_hu - fx_hu_l)
                    - (dt / dy) * (fy_hu - fy_hu_d)
                );

                next_my[center] = 0.5 * (
                    momentum_y[center] + temp_my[center]
                    - (dt / dx) * (fx_hv - fx_hv_l)
                    - (dt / dy) * (fy_hv - fy_hv_d)
                );

                if (next_height[center] < MIN_HEIGHT) {
                    next_height[center] = MIN_HEIGHT;
                    next_mx[center] = 0.0;
                    next_my[center] = 0.0;
                }
            }
        }

        apply_boundary_conditions(next_height, next_mx, next_my, local_rows, ny, rank, world_size);
        exchange_all_fields(next_height, next_mx, next_my, local_rows, ny, rank, world_size);

        height.swap(next_height);
        momentum_x.swap(next_mx);
        momentum_y.swap(next_my);

        // Rank 0 gathers the data and writes the output file
        if (write_output && step % output_interval == 0) {
            write_frame_mpi(out, height, local_rows, ny, nx, rank, world_size);
        }
    }

    double local_compute_seconds = MPI_Wtime() - compute_start;
    double compute_seconds = 0.0;
    MPI_Reduce(&local_compute_seconds, &compute_seconds, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (write_output && rank == 0) {
        out.close();
        std::cout << "MPI simulation finished. Output saved to "
                  << MPI_OUTPUT_FILE << "\n";
    }

    if (rank == 0) {
        std::cout << "BENCHMARK mode=" << (BENCHMARK_MODE ? 1 : 0)
                  << " nx=" << nx
                  << " ny=" << ny
                  << " steps=" << steps
                  << " compute_seconds=" << compute_seconds
                  << " processes=" << world_size
                  << "\n";
    }

    return 0;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    int status = run_simulation(rank, world_size);

    MPI_Finalize();
    return status;
}
