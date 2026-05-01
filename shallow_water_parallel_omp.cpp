#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <vector>
#include <omp.h>
#include "sim_params.h"

inline int idx(int i, int j, int ny) {
    return i * ny + j;
}

void initialize_field(std::vector<double>& height,
                      std::vector<double>& momentum_x,
                      std::vector<double>& momentum_y,
                      int nx, int ny) {
    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            int id = idx(i, j, ny);
            height[id] = 1.0;
            momentum_x[id] = 0.0;
            momentum_y[id] = 0.0;

            if (i > nx / 3 && i < (2 * nx) / 3 &&
                j > ny / 3 && j < (2 * ny) / 3) {
                height[id] = 2.5;
            }
        }
    }
}

void apply_boundary_conditions(std::vector<double>& height,
                               std::vector<double>& momentum_x,
                               std::vector<double>& momentum_y,
                               int nx, int ny) {
    #pragma omp parallel for
    for (int i = 0; i < nx; ++i) {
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

    #pragma omp parallel for
    for (int j = 0; j < ny; ++j) {
        int bottom = idx(0, j, ny);
        int bottom_in = idx(1, j, ny);
        int top = idx(nx - 1, j, ny);
        int top_in = idx(nx - 2, j, ny);

        height[bottom] = height[bottom_in];
        height[top] = height[top_in];
        momentum_x[bottom] = momentum_x[bottom_in];
        momentum_x[top] = momentum_x[top_in];
        momentum_y[bottom] = momentum_y[bottom_in];
        momentum_y[top] = momentum_y[top_in];
    }
}

double estimate_dt(const std::vector<double>& height,
                   const std::vector<double>& momentum_x,
                   const std::vector<double>& momentum_y,
                   int nx, int ny,
                   double dx, double dy,
                   double cfl) {
    double max_speed = 0.0;

    #pragma omp parallel
    {
        double local_max = 0.0;

        #pragma omp for nowait
        for (int i = 0; i < nx; ++i) {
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

        #pragma omp critical
        {
            max_speed = std::max(max_speed, local_max);
        }
    }

    if (max_speed < MIN_HEIGHT) {
        return 0.001;
    }

    return cfl * std::min(dx, dy) / max_speed;
}

void write_frame(std::ofstream& out,
                 const std::vector<double>& height,
                 int nx, int ny) {
    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            out << height[idx(i, j, ny)];
            if (j + 1 < ny) {
                out << ' ';
            }
        }
        out << '\n';
    }
}

int run_simulation() {
    // The simulation parameters match the serial version and are defined in sim_params.h
    const int nx = GRID_NX;
    const int ny = GRID_NY;
    const int steps = TOTAL_STEPS;
    const int output_interval = OUTPUT_INTERVAL;
    const double dx = GRID_DX;
    const double dy = GRID_DY;
    const double cfl = CFL_NUMBER;
    const bool write_output = BENCHMARK_WRITE_OUTPUT;

    std::vector<double> height(nx * ny);
    std::vector<double> momentum_x(nx * ny);
    std::vector<double> momentum_y(nx * ny);

    std::vector<double> temp_height(nx * ny);
    std::vector<double> temp_mx(nx * ny);
    std::vector<double> temp_my(nx * ny);

    std::vector<double> next_height(nx * ny);
    std::vector<double> next_mx(nx * ny);
    std::vector<double> next_my(nx * ny);

    initialize_field(height, momentum_x, momentum_y, nx, ny);
    apply_boundary_conditions(height, momentum_x, momentum_y, nx, ny);

    double dt = estimate_dt(height, momentum_x, momentum_y, nx, ny, dx, dy, cfl);

    std::ofstream out;
    if (write_output) {
        out.open(OMP_OUTPUT_FILE);
        if (!out.is_open()) {
            std::cerr << "Cannot create OpenMP output file.\n";
            return 1;
        }

        out << nx << ' ' << ny << '\n';
    }

    double start = omp_get_wtime();

    for (int step = 0; step < steps; ++step) {
        // Predictor step; this loop can be parallelized with OpenMP
        #pragma omp parallel for collapse(2)
        for (int i = 1; i < nx - 1; ++i) {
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

        apply_boundary_conditions(temp_height, temp_mx, temp_my, nx, ny);

        // Corrector
        #pragma omp parallel for collapse(2)
        for (int i = 1; i < nx - 1; ++i) {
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

        apply_boundary_conditions(next_height, next_mx, next_my, nx, ny);

        height.swap(next_height);
        momentum_x.swap(next_mx);
        momentum_y.swap(next_my);

        // Write output frames at the configured interval
        if (write_output && step % output_interval == 0) {
            write_frame(out, height, nx, ny);
        }
    }

    double finish = omp_get_wtime();

    if (write_output) {
        out.close();
        std::cout << "OpenMP simulation finished in "
                  << (finish - start)
                  << " seconds. Output saved to "
                  << OMP_OUTPUT_FILE << "\n";
    }

    std::cout << "BENCHMARK mode=" << (BENCHMARK_MODE ? 1 : 0)
              << " nx=" << nx
              << " ny=" << ny
              << " steps=" << steps
              << " compute_seconds=" << (finish - start)
              << " threads=" << omp_get_max_threads()
              << "\n";
    return 0;
}

int main() {
    return run_simulation();
}
