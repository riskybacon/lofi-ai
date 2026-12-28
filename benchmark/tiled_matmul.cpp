/**
 * @brief Compares the speed of a matmul with tiles, the same loops by hand, and OpenBLAS, on one core
 *
 * Usage: tiled_matmul [rows and columns of the matrices]
 */
#include <algorithm>
#include <chrono>
#include <format>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include <cblas.h>
#include <omp.h>

#include <lofi/layout.hpp>
#include <test/shared/tiled_matmul.hpp>

constexpr size_t tile_size = 64;

void matmul_by_hand(float *c, const float *a, const float *b, const size_t n) {
    for (size_t row = 0; row < n; row += tile_size) {
        for (size_t inner = 0; inner < n; inner += tile_size) {
            for (size_t column = 0; column < n; column += tile_size) {
                const size_t last_column = std::min(n, column + tile_size);
                for (size_t i = row; i < std::min(n, row + tile_size); ++i) {
                    for (size_t k = inner; k < std::min(n, inner + tile_size); ++k) {
                        const float a_ik = a[i * n + k];
                        for (size_t j = column; j < last_column; ++j) {
                            c[i * n + j] += a_ik * b[k * n + j];
                        }
                    }
                }
            }
        }
    }
}

/**
 * @brief Print the shortest time of several runs
 */
template <typename Func>
void measure(const std::string_view name, const size_t n, Func func) {
    double best = std::numeric_limits<double>::infinity();
    for (int run = 0; run < 10; ++run) {
        std::vector<float> c(n * n);
        const auto start = std::chrono::steady_clock::now();
        func(c.data());
        const std::chrono::duration<double, std::milli> duration = std::chrono::steady_clock::now() - start;
        best = std::min(best, duration.count());
    }
    std::cout << std::format("{:12} {:8.2f} ms", name, best) << std::endl;
}

int main(int argc, char **argv) {
    const size_t n = argc > 1 ? std::stoul(argv[1]) : 512;
    // OpenBLAS uses the threads of OpenMP or its own, depending on how it was built
    omp_set_num_threads(1);
    openblas_set_num_threads(1);

    std::mt19937 gen(42);
    std::normal_distribution<float> dist;
    std::vector<float> a(n * n);
    std::vector<float> b(n * n);
    std::ranges::generate(a, [&]() { return dist(gen); });
    std::ranges::generate(b, [&]() { return dist(gen); });

    const auto tiles = or_throw(Tiles<tile_size, tile_size>::create(or_throw(Layout::create({n, n}))));
    measure("tiles", n, [&](float *c) { tiled_matmul(c, a.data(), b.data(), tiles, tiles, tiles); });
    measure("by hand", n, [&](float *c) { matmul_by_hand(c, a.data(), b.data(), n); });
    measure("OpenBLAS", n, [&](float *c) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1, a.data(), n, b.data(), n, 1, c, n);
    });
    return 0;
}
