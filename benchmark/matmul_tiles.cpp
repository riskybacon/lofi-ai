/**
 * @brief Compares tiles of different shapes for a matmul with tensor cores
 *
 * Usage: matmul_tiles
 *
 * Which one is the fastest depends on the GPU. Run this on a new one, to choose SMALL_MATMUL_TILES and
 * LARGE_MATMUL_TILES in lofi/shared/tensor_view.hpp. The times are medians in microseconds.
 */
#include <algorithm>
#include <array>
#include <chrono>
#include <format>
#include <iostream>
#include <random>
#include <stdfloat>
#include <string>
#include <vector>

#include <lofi/cuda.hpp>
#include <lofi/tensor.hpp>

#include "matmul_tiles.hpp"

template <typename T>
using CudaTensor = Tensor<T, Device::CUDA>;

struct Shape {
    lofi::MatmulTiles tiles;
    std::string kernel_name;
    cudaKernel_t kernel = nullptr;
    unsigned group_rows = 1;

    size_t num_blocks(const size_t rows, const size_t columns) const {
        return num_matmul_blocks(tiles, 1, rows, columns);
    }

    template <typename In>
    void start(const CudaTensor<float> &out, const CudaTensor<In> &a, const CudaTensor<In> &b) const {
        const extent_type batch = batch_extents(out.extents());
        const auto view = [&](const CudaTensor<In> &x) {
            return matrix_view(Elements<const In, Device::CUDA>{x.elements().data, x.elements().layout}, batch);
        };
        auto out_view = matrix_view(out.elements(), batch);
        auto a_view = view(a);
        auto b_view = view(b);
        unsigned rows = group_rows;
        std::array<void *, 4> args = {&out_view, &a_view, &b_view, &rows};
        const auto blocks = static_cast<unsigned>(num_blocks(out.extents(0), out.extents(1)));
        check_cuda(cudaLaunchKernel(static_cast<const void *>(kernel), dim3(blocks), dim3(tiles.threads), args.data(),
                                    0, cuda_stream()));
    }
};

/**
 * @param type The end of the names of the kernels: float or bf16
 */
std::vector<Shape> load_shapes(const std::string &type) {
#define SHAPE(ROWS, COLUMNS, THREADS, WARP_ROWS, WARP_COLUMNS)                                                         \
    Shape({ROWS, COLUMNS, THREADS, WARP_ROWS, WARP_COLUMNS},                                                           \
          "tiles_" #ROWS "_" #COLUMNS "_" #THREADS "_" #WARP_ROWS "_" #WARP_COLUMNS),
    std::vector<Shape> shapes = {TILE_SHAPES(SHAPE)};
#undef SHAPE
    cudaLibrary_t library = nullptr;
    check_cuda(cudaLibraryLoadFromFile(&library, TILE_KERNELS, nullptr, nullptr, 0, nullptr, nullptr, 0));
    for (Shape &shape : shapes) {
        check_cuda(cudaLibraryGetKernel(&shape.kernel, library, (shape.kernel_name + "_" + type).c_str()));
        shape.group_rows = matmul_group_rows(max_active_blocks(shape.kernel, shape.tiles.threads));
    }
    return shapes;
}

/**
 * @brief The time of each shape. They take turns, so that a change of the clock affects all of them.
 */
template <typename In>
std::vector<double> median_times(const std::vector<Shape> &shapes, const CudaTensor<float> &out,
                                 const CudaTensor<In> &a, const CudaTensor<In> &b) {
    using clock = std::chrono::steady_clock;
    const size_t calls = out.size() * b.extents(0) > (1 << 28) ? 5 : 50;
    std::vector<std::vector<double>> times(shapes.size());
    for (size_t round = 0; round < 12; ++round) {
        for (size_t i = 0; i < shapes.size(); ++i) {
            const auto start = clock::now();
            for (size_t call = 0; call < calls; ++call) {
                shapes[i].start(out, a, b);
            }
            check_cuda(cudaStreamSynchronize(cuda_stream()));
            const std::chrono::duration<double, std::micro> duration = clock::now() - start;
            if (round > 0) { // The GPU may have been idle before the first one
                times[i].push_back(duration.count() / static_cast<double>(calls));
            }
        }
    }
    std::vector<double> medians;
    for (auto &x : times) {
        std::ranges::nth_element(x, x.begin() + x.size() / 2);
        medians.push_back(x[x.size() / 2]);
    }
    return medians;
}

/**
 * @brief Compare all shapes for one type of the inputs
 */
template <typename In>
void compare(const std::string &type) {
    std::mt19937 gen(42);
    const std::vector<Shape> shapes = load_shapes(type);
    std::cout << std::format("\nInputs in {}\n{:<12}{:>9}{:>12}{:>24}{:>16}\n", type, "block", "threads", "warp",
                             "registers per thread", "blocks per core");
    for (const Shape &shape : shapes) {
        const auto *const kernel = static_cast<const void *>(shape.kernel);
        cudaFuncAttributes attributes{};
        check_cuda(cudaFuncGetAttributes(&attributes, kernel));
        int blocks = 0;
        check_cuda(
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, static_cast<int>(shape.tiles.threads), 0));
        const lofi::MatmulTiles &tiles = shape.tiles;
        std::cout << std::format("{:<12}{:>9}{:>12}{:>24}{:>16}\n", std::format("{} x {}", tiles.rows, tiles.columns),
                                 tiles.threads, std::format("{} x {}", tiles.warp_rows, tiles.warp_columns),
                                 attributes.numRegs, blocks);
    }

    struct Case {
        size_t m, k, n;
    };
    const std::vector<Case> cases = {
        // From the GPT in examples/gpt.hpp
        {768, 128, 512},
        {768, 512, 128},
        {128, 768, 512},
        {1, 128, 512},
        {1, 512, 128},
        // From 16 to 256 blocks with 128 x 128 results
        {512, 512, 512},
        {768, 512, 512},
        {768, 128, 640},
        {768, 512, 640},
        {1024, 128, 512},
        {1024, 512, 512},
        {768, 128, 768},
        {768, 768, 768},
        {1024, 768, 768},
        {1024, 1024, 1024},
        {2048, 2048, 2048},
    };
    std::cout << std::format("\n{:<22}", "sizes");
    for (const Shape &shape : shapes) {
        std::cout << std::format("{:>12}",
                                 std::format("{}x{}/{}", shape.tiles.rows, shape.tiles.columns, shape.tiles.threads));
    }
    std::cout << "\n";
    for (const auto &[m, k, n] : cases) {
        const auto random = [&](const extent_type &extents) {
            const auto x = CudaTensor<In>::empty(extents);
            copy_elements(x.elements(), Tensor<float>::randn(extents, gen).to<In>().elements());
            return x;
        };
        const auto a = random({m, k});
        const auto b = random({k, n});
        const auto out = CudaTensor<float>::empty({m, n});
        std::cout << std::format("{:<22}", std::format("{} x {} x {}", m, k, n));
        for (const double time : median_times(shapes, out, a, b)) {
            std::cout << std::format("{:>12.1f}", time);
        }
        std::cout << std::endl;
    }
}

int main() {
    no_grad ng_;
    int cores = 0;
    check_cuda(cudaDeviceGetAttribute(&cores, cudaDevAttrMultiProcessorCount, 0));
    std::cout << std::format("The GPU has {} cores\n", cores);
    compare<float>("float");
    compare<std::bfloat16_t>("bf16");
    return 0;
}
