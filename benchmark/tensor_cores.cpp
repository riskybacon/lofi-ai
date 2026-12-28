/**
 * @brief Compares our matmul with tensor cores, which divides the work into tiles, with the ones of cuBLAS
 *
 * Usage: tensor_cores
 *
 * The times are medians in microseconds, for many calls without waiting for each one. Ours gets the same numbers with
 * 32 bits as the first one of cuBLAS, and rounds them to BF16 itself, or gets them in BF16 like the second one of
 * cuBLAS.
 */
#include <algorithm>
#include <chrono>
#include <format>
#include <iostream>
#include <random>
#include <stdfloat>
#include <string>
#include <vector>

#include <lofi/cuda.hpp>
#include <lofi/tensor.hpp>

template <typename T>
using CudaTensor = Tensor<T, Device::CUDA>;

template <typename Func>
double median_time(Func func) {
    using clock = std::chrono::steady_clock;
    constexpr size_t calls = 50;
    std::vector<double> times;
    for (size_t round = 0; round < 22; ++round) {
        const auto start = clock::now();
        for (size_t i = 0; i < calls; ++i) {
            func();
        }
        check_cuda(cudaStreamSynchronize(cuda_stream()));
        const std::chrono::duration<double, std::micro> duration = clock::now() - start;
        if (round > 0) { // The GPU may have been idle before the first one
            times.push_back(duration.count() / calls);
        }
    }
    std::ranges::nth_element(times, times.begin() + times.size() / 2);
    return times[times.size() / 2];
}

/**
 * @brief out = a @ b with cuBLAS, for matrices without gaps
 */
void cublas_bf16(const CudaTensor<float> &out, const CudaTensor<std::bfloat16_t> &a,
                 const CudaTensor<std::bfloat16_t> &b) {
    const size_t rank = out.rank();
    const auto m = static_cast<int>(out.extents(rank - 2));
    const auto n = static_cast<int>(out.extents(rank - 1));
    const auto k = static_cast<int>(a.extents(rank - 1));
    const float one = 1;
    const float zero = 0;
    // cuBLAS expects columns instead of rows, so this computes the transposed result
    check_cublas(cublasGemmStridedBatchedEx(cublas_handle(), CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &one, b.elements().data,
                                            CUDA_R_16BF, n, k * n, a.elements().data, CUDA_R_16BF, k, m * k, &zero,
                                            out.elements().data, CUDA_R_32F, n, m * n,
                                            static_cast<int>(out.size()) / m / n, CUDA_R_32F, CUBLAS_GEMM_DEFAULT));
}

int main() {
    std::mt19937 gen(42);
    no_grad ng_;

    struct Case {
        std::string name;
        extent_type a;
        extent_type b;
    };
    // The first ones are from the GPT in examples/gpt.hpp
    const std::vector<Case> cases = {
        {"attention scores", {48, 64, 32}, {48, 32, 64}},
        {"attention, values", {48, 64, 64}, {48, 64, 32}},
        {"MLP, first layer", {768, 128}, {128, 512}},
        {"MLP, second layer", {768, 512}, {512, 128}},
        {"MLP, gradient", {128, 768}, {768, 512}},
        {"one token, first layer", {1, 128}, {128, 512}},
        {"one token, second layer", {1, 512}, {512, 128}},
        {"odd sizes", {101, 67}, {67, 45}},
        {"512 x 512", {512, 512}, {512, 512}},
        {"2048 x 2048", {2048, 2048}, {2048, 2048}},
    };

    std::cout << std::format("{:<26}{:>14}{:>14}{:>14}{:>14}\n", "", "cuBLAS float", "ours float", "ours BF16",
                             "cuBLAS BF16");
    for (const auto &[name, a_extents, b_extents] : cases) {
        const auto a = Tensor<float>::randn(a_extents, gen);
        const auto b = Tensor<float>::randn(b_extents, gen);
        const auto a_float = a.to<Device::CUDA>();
        const auto b_float = b.to<Device::CUDA>();
        const auto a_bf16 = CudaTensor<std::bfloat16_t>::empty(a_extents);
        copy_elements(a_bf16.elements(), a.to<std::bfloat16_t>().elements());
        const auto b_bf16 = CudaTensor<std::bfloat16_t>::empty(b_extents);
        copy_elements(b_bf16.elements(), b.to<std::bfloat16_t>().elements());
        const auto extents = matmul_extents(a_extents, b_extents);

        const double cublas_float = median_time([&]() { matmul(a_float, b_float); });
        const double ours = median_time([&]() {
            const auto out = CudaTensor<float>::empty(extents);
            matmul_bf16(out.elements(), a_float.elements(), b_float.elements());
        });
        const double ours_bf16 = median_time([&]() {
            const auto out = CudaTensor<float>::empty(extents);
            matmul_bf16(out.elements(), a_bf16.elements(), b_bf16.elements());
        });
        const double cublas = median_time([&]() { cublas_bf16(CudaTensor<float>::empty(extents), a_bf16, b_bf16); });
        std::cout << std::format("{:<26}{:>14.1f}{:>14.1f}{:>14.1f}{:>14.1f}", name, cublas_float, ours, ours_bf16,
                                 cublas)
                  << std::endl;
    }
    return 0;
}
