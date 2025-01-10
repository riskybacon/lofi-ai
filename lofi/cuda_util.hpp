#pragma once
#ifdef __CUDACC__
#include <cstdlib>
#include <cuda_runtime.h>
#include <iostream>
#include <memory>
#include <cuda/std/span>

#define CALLABLE_ANY __host__ __device__
#define CALLABLE_HOST __host__
#define CALLABLE_DEVICE __device__

// Macro to check CUDA calls and print errors
#define CUDA_CALL(call)                                              \
    do                                                               \
    {                                                                \
        cudaError_t err = call;                                      \
        if (err != cudaSuccess)                                      \
        {                                                            \
            std::cerr << "CUDA error in " << __FILE__ << " at line " \
                      << __LINE__ << ": " << cudaGetErrorString(err) \
                      << std::endl;                                  \
            std::exit(EXIT_FAILURE);                                 \
        }                                                            \
    } while (0)


#include <cublas_v2.h>

const char* cublasGetErrorString(cublasStatus_t error)
{
    switch (error)
    {
        case CUBLAS_STATUS_SUCCESS:
            return "CUBLAS_STATUS_SUCCESS: The operation completed successfully.";
        case CUBLAS_STATUS_NOT_INITIALIZED:
            return "CUBLAS_STATUS_NOT_INITIALIZED: The cuBLAS library was not initialized.";
        case CUBLAS_STATUS_ALLOC_FAILED:
            return "CUBLAS_STATUS_ALLOC_FAILED: Resource allocation failed inside the cuBLAS library.";
        case CUBLAS_STATUS_INVALID_VALUE:
            return "CUBLAS_STATUS_INVALID_VALUE: An invalid value was passed as an argument.";
        case CUBLAS_STATUS_ARCH_MISMATCH:
            return "CUBLAS_STATUS_ARCH_MISMATCH: The function requires a feature absent from the architecture of the GPU.";
        case CUBLAS_STATUS_MAPPING_ERROR:
            return "CUBLAS_STATUS_MAPPING_ERROR: An access to GPU memory space failed.";
        case CUBLAS_STATUS_EXECUTION_FAILED:
            return "CUBLAS_STATUS_EXECUTION_FAILED: The GPU program failed to execute.";
        case CUBLAS_STATUS_INTERNAL_ERROR:
            return "CUBLAS_STATUS_INTERNAL_ERROR: An internal cuBLAS operation failed.";
        case CUBLAS_STATUS_NOT_SUPPORTED:
            return "CUBLAS_STATUS_NOT_SUPPORTED: The operation is not supported on the current configuration.";
        case CUBLAS_STATUS_LICENSE_ERROR:
            return "CUBLAS_STATUS_LICENSE_ERROR: The requested feature requires a license and the license was not found.";
        default:
            return "Unknown cuBLAS error.";
    }
}

// Macro to check cuBLAS calls and print errors
#define CUBLAS_CALL(call)                                              \
    do                                                                 \
    {                                                                  \
        cublasStatus_t err = call;                                     \
        if (err != CUBLAS_STATUS_SUCCESS)                              \
        {                                                              \
            std::cerr << "cuBLAS error in " << __FILE__ << " at line " \
                      << __LINE__ << ": " << cublasGetErrorString(err) \
                      << std::endl;                                    \
            std::exit(EXIT_FAILURE);                                   \
        }                                                              \
    } while (0)


struct execution_params
{
    dim3 grid;
    dim3 block;

    execution_params(const dim3 &grid, const dim3 &block) : grid(grid), block(block) {}
};

template <typename T> auto make_shared_cuda(size_t n = 1) {
    T *ptr;
    CUDA_CALL(cudaMalloc(&ptr, sizeof(T) * n));
    return std::shared_ptr<T>(ptr, [](T *p) { CUDA_CALL(cudaFree(p)); });
}

template<typename T>
void copy_to_cuda(T *dst, const T * src, size_t n = 1) {
    CUDA_CALL(cudaMemcpy(dst, src, sizeof(T) * n, cudaMemcpyHostToDevice));
}

template<typename T>
void copy_to_cuda(std::shared_ptr<T> &dst, const std::shared_ptr<T> &src, size_t n = 1) {
    copy_to_cuda(dst.get(), src.get(), n);
}

template<typename T>
void copy_to_cuda(std::shared_ptr<T> &dst, const T * src, size_t n = 1) {
    copy_to_cuda(dst.get(), src, n);
}

template<typename T>
auto copy_to_cuda(const T *src, size_t n = 1) {
    auto dst = make_shared_cuda<T>(n);
    copy_to_cuda(dst.get(), src, n);
    return dst;
}

template<typename T>
auto copy_to_cuda(const T &src, size_t n = 1) {
    auto dst = make_shared_cuda<T>(n);
    copy_to_cuda(dst.get(), &src, n);
    return dst;
}

template<typename T>
void copy_to_cuda(T *dst, const std::shared_ptr<T> &src, size_t n = 1) {
    copy_to_cuda(dst, src.get(), n);
}

template<typename T>
auto copy_to_cuda(const cuda::std::span<T> &src) {
    return copy_to_cuda(src.data(), src.size());
}

template<typename T>
auto copy_to_cuda(cuda::std::span<const T> &src) {
    return copy_to_cuda(src.data(), src.size());
}

template<typename T>
void copy_to_host(T *dst, const T * src, size_t n = 1) {
    CUDA_CALL(cudaMemcpy(dst, src, sizeof(T) * n, cudaMemcpyDeviceToHost));
}

template<typename T>
void copy_to_host(std::shared_ptr<T> &dst, const std::shared_ptr<T> &src, size_t n = 1) {
    copy_to_host(dst.get(), src.get(), n);
}

template<typename T>
void copy_to_host(std::shared_ptr<T> &dst, const T * src, size_t n = 1) {
    copy_to_host(dst.get(), src, n);
}

template<typename T>
void copy_to_host(T *dst, const std::shared_ptr<T> &src, size_t n = 1) {
    copy_to_host(dst, src.get(), n);
}

template<typename T>
auto copy_to_host(T *src, size_t n = 1) {
    auto dst = std::make_shared<T>(n);
    copy_to_host(dst.get(), src, n);
    return dst;
}

template<typename T>
auto copy_to_host(std::shared_ptr<T> &src, size_t n = 1) {
    return copy_to_host(src.get(), n);
}

#else

#define CALLABLE_ANY
#define CALLABLE_HOST
#define CALLABLE_DEVICE

using std::min;
#endif