/**
 * @brief Everything that tensors on the GPU need. Include this to use Device::CUDA.
 *
 * All work goes to the default stream of CUDA, which runs it in the order in which it was started. The
 * CPU doesn't wait for it, except to copy results back. An error in a kernel is therefore reported by a
 * later call.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <limits>
#include <memory>
#include <source_location>
#include <stdexcept>
#include <string_view>
#include <vector>

#include <cuda_runtime_api.h>

#include <lofi/device.hpp>
#include <lofi/loops.hpp>
#include <lofi/shared/tiles/tiles.hpp>
#include <lofi/tensor.hpp>

/**
 * @brief Throw if a call of the CUDA API returned an error
 */
inline void check_cuda(const cudaError_t error, const std::source_location location = std::source_location::current()) {
    if (error != cudaSuccess) {
        throw std::runtime_error(
            std::format("{}:{}: CUDA error: {}", location.file_name(), location.line(), cudaGetErrorString(error)));
    }
}

/**
 * @brief Memory of the GPU, from the pool of CUDA, which keeps freed memory to use it again
 *
 * Memory can be freed while kernels still use it. The pool only gives it to work that was started
 * later, and that waits for these kernels, because everything runs in order.
 */
template <>
struct Memory<Device::CUDA> {
    template <typename T>
    static std::shared_ptr<T[]> allocate(const size_t size) {
        keep_freed_memory();
        void *values = nullptr;
        check_cuda(cudaMallocAsync(&values, std::max<size_t>(1, size) * sizeof(T), nullptr));
        return {static_cast<T *>(values), [](T *values) { cudaFreeAsync(values, nullptr); }};
    }

    static void set_zero(void *values, const size_t num_bytes) {
        check_cuda(cudaMemsetAsync(values, 0, num_bytes, nullptr));
    }

  private:
    /**
     * @brief By default, the pool returns its memory whenever the CPU waits for the GPU
     */
    static void keep_freed_memory() {
        [[maybe_unused]] static const bool once = [] {
            int device = 0;
            cudaMemPool_t pool = nullptr;
            uint64_t max_size = std::numeric_limits<uint64_t>::max();
            check_cuda(cudaGetDevice(&device));
            check_cuda(cudaDeviceGetDefaultMemPool(&pool, device));
            check_cuda(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &max_size));
            return true;
        }();
    }
};

/**
 * @brief Every kernel in lofi/cuda/kernels.cu, as an operation and an element type
 */
inline constexpr std::array<const char *, 4> kernel_names = {"add_float", "add_double", "fill_float", "fill_double"};

template <typename T>
inline constexpr std::string_view type_name = "unknown";
template <>
inline constexpr std::string_view type_name<float> = "float";
template <>
inline constexpr std::string_view type_name<double> = "double";

/**
 * @brief The position of a kernel in kernel_names. Doesn't compile if it isn't there.
 */
template <typename T>
consteval size_t find_kernel(const std::string_view operation) {
    for (size_t i = 0; i < kernel_names.size(); ++i) {
        const std::string_view name = kernel_names[i];
        if (name.size() == operation.size() + 1 + type_name<T>.size() && name.starts_with(operation) &&
            name.ends_with(type_name<T>)) {
            return i;
        }
    }
    throw "there is no kernel for this operation and element type";
}

/**
 * @brief The kernel with this position in kernel_names. The first call loads all of them, and throws if one is missing.
 */
inline cudaKernel_t get_kernel(const size_t i) {
    static const auto kernels = [] {
        cudaLibrary_t library = nullptr;
        check_cuda(cudaLibraryLoadFromFile(&library, LOFI_KERNELS, nullptr, nullptr, 0, nullptr, nullptr, 0));
        std::array<cudaKernel_t, kernel_names.size()> kernels{};
        for (size_t i = 0; i < kernels.size(); ++i) {
            if (cudaLibraryGetKernel(&kernels[i], library, kernel_names[i]) != cudaSuccess) {
                throw std::runtime_error(std::format("there is no kernel {} in {}", kernel_names[i], LOFI_KERNELS));
            }
        }
        return kernels;
    }();
    return kernels[i];
}

/**
 * @brief Start a kernel with one thread for each element
 *
 * @param args Must have exactly the types of the parameters in kernels.cu, because CUDA doesn't check them
 */
template <typename... Args>
void launch(const size_t kernel, const size_t num_elements, Args... args) {
    if (num_elements == 0) {
        return;
    }
    constexpr size_t threads = 256;
    const size_t blocks = (num_elements + threads - 1) / threads;
    if (blocks > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(std::format("{} elements are too many for a kernel", num_elements));
    }
    std::array<void *, sizeof...(Args)> pointers = {&args...};
    check_cuda(cudaLaunchKernel(static_cast<const void *>(get_kernel(kernel)), dim3(static_cast<unsigned>(blocks)),
                                dim3(threads), pointers.data(), 0, nullptr));
}

/**
 * @brief The layout with as many dimensions as all kernels use
 */
inline lofi::View<MAX_RANK> kernel_view(const Layout &layout) {
    extent_type extents = layout.extents();
    Dims<size_t> all;
    for (size_t i = extents.size(); i < MAX_RANK; ++i) {
        all.push_back(1);
    }
    for (const size_t extent : extents) {
        all.push_back(extent);
    }
    return or_throw(lofi::View<MAX_RANK>::create(or_throw(layout.broadcast(all))));
}

/**
 * @brief y += x for each element. If y repeats an element, this adds all of its copies, in any order.
 */
template <typename T>
void add_elements(const Elements<T, Device::CUDA> &y, const Elements<T, Device::CUDA> &x) {
    assert_equal_extents(y.layout.extents(), x.layout.extents());
    launch(find_kernel<T>("add"), y.layout.size(), y.data, static_cast<const T *>(x.data), kernel_view(y.layout),
           kernel_view(x.layout), y.layout.has_repeats());
}

template <typename T>
void fill_elements(const Elements<T, Device::CUDA> &y, const T &value) {
    launch(find_kernel<T>("fill"), y.layout.size(), y.data, kernel_view(y.layout), value);
}

/**
 * @brief Copy elements from the CPU to a compact array on the GPU
 */
template <typename T>
void copy_elements(const Elements<T, Device::CUDA> &to, const Elements<T> &from) {
    const auto copy = [&](const T *values) {
        check_cuda(cudaMemcpy(to.data, values, to.layout.size() * sizeof(T), cudaMemcpyHostToDevice));
    };
    if (from.layout.is_compact()) {
        copy(from.data + from.layout.offset());
        return;
    }
    const auto compact = Memory<Device::CPU>::allocate<T>(from.layout.size());
    for_each_element([](T &to, const T &from) { to = from; }, Elements<T>{compact.get(), from.layout.compact()}, from);
    copy(compact.get());
}

/**
 * @brief Copy elements from the GPU to a compact array on the CPU. Waits until they are computed.
 */
template <typename T>
void copy_elements(const Elements<T> &to, const Elements<T, Device::CUDA> &from) {
    const Layout &layout = from.layout;
    if (layout.size() == 0) {
        return;
    }
    if (layout.is_compact()) {
        check_cuda(cudaMemcpy(to.data, from.data + layout.offset(), layout.size() * sizeof(T), cudaMemcpyDeviceToHost));
        return;
    }

    // Copy everything between the first and the last element, and then choose the right ones
    ssize_t first = layout.offset();
    for (size_t axis = 0; axis < layout.rank(); ++axis) {
        first += std::min<ssize_t>(0, layout.strides(axis) * static_cast<ssize_t>(layout.extents(axis) - 1));
    }
    const size_t size = layout.required_size() - static_cast<size_t>(first);
    const auto values = Memory<Device::CPU>::allocate<T>(size);
    check_cuda(cudaMemcpy(values.get(), from.data + first, size * sizeof(T), cudaMemcpyDeviceToHost));
    const Layout shifted = or_throw(Layout::create(layout.extents(), layout.strides(), layout.offset() - first));
    for_each_element([](T &to, const T &from) { to = from; }, to, Elements<T>{values.get(), shifted});
}
