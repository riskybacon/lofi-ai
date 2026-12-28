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
#include <concepts>
#include <cstdint>
#include <format>
#include <limits>
#include <memory>
#include <source_location>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

#include <cuda_runtime_api.h>

#include <lofi/device.hpp>
#include <lofi/loops.hpp>
#include <lofi/shared/tensor_view.hpp>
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
 * @brief The operations that have a kernel in lofi/cuda/kernels.cu, for each type in kernel_types
 */
inline constexpr std::array<std::string_view, 19> kernel_operations = {"accumulate",
                                                                       "fill",
                                                                       "copy",
                                                                       "add",
                                                                       "subtract",
                                                                       "multiply",
                                                                       "divide",
                                                                       "add_number",
                                                                       "multiply_number",
                                                                       "divide_number",
                                                                       "number_subtract",
                                                                       "number_divide",
                                                                       "pow",
                                                                       "exp",
                                                                       "log",
                                                                       "tanh",
                                                                       "erf",
                                                                       "gelu",
                                                                       "gelu_gradient"};

using kernel_types = std::tuple<float, double>;
inline constexpr std::array<std::string_view, std::tuple_size_v<kernel_types>> kernel_type_names = {"float", "double"};

inline constexpr size_t num_kernels = kernel_operations.size() * kernel_type_names.size();

/**
 * @brief The number of a kernel. Doesn't compile if there is none for this operation and element type.
 */
template <typename T>
consteval size_t find_kernel(const std::string_view operation) {
    const auto found = std::ranges::find(kernel_operations, operation);
    if (found == kernel_operations.end()) {
        throw "this operation is not in kernel_operations";
    }
    const std::array is_type = []<typename... Types>(std::type_identity<std::tuple<Types...>>) {
        return std::array{std::same_as<T, Types>...};
    }(std::type_identity<kernel_types>{});
    const auto type = std::ranges::find(is_type, true);
    if (type == is_type.end()) {
        throw "there are no kernels for this element type";
    }
    return static_cast<size_t>(found - kernel_operations.begin()) * is_type.size() +
           static_cast<size_t>(type - is_type.begin());
}

/**
 * @brief The kernel with this number. The first call loads all of them, and throws if one is missing.
 */
inline cudaKernel_t get_kernel(const size_t i) {
    static const auto kernels = [] {
        cudaLibrary_t library = nullptr;
        check_cuda(cudaLibraryLoadFromFile(&library, LOFI_KERNELS, nullptr, nullptr, 0, nullptr, nullptr, 0));
        std::array<cudaKernel_t, num_kernels> kernels{};
        for (size_t i = 0; i < kernels.size(); ++i) {
            const auto name = std::format("{}_{}", kernel_operations[i / kernel_type_names.size()],
                                          kernel_type_names[i % kernel_type_names.size()]);
            if (cudaLibraryGetKernel(&kernels[i], library, name.c_str()) != cudaSuccess) {
                throw std::runtime_error(std::format("there is no kernel {} in {}", name, LOFI_KERNELS));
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
 * @brief Arrays with the same extents, as arguments of a kernel
 *
 * Dimensions that are next to each other in all arrays are joined. Most arrays then have only one, and
 * kernels are faster with fewer dimensions.
 */
template <typename... T>
std::tuple<lofi::TensorView<T>...> kernel_views(const Elements<T, Device::CUDA> &...arrays) {
    const Layout layouts[] = {arrays.layout...};
    for (const Layout &layout : layouts) {
        assert_equal_extents(layout.extents(), layouts[0].extents());
    }
    const auto dims = loop_dims(layouts); // Starts with the last dimension

    const auto make_view = [&](const size_t k) {
        extent_type extents;
        stride_type strides;
        for (size_t axis = MAX_RANK; axis-- > 0;) {
            extents.push_back(axis < dims.size() ? dims[axis].size : 1);
            strides.push_back(axis < dims.size() ? dims[axis].strides[k] : 0);
        }
        const auto joined = or_throw(Layout::create(extents, strides, layouts[k].offset()));
        return or_throw(lofi::View<MAX_RANK>::create(joined));
    };
    return [&]<size_t... K>(std::index_sequence<K...>) {
        return std::tuple{lofi::TensorView<T>{arrays.data, make_view(K)}...};
    }(std::index_sequence_for<T...>{});
}

/**
 * @brief out = func(x...) for each element. func has to be one of the formulas in lofi/shared/functions.hpp.
 */
template <typename Func, typename T, std::same_as<Elements<T, Device::CUDA>>... In>
void compute_elements(const Func func, const Elements<T, Device::CUDA> &out, const In &...x) {
    if (out.layout.size() == 0) {
        return;
    }
    std::apply([&](const auto &...views) { launch(find_kernel<T>(Func::name), out.layout.size(), views..., func); },
               kernel_views(out, Elements<const T, Device::CUDA>{x.data, x.layout}...));
}

template <typename Func, typename T, std::same_as<Elements<T, Device::CUDA>>... In>
void compute_elements_parallel(const Func func, const Elements<T, Device::CUDA> &out, const In &...x) {
    compute_elements(func, out, x...);
}

/**
 * @brief x = func(x, y...) for each element
 */
template <typename Func, typename T, std::same_as<Elements<T, Device::CUDA>>... In>
void update_elements(const Func func, const Elements<T, Device::CUDA> &x, const In &...y) {
    compute_elements(func, x, x, y...);
}

/**
 * @brief y += x for each element. If y repeats an element, this adds all of its copies, in any order.
 */
template <typename T>
void add_elements(const Elements<T, Device::CUDA> &y, const Elements<T, Device::CUDA> &x) {
    if (y.layout.size() == 0) {
        return;
    }
    const auto [y_view, x_view] = kernel_views(y, Elements<const T, Device::CUDA>{x.data, x.layout});
    launch(find_kernel<T>("accumulate"), y.layout.size(), y_view, x_view, y.layout.has_repeats());
}

template <typename T>
void fill_elements(const Elements<T, Device::CUDA> &y, const T &value) {
    if (y.layout.size() > 0) {
        launch(find_kernel<T>("fill"), y.layout.size(), std::get<0>(kernel_views(y)), value);
    }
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
