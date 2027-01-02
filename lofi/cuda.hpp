/**
 * @brief Everything that tensors on the GPU need. Include this to use Device::CUDA.
 *
 * All work goes to the default stream of CUDA, which runs it in the order in which it was started, or into a
 * CudaGraph while one is recorded. The CPU doesn't wait for it, except to copy results back. An error in a
 * kernel is therefore reported by a later call.
 */
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <source_location>
#include <stdexcept>
#include <stdfloat>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <lofi/blas.hpp>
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
 * @brief What is different while a CudaGraph is recorded, see lofi/cuda_graph.hpp
 *
 * A graph uses the same addresses every time it runs. While it is recorded, tensors therefore get blocks of
 * memory that belong to the graph. When a tensor is gone, a later one can use its block, because the graph
 * runs everything in the same order.
 */
struct Recording {
    cudaStream_t stream = nullptr;
    std::multimap<size_t, std::shared_ptr<void>> free_blocks; //< By their size in bytes
    std::vector<std::shared_ptr<void>> used_blocks;           //< From outside, but the graph may use them
};

/**
 * @brief Where to start work: the default stream, or the one that is recorded
 */
inline cudaStream_t cuda_stream() { return current_recording ? current_recording->stream : nullptr; }

/**
 * @brief Memory of the GPU, from the pool of CUDA, which keeps freed memory to use it again
 *
 * Memory can be freed while kernels still use it. The pool only gives it to work that was started
 * later, and that waits for these kernels, because everything runs in order.
 *
 * The size is a multiple of 16 bytes, because kernels read that much at once, also at the end of a tensor.
 */
template <>
struct Memory<Device::CUDA> {
    template <typename T>
    static std::shared_ptr<T[]> allocate(const size_t size) {
        const size_t num_bytes = (std::max<size_t>(1, size) * sizeof(T) + 15) / 16 * 16;
        const auto block = current_recording ? allocate_for_graph(current_recording, num_bytes) : allocate(num_bytes);
        return {block, static_cast<T *>(block.get())};
    }

    static void set_zero(void *values, const size_t num_bytes) {
        check_cuda(cudaMemsetAsync(values, 0, num_bytes, cuda_stream()));
    }

  private:
    static std::shared_ptr<void> allocate(const size_t num_bytes) {
        keep_freed_memory();
        void *values = nullptr;
        // While recording, CUDA refuses everything that a graph can't repeat. This isn't a part of the graph.
        auto mode = cudaStreamCaptureModeRelaxed;
        check_cuda(cudaThreadExchangeStreamCaptureMode(&mode));
        const auto error = cudaMallocAsync(&values, num_bytes, nullptr);
        check_cuda(cudaThreadExchangeStreamCaptureMode(&mode));
        check_cuda(error);
        return {values, free};
    }

    static void free(void *values) {
        if (current_recording) {
            current_recording->used_blocks.emplace_back(values, free);
        } else {
            cudaFreeAsync(values, nullptr);
        }
    }

    static std::shared_ptr<void> allocate_for_graph(const std::shared_ptr<Recording> &recording,
                                                    const size_t num_bytes) {
        const auto found = recording->free_blocks.lower_bound(num_bytes);
        const bool exists = found != recording->free_blocks.end();
        const auto block =
            exists ? *found : std::pair<const size_t, std::shared_ptr<void>>{num_bytes, allocate(num_bytes)};
        if (exists) {
            recording->free_blocks.erase(found);
        }
        return {block.second.get(), [recording, block](void *) { recording->free_blocks.insert(block); }};
    }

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
 * @brief The operations that have a kernel in lofi/cuda, for each type in kernel_types
 */
inline constexpr std::array<std::string_view, 98> kernel_operations = {"multiply_few_rows",
                                                                       "normalize_and_multiply_few_rows",
                                                                       "gated_multiply_few_rows_to_bf16",
                                                                       "normalize_and_gated_multiply_few_rows_to_bf16",
                                                                       "accumulate_float",
                                                                       "accumulate_double",
                                                                       "accumulate_bf16",
                                                                       "sum",
                                                                       "argmax",
                                                                       "max_of_parts",
                                                                       "argmax_of_parts",
                                                                       "gather",
                                                                       "index_copy",
                                                                       "scatter_add",
                                                                       "fill",
                                                                       "dropout_mask",
                                                                       "copy",
                                                                       "add",
                                                                       "subtract",
                                                                       "multiply",
                                                                       "divide",
                                                                       "add_number",
                                                                       "multiply_number",
                                                                       "number_subtract",
                                                                       "number_divide",
                                                                       "pow",
                                                                       "exp",
                                                                       "log",
                                                                       "tanh",
                                                                       "erf",
                                                                       "relu",
                                                                       "relu_gradient",
                                                                       "gelu",
                                                                       "gelu_gradient",
                                                                       "silu",
                                                                       "silu_gradient",
                                                                       "rotate",
                                                                       "softmax",
                                                                       "softmax_gradient",
                                                                       "log_softmax",
                                                                       "log_softmax_gradient",
                                                                       "rms_normalize",
                                                                       "standardize",
                                                                       "standardize_gradient",
                                                                       "adam_step",
                                                                       "silu_multiply",
                                                                       "silu_multiply_to_bf16",
                                                                       "sigmoid_multiply",
                                                                       "sigmoid_multiply_to_bf16",
                                                                       "rms_normalize_to_bf16",
                                                                       "rms_normalize_and_rotate",
                                                                       "rms_normalize_and_rotate_to_bf16",
                                                                       "masked_softmax",
                                                                       "masked_softmax_to_bf16",
                                                                       "aligned_rms_normalize",
                                                                       "aligned_rms_normalize_to_bf16",
                                                                       "normalize_and_multiply",
                                                                       "normalize_and_gated_multiply",
                                                                       "normalize_and_gated_multiply_to_bf16",
                                                                       "attention_parts",
                                                                       "attention_parts_of_bf16",
                                                                       "attention_parts_256",
                                                                       "attention_parts_256_of_bf16",
                                                                       "store_in_cache",
                                                                       "store_in_cache_of_bf16",
                                                                       "store_in_cache_256",
                                                                       "store_in_cache_256_of_bf16",
                                                                       "attention_of_group",
                                                                       "attention_of_group_of_bf16",
                                                                       "attention_of_group_256",
                                                                       "attention_of_group_256_of_bf16",
                                                                       "linear_attention",
                                                                       "add_and_normalize_to_bf16",
                                                                       "prepare_linear_attention",
                                                                       "prepare_linear_attention_of_bf16",
                                                                       "linear_attention_of_parts",
                                                                       "linear_attention_of_parts_of_bf16",
                                                                       "store_recent",
                                                                       "gated_matmul_to_bf16",
                                                                       "large_gated_matmul_to_bf16",
                                                                       "matmul_add_gelu_to_bf16",
                                                                       "large_matmul_add_gelu_to_bf16",
                                                                       "multiply_with_vector",
                                                                       "gated_multiply_with_vector",
                                                                       "gated_multiply_with_vector_to_bf16",
                                                                       "matmul_bf16",
                                                                       "aligned_matmul_bf16",
                                                                       "large_matmul_bf16",
                                                                       "matmul_of_bf16",
                                                                       "aligned_matmul_of_bf16",
                                                                       "large_matmul_of_bf16",
                                                                       "aligned_matmul_of_transposed_a",
                                                                       "large_matmul_of_transposed_a",
                                                                       "aligned_matmul_of_transposed_b",
                                                                       "large_matmul_of_transposed_b",
                                                                       "to_float",
                                                                       "to_double",
                                                                       "to_bf16"};

/**
 * @brief The ones that also have a kernel for BF16. Only matrices and their gradients need this type.
 */
inline constexpr std::array<std::string_view, 11> bf16_kernel_operations = {
    "accumulate_float", "accumulate_double", "accumulate_bf16", "sum", "gather", "index_copy", "fill", "copy",
    "to_float",         "to_double",         "to_bf16"};

/**
 * @brief Operations that only have a kernel for float
 */
inline constexpr std::array<std::string_view, 32> float_kernel_operations = {
    "multiply_few_rows",
    "normalize_and_multiply_few_rows",
    "gated_multiply_few_rows_to_bf16",
    "normalize_and_gated_multiply_few_rows_to_bf16",
    "aligned_rms_normalize",
    "aligned_rms_normalize_to_bf16",
    "normalize_and_multiply",
    "normalize_and_gated_multiply",
    "normalize_and_gated_multiply_to_bf16",
    "attention_parts",
    "attention_parts_of_bf16",
    "attention_parts_256",
    "attention_parts_256_of_bf16",
    "store_in_cache",
    "store_in_cache_of_bf16",
    "store_in_cache_256",
    "store_in_cache_256_of_bf16",
    "attention_of_group",
    "attention_of_group_of_bf16",
    "attention_of_group_256",
    "attention_of_group_256_of_bf16",
    "linear_attention",
    "add_and_normalize_to_bf16",
    "prepare_linear_attention",
    "prepare_linear_attention_of_bf16",
    "linear_attention_of_parts",
    "linear_attention_of_parts_of_bf16",
    "store_recent",
    "gated_matmul_to_bf16",
    "large_gated_matmul_to_bf16",
    "matmul_add_gelu_to_bf16",
    "large_matmul_add_gelu_to_bf16"};

using kernel_types = std::tuple<float, double, std::bfloat16_t>;
inline constexpr std::array<std::string_view, std::tuple_size_v<kernel_types>> kernel_type_names = {"float", "double",
                                                                                                    "bf16"};

inline constexpr size_t num_kernels = kernel_operations.size() * kernel_type_names.size();

/**
 * @brief The position of a type in kernel_types. Doesn't compile if there are no kernels for it.
 */
template <typename T>
consteval size_t kernel_type() {
    const std::array is_type = []<typename... Types>(std::type_identity<std::tuple<Types...>>) {
        return std::array{std::same_as<T, Types>...};
    }(std::type_identity<kernel_types>{});
    const auto type = std::ranges::find(is_type, true);
    if (type == is_type.end()) {
        throw "there are no kernels for this element type";
    }
    return static_cast<size_t>(type - is_type.begin());
}

constexpr bool has_kernel(const std::string_view operation, const std::string_view type) {
    if (std::ranges::contains(float_kernel_operations, operation)) {
        return type == "float";
    }
    return type != "bf16" || std::ranges::contains(bf16_kernel_operations, operation);
}

/**
 * @brief The number of a kernel. Doesn't compile if there is none for this operation and element type.
 */
template <typename T>
consteval size_t find_kernel(const std::string_view operation) {
    const auto found = std::ranges::find(kernel_operations, operation);
    if (found == kernel_operations.end()) {
        throw "this operation is not in kernel_operations";
    }
    if (!has_kernel(operation, kernel_type_names[kernel_type<T>()])) {
        throw "this operation has no kernel for this element type. For BF16, convert to float before it.";
    }
    return static_cast<size_t>(found - kernel_operations.begin()) * kernel_type_names.size() + kernel_type<T>();
}

/**
 * @brief The same for a kernel whose inputs have the type T and whose result has the type To. If they are different,
 *        its name ends with this type, like masked_softmax_to_bf16.
 */
template <typename T, typename To>
consteval size_t find_kernel(const std::string_view operation) {
    if constexpr (std::same_as<T, To>) {
        return find_kernel<T>(operation);
    } else {
        for (const std::string_view name : kernel_operations) {
            if (name.starts_with(operation) && name.substr(operation.size()).starts_with("_to_") &&
                name.substr(operation.size() + 4) == kernel_type_names[kernel_type<To>()]) {
                return find_kernel<T>(name);
            }
        }
        throw "this operation has no kernel with a result of this type";
    }
}

/**
 * @brief The kernel with this number. The first call loads all of them, and throws if one is missing.
 */
inline cudaKernel_t get_kernel(const size_t i) {
    static const auto kernels = [] {
        // The files of lofi/cuda, compiled by CMake to the folder LOFI_KERNELS
        std::array<cudaLibrary_t, 2> libraries{};
        for (size_t i = 0; const auto *const file : {LOFI_KERNELS "/kernels.fatbin", LOFI_KERNELS "/matmul.fatbin"}) {
            check_cuda(cudaLibraryLoadFromFile(&libraries[i++], file, nullptr, nullptr, 0, nullptr, nullptr, 0));
        }
        std::array<cudaKernel_t, num_kernels> kernels{};
        for (size_t i = 0; i < kernels.size(); ++i) {
            const auto operation = kernel_operations[i / kernel_type_names.size()];
            const auto type = kernel_type_names[i % kernel_type_names.size()];
            if (!has_kernel(operation, type)) {
                continue;
            }
            const auto name = std::format("{}_{}", operation, type);
            if (std::ranges::none_of(libraries, [&](const cudaLibrary_t library) {
                    return cudaLibraryGetKernel(&kernels[i], library, name.c_str()) == cudaSuccess;
                })) {
                throw std::runtime_error(std::format("there is no kernel {} in {}", name, LOFI_KERNELS));
            }
        }
        return kernels;
    }();
    return kernels[i];
}

/**
 * @brief Start a kernel
 *
 * @param shared_bytes Shared memory for each block, in addition to what the kernel reserves itself
 * @param args Must have exactly the types of the parameters in lofi/cuda, because CUDA doesn't check them
 */
template <typename... Args>
void launch_kernel(const cudaKernel_t kernel, const size_t blocks, const unsigned threads, const size_t shared_bytes,
                   Args... args) {
    if (blocks > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(std::format("{} blocks of threads are too many for a kernel", blocks));
    }
    std::array<void *, sizeof...(Args)> pointers = {&args...};
    check_cuda(cudaLaunchKernel(static_cast<const void *>(kernel), dim3(static_cast<unsigned>(blocks)), dim3(threads),
                                pointers.data(), shared_bytes, cuda_stream()));
}

/**
 * @brief The same for a kernel from kernel_operations
 *
 * @param args Must have exactly the types of the parameters in lofi/cuda, because CUDA doesn't check them
 */
template <typename... Args>
void launch_blocks(const size_t kernel, const size_t blocks, const unsigned threads, Args... args) {
    launch_kernel(get_kernel(kernel), blocks, threads, 0, args...);
}

/**
 * @brief The number of cores of the GPU, which CUDA calls streaming multiprocessors
 */
inline size_t num_cores() {
    static const size_t cores = [] {
        int cores = 0;
        check_cuda(cudaDeviceGetAttribute(&cores, cudaDevAttrMultiProcessorCount, 0));
        return static_cast<size_t>(cores);
    }();
    return cores;
}

/**
 * @brief How many blocks of a kernel can run on the GPU at once. The others wait.
 *
 * This depends on the number of cores, and on the registers and the shared memory that the kernel needs.
 */
inline size_t max_active_blocks(const cudaKernel_t kernel, const unsigned threads, const size_t shared_bytes = 0) {
    int blocks_per_core = 0;
    check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_core, static_cast<const void *>(kernel),
                                                             static_cast<int>(threads), shared_bytes));
    return num_cores() * static_cast<size_t>(blocks_per_core);
}

/**
 * @brief Start a kernel with one thread for each element, or a few more to fill the last block
 */
template <typename... Args>
void launch(const size_t kernel, const size_t num_elements, const Args... args) {
    constexpr size_t threads = lofi::THREADS_PER_BLOCK;
    launch_blocks(kernel, (num_elements + threads - 1) / threads, threads, args...);
}

/**
 * @brief The same layouts with MAX_RANK dimensions, after joining those that are next to each other in all of them
 *
 * Most arrays then have only one dimension that is larger than 1, and kernels are faster with fewer.
 */
template <size_t N>
std::array<Layout, N> join_dims(const Layout (&layouts)[N]) {
    for (const Layout &layout : layouts) {
        assert_equal_extents(layout.extents(), layouts[0].extents());
    }
    const auto dims = loop_dims(layouts); // Starts with the last dimension
    std::array<Layout, N> out;
    for (size_t k = 0; k < N; ++k) {
        extent_type extents;
        stride_type strides;
        for (size_t axis = MAX_RANK; axis-- > 0;) {
            extents.push_back(axis < dims.size() ? dims[axis].size : 1);
            strides.push_back(axis < dims.size() ? dims[axis].strides[k] : 0);
        }
        out[k] = or_throw(Layout::create(extents, strides, layouts[k].offset()));
    }
    return out;
}

/**
 * @brief Arrays with the same extents, as arguments of a kernel
 */
template <typename... T>
std::tuple<lofi::TensorView<T>...> kernel_views(const Elements<T, Device::CUDA> &...arrays) {
    const auto layouts = join_dims({arrays.layout...});
    return [&]<size_t... K>(std::index_sequence<K...>) {
        return std::tuple{lofi::TensorView<T>{arrays.data, or_throw(lofi::View<MAX_RANK>::create(layouts[K]))}...};
    }(std::index_sequence_for<T...>{});
}

/**
 * @brief out = func(x...) for each element. func has to be one of the formulas in lofi/shared/functions.hpp.
 */
template <typename Func, typename To, typename T, typename... More>
    requires((std::same_as<More, T> || std::same_as<More, To>) && ...)
void compute_elements(const Func func, const Elements<To, Device::CUDA> &out, const Elements<T, Device::CUDA> &x,
                      const Elements<More, Device::CUDA> &...more) {
    if (out.layout.size() == 0) {
        return;
    }
    std::apply([&](const auto &...views) { launch(find_kernel<T, To>(Func::name), out.layout.size(), views..., func); },
               kernel_views(out, Elements<const T, Device::CUDA>{x.data, x.layout},
                            Elements<const More, Device::CUDA>{more.data, more.layout}...));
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
 * @brief func(x...) for each element, where func is a formula in lofi/shared/functions.hpp that can change all of
 *        them, like AdamStep
 */
template <typename Func, typename T, std::same_as<Elements<T, Device::CUDA>>... Others>
void for_each_element(const Func func, const Elements<T, Device::CUDA> &x, const Others &...others) {
    if (x.layout.size() == 0) {
        return;
    }
    std::apply([&](const auto &...views) { launch(find_kernel<T>(Func::name), x.layout.size(), views..., func); },
               kernel_views(x, others...));
}

/**
 * @brief How many threads should share a row, for example to add it up, see Team in kernels.cu
 */
inline unsigned team_size(const bool has_gaps) { return has_gaps ? 8 : 32; }

/**
 * @brief The same if there are only num_rows rows with n elements, which would leave most of the GPU idle
 *
 * More threads for each row helped until the GPU had about two blocks for each core. On an Orin, the largest of 151,936
 * numbers then takes 0.14 instead of 1.06 ms.
 */
inline unsigned team_size(const bool has_gaps, const size_t num_rows, const size_t n) {
    unsigned team = team_size(has_gaps);
    while (!has_gaps && team < lofi::THREADS_PER_BLOCK && team < n &&
           num_rows * team * 2 <= 2 * num_cores() * lofi::THREADS_PER_BLOCK) {
        team *= 2;
    }
    return team;
}

/**
 * @brief Call a formula from lofi/shared/row_functions.hpp for each row along an axis, see the version for the CPU
 *
 * At most one block of threads shares a row, so this is slow for a small number of extremely long ones.
 */
template <typename Func, typename To, typename T, std::same_as<Elements<T, Device::CUDA>>... Others>
void compute_rows(const Func func, const size_t axis, const Elements<To, Device::CUDA> &out,
                  const Elements<T, Device::CUDA> &x, const Others &...others) {
    if (out.layout.size() == 0) {
        return;
    }
    const auto compute = [&]<typename... Types>(const Elements<Types, Device::CUDA> &...arrays) {
        const size_t n = out.layout.extents(axis);
        const unsigned team = team_size((has_gaps_along(axis, arrays) || ...), out.layout.size() / n, n);
        std::apply(
            [&](const auto &...firsts) {
                launch(find_kernel<T, To>(Func::name), out.layout.size() / n * team,
                       lofi::TensorRows<Types>{firsts, arrays.layout.strides(axis)}..., n, team, func);
            },
            kernel_views(first_of_rows(axis, arrays)...));
    };
    compute(out, x, others...);
}

/**
 * @brief The sums along an axis, in new memory. The result has one element along this axis.
 *
 * One thread adds up at most max_terms elements. If there are more, the sums are added up again. The order is
 * always the same, and so is the result. The rounding errors are also smaller than when adding one element
 * after the other, because the terms have similar sizes.
 */
template <typename T>
std::pair<std::shared_ptr<T[]>, Layout> sum_along(const Elements<const T, Device::CUDA> &x, const size_t axis) {
    constexpr size_t max_terms = 128;
    const size_t n = x.layout.extents(axis);
    const ssize_t stride = x.layout.strides(axis);
    const unsigned team = team_size(stride != 1);
    const size_t part_size = team * max_terms;
    const size_t num_parts = (n + part_size - 1) / part_size;

    extent_type extents = x.layout.extents();
    extents[axis] = num_parts;
    const Layout sums = or_throw(Layout::create(extents));
    const auto out = Memory<Device::CUDA>::allocate<T>(sums.size());

    stride_type to_next_part = x.layout.strides();
    to_next_part[axis] *= static_cast<ssize_t>(part_size);
    stride_type count;
    for (size_t i = 0; i < extents.size(); ++i) {
        count.push_back(i == axis ? 1 : 0);
    }
    const auto [out_view, x_view, part_view] = kernel_views(
        Elements<T, Device::CUDA>{out.get(), sums},
        Elements<const T, Device::CUDA>{x.data, or_throw(Layout::create(extents, to_next_part, x.layout.offset()))},
        Elements<const T, Device::CUDA>{nullptr, or_throw(Layout::create(extents, count, 0))});
    launch(find_kernel<T>("sum"), sums.size() * team, out_view, x_view, part_view, part_size, n, stride, team);
    return num_parts == 1 ? std::pair{out, sums} : sum_along<T>({out.get(), sums}, axis);
}

/**
 * @brief y += x for each element. If y repeats an element, this adds the sum of its copies.
 */
template <typename T, typename From>
void add_elements(const Elements<T, Device::CUDA> &y, const Elements<From, Device::CUDA> &x) {
    if (y.layout.size() == 0) {
        return;
    }
    auto [y_layout, x_layout] = join_dims({y.layout, x.layout}); // So that there are fewer axes to sum over
    const From *x_data = x.data;
    std::shared_ptr<From[]> sums;
    for (size_t axis = 0; axis < MAX_RANK; ++axis) {
        if (y_layout.strides(axis) == 0 && y_layout.extents(axis) > 1) {
            std::tie(sums, x_layout) = sum_along<From>({x_data, x_layout}, axis);
            x_data = sums.get();
            y_layout = or_throw(y_layout.select(axis, 0, KeepDim::True));
        }
    }
    const auto [y_view, x_view] =
        kernel_views(Elements<T, Device::CUDA>{y.data, y_layout}, Elements<const From, Device::CUDA>{x_data, x_layout});
    constexpr std::array operations = {"accumulate_float", "accumulate_double", "accumulate_bf16"};
    launch(find_kernel<T>(operations[kernel_type<From>()]), y_layout.size(), y_view, x_view);
}

/**
 * @brief Throw an exception if a function of cuBLAS failed
 */
inline void check_cublas(const cublasStatus_t status,
                         const std::source_location location = std::source_location::current()) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::format("cuBLAS error `{}` in {}:{}", cublasGetStatusString(status),
                                             location.file_name(), location.line()));
    }
}

/**
 * @brief What cuBLAS needs for every call. It uses the default stream, like the kernels.
 */
inline cublasHandle_t cublas_handle() {
    static const cublasHandle_t handle = [] {
        cublasHandle_t handle = nullptr;
        check_cublas(cublasCreate(&handle));
        return handle;
    }();
    check_cublas(cublasSetStream(handle, cuda_stream()));
    return handle;
}

/**
 * @brief out += a @ b for num matrices, or out = a @ b, see the version for the CPU
 *
 * cuBLAS reads matrices column by column, so for it, all of ours are transposed: it computes
 * out.T += b.T @ a.T, and n and m change places.
 *
 * @param gemm The function of cuBLAS for these element types, with everything between its handle and its flags
 */
template <typename T, typename In, typename Gemm>
void cublas_products(const BlasMatrices<T, Device::CUDA> &out, const BlasMatrices<In, Device::CUDA> &a,
                     const BlasMatrices<In, Device::CUDA> &b, const int m, const int n, const int k, const size_t num,
                     const Before before, const Gemm gemm) {
    const auto order = [](const BlasMatrix &x) { return x.order == CblasNoTrans ? CUBLAS_OP_N : CUBLAS_OP_T; };
    // cuBLAS computes a batch at the same time, so it can't add several products to the same matrix
    const size_t batch = out.distance == 0 ? 1 : std::min<size_t>(num, std::numeric_limits<int>::max());
    const T one = 1;
    const T beta = before == Before::Add ? 1 : 0;
    for (size_t i = 0; i < num; i += batch) {
        const auto matrix = [i](const auto &x) { return x.data + static_cast<ssize_t>(i) * x.distance; };
        check_cublas(gemm(cublas_handle(), order(b.as), order(a.as), n, m, k, &one, matrix(b), b.as.stride, b.distance,
                          matrix(a), a.as.stride, a.distance, &beta, matrix(out), out.as.stride, out.distance,
                          static_cast<int>(std::min(batch, num - i))));
    }
}

inline void add_products(const BlasMatrices<float, Device::CUDA> &out, const BlasMatrices<float, Device::CUDA> &a,
                         const BlasMatrices<float, Device::CUDA> &b, const int m, const int n, const int k,
                         const size_t num, const Before before) {
    cublas_products(out, a, b, m, n, k, num, before, cublasSgemmStridedBatched);
}

inline void add_products(const BlasMatrices<double, Device::CUDA> &out, const BlasMatrices<double, Device::CUDA> &a,
                         const BlasMatrices<double, Device::CUDA> &b, const int m, const int n, const int k,
                         const size_t num, const Before before) {
    cublas_products(out, a, b, m, n, k, num, before, cublasDgemmStridedBatched);
}

/**
 * @brief The matrices in the last two dimensions, for kernels
 *
 * @param batch The extents before them. x is broadcast to these.
 */
template <typename T>
lofi::MatrixView<T> matrix_view(const Elements<T, Device::CUDA> &x, const extent_type &batch) {
    extent_type extents = batch;
    const size_t rank = x.layout.rank();
    extents.push_back(x.layout.extents(rank - 2));
    extents.push_back(x.layout.extents(rank - 1));
    const Layout layout = or_throw(x.layout.broadcast(extents));

    // All kernels get MAX_RANK dimensions. The ones that are missing have size 1.
    extent_type first_extents;
    stride_type first_strides;
    for (size_t axis = 0; axis < MAX_RANK - 2; ++axis) {
        const size_t missing = MAX_RANK - 2 - batch.size();
        first_extents.push_back(axis < missing ? 1 : batch[axis - missing]);
        first_strides.push_back(axis < missing ? 0 : layout.strides(axis - missing));
    }
    const size_t row = batch.size();
    const Layout firsts = or_throw(Layout::create(first_extents, first_strides, layout.offset()));
    const Layout matrix = or_throw(Layout::create({layout.extents(row), layout.extents(row + 1)},
                                                  {layout.strides(row), layout.strides(row + 1)}, 0));
    return {x.data, or_throw(lofi::View<MAX_RANK - 2>::create(firsts)), or_throw(lofi::View<2>::create(matrix))};
}

/**
 * @brief How many rows of tiles the blocks of a matmul with tensor cores compute at once, see matmul() in matmul.cu
 *
 * @param active_blocks How many of them run at the same time
 */
inline unsigned matmul_group_rows(const size_t active_blocks) {
    return std::max(1u, static_cast<unsigned>(std::sqrt(static_cast<double>(active_blocks))));
}

/**
 * @brief The number of blocks for num matrices with m x n results
 */
inline size_t num_matmul_blocks(const lofi::MatmulTiles &tiles, const size_t num, const size_t m, const size_t n) {
    const auto count = [](const size_t extent, const size_t size) { return (extent + size - 1) / size; };
    return num * count(m, tiles.rows) * count(n, tiles.columns);
}

/**
 * @brief Start a kernel of matmul.cu with small or with large tiles
 *
 * @tparam Small, Large The numbers of the kernels
 * @param num How many matrices there are, with m x n results
 * @param prefers_small Whether the small tiles are probably faster. It gets the number of rounds for both, because one
 *                      that isn't full takes about as long.
 * @param args What the kernels need, except the number of rows of a group, which is their last argument
 */
template <size_t Small, size_t Large>
void launch_tiles(const lofi::MatmulTiles &small, const lofi::MatmulTiles &large, const size_t num, const size_t m,
                  const size_t n, const auto &prefers_small, const auto &...args) {
    static const size_t active_small = max_active_blocks(get_kernel(Small), small.threads);
    static const size_t active_large = max_active_blocks(get_kernel(Large), large.threads);
    const size_t small_blocks = num_matmul_blocks(small, num, m, n);
    const size_t large_blocks = num_matmul_blocks(large, num, m, n);
    if (prefers_small((small_blocks + active_small - 1) / active_small,
                      (large_blocks + active_large - 1) / active_large)) {
        launch_blocks(Small, small_blocks, small.threads, args..., matmul_group_rows(active_small));
    } else {
        launch_blocks(Large, large_blocks, large.threads, args..., matmul_group_rows(active_large));
    }
}

/**
 * @brief Start a matmul with tensor cores, with the tiles that are probably faster. See matmul() in matmul.cu.
 *
 * @tparam Small The number of the kernel with SMALL_MATMUL_TILES
 * @tparam Large The same for LARGE_MATMUL_TILES
 * @param num How many matrices there are, with m x n results that are sums with k terms
 */
template <size_t Small, size_t Large, typename T, typename In>
void launch_matmul(const lofi::MatrixView<T> &out, const lofi::MatrixView<const In> &a,
                   const lofi::MatrixView<const In> &b, const size_t num, const size_t m, const size_t n,
                   const size_t k) {
    // Large blocks read each element less often, which doesn't help if the sums are short. Otherwise, the number of
    // rounds decides. A round of large blocks takes a bit longer than one of small blocks. For 1,000 random sizes on an
    // Orin, this was about 1% slower than the best choice on average.
    const auto prefers_small = [k](const size_t small_rounds, const size_t large_rounds) {
        return k <= lofi::LARGE_MATMUL_TILES.rows || 4 * small_rounds < 5 * large_rounds;
    };
    launch_tiles<Small, Large>(lofi::SMALL_MATMUL_TILES, lofi::LARGE_MATMUL_TILES, num, m, n, prefers_small, out, a, b);
}

/**
 * @brief out = a @ b with tensor cores, which multiply 16-bit floats (BF16)
 *
 * a and b are rounded to BF16 if they aren't in it yet. If they are, this is faster, because it reads less memory.
 *
 * Unlike add_matmul(), this can read any layout, for example with gaps between columns. It is slower for those, for
 * transposed matrices, and for rows whose distance isn't a multiple of 16 bytes.
 */
template <typename T, typename In>
    requires std::same_as<In, T> || std::same_as<In, std::bfloat16_t>
void matmul_bf16(const Elements<T, Device::CUDA> &out, const Elements<In, Device::CUDA> &a,
                 const Elements<In, Device::CUDA> &b) {
    const extent_type extents = matmul_extents(a.layout.extents(), b.layout.extents());
    assert_equal_extents(out.layout.extents(), extents);
    if (out.layout.size() == 0) {
        return;
    }
    const extent_type batch = batch_extents(extents);
    const auto as_input = [&](const auto &x) {
        return matrix_view(Elements<const In, Device::CUDA>{x.data, x.layout}, batch);
    };
    const auto a_view = as_input(a);
    const auto b_view = as_input(b);
    const bool aligned = a_view.has_aligned_rows() && b_view.has_aligned_rows();
    const size_t num = num_elements(batch);
    const size_t m = extents[extents.size() - 2];
    const size_t n = extents[extents.size() - 1];
    constexpr bool converts = std::same_as<In, T>;
    if (aligned) {
        constexpr size_t small = find_kernel<T>(converts ? "aligned_matmul_bf16" : "aligned_matmul_of_bf16");
        constexpr size_t large = find_kernel<T>(converts ? "large_matmul_bf16" : "large_matmul_of_bf16");
        launch_matmul<small, large>(matrix_view(out, batch), a_view, b_view, num, m, n,
                                    a.layout.extents(a.layout.rank() - 1));
    } else {
        const lofi::MatmulTiles &tiles = lofi::SMALL_MATMUL_TILES;
        constexpr size_t kernel = find_kernel<T>(converts ? "matmul_bf16" : "matmul_of_bf16");
        static const size_t active_blocks = max_active_blocks(get_kernel(kernel), tiles.threads);
        launch_blocks(kernel, num_matmul_blocks(tiles, num, m, n), tiles.threads, matrix_view(out, batch), a_view,
                      b_view, matmul_group_rows(active_blocks));
    }
}

/**
 * @brief x @ b, where x is a single row, with the numbers that a kernel needs
 *
 * @tparam In The type of x. It is float if the kernel normalizes x first.
 */
template <typename T, typename In>
struct VectorProduct {
    const In *x;
    size_t n; //< Of x
    lofi::MatrixTimesVector<T, std::bfloat16_t> matrix;
};

/**
 * @brief What a kernel needs for x @ b, or nothing if it can't read these layouts, or if a matmul is faster
 *
 * The columns of b have to be next to each other in memory, like after b = weight.mT().
 *
 * @param out One element for each column of b
 */
template <typename T, typename In>
std::optional<VectorProduct<T, In>> times_vector(T *out, const In *x, const BlasMatrix &x_as, const std::bfloat16_t *b,
                                                 const BlasMatrix &b_as, const size_t n, const size_t columns) {
    const auto is_aligned = [](const auto *data) { return reinterpret_cast<uintptr_t>(data) % 16 == 0; };
    // A warp computes each result, so with short sums, most of it is idle. For 40 sizes on an Orin, this rule was at
    // most 1.2 times slower than cuBLAS and our other kernels, and up to 4 times faster.
    const bool is_fast = n >= 512 || (n >= 64 && columns <= 1024);
    if (!is_fast || x_as.order != CblasNoTrans || b_as.order != CblasTrans || n % 8 != 0 || b_as.stride % 8 != 0 ||
        !is_aligned(x) || !is_aligned(b)) {
        return std::nullopt;
    }
    return VectorProduct<T, In>{x, n, {out, b, columns, static_cast<size_t>(b_as.stride)}};
}

/**
 * @brief The same for arrays that fit together. If x has more than one row, or b is more than one matrix, there is
 *        also nothing.
 */
template <typename T, typename In>
std::optional<VectorProduct<T, In>> times_vector(const Elements<T, Device::CUDA> &out,
                                                 const Elements<In, Device::CUDA> &x,
                                                 const Elements<std::bfloat16_t, Device::CUDA> &b) {
    const auto x_as = blas_matrix(x.layout);
    const auto b_as = blas_matrix(b.layout);
    if (!x_as || !b_as || b.layout.rank() != 2 || x.layout.size() != b.layout.extents(0) || out.layout.size() == 0) {
        return std::nullopt;
    }
    return times_vector(out.data + out.layout.offset(), static_cast<const In *>(x.data + x.layout.offset()), *x_as,
                        b.data + b.layout.offset(), *b_as, b.layout.extents(0), b.layout.extents(1));
}

/**
 * @brief x of a product, for a kernel that normalizes it first. Nothing if there is no kernel for this.
 */
template <typename T>
std::optional<lofi::RowToNormalize> row_to_normalize(const VectorProduct<T, float> &product,
                                                     const Elements<float, Device::CUDA> &weight, const float eps) {
    const float *const first = weight.data + weight.layout.offset();
    if (product.n > lofi::RowToNormalize::max_size || weight.layout.size() != product.n ||
        !weight.layout.is_compact() || reinterpret_cast<uintptr_t>(first) % 16 != 0) {
        return std::nullopt;
    }
    return lofi::RowToNormalize{product.x, first, eps};
}

/**
 * @brief Start a kernel for up to three products with the same row
 *
 * @param team How many warps compute each result. The kernel gets it as its last argument if it is given.
 */
template <typename T, typename In, typename Row, std::same_as<unsigned>... Team>
void launch_products(const size_t kernel, const std::vector<std::optional<VectorProduct<T, In>>> &products,
                     const Row row, const Team... team) {
    std::array<lofi::MatrixTimesVector<T, std::bfloat16_t>, 3> matrices{};
    size_t rows = 0;
    for (size_t i = 0; i < products.size(); ++i) {
        matrices.at(i) = products[i]->matrix;
        rows += matrices[i].rows;
    }
    launch(kernel, rows * 32 * (size_t{team} * ... * 1), matrices[0], matrices[1], matrices[2], row, products[0]->n,
           team...);
}

/**
 * @brief Compute up to three products with the same x in one kernel
 *
 * @return Whether this was possible. Nothing happens if one of the products is missing.
 */
template <typename T>
bool multiply_with_vector(const std::vector<std::optional<VectorProduct<T, std::bfloat16_t>>> &products) {
    if (!std::ranges::all_of(products, [](const auto &product) { return product.has_value(); })) {
        return false;
    }
    // A warp loads 1,024 elements at once. With long rows, several warps can load all of them, if there is room for
    // that on the GPU.
    constexpr size_t kernel = find_kernel<T>("multiply_with_vector");
    constexpr unsigned warps = lofi::THREADS_PER_BLOCK / 32;
    static const size_t active_warps = warps * max_active_blocks(get_kernel(kernel), lofi::THREADS_PER_BLOCK);
    size_t rows = 0;
    for (const auto &product : products) {
        rows += product->matrix.rows;
    }
    auto team = static_cast<unsigned>(std::min<size_t>(std::bit_ceil((products[0]->n + 1023) / 1024), size_t{warps}));
    // If warps share a result, they wait for their block. So its rows then have to be from one matrix, see the kernel.
    const auto fills_blocks = [&](const auto &product) { return product->matrix.rows * team % warps == 0; };
    while (team > 1 && (rows * team > active_warps || !std::ranges::all_of(products, fills_blocks))) {
        team /= 2;
    }
    launch_products(kernel, products, products[0]->x, team);
    return true;
}

/**
 * @brief The same after normalizing x, see RmsNormalize. x must not be too long for the shared memory of a block.
 */
inline bool multiply_with_vector(const std::vector<std::optional<VectorProduct<float, float>>> &products,
                                 const Elements<float, Device::CUDA> &weight, const float eps) {
    if (!std::ranges::all_of(products, [](const auto &product) { return product.has_value(); })) {
        return false;
    }
    const auto row = row_to_normalize(*products[0], weight, eps);
    if (row) {
        launch_products(find_kernel<float>("normalize_and_multiply"), products, *row);
    }
    return row.has_value();
}

/**
 * @brief silu(x @ gate) * (x @ b) in one kernel. Both have the same extents, and out of the gate gets the result.
 */
template <typename T, typename To>
bool gated_multiply_with_vector(const std::optional<VectorProduct<To, std::bfloat16_t>> &gate,
                                const std::optional<VectorProduct<To, std::bfloat16_t>> &b) {
    if (!gate || !b) {
        return false;
    }
    launch(find_kernel<T, To>("gated_multiply_with_vector"), gate->matrix.rows * 32, gate->matrix, b->matrix, gate->x,
           gate->n);
    return true;
}

/**
 * @brief The same after normalizing x, see multiply_with_vector()
 */
template <typename T, typename To>
bool gated_multiply_with_vector(const std::optional<VectorProduct<To, float>> &gate,
                                const std::optional<VectorProduct<To, float>> &b,
                                const Elements<float, Device::CUDA> &weight, const float eps) {
    const auto row = gate && b ? row_to_normalize(*gate, weight, eps) : std::nullopt;
    if (row) {
        launch(find_kernel<T, To>("normalize_and_gated_multiply"), gate->matrix.rows * 32, gate->matrix, b->matrix,
               *row, gate->n);
    }
    return row.has_value();
}

/**
 * @brief out += a @ b for num matrices in BF16 with cuBLAS, or out = a @ b
 */
inline void cublas_products(const BlasMatrices<float, Device::CUDA> &out,
                            const BlasMatrices<std::bfloat16_t, Device::CUDA> &a,
                            const BlasMatrices<std::bfloat16_t, Device::CUDA> &b, const int m, const int n, const int k,
                            const size_t num, const Before before) {
    const auto gemm = [](const cublasHandle_t handle, const cublasOperation_t a_order, const cublasOperation_t b_order,
                         const int m, const int n, const int k, const float *alpha, const std::bfloat16_t *a,
                         const int a_stride, const ssize_t a_distance, const std::bfloat16_t *b, const int b_stride,
                         const ssize_t b_distance, const float *beta, float *out, const int out_stride,
                         const ssize_t out_distance, const int num) {
        return cublasGemmStridedBatchedEx(handle, a_order, b_order, m, n, k, alpha, a, CUDA_R_16BF, a_stride,
                                          a_distance, b, CUDA_R_16BF, b_stride, b_distance, beta, out, CUDA_R_32F,
                                          out_stride, out_distance, num, CUDA_R_32F, CUBLAS_GEMM_DEFAULT);
    };
    cublas_products(out, a, b, m, n, k, num, before, gemm);
}

/**
 * @brief out = a @ b for num matrices in BF16 with our kernels
 *
 * @return Whether there is a kernel for these layouts
 */
inline bool tiled_products(const BlasMatrices<float, Device::CUDA> &out,
                           const BlasMatrices<std::bfloat16_t, Device::CUDA> &a,
                           const BlasMatrices<std::bfloat16_t, Device::CUDA> &b, const int m, const int n, const int k,
                           const size_t num) {
    // The rows and columns in memory. If a matrix is transposed, its columns are next to each other.
    const auto view = []<typename T>(const BlasMatrices<T, Device::CUDA> &x, const int rows, const int columns,
                                     const size_t num) {
        const bool transposed = x.as.order == CblasTrans;
        const extent_type extents = {static_cast<size_t>(transposed ? columns : rows),
                                     static_cast<size_t>(transposed ? rows : columns)};
        const Layout firsts = or_throw(Layout::create({1, 1, num}, {0, 0, x.distance}, 0));
        const Layout matrix = or_throw(Layout::create(extents, {x.as.stride, 1}, 0));
        return lofi::MatrixView<T>{x.data, or_throw(lofi::View<MAX_RANK - 2>::create(firsts)),
                                   or_throw(lofi::View<2>::create(matrix))};
    };
    const auto a_view = view(BlasMatrices<const std::bfloat16_t, Device::CUDA>{a.data, a.as, a.distance}, m, k, num);
    const auto b_view = view(BlasMatrices<const std::bfloat16_t, Device::CUDA>{b.data, b.as, b.distance}, k, n, num);
    const bool transposed_a = a.as.order == CblasTrans;
    const bool transposed_b = b.as.order == CblasTrans;

    if ((transposed_a && transposed_b) || !a_view.has_aligned_rows() || !b_view.has_aligned_rows()) {
        return false;
    }
    const auto launch = [&]<size_t Small, size_t Large>() {
        launch_matmul<Small, Large>(view(out, m, n, num), a_view, b_view, num, static_cast<size_t>(m),
                                    static_cast<size_t>(n), static_cast<size_t>(k));
    };
    if (transposed_a) {
        launch.template operator()<find_kernel<float>("aligned_matmul_of_transposed_a"),
                                   find_kernel<float>("large_matmul_of_transposed_a")>();
    } else if (transposed_b) {
        launch.template operator()<find_kernel<float>("aligned_matmul_of_transposed_b"),
                                   find_kernel<float>("large_matmul_of_transposed_b")>();
    } else {
        launch.template
        operator()<find_kernel<float>("aligned_matmul_of_bf16"), find_kernel<float>("large_matmul_of_bf16")>();
    }
    return true;
}

/**
 * @brief How long our kernels take for matrix products in BF16, compared with cuBLAS. Measured on this GPU.
 *
 * On an Orin, this needs about 0.13 s.
 */
inline double measure_tiled_products() {
    // Large enough to take longer than starting them
    struct Size {
        int m, n, k;
    };
    constexpr std::array sizes = {Size{1024, 1024, 256}, Size{512, 2048, 512}, Size{512, 2048, 1024}};
    constexpr size_t max_elements = 2048 * 1024;
    const auto out = Memory<Device::CUDA>::allocate<float>(max_elements);
    const auto in = Memory<Device::CUDA>::allocate<std::bfloat16_t>(max_elements);
    check_cuda(cudaMemset(in.get(), 0, max_elements * sizeof(std::bfloat16_t)));

    const auto time = [&](const Size &size, const bool tiled) {
        const auto [m, n, k] = size;
        const BlasMatrices<float, Device::CUDA> result{static_cast<float *>(out.get()), {CblasNoTrans, n}, 0};
        const BlasMatrices<std::bfloat16_t, Device::CUDA> a{
            static_cast<std::bfloat16_t *>(in.get()), {CblasNoTrans, k}, 0};
        const BlasMatrices<std::bfloat16_t, Device::CUDA> b{a.data, {CblasTrans, k}, 0};
        check_cuda(cudaDeviceSynchronize());
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 4; ++i) {
            if (!tiled || !tiled_products(result, a, b, m, n, k, 1)) {
                cublas_products(result, a, b, m, n, k, 1, Before::Overwrite);
            }
        }
        check_cuda(cudaDeviceSynchronize());
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    };
    double product = 1;
    for (const Size &size : sizes) {
        time(size, true); // The first calls take longer
        time(size, false);
        // The clock of the GPU gets faster meanwhile, so only runs right after each other can be compared
        std::array<double, 11> ratios;
        for (double &ratio : ratios) {
            const double before = time(size, true);
            const double cublas = time(size, false);
            ratio = (before + time(size, true)) / 2 / cublas;
        }
        std::ranges::sort(ratios);
        product *= ratios[ratios.size() / 2];
    }
    return std::pow(product, 1.0 / sizes.size());
}

/**
 * @brief The environment variable LOFI_MATMUL: "tiles" for our kernels, "cublas", or "" to let the program choose
 */
inline std::string_view matmul_choice() {
    static const std::string choice = [] {
        const char *const value = std::getenv("LOFI_MATMUL");
        const std::string name = value ? value : "";
        if (value && name != "tiles" && name != "cublas") {
            throw std::invalid_argument(std::format("LOFI_MATMUL has to be tiles or cublas, and not {}", name));
        }
        return name;
    }();
    return choice;
}

/**
 * @brief Whether matmul in BF16 uses our kernels for the sizes that suit them, or always cuBLAS
 *
 * This depends on the GPU, so the first call measures it. The answer stays the same until the program ends, because
 * the results of both are rounded differently. The environment variable LOFI_MATMUL chooses without a measurement.
 */
inline bool prefers_tiled_products() {
    static const bool prefers = [] {
        if (!matmul_choice().empty()) {
            return matmul_choice() == "tiles";
        }
        // On an Orin, this was 0.84 to 0.93 in 70 processes. On an A100, where cuBLAS is faster for almost all sizes,
        // our kernels took 1.2 to 1.5 times as long for similar ones.
        return measure_tiled_products() < 1.1;
    }();
    return prefers;
}

/**
 * @brief out += a @ b for num matrices in BF16, or out = a @ b, see the version for the CPU
 */
inline void add_products(const BlasMatrices<float, Device::CUDA> &out,
                         const BlasMatrices<std::bfloat16_t, Device::CUDA> &a,
                         const BlasMatrices<std::bfloat16_t, Device::CUDA> &b, const int m, const int n, const int k,
                         const size_t num, const Before before) {
    const std::bfloat16_t *const row = a.data;
    if (m == 1 && num == 1 && before == Before::Overwrite &&
        multiply_with_vector<float>(
            {times_vector(out.data, row, a.as, b.data, b.as, static_cast<size_t>(k), static_cast<size_t>(n))})) {
        return;
    }

    // On an Orin, our kernels are usually faster for sums with up to 1,024 terms, and cuBLAS for longer ones. For
    // 10,000 random sizes, this was 5% slower than the best choice on average. With few rows and more than 512 terms,
    // cuBLAS is only slower to start, which doesn't matter in a CudaGraph. For some sizes, it is much slower than for
    // larger ones: 512 x 1024 times 1024 x 3072 took 273 us, and 151 us with our kernels.
    // For more than 64 rows, cuBLAS also was: 96 x 1024 times 1024 x 4096 took 106 us, and 67 us with our kernels.
    const bool suits_tiles = k <= 512 || (k <= 1024 && (m >= 128 || (m > 64 && n >= 3072)));
    if (suits_tiles && before == Before::Overwrite && prefers_tiled_products() &&
        tiled_products(out, a, b, m, n, k, num)) {
        return;
    }
    cublas_products(out, a, b, m, n, k, num, before);
}

/**
 * @brief The rows of x, for kernels that read 16 bytes at once. Nothing if there are gaps, or if this isn't possible.
 */
template <typename T>
const T *aligned_rows(const Elements<T, Device::CUDA> &x) {
    const T *const first = x.data + x.layout.offset();
    const bool is_aligned = reinterpret_cast<uintptr_t>(first) % 16 == 0;
    return x.layout.is_compact() && is_aligned ? first : nullptr;
}

/**
 * @brief Whether multiply_few_rows() is probably faster than cuBLAS
 *
 * With 48 random sizes on an H100, this rule took 0.8 of the time of separate kernels with cuBLAS on average. But with
 * large weights, cuBLAS was up to 1.6 times faster.
 *
 * @param size The number of elements of all weights together
 */
inline bool suits_few_rows(const size_t rows, const size_t size, const size_t num_weights) {
    const size_t max_size = num_weights == 1 ? 5'000'000 : 7'000'000;
    return rows >= 2 && rows <= lofi::MAX_FEW_ROWS && size <= max_size && matmul_choice() != "cublas";
}

/**
 * @brief A product of up to 16 rows with one or two weights, as one kernel. See multiply_few_rows() in matmul.cu.
 *
 * @param x The rows as a pointer, or RowToNormalize for the first one
 * @param weights With the same extents, strides and order in memory
 * @param more Arguments for the kernel after the weights
 * @return Whether it is possible, and probably faster than cuBLAS
 */
template <typename To, typename X>
bool multiply_few_rows(const size_t kernel, const Elements<To, Device::CUDA> &out, const std::optional<X> &x,
                       const std::vector<Elements<std::bfloat16_t, Device::CUDA>> &weights, const auto... more) {
    const Layout &weight = weights[0].layout;
    if (!x || weight.rank() != 2 || out.layout.size() == 0 || !out.layout.is_compact()) {
        return false;
    }
    const size_t num_terms = weight.extents(0);
    const size_t columns = weight.extents(1);
    const size_t rows = out.layout.size() / columns;
    const auto as = blas_matrix(weight);
    const auto is_readable = [&as](const auto &weight) {
        const auto same = blas_matrix(weight.layout);
        return same && same->order == CblasTrans && same->stride == as->stride && as->stride % 8 == 0 &&
               reinterpret_cast<uintptr_t>(weight.data + weight.layout.offset()) % 16 == 0;
    };
    if (!suits_few_rows(rows, weights.size() * num_terms * columns, weights.size()) || num_terms == 0 ||
        num_terms % 8 != 0 || !std::ranges::all_of(weights, is_readable)) {
        return false;
    }
    const auto sizes = lofi::FewRows{rows, columns, num_terms, static_cast<size_t>(as->stride)};
    const auto first = [&](const size_t i) {
        return static_cast<const std::bfloat16_t *>(weights[i].data + weights[i].layout.offset());
    };
    // With 512 threads, a block loads twice as much at once. This was up to 1.9 times faster on an H100, unless there
    // are so many blocks that the GPU is busy anyway.
    const size_t num_blocks = (columns + 7) / 8;
    const bool is_wide = num_blocks <= num_cores() || (num_terms > 1024 && num_blocks <= 2 * num_cores());
    const unsigned threads = is_wide ? 512 : 256;
    launch_blocks(kernel, num_blocks, threads, out.data + out.layout.offset(), *x, sizes, first(0),
                  first(weights.size() - 1), more...);
    return true;
}

/**
 * @brief x of such a product, if its rows have to be normalized first
 */
inline std::optional<lofi::RowToNormalize> rows_to_normalize(const Elements<float, Device::CUDA> &x,
                                                             const Elements<float, Device::CUDA> &weight,
                                                             const float eps) {
    const float *const first = aligned_rows(x);
    const float *const first_weight = aligned_rows(weight);
    if (!first || !first_weight || weight.layout.size() != x.layout.extents(x.layout.rank() - 1)) {
        return std::nullopt;
    }
    return lofi::RowToNormalize{first, first_weight, eps};
}

/**
 * @brief out = rms_norm(x, norm_weight, eps) @ weight for a few rows, as one kernel
 *
 * @return Whether there is a fast kernel for this. For a single row, see multiply_with_vector().
 */
inline bool normalize_and_matmul(const Elements<float, Device::CUDA> &out, const Elements<float, Device::CUDA> &x,
                                 const Elements<float, Device::CUDA> &norm_weight, const float eps,
                                 const Elements<std::bfloat16_t, Device::CUDA> &weight) {
    constexpr size_t kernel = find_kernel<float>("normalize_and_multiply_few_rows");
    return multiply_few_rows(kernel, out, rows_to_normalize(x, norm_weight, eps), {weight},
                             static_cast<const float *>(nullptr));
}

/**
 * @brief out = silu(x @ gate) * (x @ y) after x = rms_norm(x, norm_weight, eps) for a few rows, as one kernel
 *
 * @return Whether there is a fast kernel for this. For a single row, see gated_multiply_with_vector().
 */
inline bool normalize_and_gated_matmul(const Elements<std::bfloat16_t, Device::CUDA> &out,
                                       const Elements<float, Device::CUDA> &x,
                                       const Elements<float, Device::CUDA> &norm_weight, const float eps,
                                       const Elements<std::bfloat16_t, Device::CUDA> &gate,
                                       const Elements<std::bfloat16_t, Device::CUDA> &y) {
    constexpr size_t kernel = find_kernel<float>("normalize_and_gated_multiply_few_rows_to_bf16");
    return multiply_few_rows(kernel, out, rows_to_normalize(x, norm_weight, eps), {gate, y});
}

/**
 * @brief The rows of x for multiply_few_rows(), if they don't have to be normalized
 */
inline std::optional<const std::bfloat16_t *> rows_of(const Elements<std::bfloat16_t, Device::CUDA> &x) {
    const auto *const first = aligned_rows(x);
    return first ? std::optional(first) : std::nullopt;
}

/**
 * @brief out = a @ b + c. For a single row of a, this is one kernel.
 */
inline void matmul_plus(const Elements<float, Device::CUDA> &out, const Elements<std::bfloat16_t, Device::CUDA> &a,
                        const Elements<std::bfloat16_t, Device::CUDA> &b, const Elements<float, Device::CUDA> &c) {
    auto product = times_vector(out, a, b);
    if (product && c.layout.size() == out.layout.size() && c.layout.is_compact()) {
        product->matrix.addend = c.data + c.layout.offset();
        multiply_with_vector<float>({product});
        return;
    }
    constexpr size_t kernel = find_kernel<float>("multiply_few_rows");
    if (c.layout.size() == out.layout.size() && c.layout.is_compact() &&
        multiply_few_rows(kernel, out, rows_of(a), {b}, static_cast<const float *>(c.data + c.layout.offset()))) {
        return;
    }
    add_matmul(out, a, b, Before::Overwrite);
    add_elements(out, c.broadcast(out.layout.extents()));
}

/**
 * @brief The elements as a pointer, for kernels that read or write 16 bytes at once. Throws if they aren't in order
 *        and without gaps, or don't start at a multiple of 16 bytes.
 */
template <typename T>
T *aligned_pointer(const Elements<T, Device::CUDA> &x) {
    T *const first = x.data + x.layout.offset();
    if (!x.layout.is_compact() || reinterpret_cast<uintptr_t>(first) % 16 != 0) {
        throw std::invalid_argument("this operation needs elements without gaps, at a multiple of 16 bytes. copy() "
                                    "creates them.");
    }
    return first;
}

/**
 * @brief sum = a @ b + c, and normed = rms_norm(sum, weight, eps)
 *
 * @return Whether there is a kernel for the sum and the norm. It isn't used if a product with a few rows is faster,
 * which includes the sum. The next product then usually includes the norm, too.
 */
inline bool matmul_plus_and_normalize(const Elements<float, Device::CUDA> &sum,
                                      const Elements<std::bfloat16_t, Device::CUDA> &normed,
                                      const Elements<std::bfloat16_t, Device::CUDA> &a,
                                      const Elements<std::bfloat16_t, Device::CUDA> &b,
                                      const Elements<float, Device::CUDA> &c,
                                      const Elements<float, Device::CUDA> &weight, const float eps) {
    const size_t n = weight.layout.size();
    const float *const first_c = aligned_rows(c);
    const float *const first_weight = aligned_rows(weight);
    if (n == 0 || n % 4 != 0 || n > lofi::MAX_NORMALIZED_SUM || !first_c || !first_weight) {
        return false;
    }
    const size_t rows = sum.layout.size() / n;
    if (rows <= 1 || suits_few_rows(rows, b.layout.size(), 1)) {
        return false;
    }
    add_matmul(sum, a, b, Before::Overwrite);
    launch_blocks(find_kernel<float>("add_and_normalize_to_bf16"), rows, lofi::THREADS_PER_BLOCK, aligned_pointer(sum),
                  aligned_pointer(normed), first_c, first_weight, n, eps);
    return true;
}

/**
 * @brief The heads of some tokens as a pointer, and the distance from one token to the next. Throws if there are gaps
 *        between the heads of a token, or if rows don't start at multiples of 16 bytes.
 *
 * @param x (tokens, heads, head_size)
 */
template <typename T>
std::pair<T *, size_t> aligned_heads(const Elements<T, Device::CUDA> &x) {
    const size_t token_size = x.layout.extents(1) * x.layout.extents(2);
    const auto distance = x.layout.extents(0) > 1 ? x.layout.strides(0) : static_cast<ssize_t>(token_size);
    Elements<T, Device::CUDA> first = x;
    first.layout = or_throw(x.layout.slice(
        {{0, std::min<size_t>(x.layout.extents(0), 1)}, {0, x.layout.extents(1)}, {0, x.layout.extents(2)}}));
    if (distance < 0 || distance * static_cast<ssize_t>(sizeof(T)) % 16 != 0) {
        throw std::invalid_argument("this operation needs tokens in order, with distances of a multiple of 16 bytes");
    }
    return {aligned_pointer(first), static_cast<size_t>(distance)};
}

/**
 * @brief The index of the largest element along an axis, see the version for the CPU
 */
template <typename T>
void argmax_elements(const Elements<size_t, Device::CUDA> &out, const Elements<T, Device::CUDA> &x, const size_t axis) {
    if (out.layout.size() == 0) {
        return;
    }
    const Layout firsts = or_throw(x.layout.select(axis, 0, KeepDim::True));
    const auto [out_view, x_view] = kernel_views(out, Elements<const T, Device::CUDA>{x.data, firsts});
    const ssize_t stride = x.layout.strides(axis);
    const size_t n = x.layout.extents(axis);

    // One block for each row would leave most of the GPU idle if there are only a few long ones, like the logits of the
    // next tokens. With many numbers, more blocks read them faster. On an Orin, the largest of 151,936 numbers in each
    // of 64 rows then takes 0.3 instead of 0.9 ms. With fewer, they only take longer to start.
    constexpr size_t threads = lofi::THREADS_PER_BLOCK;
    const size_t num_rows = out.layout.size();
    const bool are_many = n >= 64 * threads && num_rows * n >= 1 << 20;
    const size_t num_parts =
        are_many ? std::max<size_t>(8 * num_cores() / num_rows, 1) : std::min(2 * num_cores() / num_rows, n / threads);
    if (num_parts > 1 || are_many) {
        const auto parts = Memory<Device::CUDA>::allocate<lofi::MaxElement<T>>(num_rows * num_parts);
        launch(find_kernel<T>("max_of_parts"), num_rows * num_parts * threads, parts.get(), x_view, n, stride,
               num_parts, (n + num_parts - 1) / num_parts);
        launch(find_kernel<T>("argmax_of_parts"), num_rows * 32, out_view,
               static_cast<const lofi::MaxElement<T> *>(parts.get()), num_parts);
        return;
    }
    // In short rows, like pairs of neighbors, most threads of a team would have nothing to do
    const unsigned team = n <= 32 ? 1 : team_size(stride != 1, num_rows, n);
    launch(find_kernel<T>("argmax"), out.layout.size() * team, out_view, x_view, n, stride, team);
}

/**
 * @brief Where kernels report indexes that are out of range. The CPU can read it without a copy.
 */
inline lofi::IndexError *index_error() {
    static lofi::IndexError *const error = [] {
        void *memory = nullptr;
        check_cuda(cudaMallocHost(&memory, sizeof(lofi::IndexError)));
        return new (memory) lofi::IndexError{};
    }();
    return error;
}

/**
 * @brief Throw if an earlier kernel found an index that is out of range. The kernels must be finished.
 */
inline void check_index_error() {
    const lofi::IndexError error = std::exchange(*index_error(), {});
    if (error.size > 0) {
        throw std::out_of_range(std::format("an earlier operation on the GPU used index {}, which is out of range for "
                                            "{} elements, so its result is wrong",
                                            error.index, error.size));
    }
}

#ifdef LOFI_HOPPER_KERNELS // CMake defines it if the kernels are for an H100

/**
 * @brief The kernels of matmul_hopper.cu for one operation, with a shape for each
 */
template <size_t N>
struct HopperKernels {
    const lofi::HopperTiles (&shapes)[N];
    std::array<cudaKernel_t, N> kernels{};
    std::array<size_t, N> active_blocks{}; //< See max_active_blocks()

    HopperKernels(const std::string_view name, const lofi::HopperTiles (&shapes)[N]) : shapes(shapes) {
        static const cudaLibrary_t library = [] {
            cudaLibrary_t library = nullptr;
            check_cuda(cudaLibraryLoadFromFile(&library, LOFI_KERNELS "/matmul_hopper.fatbin", nullptr, nullptr, 0,
                                               nullptr, nullptr, 0));
            return library;
        }();
        for (size_t i = 0; i < N; ++i) {
            const size_t bytes = shapes[i].shared_bytes();
            check_cuda(cudaLibraryGetKernel(&kernels[i], library, std::format("{}_{}", name, i).c_str()));
            check_cuda(cudaFuncSetAttribute(static_cast<const void *>(kernels[i]),
                                            cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
            active_blocks[i] = max_active_blocks(kernels[i], shapes[i].tiles.threads, bytes);
        }
    }

    /**
     * @brief The number of the shape that is probably the fastest for a result with this size
     *
     * With too few blocks to fill the GPU, the time gets shorter, but only down to a part of it.
     */
    size_t choose(const size_t rows, const size_t columns) const {
        std::array<double, N> time{};
        for (size_t i = 0; i < N; ++i) {
            const auto blocks = static_cast<double>(num_matmul_blocks(shapes[i].tiles, 1, rows, columns));
            time[i] = shapes[i].round_time * std::max(0.4, blocks / static_cast<double>(active_blocks[i]));
        }
        return static_cast<size_t>(std::ranges::min_element(time) - time.begin());
    }

    /**
     * @brief Start the kernel with this shape
     */
    template <typename... Args>
    void launch(const size_t shape, const lofi::MatrixView<std::bfloat16_t> &out, const Args &...args) const {
        const auto &tiles = shapes[shape].tiles;
        launch_kernel(kernels[shape], num_matmul_blocks(tiles, 1, out.matrix.extents(0), out.matrix.extents(1)),
                      tiles.threads, shapes[shape].shared_bytes(), out, args...,
                      matmul_group_rows(active_blocks[shape]));
    }
};

/**
 * @brief The first call of each loads its kernels
 */
inline const auto &hopper_matmul_add_gelu_kernels() {
    static const HopperKernels kernels("matmul_add_gelu_to_bf16", lofi::HOPPER_TILES);
    return kernels;
}
inline const auto &hopper_gated_matmul_kernels() {
    static const HopperKernels kernels("gated_matmul_to_bf16", lofi::HOPPER_GATED_TILES);
    return kernels;
}

/**
 * @brief Describe a matrix for the hardware that loads tiles, in boxes with 128 bytes from each of box_rows rows
 *
 * @return Nothing if it can't load this matrix, for example because rows overlap
 */
inline std::optional<lofi::TensorMap> describe_matrix(const lofi::MatrixView<const std::bfloat16_t> &x,
                                                      const size_t box_rows) {
    constexpr size_t max_extent = size_t{1} << 31;
    constexpr size_t max_stride = size_t{1} << 40;
    const size_t rows = x.matrix.extents(0);
    const size_t columns = x.matrix.extents(1);
    // The distance to a second row doesn't matter if there is none, but has to be a valid number
    const ssize_t distance = rows == 1 ? static_cast<ssize_t>(columns + 7) / 8 * 8 : x.matrix.strides(0);
    if (!x.has_aligned_rows() || distance < static_cast<ssize_t>(columns) || rows > max_extent ||
        columns > max_extent || static_cast<size_t>(distance) * sizeof(std::bfloat16_t) >= max_stride) {
        return std::nullopt;
    }
    // Through the runtime library, so that programs don't have to link to the driver
    static const auto encode = [] {
        void *function = nullptr;
        cudaDriverEntryPointQueryResult status{};
        check_cuda(
            cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &function, 12000, cudaEnableDefault, &status));
        if (status != cudaDriverEntryPointSuccess) {
            throw std::runtime_error("the driver has no function cuTensorMapEncodeTiled");
        }
        return reinterpret_cast<decltype(&cuTensorMapEncodeTiled)>(function);
    }();
    static_assert(sizeof(CUtensorMap) == sizeof(lofi::TensorMap) && alignof(CUtensorMap) <= alignof(lofi::TensorMap));
    // The first dimension is the one whose elements are next to each other
    const std::array<cuuint64_t, 2> extents = {columns, rows};
    const std::array<cuuint64_t, 1> strides = {static_cast<size_t>(distance) * sizeof(std::bfloat16_t)};
    const std::array<cuuint32_t, 2> box = {128 / sizeof(std::bfloat16_t), static_cast<cuuint32_t>(box_rows)};
    const std::array<cuuint32_t, 2> steps = {1, 1};
    lofi::TensorMap map{};
    const CUresult error =
        encode(reinterpret_cast<CUtensorMap *>(&map), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, extents.size(),
               const_cast<std::bfloat16_t *>(x.first(0, 0, 0)), extents.data(), strides.data(), box.data(),
               steps.data(), CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
               CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (error != CUDA_SUCCESS) {
        throw std::runtime_error(std::format("cuTensorMapEncodeTiled: error {}", static_cast<int>(error)));
    }
    return map;
}

/**
 * @brief matmul_add_gelu() on an H100, where this is faster than cuBLAS and separate kernels
 *
 * @param bias Without gaps
 * @return Whether it started a kernel. If not, others are faster, or the hardware can't load x or weight.
 */
inline bool hopper_matmul_add_gelu(const lofi::MatrixView<std::bfloat16_t> &out,
                                   const lofi::MatrixView<const std::bfloat16_t> &x,
                                   const lofi::MatrixView<const std::bfloat16_t> &weight, const float *const bias) {
    const size_t m = out.matrix.extents(0);
    const size_t n = out.matrix.extents(1);
    // For few rows, most of the time is reading the weight, and a large one is faster with cuBLAS
    if (m <= 16 && x.matrix.extents(1) * n >= 6'000'000) {
        return false;
    }
    // For 405 sizes on an H100, this took 1.01 times as long as the best choice on average
    const auto &kernels = hopper_matmul_add_gelu_kernels();
    const size_t shape = kernels.choose(m, n);
    const auto x_map = describe_matrix(x, kernels.shapes[shape].tiles.rows);
    const auto weight_map = describe_matrix(weight, 128 / sizeof(std::bfloat16_t));
    if (!x_map || !weight_map) {
        return false;
    }
    kernels.launch(shape, out, *x_map, *weight_map, x.matrix.extents(1), bias);
    return true;
}

/**
 * @brief gated_matmul() on an H100
 *
 * @param gate, y Transposed in memory
 * @return Whether the hardware can load the inputs
 */
inline bool hopper_gated_matmul(const lofi::MatrixView<std::bfloat16_t> &out,
                                const lofi::MatrixView<const std::bfloat16_t> &x,
                                const lofi::MatrixView<const std::bfloat16_t> &gate,
                                const lofi::MatrixView<const std::bfloat16_t> &y) {
    const auto &kernels = hopper_gated_matmul_kernels();
    const size_t shape = kernels.choose(out.matrix.extents(0), out.matrix.extents(1));
    const auto &tiles = kernels.shapes[shape].tiles;
    const auto x_map = describe_matrix(x, tiles.rows);
    const auto gate_map = describe_matrix(gate, tiles.columns);
    const auto y_map = describe_matrix(y, tiles.columns);
    if (!x_map || !gate_map || !y_map) {
        return false;
    }
    kernels.launch(shape, out, *x_map, *gate_map, *y_map, x.matrix.extents(1));
    return true;
}

#endif

/**
 * @brief Whether gated_matmul() is probably faster than one product for the gate and the weight, and then SiLU
 *
 * On an Orin, it was from 48 rows on, by up to 1.5 times. If cuBLAS is faster than our matmul, its product should be
 * too.
 */
inline bool prefers_gated_matmul(const Elements<std::bfloat16_t, Device::CUDA> &weights, const size_t rows) {
    if (suits_few_rows(rows, weights.layout.size(), 2)) {
        return true;
    }
#ifdef LOFI_HOPPER_KERNELS
    // With few rows, both take about as long as reading the weights, and cuBLAS does that a bit faster. The hardware
    // that loads tiles reads 32 bytes at once, so it reads more if rows don't start at multiples of that. For sizes
    // that are multiples of 64, like in most models, this took 0.82 to 0.89 of the time of cuBLAS on average.
    const bool whole_reads = weights.layout.strides(1) * sizeof(std::bfloat16_t) % 32 == 0;
    const bool large = weights.layout.size() >= 3'000'000;
    // For the 178 million numbers of Qwen3.8-27B, cuBLAS took 0.91 of the time for 128 and 256 rows, but not for 512.
    // For the 101 million of Qwen3.5-9B, this was faster for all of them.
    const bool huge = weights.layout.size() >= 150'000'000;
    return matmul_choice() != "cublas" && (!large || rows > (huge ? 384 : whole_reads ? 32 : 300));
#else
    return rows >= 48 && prefers_tiled_products();
#endif
}

/**
 * @brief out = silu(x @ gate) * (x @ y) with tensor cores, as one kernel
 *
 * @return Whether there is a fast kernel for this. It needs a single matrix x with enough rows, weights that are
 *         transposed in memory, and rows that start at multiples of 16 bytes.
 */
inline bool gated_matmul(const Elements<std::bfloat16_t, Device::CUDA> &out,
                         const Elements<std::bfloat16_t, Device::CUDA> &x,
                         const Elements<std::bfloat16_t, Device::CUDA> &gate,
                         const Elements<std::bfloat16_t, Device::CUDA> &y) {
    constexpr size_t kernel = find_kernel<float>("gated_multiply_few_rows_to_bf16");
    if (multiply_few_rows(kernel, out, rows_of(x), {gate, y})) {
        return true;
    }
    const extent_type extents = matmul_extents(x.layout.extents(), y.layout.extents());
    const extent_type batch = batch_extents(extents);
    if (num_elements(extents) == 0 || num_elements(batch) != 1 || y.layout.rank() != 2) {
        return false;
    }
    using In = const std::bfloat16_t;
    const auto transposed = [](const auto &weight) {
        return matrix_view(Elements<In, Device::CUDA>{weight.data, or_throw(weight.layout.transpose(0, 1))}, {});
    };
    const auto out_view = matrix_view(out, batch);
    const auto x_view = matrix_view(Elements<In, Device::CUDA>{x.data, x.layout}, batch);
    const auto gate_view = transposed(gate);
    const auto y_view = transposed(y);
    if (!out_view.has_aligned_rows() || !x_view.has_aligned_rows() || !gate_view.has_aligned_rows() ||
        !y_view.has_aligned_rows()) {
        return false;
    }
    const size_t rows = extents[extents.size() - 2];
#ifdef LOFI_HOPPER_KERNELS
    if (matmul_choice() != "cublas" && hopper_gated_matmul(out_view, x_view, gate_view, y_view)) {
        return true;
    }
#endif
    // With fewer rows, most of each tile is empty. Separate kernels then took 3% less time per token for 8 and 16 texts
    // of Qwen3 on an A100, and the same on an Orin.
    if (rows < 48) {
        return false;
    }
    // For the sizes of Qwen3 and 2 to 1,024 rows on an Orin, this chose the faster tiles, except for 96 rows, which
    // took 1.1 times as long.
    const auto prefers_small = [](const size_t small_rounds, const size_t large_rounds) {
        return 2 * small_rounds < 3 * large_rounds;
    };
    launch_tiles<find_kernel<float>("gated_matmul_to_bf16"), find_kernel<float>("large_gated_matmul_to_bf16")>(
        lofi::SMALL_GATED_TILES, lofi::LARGE_GATED_TILES, 1, rows, extents[extents.size() - 1], prefers_small, out_view,
        x_view, gate_view, y_view);
    return true;
}

/**
 * @brief out = gelu(x @ weight + bias) with tensor cores, as one kernel
 *
 * @return Whether there is a fast kernel for this. It needs rows that start at multiples of 16 bytes, a weight that
 * isn't transposed in memory, a bias without gaps, and all rows of x in one matrix.
 */
inline bool matmul_add_gelu(const Elements<std::bfloat16_t, Device::CUDA> &out,
                            const Elements<std::bfloat16_t, Device::CUDA> &x,
                            const Elements<std::bfloat16_t, Device::CUDA> &weight,
                            const Elements<float, Device::CUDA> &bias) {
    const size_t k = x.layout.extents(x.layout.rank() - 1);
    const size_t n = out.layout.extents(out.layout.rank() - 1);
    if (out.layout.size() == 0 || k == 0 || weight.layout.rank() != 2 || bias.layout.extents() != extent_type{n} ||
        !bias.layout.is_compact()) {
        return false;
    }
    const size_t m = out.layout.size() / n;
    const auto x_layout = x.layout.view({m, k});
    const auto out_layout = out.layout.view({m, n});
    if (!x_layout || !out_layout || matmul_choice() == "cublas") {
        return false;
    }
    using In = const std::bfloat16_t;
    const auto x_view = matrix_view(Elements<In, Device::CUDA>{x.data, *x_layout}, {});
    const auto weight_view = matrix_view(Elements<In, Device::CUDA>{weight.data, weight.layout}, {});
    const auto out_view = matrix_view(Elements<std::bfloat16_t, Device::CUDA>{out.data, *out_layout}, {});
    const auto *const first_bias = static_cast<const float *>(bias.data + bias.layout.offset());
#ifdef LOFI_HOPPER_KERNELS
    if (hopper_matmul_add_gelu(out_view, x_view, weight_view, first_bias)) {
        return true;
    }
#endif
    if (!x_view.has_aligned_rows() || !weight_view.has_aligned_rows() || !prefers_tiled_products()) {
        return false;
    }
    // For 384 to 1,600 columns of x and 2 to 4,096 rows on an Orin, this chose the faster tiles. Large ones that are
    // partly empty are slow, probably because GELU makes their code large.
    const auto prefers_small = [k](const size_t small_rounds, const size_t large_rounds) {
        return k <= 512 || large_rounds == 1 || 5 * small_rounds < 8 * large_rounds;
    };
    launch_tiles<find_kernel<float>("matmul_add_gelu_to_bf16"), find_kernel<float>("large_matmul_add_gelu_to_bf16")>(
        lofi::SMALL_MATMUL_TILES, lofi::LARGE_MATMUL_TILES, 1, m, n, prefers_small, out_view, x_view, weight_view,
        first_bias);
    return true;
}

/**
 * @brief Attention for new tokens, with the keys and values of the tokens before them, see attend_with_cache()
 *
 * The positions come from GPU memory, so a CudaGraph with this works for each token of a text.
 *
 * @param out A row for each query
 * @param num_tokens All new tokens
 * @param num_single How many of them, at the start, are each the only one of their text
 * @param num_groups The others are in this many groups of up to ATTENTION_GROUP neighbors
 */
template <size_t N, typename In>
void attend_with_cache(const Elements<In, Device::CUDA> &out, const lofi::NewTokens<float, In> &tokens,
                       const size_t num_tokens, const size_t num_single, const size_t num_groups) {
    static_assert(N == 128 || N == 256);
    constexpr bool is_bf16 = std::same_as<In, std::bfloat16_t>;
    constexpr unsigned threads = lofi::THREADS_PER_BLOCK;
    if (num_single > 0) {
        constexpr size_t kernel =
            find_kernel<float>(N == 128 ? (is_bf16 ? "attention_parts_of_bf16" : "attention_parts")
                                        : (is_bf16 ? "attention_parts_256_of_bf16" : "attention_parts_256"));
        const size_t queries = num_single * tokens.heads;
        const size_t pairs = queries / lofi::ATTENTION_QUERIES;
        // One block for each core. Two of them read faster, but there are also more parts to add up. With 1,000 tokens
        // on an H100, one took 0.81 of the time for one text, 0.94 for two, and up to 1.06 for four to eight.
        const size_t num_parts = pairs > lofi::MAX_SHARED_RESULTS
                                     ? 1
                                     : std::clamp<size_t>(num_cores() / pairs, 1, lofi::MAX_ATTENTION_PARTS);
        const auto parts =
            Memory<Device::CUDA>::allocate<lofi::AttentionPart<float, N>>(num_parts > 1 ? queries * num_parts : 0);
        launch_blocks(kernel, pairs * num_parts, threads, aligned_pointer(out), parts.get(), tokens, num_parts,
                      index_error());
    }
    if (num_groups > 0) {
        constexpr size_t store =
            find_kernel<float>(N == 128 ? (is_bf16 ? "store_in_cache_of_bf16" : "store_in_cache")
                                        : (is_bf16 ? "store_in_cache_256_of_bf16" : "store_in_cache_256"));
        constexpr size_t attend =
            find_kernel<float>(N == 128 ? (is_bf16 ? "attention_of_group_of_bf16" : "attention_of_group")
                                        : (is_bf16 ? "attention_of_group_256_of_bf16" : "attention_of_group_256"));
        // Tokens also need the keys of their neighbors, so all of them have to be in the cache first
        const size_t num_others = num_tokens - num_single;
        const size_t row_threads = std::min<size_t>(N * sizeof(In) / 16, 32);
        launch(store, num_others * tokens.key_value_heads * row_threads, tokens, num_single, num_others, index_error());
        if constexpr (N > 128) {
            [[maybe_unused]] static const bool is_allowed = [] {
                check_cuda(cudaFuncSetAttribute(static_cast<const void *>(get_kernel(attend)),
                                                cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                static_cast<int>(lofi::ATTENTION_SHARED_BYTES)));
                return true;
            }();
        }
        launch_kernel(get_kernel(attend), num_groups * tokens.heads / lofi::ATTENTION_QUERIES,
                      lofi::ATTENTION_GROUP_THREADS, N > 128 ? lofi::ATTENTION_SHARED_BYTES : 0, aligned_pointer(out),
                      tokens, num_groups);
    }
}

/**
 * @brief Linear attention for new tokens, see linear_attention() in lofi/fused.hpp
 *
 * Like attend_with_cache(), this can be in a CudaGraph if each token belongs to another text.
 *
 * @param num_single How many tokens are each the only new one of their text
 * @param num_parts, num_groups The others are in this many parts of texts, and groups
 * @tparam InProducts The type of the products of matrices for these parts
 */
template <typename InProducts>
void linear_attention(const Elements<float, Device::CUDA> &out, const lofi::NewLinearTokens<float> &tokens,
                      const size_t num_single, const size_t num_parts, const size_t num_groups) {
    if (num_single > 0) {
        launch_blocks(find_kernel<float>("linear_attention"), num_single * tokens.value_heads, lofi::THREADS_PER_BLOCK,
                      aligned_pointer(out), tokens, index_error());
    }
    if (num_parts > 0) {
        constexpr bool is_float = std::is_same_v<InProducts, float>;
        constexpr size_t group_size = lofi::ATTENTION_GROUP * lofi::LINEAR_HEAD_SIZE;
        const auto rows = Memory<Device::CUDA>::allocate<InProducts>(num_groups * tokens.key_heads * 2 * group_size);
        const auto values = Memory<Device::CUDA>::allocate<float>(num_groups * tokens.value_heads * group_size);
        const auto factors =
            Memory<Device::CUDA>::allocate<lofi::LinearFactors<InProducts>>(num_groups * tokens.value_heads);
        const lofi::PreparedLinearTokens<InProducts> prepared{rows.get(), values.get(), factors.get()};
        launch_blocks(find_kernel<float>(is_float ? "prepare_linear_attention" : "prepare_linear_attention_of_bf16"),
                      num_groups * tokens.value_heads, lofi::THREADS_PER_BLOCK, tokens, prepared);
        static constexpr size_t kernel =
            find_kernel<float>(is_float ? "linear_attention_of_parts" : "linear_attention_of_parts_of_bf16");
        [[maybe_unused]] static const bool is_allowed = [] {
            check_cuda(cudaFuncSetAttribute(static_cast<const void *>(get_kernel(kernel)),
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(lofi::LINEAR_SHARED_BYTES)));
            return true;
        }();
        launch_kernel(
            get_kernel(kernel), num_parts * tokens.value_heads * (lofi::LINEAR_HEAD_SIZE / lofi::LINEAR_PART_COLUMNS),
            lofi::THREADS_PER_BLOCK, lofi::LINEAR_SHARED_BYTES, aligned_pointer(out), tokens, prepared, index_error());
        const size_t channels = (2 * tokens.key_heads + tokens.value_heads) * lofi::LINEAR_HEAD_SIZE;
        launch(find_kernel<float>("store_recent"), num_parts * lofi::MIXED_TOKENS * channels, tokens, num_parts);
    }
}

/**
 * @brief Divide each row by the root of its mean square, and multiply it with the weight, see RmsNormalize
 *
 * @return Whether this was possible. It needs rows without gaps, and a multiple of 4 elements in each.
 */
template <typename To>
bool aligned_rms_normalize(const Elements<To, Device::CUDA> &out, const Elements<float, Device::CUDA> &x,
                           const Elements<float, Device::CUDA> &weight, const float eps) {
    const auto is_aligned = [](const Elements<float, Device::CUDA> &x) {
        return x.layout.is_compact() && reinterpret_cast<uintptr_t>(x.data + x.layout.offset()) % 16 == 0;
    };
    const size_t n = weight.layout.size();
    if (n == 0 || n % 4 != 0 || !is_aligned(x) || !is_aligned(weight)) {
        return false;
    }
    // Each thread reads 8 elements at once
    const auto threads = static_cast<unsigned>(std::clamp<size_t>(std::bit_ceil(n / 8), 32, lofi::THREADS_PER_BLOCK));
    launch_blocks(find_kernel<float, To>("aligned_rms_normalize"), x.layout.size() / n, threads,
                  out.data + out.layout.offset(), static_cast<const float *>(x.data + x.layout.offset()),
                  static_cast<const float *>(weight.data + weight.layout.offset()), n, eps);
    return true;
}

/**
 * @brief out = the elements of x that index selects along an axis, see the version for the CPU
 *
 * If an index is out of range, the next copy to the CPU throws an exception.
 */
template <typename T>
void gather_elements(const Elements<T, Device::CUDA> &out, const Elements<T, Device::CUDA> &x, const size_t axis,
                     const Elements<size_t, Device::CUDA> &index) {
    const Layout firsts = first_selected(x.layout, axis, index.layout.extents());
    if (out.layout.size() == 0) {
        return;
    }
    const auto [out_view, x_view, index_view] =
        kernel_views(out, Elements<const T, Device::CUDA>{x.data, firsts},
                     Elements<const size_t, Device::CUDA>{index.data, index.layout});
    launch(find_kernel<T>("gather"), out.layout.size(), out_view, x_view, index_view, x.layout.extents(axis),
           x.layout.strides(axis), index_error());
}

/**
 * @brief Add g to the elements of x that index selects along an axis, see the version for the CPU
 *
 * Several threads can add to the same element, in any order, so rounding errors can be different every time.
 */
template <typename T>
void scatter_add_elements(const Elements<T, Device::CUDA> &x, const Elements<T, Device::CUDA> &g, const size_t axis,
                          const Elements<size_t, Device::CUDA> &index) {
    const Layout firsts = first_selected(x.layout, axis, index.layout.extents());
    if (g.layout.size() == 0) {
        return;
    }
    const auto [x_view, g_view, index_view] =
        kernel_views(Elements<T, Device::CUDA>{x.data, firsts}, Elements<const T, Device::CUDA>{g.data, g.layout},
                     Elements<const size_t, Device::CUDA>{index.data, index.layout});
    launch(find_kernel<T>("scatter_add"), g.layout.size(), x_view, g_view, index_view, x.layout.extents(axis),
           x.layout.strides(axis), index_error());
}

/**
 * @brief Replace the elements of x that index selects along an axis, see the version for the CPU
 *
 * If an index is out of range, the next copy to the CPU throws an exception.
 */
template <typename T>
void index_copy_elements(const Elements<T, Device::CUDA> &x, const Elements<T, Device::CUDA> &y, const size_t axis,
                         const Elements<size_t, Device::CUDA> &index) {
    const Layout firsts = first_selected(x.layout, axis, index.layout.extents());
    if (y.layout.size() == 0) {
        return;
    }
    const auto [x_view, y_view, index_view] =
        kernel_views(Elements<T, Device::CUDA>{x.data, firsts}, Elements<const T, Device::CUDA>{y.data, y.layout},
                     Elements<const size_t, Device::CUDA>{index.data, index.layout});
    launch(find_kernel<T>("index_copy"), y.layout.size(), x_view, y_view, index_view, x.layout.extents(axis),
           x.layout.strides(axis), index_error());
}

/**
 * @brief out = the elements of x as another type
 */
template <typename To, typename From>
void convert_elements(const Elements<To, Device::CUDA> &out, const Elements<From, Device::CUDA> &x) {
    if (out.layout.size() == 0) {
        return;
    }
    constexpr std::array operations = {"to_float", "to_double", "to_bf16"}; // In the order of kernel_types
    const auto [out_view, x_view] = kernel_views(out, Elements<const From, Device::CUDA>{x.data, x.layout});
    launch(find_kernel<From>(operations[kernel_type<To>()]), out.layout.size(), out_view, x_view);
}

template <typename T>
void fill_elements(const Elements<T, Device::CUDA> &y, const T &value) {
    if (y.layout.size() > 0) {
        launch(find_kernel<T>("fill"), y.layout.size(), std::get<0>(kernel_views(y)), value);
    }
}

/**
 * @brief The same random numbers as on the CPU. Each thread makes four of them.
 */
template <typename Func, typename T>
void fill_with_random(const Func func, const uint64_t key, const Elements<T, Device::CUDA> &out) {
    if (current_recording) {
        throw std::logic_error(
            "a CudaGraph can't make random numbers, because they would be the same each time it runs");
    }
    if (const size_t size = out.layout.size(); size > 0) {
        launch(find_kernel<T>(Func::name), (size + 3) / 4, out.data, size, key, func);
    }
}

/**
 * @brief Throw while a CudaGraph is recorded. The copy would only happen once, and too early.
 */
inline void check_can_copy() {
    if (current_recording) {
        throw std::logic_error("a CudaGraph can't copy from or to the CPU, like item() does");
    }
}

/**
 * @brief Copy elements from the CPU to a compact array on the GPU
 */
template <typename T>
void copy_elements(const Elements<T, Device::CUDA> &to, const Elements<T> &from) {
    check_can_copy();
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
 * @brief Copy elements from the GPU to a compact array on the CPU. Waits until they are computed, and throws if
 *        an earlier kernel used an index that is out of range.
 */
template <typename T>
void copy_elements(const Elements<T> &to, const Elements<T, Device::CUDA> &from) {
    check_can_copy();
    const Layout &layout = from.layout;
    if (layout.size() == 0) {
        return;
    }
    if (layout.is_compact()) {
        check_cuda(cudaMemcpy(to.data, from.data + layout.offset(), layout.size() * sizeof(T), cudaMemcpyDeviceToHost));
        check_index_error();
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
    check_index_error();
    const Layout shifted = or_throw(Layout::create(layout.extents(), layout.strides(), layout.offset() - first));
    for_each_element([](T &to, const T &from) { to = from; }, to, Elements<T>{values.get(), shifted});
}

#ifdef LOFI_CUDNN
#include <lofi/cudnn.hpp>
#else
template <typename T>
void convolve(Convolution, const Elements<T, Device::CUDA> &, const Elements<T, Device::CUDA> &,
              const Elements<T, Device::CUDA> &) {
    static_assert(false, "conv2d on the GPU needs cuDNN, and CMake didn't find it. CUDNN_ROOT can say where it is.");
}
#endif
