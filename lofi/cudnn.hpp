/**
 * @brief Convolution on the GPU, with cuDNN, NVIDIA's library for neural networks
 *
 * lofi/cuda.hpp includes this if CMake found cuDNN. Everything else on the GPU works without it.
 *
 * cuDNN is told what to compute with descriptors, which are like structs without a type: set() gives a value to one
 * of their attributes, and finish() checks them. They are put together to a plan, which can then be run with any
 * tensors that have the same extents.
 *
 * For float, cuDNN can use tensor cores, which round the inputs to 11 bits (TF32) and add up in float. The results then
 * have errors of about 0.03%. PyTorch allows that for convolutions, too.
 */
#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <format>
#include <map>
#include <memory>
#include <source_location>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <cudnn.h>

#include <lofi/convolution.hpp>
#include <lofi/cuda.hpp>

/**
 * @brief Throw an exception if a function of cuDNN failed
 */
inline void check_cudnn(const cudnnStatus_t status,
                        const std::source_location location = std::source_location::current()) {
    if (status != CUDNN_STATUS_SUCCESS) {
        std::string details(4096, '\0');
        cudnnGetLastErrorString(details.data(), details.size());
        throw std::runtime_error(std::format("cuDNN error `{}` in {}:{} {}", cudnnGetErrorString(status),
                                             location.file_name(), location.line(), details.c_str()));
    }
}

/**
 * @brief What cuDNN needs for every call. It uses the default stream, like the kernels.
 */
inline cudnnHandle_t cudnn_handle() {
    static const cudnnHandle_t handle = [] {
        cudnnHandle_t handle = nullptr;
        // It allocates memory, which CUDA refuses while a graph is recorded. This isn't a part of the graph.
        auto mode = cudaStreamCaptureModeRelaxed;
        check_cuda(cudaThreadExchangeStreamCaptureMode(&mode));
        const auto status = cudnnCreate(&handle);
        check_cuda(cudaThreadExchangeStreamCaptureMode(&mode));
        check_cudnn(status);
        return handle;
    }();
    check_cudnn(cudnnSetStream(handle, cuda_stream()));
    return handle;
}

/**
 * @brief A part of what cuDNN should compute. Copies are the same descriptor.
 */
class CudnnDescriptor {
    std::shared_ptr<void> descriptor_;
    std::vector<CudnnDescriptor> parts_; //< They exist as long as this, because nothing says that cuDNN copies them

  public:
    explicit CudnnDescriptor(const cudnnBackendDescriptorType_t type) {
        cudnnBackendDescriptor_t descriptor = nullptr;
        check_cudnn(cudnnBackendCreateDescriptor(type, &descriptor));
        descriptor_ = {descriptor, cudnnBackendDestroyDescriptor};
    }

    cudnnBackendDescriptor_t get() const { return descriptor_.get(); }

    template <typename T>
    void set(const cudnnBackendAttributeName_t name, const cudnnBackendAttributeType_t type, const T value) {
        check_cudnn(cudnnBackendSetAttribute(get(), name, type, 1, &value));
    }

    void set(const cudnnBackendAttributeName_t name, const std::vector<int64_t> &values) {
        check_cudnn(cudnnBackendSetAttribute(get(), name, CUDNN_TYPE_INT64, std::ssize(values), values.data()));
    }

    void set(const cudnnBackendAttributeName_t name, const CudnnDescriptor &part) {
        set(name, CUDNN_TYPE_BACKEND_DESCRIPTOR, part.get());
        parts_.push_back(part);
    }

    void finish() { check_cudnn(cudnnBackendFinalize(get())); }
    bool try_to_finish() { return cudnnBackendFinalize(get()) == CUDNN_STATUS_SUCCESS; }
};

/**
 * @brief How cuDNN computes one of the three tensors of a convolution, for some extents
 */
struct ConvolutionPlan {
    CudnnDescriptor plan;
    size_t workspace_size; //< The memory in bytes that it needs meanwhile
};

template <typename T>
ConvolutionPlan make_convolution_plan(const Convolution what, const Layout &y, const Layout &x, const Layout &weight) {
    static_assert(std::same_as<T, float> || std::same_as<T, double>, "conv2d on the GPU is for float and double");
    constexpr bool is_float = std::same_as<T, float>;
    constexpr cudnnDataType_t type = is_float ? CUDNN_DATA_FLOAT : CUDNN_DATA_DOUBLE;

    const auto describe = [](const int64_t id, const Layout &layout) {
        // Layouts have a stride of 0 for dimensions of size 1, which cuDNN doesn't accept
        std::vector<int64_t> strides(layout.rank());
        int64_t stride = 1;
        for (size_t axis = layout.rank(); axis-- > 0;) {
            strides[axis] = stride;
            stride *= static_cast<int64_t>(layout.extents(axis));
        }
        CudnnDescriptor out(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
        out.set(CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, type);
        out.set(CUDNN_ATTR_TENSOR_DIMENSIONS, {layout.extents().begin(), layout.extents().end()});
        out.set(CUDNN_ATTR_TENSOR_STRIDES, strides);
        out.set(CUDNN_ATTR_TENSOR_UNIQUE_ID, {id});
        out.set(CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, {sizeof(T)}); // A slice can start anywhere
        out.finish();
        return out;
    };

    CudnnDescriptor windows(CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR);
    windows.set(CUDNN_ATTR_CONVOLUTION_COMP_TYPE, CUDNN_TYPE_DATA_TYPE, type);
    windows.set(CUDNN_ATTR_CONVOLUTION_CONV_MODE, CUDNN_TYPE_CONVOLUTION_MODE, CUDNN_CROSS_CORRELATION);
    windows.set(CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS, {2});
    windows.set(CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS, {0, 0});
    windows.set(CUDNN_ATTR_CONVOLUTION_POST_PADDINGS, {0, 0});
    windows.set(CUDNN_ATTR_CONVOLUTION_DILATIONS, {1, 1});
    windows.set(CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES, {1, 1});
    windows.finish();

    // The attributes of the three operations have different names, but the same meaning
    struct Names {
        cudnnBackendDescriptorType_t type;
        cudnnBackendAttributeName_t windows, y, x, weight, alpha, beta;
    };
    const Names names = [what] -> Names {
        switch (what) {
        case Convolution::Result:
            return {CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR,
                    CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC,
                    CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y,
                    CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X,
                    CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W,
                    CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA,
                    CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA};
        case Convolution::GradientOfX:
            return {CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_DATA_DESCRIPTOR,
                    CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_CONV_DESC,
                    CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DY,
                    CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_DX,
                    CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_W,
                    CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_ALPHA,
                    CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_DATA_BETA};
        default:
            return {CUDNN_BACKEND_OPERATION_CONVOLUTION_BACKWARD_FILTER_DESCRIPTOR,
                    CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_CONV_DESC,
                    CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DY,
                    CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_X,
                    CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_DW,
                    CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_ALPHA,
                    CUDNN_ATTR_OPERATION_CONVOLUTION_BWD_FILTER_BETA};
        }
    }();
    CudnnDescriptor operation(names.type);
    operation.set(names.windows, windows);
    operation.set(names.y, describe(0, y));
    operation.set(names.x, describe(1, x));
    operation.set(names.weight, describe(2, weight));
    // result = alpha * convolution + beta * result. With another type than the one of the tensors, cuDNN reports no
    // error, but the result is 0.
    constexpr auto number_type = is_float ? CUDNN_TYPE_FLOAT : CUDNN_TYPE_DOUBLE;
    operation.set(names.alpha, number_type, T(1));
    operation.set(names.beta, number_type, T(0));
    operation.finish();

    CudnnDescriptor graph(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
    graph.set(CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, cudnn_handle());
    graph.set(CUDNN_ATTR_OPERATIONGRAPH_OPS, operation);
    graph.finish();

    // cuDNN has many ways to compute this. It sorts them by how fast they should be, and the first that works is used.
    CudnnDescriptor choices(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR);
    choices.set(CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, graph);
    choices.set(CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_TYPE_HEUR_MODE, CUDNN_HEUR_MODE_A);
    choices.finish();
    int64_t num_choices = 0;
    check_cudnn(cudnnBackendGetAttribute(choices.get(), CUDNN_ATTR_ENGINEHEUR_RESULTS, CUDNN_TYPE_BACKEND_DESCRIPTOR, 0,
                                         &num_choices, nullptr));
    std::vector<CudnnDescriptor> engines;
    std::vector<cudnnBackendDescriptor_t> pointers;
    for (int64_t i = 0; i < num_choices; ++i) {
        pointers.push_back(engines.emplace_back(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR).get());
    }
    check_cudnn(cudnnBackendGetAttribute(choices.get(), CUDNN_ATTR_ENGINEHEUR_RESULTS, CUDNN_TYPE_BACKEND_DESCRIPTOR,
                                         num_choices, &num_choices, pointers.data()));

    for (const auto &engine : engines) {
        CudnnDescriptor plan(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);
        plan.set(CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, cudnn_handle());
        plan.set(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, engine);
        if (plan.try_to_finish()) {
            int64_t size = 0;
            int64_t num_values = 0;
            check_cudnn(cudnnBackendGetAttribute(plan.get(), CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE, CUDNN_TYPE_INT64,
                                                 1, &num_values, &size));
            return {plan, static_cast<size_t>(size)};
        }
    }
    throw std::runtime_error("conv2d: cuDNN can't compute a convolution with these extents");
}

/**
 * @brief Compute one of the three tensors of a convolution, see the version for the CPU
 *
 * The first time for some extents takes longer, up to 0.2 s, because cuDNN then makes a plan.
 */
template <typename T>
void convolve(const Convolution what, const Elements<T, Device::CUDA> &y, const Elements<T, Device::CUDA> &x,
              const Elements<T, Device::CUDA> &weight) {
    using Key = std::tuple<Convolution, std::array<size_t, 4>, std::array<size_t, 4>>;
    static std::map<Key, ConvolutionPlan> plans;
    const auto extents = [](const Layout &layout) {
        return std::array{layout.extents(0), layout.extents(1), layout.extents(2), layout.extents(3)};
    };
    const Key key{what, extents(x.layout), extents(weight.layout)};
    auto found = plans.find(key);
    if (found == plans.end()) {
        found = plans.emplace(key, make_convolution_plan<T>(what, y.layout, x.layout, weight.layout)).first;
    }
    const auto &[plan, workspace_size] = found->second;

    const auto workspace = Memory<Device::CUDA>::allocate<std::byte>(workspace_size);
    const std::array<void *, 3> pointers = {y.data + y.layout.offset(), x.data + x.layout.offset(),
                                            weight.data + weight.layout.offset()};
    CudnnDescriptor arguments(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
    arguments.set(CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, {0, 1, 2});
    check_cudnn(cudnnBackendSetAttribute(arguments.get(), CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR,
                                         std::ssize(pointers), pointers.data()));
    arguments.set(CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, static_cast<void *>(workspace.get()));
    arguments.finish();
    check_cudnn(cudnnBackendExecute(cudnn_handle(), plan.get(), arguments.get()));
}
