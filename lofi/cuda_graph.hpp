/**
 * @brief Records work for the GPU once, to start all of it with a single call
 */
#pragma once

#include <memory>
#include <utility>

#include <lofi/cuda.hpp>

/**
 * @brief All kernels that a function starts, to run them again without calling the function
 *
 * The CPU needs about 10 us to start a kernel, which is more than most small kernels take. A graph only needs
 * a few for all of them.
 *
 *     const Tensor<size_t, Device::CUDA> tokens({1, 64});
 *     std::optional<Tensor<float, Device::CUDA>> logits;
 *     const CudaGraph graph([&] { logits = model(tokens); });
 *
 *     tokens.copy_from(...);
 *     graph.run(); // Computes logits again
 *
 * The function is called once, and nothing that it does on the CPU happens again. Extents, numbers and the
 * learning rate therefore stay the same. It can't copy anything from or to the CPU, like item() does, or
 * backward() with an input that to() copied from the CPU.
 *
 * The graph always uses the same memory. Tensors that the function creates belong to it, and get new values
 * each time. Tensors from outside, like the parameters of a model, must exist as long as the graph is used.
 */
class CudaGraph {
    std::shared_ptr<Recording> recording_ = std::make_shared<Recording>();
    std::shared_ptr<std::remove_pointer_t<cudaGraphExec_t>> graph_;

  public:
    template <typename Func>
    explicit CudaGraph(const Func &func) {
        if (current_recording) {
            throw std::logic_error("CudaGraph: another graph is already being recorded");
        }
        // These prepare something when they are used for the first time, which can't be recorded
        get_kernel(0);
        cublas_handle();
        index_error();
        prefers_tiled_products();
#ifdef LOFI_HOPPER_KERNELS
        hopper_matmul_add_gelu_kernels();
        hopper_gated_matmul_kernels();
#endif
        Memory<Device::CUDA>::allocate<char>(1);

        // The default stream can't be recorded
        cudaStream_t stream = nullptr;
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        const std::shared_ptr<std::remove_pointer_t<cudaStream_t>> stream_owner(stream, cudaStreamDestroy);
        recording_->stream = stream;

        cudaGraph_t recorded = nullptr;
        check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        current_recording = recording_;
        try {
            func();
        } catch (...) {
            current_recording = nullptr;
            cudaStreamEndCapture(stream, &recorded);
            cudaGraphDestroy(recorded);
            throw;
        }
        current_recording = nullptr;
        check_cuda(cudaStreamEndCapture(stream, &recorded));
        const std::shared_ptr<std::remove_pointer_t<cudaGraph_t>> recorded_owner(recorded, cudaGraphDestroy);

        cudaGraphExec_t graph = nullptr;
        check_cuda(cudaGraphInstantiate(&graph, recorded, 0));
        graph_ = {graph, cudaGraphExecDestroy};
    }

    /**
     * @brief Start everything again, after all work that was started before. The CPU doesn't wait for it.
     */
    void run() const { check_cuda(cudaGraphLaunch(graph_.get(), nullptr)); }
};
