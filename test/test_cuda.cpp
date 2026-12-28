/**
 * @brief Tests of tensors on the GPU
 */
#include <iostream>
#include <limits>
#include <random>
#include <vector>

#include <lofi/cuda.hpp>
#include <lofi/tensor.hpp>
#include <lofi/test_helper.hpp>

constexpr Device CPU = Device::CPU;
constexpr Device CUDA = Device::CUDA;

static std::mt19937 gen(42);

template <typename T>
void test_copies() {
    const auto x = Tensor<T>::randn({3, 4, 5}, gen);
    is_equal(x.template to<CUDA>().template to<CPU>(), x);
    is_equal(x.template to<CPU>().node() == x.node(), true);

    // Every kind of view, made on the CPU before the copy, or on the GPU after it
    const auto check = [&](const auto &view) {
        is_equal(view(x).template to<CUDA>().template to<CPU>(), view(x));
        is_equal(view(x.template to<CUDA>()).template to<CPU>(), view(x));
    };
    check([](const auto &x) { return x.slice({{1, 3}, {0, 2}, {2, 3}}); });
    check([](const auto &x) { return x.select(0, 2); });
    check([](const auto &x) { return x.select(2, 4); });
    check([](const auto &x) { return x.transpose(0, 2); });
    check([](const auto &x) { return x.view({4, 15}).transpose(0, 1).slice({{3, 9}}); });
    check([](const auto &x) { return x.select(1, 3, KeepDim::True).broadcast({2, 3, 6, 5}); });

    is_equal(Tensor<T>({2, 0}).template to<CUDA>().template to<CPU>().extents(), extent_type({2, 0}));
    is_equal(x.template to<CUDA>().select(0, 1).select(0, 2).select(0, 3).item(), x.at(1, 2, 3));
    throws_exception(std::invalid_argument, x.template to<CUDA>().item());

    std::stringstream on_cpu, on_gpu;
    on_cpu << x;
    on_gpu << x.template to<CUDA>();
    is_equal(on_gpu.str(), on_cpu.str());
}

void test_integers() {
    // For tokens and indexes. They have no gradient.
    const Tensor<size_t> x({2, 2}, {1, 2, 3, std::numeric_limits<size_t>::max()});
    is_equal(x.to<CUDA>().to<CPU>(), x);
    is_equal(x.to<CUDA>().node()->prev.size(), 0);
}

template <typename T>
void test_fill() {
    is_equal((Tensor<T, CUDA>({2, 3}).template to<CPU>()), Tensor<T>::zeros({2, 3}));
    is_equal((Tensor<T, CUDA>::ones({300, 3}).template to<CPU>()), Tensor<T>::ones({300, 3}));

    // Only the elements of the view
    auto x = Tensor<T, CUDA>::zeros({3, 4});
    x.slice({{1, 3}, {1, 2}}) = 7;
    is_equal(x.template to<CPU>(), Tensor<T>({3, 4}, {0, 0, 0, 0, 0, 7, 0, 0, 0, 7, 0, 0}));
    x.select(1, 3).fill_value(2);
    is_equal(x.template to<CPU>(), Tensor<T>({3, 4}, {0, 0, 0, 2, 0, 7, 0, 2, 0, 7, 0, 2}));
}

template <typename T>
void test_gradients() {
    // The gradient crosses to the GPU and back, through views on both sides
    const auto x = Tensor<T>::randn({4, 3}, gen);
    const auto weights = Tensor<T>::randn({2, 4}, gen);
    const auto y = x.transpose(0, 1).template to<CUDA>().slice({{1, 3}}).template to<CPU>();
    is_equal(y, x.transpose(0, 1).slice({{1, 3}}));
    for (size_t i = 0; i < 2; ++i) {
        y.backward(weights);
    }
    Tensor<T> expected({4, 3});
    {
        no_grad ng_;
        expected.transpose(0, 1).slice({{1, 3}}) += weights * 2;
    }
    is_equal(x.grad(), expected);

    // Starting on the GPU. The gradient there also stays available.
    y.zero_grad();
    is_equal(x.grad(), Tensor<T>::zeros({4, 3}));
    const auto on_gpu = x.template to<CUDA>();
    on_gpu.backward(Tensor<T, CUDA>::ones({4, 3}));
    is_equal(x.grad(), Tensor<T>::ones({4, 3}));
    is_equal(on_gpu.grad().template to<CPU>(), Tensor<T>::ones({4, 3}));

    // The copies of a broadcast element are added up, by many threads at the same time
    const Tensor<T, CUDA> row = Tensor<T>({1, 2}, {1, 2}).template to<CUDA>();
    row.broadcast({5000, 2}).backward(Tensor<T, CUDA>::ones({5000, 2}));
    is_equal(row.grad().template to<CPU>(), Tensor<T>({1, 2}, {5000, 5000}));

    // sum() only needs that as well. Whole numbers have no rounding errors.
    Tensor<T> numbers({7, 300});
    std::ranges::generate(numbers, [i = 0]() mutable { return static_cast<T>(i++ % 10); });
    const auto on_gpu_numbers = numbers.template to<CUDA>();
    is_equal(on_gpu_numbers.sum(0).template to<CPU>(), numbers.sum(0));
    is_equal(on_gpu_numbers.sum(1, KeepDim::True).template to<CPU>(), numbers.sum(1, KeepDim::True));
    is_equal(on_gpu_numbers.sum().item(), numbers.sum().item());
    on_gpu_numbers.sum().backward();
    is_equal(numbers.grad(), Tensor<T>::ones({7, 300}));
}

/**
 * @brief Every formula, with the same result and the same gradients as on the CPU
 *
 * compare_random_programs.py also compares small tensors with PyTorch. These are larger than one block of threads.
 */
template <typename T>
void test_elementwise() {
    const auto check = [](const auto &func) {
        // Between 0.5 and 2, so that log() and divisions work
        auto x = Tensor<T>::randn({7, 6, 50}, gen).tanh() * T(0.75) + T(1.25);
        auto y = Tensor<T>::randn({6, 1}, gen).tanh() * T(0.75) + T(1.25);
        const auto weights = Tensor<T>::randn({50, 7, 6}, gen);

        const auto on_cpu = func(x, y).transpose(1, 2).transpose(0, 1);
        on_cpu.backward(weights);
        const auto x_grad = x.grad().copy();
        const auto y_grad = y.grad().copy();
        x.zero_grad();
        y.zero_grad();

        const auto on_gpu = func(x.template to<CUDA>(), y.template to<CUDA>()).transpose(1, 2).transpose(0, 1);
        on_gpu.backward(weights.template to<CUDA>());
        is_close(on_gpu.template to<CPU>(), on_cpu);
        is_close(x.grad(), x_grad);
        is_close(y.grad(), y_grad);
    };
    check([](const auto &x, const auto &y) { return x + y; });
    check([](const auto &x, const auto &y) { return y - x; });
    check([](const auto &x, const auto &y) { return x * y; });
    check([](const auto &x, const auto &y) { return y / x; });
    check([](const auto &x, const auto &y) { return (x + 2) * (3 - y) / 4 - 1 / x; });
    check([](const auto &x, const auto &y) { return x.pow(T(1.5)) * y.pow(0); });
    check([](const auto &x, const auto &y) { return x.exp() + y.log(); });
    check([](const auto &x, const auto &y) { return x.tanh() - y.erf(); });
    check([](const auto &x, const auto &y) { return gelu(x - y); });
    check([](const auto &x, const auto &y) { return x.transpose(0, 2).copy().transpose(0, 2) * y; });
    check([](const auto &x, const auto &y) { return x.standardize(2, T(0.01)).values * y.mean(); });
}

void test_in_place() {
    no_grad ng_;
    auto x = Tensor<float>({2, 3}, {1, 2, 3, 4, 5, 6}).to<CUDA>();
    x += 1;
    x -= x.select(0, 0, KeepDim::True).copy();
    is_equal(x.to<CPU>(), Tensor<float>({2, 3}, {0, 0, 0, 3, 3, 3}));
    x.select(1, 2) *= 4;
    x /= 2;
    is_equal(x.to<CPU>(), Tensor<float>({2, 3}, {0, 0, 0, 1.5, 1.5, 6}));

    // Uses the elements of the other view from before the change
    auto y = Tensor<float>({4}, {1, 2, 3, 4}).to<CUDA>();
    y.slice({{1, 4}}) += y.slice({{0, 3}});
    is_equal(y.to<CPU>(), Tensor<float>({4}, {1, 3, 5, 7}));
    auto square = Tensor<float>({2, 2}, {1, 2, 3, 4}).to<CUDA>();
    square += square.transpose(0, 1);
    is_equal(square.to<CPU>(), Tensor<float>({2, 2}, {2, 5, 5, 8}));
}

void test_changed_values() {
    // The copy back doesn't need the values, so changing them is allowed, like for copy()
    auto x = Tensor<float>::ones({3});
    const auto y = x.to<CUDA>();
    {
        no_grad ng_;
        x += 1;
    }
    is_equal(y.to<CPU>(), Tensor<float>::ones({3}));
    y.backward(Tensor<float, CUDA>::ones({3}));
    is_equal(x.grad(), Tensor<float>::ones({3}));
}

/**
 * @brief Memory that was freed is used again, also while kernels still work with it
 */
void test_memory() {
    const auto x = Tensor<float, CUDA>::ones({1 << 20});
    check_cuda(cudaDeviceSynchronize());
    size_t free_before = 0;
    size_t free_after = 0;
    size_t total = 0;
    check_cuda(cudaMemGetInfo(&free_before, &total));
    for (int i = 0; i < 5000; ++i) { // 20 GB in total
        Tensor<float, CUDA> y({1 << 20});
        y = static_cast<float>(i % 7);
        if (i % 1000 == 999) {
            is_equal(y.select(0, (1 << 20) - 1).item(), static_cast<float>(i % 7));
        }
    }
    check_cuda(cudaMemGetInfo(&free_after, &total));
    is_equal(free_before < free_after + (size_t{1} << 30), true);
}

void test_errors() {
    try {
        check_cuda(cudaErrorInvalidValue);
        is_equal(true, false);
    } catch (const std::runtime_error &e) {
        is_equal(std::string(e.what()).contains("test_cuda.cpp:"), true);
    }
    const auto x = Tensor<float, CUDA>::ones({2});
    throws_exception(std::invalid_argument, x.backward(x.slice({{0, 1}})));
}

int main(int, char **argv) {
    int num_gpus = 0;
    if (cudaGetDeviceCount(&num_gpus) != cudaSuccess || num_gpus == 0) {
        std::cout << "There is no GPU" << std::endl;
        return 77;
    }

    test_copies<float>();
    test_copies<double>();
    test_integers();
    test_fill<float>();
    test_fill<double>();
    test_gradients<float>();
    test_gradients<double>();
    test_elementwise<float>();
    test_elementwise<double>();
    test_in_place();
    test_changed_values();
    test_memory();
    test_errors();

    return report_results(argv[0]);
}
