/**
 * @brief Tests of tensors on the GPU
 */
#include <filesystem>
#include <iostream>
#include <limits>
#include <random>
#include <stdfloat>
#include <string>
#include <type_traits>
#include <vector>

#include <unistd.h>

#include <lofi/cuda.hpp>
#include <lofi/cuda_graph.hpp>
#include <lofi/fused.hpp>
#include <lofi/nn.hpp>
#include <lofi/optim.hpp>
#include <lofi/safetensors.hpp>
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

/**
 * @brief Conversions on the GPU give the same numbers as on the CPU, and so do their gradients
 */
template <typename T>
void test_conversions() {
    using std::bfloat16_t;
    const auto check = []<typename To>(const auto &view, To) {
        auto x = Tensor<T>::randn({30, 40}, gen);
        const auto weights = Tensor<double>::randn({30, 40}, gen).template to<To>();
        const auto on_cpu = view(x).template to<To>();
        on_cpu.backward(view(weights).copy());
        const auto x_grad = x.grad().copy();
        x.zero_grad();

        const auto on_gpu = view(x.template to<CUDA>()).template to<To>();
        on_gpu.backward(view(weights).template to<CUDA>());
        is_equal(on_gpu.template to<CPU>(), on_cpu);
        is_equal(x.grad(), x_grad);
    };
    const auto check_views = [&](auto to) {
        check([](const auto &x) { return x; }, to);
        check([](const auto &x) { return x.slice({{3, 17}, {5, 38}}).transpose(0, 1); }, to);
    };
    check_views(float(0));
    check_views(double(0));
    check_views(bfloat16_t(0));

    // Rounded to the nearest number with 8 significant bits, and to the even one in the middle
    const Tensor<T> x({7}, {1, 1.00390625, 1.01171875, 1.005, -3.1415926, 1e30, std::numeric_limits<T>::infinity()});
    is_equal(x.template to<CUDA>().template to<bfloat16_t>().template to<CPU>(), x.template to<bfloat16_t>());

    // A gradient in BF16 also gets the sums of repeated elements. They are added up with more bits.
    const auto row = Tensor<T, CUDA>::zeros({1, 2}).template to<bfloat16_t>();
    row.broadcast({5000, 2}).backward(Tensor<T, CUDA>::ones({5000, 2}).template to<bfloat16_t>());
    is_equal(row.grad().template to<T>().template to<CPU>(), Tensor<T>({1, 2}, {4992, 4992})); // 5000 with 8 bits
    const auto ones = Tensor<bfloat16_t, CUDA>::ones({3});

    // Rows of a matrix in BF16, where 1000 gradients are added to the same one
    const Tensor<size_t> index({1000});
    const auto table = Tensor<bfloat16_t>::randn({5, 7}, gen);
    const auto rows = table.template to<CUDA>()[index.template to<CUDA>()];
    is_equal(rows.template to<CPU>().template to<T>(), table[index].template to<T>());
    rows.backward(Tensor<T, CUDA>::ones({1000, 7}).template to<bfloat16_t>());
    is_equal(table.grad().select(0, 0).template to<T>(), Tensor<T>::ones({7}) * 1000);

    // 1 + 2^-8 + 2^-17 is rounded up. If the second gradient was rounded before it is added, the result would be 1.
    const auto twice = Tensor<bfloat16_t, CUDA>::zeros({1});
    twice.template to<T>().backward(Tensor<T, CUDA>::ones({1}));
    twice.template to<T>().backward(Tensor<T, CUDA>::ones({1}) * (0x1p-8 + 0x1p-17));
    is_equal(twice.grad().template to<T>().template to<CPU>(), Tensor<T>({1}, {1.0078125}));

    is_equal(ones.template to<T>().template to<CPU>(), Tensor<T>::ones({3}));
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
    check([](const auto &x, const auto &y) { return silu(x - y); });
    // Different numbers for each row instead of a cosine and a sine. They aren't part of the graph.
    check([](const auto &x, const auto &y) {
        const auto halves = [&] {
            no_grad ng_;
            return std::pair{y * T(0.4), y * T(-0.3)};
        }();
        return rotate(x, halves.first, halves.second) * y;
    });
    check([](const auto &x, const auto &y) { return x.transpose(0, 2).copy().transpose(0, 2) * y; });
    check([](const auto &x, const auto &y) {
        const auto along_columns = rms_norm(x.transpose(1, 2), y.squeeze({1}), T(0.01)).transpose(1, 2);
        return along_columns + rms_norm(x, x.select(0, 0).select(0, 0), T(0));
    });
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

    // Rounds like PyTorch on the GPU, which multiplies with the reciprocal
    const Tensor<float> numbers({4}, {0.1f, 0.7f, 1.9f, -5.3f});
    is_equal((numbers.to<CUDA>() / 3.7f).to<CPU>(), numbers * (1 / 3.7f));

    // Replaces columns
    const auto columns = Tensor<float>::randn({2, 2}, gen);
    x.index_copy(1, Tensor<size_t>({2}, {2, 0}).to<CUDA>(), columns.to<CUDA>());
    is_equal(x.select(1, 0).to<CPU>(), columns.select(1, 1).copy());
    is_equal(x.select(1, 2).to<CPU>(), columns.select(1, 0).copy());
    is_equal(x.select(1, 1).to<CPU>(), Tensor<float>({2}, {0, 1.5}));
    x.index_copy(1, Tensor<size_t>({2}, {2, 3}).to<CUDA>(), columns.to<CUDA>());
    throws_exception(std::out_of_range, x.to<CPU>());

    // Uses the elements of the other view from before the change
    auto y = Tensor<float>({4}, {1, 2, 3, 4}).to<CUDA>();
    y.slice({{1, 4}}) += y.slice({{0, 3}});
    is_equal(y.to<CPU>(), Tensor<float>({4}, {1, 3, 5, 7}));
    auto square = Tensor<float>({2, 2}, {1, 2, 3, 4}).to<CUDA>();
    square += square.transpose(0, 1);
    is_equal(square.to<CPU>(), Tensor<float>({2, 2}, {2, 5, 5, 8}));
}

/**
 * @brief Sums with as many elements as one thread adds up, one more, and so many that they are added up several times
 */
template <typename T>
void test_sums() {
    for (const size_t n : {1, 2, 31, 33, 128, 1000, 1024, 1025, 4096, 4097, 40000}) {
        // Whole numbers have no rounding errors
        Tensor<T> x({3, n, 2});
        std::ranges::generate(x, [i = 0]() mutable { return static_cast<T>(i++ % 11 - 3); });
        const auto on_gpu = x.template to<CUDA>();
        for (const size_t axis : {0, 1, 2}) {
            is_equal(on_gpu.sum(axis).template to<CPU>(), x.sum(axis));
        }
        is_equal(on_gpu.sum().item(), x.sum().item());

        const auto view = [n](const auto &x) { return x.transpose(0, 1).slice({{n / 3, n}, {1, 3}, {0, 1}}); };
        for (const size_t axis : {0, 1, 2}) {
            is_equal(view(on_gpu).sum(axis).template to<CPU>(), view(x).sum(axis));
        }
        is_equal(view(on_gpu).sum().item(), view(x).sum().item());
    }

    // With rounding errors, the result is still the same every time, and close to the right one
    const auto x = Tensor<T>::randn({300000}, gen);
    const auto on_gpu = x.template to<CUDA>();
    const T sum = on_gpu.sum().item();
    for (int i = 0; i < 20; ++i) {
        is_equal(on_gpu.sum().item(), sum);
    }
    is_equal(std::abs(static_cast<double>(sum) - x.template to<double>().sum().item()) < 0.01, true);
}

template <typename T>
void test_max() {
    const T nan = std::numeric_limits<T>::quiet_NaN();
    const Tensor<T> x({3, 4}, {1, 5, 5, 2, nan, 3, nan, 9, -1, -7, -1, -8});
    const auto on_gpu = x.template to<CUDA>();
    is_equal(on_gpu.argmax(1).template to<CPU>(), Tensor<size_t>({3}, {1, 0, 0}));
    is_equal(on_gpu.argmax(0).template to<CPU>(), x.argmax(0));
    is_equal(on_gpu.transpose(0, 1).argmax(0).template to<CPU>(), x.argmax(1));

    // The threads that share a row find the same value, or several NaN, and have to agree on the first one
    for (const size_t n : {1, 7, 8, 9, 31, 32, 33, 100}) {
        auto ties = Tensor<T>::zeros({n, 40, n});
        std::ranges::generate(ties, [&, i = 0]() mutable { return ++i % 13 == 0 ? nan : static_cast<T>(gen() % 4); });
        ties.slice({{0, n}, {0, 20}}) = 1;
        const auto ties_on_gpu = ties.template to<CUDA>();
        for (const size_t axis : {0, 1, 2}) {
            is_equal(ties_on_gpu.argmax(axis).template to<CPU>(), ties.argmax(axis));
        }
    }

    const auto large = Tensor<T>::randn({20, 700}, gen);
    // Few long rows, with the same number many times
    for (const extent_type &extents : {extent_type{1, 5000}, {3, 300}, {40, 100}}) {
        const auto ties = Tensor<size_t>::randint(0, 200, extents, gen).template to<T>();
        is_equal(ties.template to<CUDA>().argmax(1).template to<CPU>(), ties.argmax(1));
    }
    const auto [values, indices] = large.template to<CUDA>().max(1);
    is_equal(values.template to<CPU>(), large.max(1).values);
    is_equal(indices.template to<CPU>(), large.max(1).indices);
    values.sum().backward();
    is_equal(large.grad().sum().item(), T(20));
}

template <typename T>
void test_indexing() {
    const auto x = Tensor<T>::randn({30, 7}, gen);
    const auto index = Tensor<size_t>::randint(0, 30, {40, 25}, gen);
    const auto selected = x.template to<CUDA>()[index.to<CUDA>()];
    is_equal(selected.template to<CPU>(), x[index]);

    // Many threads add to the same rows
    selected.backward(Tensor<T, CUDA>::ones({40, 25, 7}));
    const auto grad = x.grad().copy();
    x.zero_grad();
    x[index].backward(Tensor<T>::ones({40, 25, 7}));
    is_equal(grad, x.grad());

    // The loss of a model
    const auto logits = Tensor<T>::randn({100, 27}, gen);
    const auto labels = Tensor<size_t>::randint(0, 27, {100}, gen);
    const auto loss = cross_entropy(logits.template to<CUDA>(), labels.to<CUDA>());
    // In float, the CPU has larger rounding errors than the GPU, so it can't say what is right
    is_close(loss.item(), static_cast<T>(cross_entropy(logits.template to<double>(), labels).item()));
    loss.backward();
    const auto from_gpu = logits.grad().copy();
    logits.zero_grad();
    cross_entropy(logits, labels).backward();
    is_close(from_gpu, logits.grad());
}

/**
 * @brief Products of matrices with different extents and strides, with the same result and gradients as on the CPU
 */
template <typename T>
void test_matmul() {
    const auto check = [](const extent_type &x_extents, const extent_type &y_extents, const auto &func) {
        const auto x = Tensor<T>::randn(x_extents, gen);
        const auto y = Tensor<T>::randn(y_extents, gen);
        const auto on_cpu = func(x, y);
        const auto weights = Tensor<T>::randn(on_cpu.extents(), gen);
        on_cpu.backward(weights);
        const auto x_grad = x.grad().copy();
        const auto y_grad = y.grad().copy();
        x.zero_grad();
        y.zero_grad();

        const auto on_gpu = func(x.template to<CUDA>(), y.template to<CUDA>());
        on_gpu.backward(weights.template to<CUDA>());
        is_close(on_gpu.template to<CPU>(), on_cpu);
        is_close(x.grad(), x_grad);
        is_close(y.grad(), y_grad);
    };
    const auto product = [](const auto &x, const auto &y) { return matmul(x, y); };
    check({5, 7}, {7, 3}, product);
    check({1, 7}, {7, 1}, product);
    check({4, 2, 5, 7}, {4, 2, 7, 3}, product);
    // The same matrix for each product, on either side
    check({4, 5, 7}, {7, 3}, product);
    check({5, 7}, {4, 7, 3}, product);
    check({4, 1, 5, 7}, {3, 7, 2}, product);
    // Attention
    check({4, 6, 2, 8}, {4, 6, 2, 8},
          [](const auto &x, const auto &y) { return matmul(x.transpose(1, 2), y.transpose(1, 2).mT()); });
    // Matrices with gaps between their rows, or between their columns
    check({6, 9}, {9, 8},
          [](const auto &x, const auto &y) { return matmul(x.slice({{1, 5}, {2, 7}}), y.slice({{3, 8}, {0, 4}})); });
    check({9, 6}, {8, 9}, [](const auto &x, const auto &y) {
        return matmul(x.slice({{2, 7}, {1, 5}}).mT(), y.slice({{0, 4}, {3, 8}}).mT());
    });
    // The sum of no products is 0
    const Tensor<T, CUDA> no_columns({2, 0});
    const Tensor<T, CUDA> no_rows({0, 3});
    is_equal(matmul(no_columns, no_rows).template to<CPU>(), Tensor<T>::zeros({2, 3}));
    throws_exception(std::invalid_argument, matmul(no_rows, no_columns.mT()));
}

/**
 * @brief The same seed gives the same model on both devices, and they stay the same in training
 */
/**
 * @brief Products of small integers are exact in BF16, so every element has to be equal
 */
template <typename T>
void test_tensor_cores() {
    const auto integers = [](const extent_type &extents) {
        return Tensor<size_t>::randint(0, 17, extents, gen).template to<T>() - T(8);
    };
    const auto check = [](const Tensor<T> &a, const Tensor<T> &b, const auto &view_of_a, const auto &view_of_b) {
        no_grad ng_;
        const auto expected = matmul(view_of_a(a).copy(), view_of_b(b).copy());
        const auto out = Tensor<T, CUDA>::empty(expected.extents());
        matmul_bf16(out.elements(), view_of_a(a.template to<CUDA>()).elements(),
                    view_of_b(b.template to<CUDA>()).elements());
        is_equal(out.template to<CPU>(), expected);

        // The same with inputs that are already in BF16
        const auto to_bf16 = [](const Tensor<T> &x) {
            const auto y = Tensor<std::bfloat16_t, CUDA>::empty(x.extents());
            copy_elements(y.elements(), x.template to<std::bfloat16_t>().elements());
            return y;
        };
        const auto out_of_bf16 = Tensor<T, CUDA>::empty(expected.extents());
        matmul_bf16(out_of_bf16.elements(), view_of_a(to_bf16(a)).elements(), view_of_b(to_bf16(b)).elements());
        is_equal(out_of_bf16.template to<CPU>(), expected);
    };
    const auto same = [](const auto &x) { return x; };
    const auto transposed = [](const auto &x) { return x.mT(); };

    // Sizes around those of the tiles
    for (const size_t m : {1, 16, 63, 64, 130}) {
        for (const size_t n : {1, 17, 64, 65}) {
            for (const size_t k : {1, 4, 15, 32, 33, 100}) {
                check(integers({m, k}), integers({k, n}), same, same);
            }
        }
    }
    check(integers({40, 70}), integers({90, 40}), transposed, transposed);
    check(integers({1000, 136}), integers({136, 1016}), same, same); // With large tiles

    // Whole rows have addresses that are multiples of 16 bytes, but the matrices end earlier. The kernels also read
    // what comes after the end, which must not change the result.
    const auto infinite_after = [&](const extent_type &extents, const size_t end) {
        auto x = integers(extents);
        for (size_t row = 0; row < extents[0]; ++row) {
            for (size_t column = end; column < extents[1]; ++column) {
                x.at(row, column) = std::numeric_limits<T>::infinity();
            }
        }
        return x;
    };
    for (const size_t m : {60, 1000}) { // With small and large tiles
        for (const size_t k : {33, 162, 163, 165}) {
            check(
                infinite_after({m, 168}, k), infinite_after({k, 1016}, 1011),
                [&](const auto &x) { return x.slice({{0, m}, {0, k}}); },
                [&](const auto &x) { return x.slice({{0, k}, {0, 1011}}); });
        }
    }

    // Rows and columns with gaps, and an address that isn't a multiple of 16 bytes
    const auto odd_rows = [](const auto &x) { return x.slice({{3, 70}, {1, 65}}); };
    const auto every_third = [](const auto &x) { return x.select(2, 1); };
    check(integers({80, 72}), integers({80, 72}), odd_rows, [&](const auto &x) { return odd_rows(x).mT(); });
    check(integers({70, 50, 3}), integers({50, 66, 3}), every_third, every_third);

    // Several matrices, also if some of them are repeated
    check(integers({3, 2, 20, 40}), integers({3, 2, 40, 70}), same, same);
    check(integers({2, 3, 2, 20, 40}), integers({2, 40, 70}), same, same);
    check(integers({20, 40}), integers({3, 1, 40, 5}), same, same);
    check(integers({5, 2, 40}), integers({2, 40, 5}), [](const auto &x) { return x.transpose(0, 1); }, same);

    // Nothing to compute, and a sum without terms
    check(integers({0, 4}), integers({4, 3}), same, same);
    check(integers({2, 0}), integers({0, 3}), same, same);
    throws_exception(std::invalid_argument, check(integers({2, 3}), integers({2, 3}), same, same));

    // Other numbers are rounded to 8 significant bits
    const auto a = Tensor<T>::randn({100, 80}, gen);
    const auto b = Tensor<T>::randn({80, 90}, gen);
    no_grad ng_;
    const auto out = Tensor<T, CUDA>::empty({100, 90});
    matmul_bf16(out.elements(), a.template to<CUDA>().elements(), b.template to<CUDA>().elements());
    const auto exact = matmul(a, b);
    const auto error = out.template to<CPU>() - exact;
    const T relative = std::sqrt((error * error).sum().item() / (exact * exact).sum().item());
    is_equal(relative > T(1e-4) && relative < T(4e-3), true);
}

/**
 * @brief matmul() of tensors in BF16, which uses our kernels or cuBLAS. Products of small integers are exact.
 */
void test_matmul_in_bf16() {
    using std::bfloat16_t;
    const auto integers = [](const extent_type &extents) {
        return Tensor<size_t>::randint(0, 9, extents, gen).to<float>() - 4;
    };
    const auto check = [&](const extent_type &a_extents, const extent_type &b_extents, const auto &product) {
        const auto a = integers(a_extents).to<bfloat16_t>();
        const auto b = integers(b_extents).to<bfloat16_t>();
        const Tensor<float> expected = product(a, b);
        const auto weights = integers(expected.extents());
        expected.backward(weights);
        const auto a_grad = a.grad().copy();
        const auto b_grad = b.grad().copy();
        expected.zero_grad();

        const Tensor<float, CUDA> actual = product(a.to<CUDA>(), b.to<CUDA>());
        actual.backward(weights.to<CUDA>());
        is_equal(actual.to<CPU>(), expected);
        is_equal(a.grad(), a_grad);
        is_equal(b.grad(), b_grad);
    };
    const auto simple = [](const auto &a, const auto &b) { return matmul(a, b); };
    const auto transposed_a = [](const auto &a, const auto &b) { return matmul(a.mT(), b); };
    const auto transposed_b = [](const auto &a, const auto &b) { return matmul(a, b.mT()); };
    const auto both_transposed = [](const auto &a, const auto &b) { return matmul(a.mT(), b.mT()); };
    // Sizes around those of the tiles, with rows whose size is a multiple of 16 bytes and others. More than 512 terms
    // use cuBLAS.
    for (const size_t m : {1, 8, 72, 136}) {
        for (const size_t n : {8, 13, 128, 200}) {
            for (const size_t k : {1, 8, 40, 64, 75, 600}) {
                check({m, k}, {k, n}, simple);
                check({k, m}, {k, n}, transposed_a);
                check({m, k}, {n, k}, transposed_b);
            }
        }
    }
    check({1000, 136}, {136, 1016}, simple); // With large tiles
    check({136, 1000}, {136, 1016}, transposed_a);
    check({1000, 136}, {1016, 136}, transposed_b);
    check({40, 72}, {24, 40}, both_transposed);

    // A linear layer, whose weight gets the sum over all texts
    check({3, 24, 16}, {16, 32}, [](const auto &x, const auto &weight) {
        return matmul_add(x, weight, std::remove_cvref_t<decltype(matmul(x, weight))>::ones({32}));
    });
    // Attention
    check({4, 48, 2, 32}, {4, 48, 2, 32},
          [](const auto &x, const auto &y) { return matmul(x.transpose(1, 2), y.transpose(1, 2).mT()); });
    check({3, 2, 40, 64}, {3, 2, 64, 24}, simple);
    check({16, 40}, {3, 2, 40, 8}, simple);
    // Views with gaps between their rows
    check({80, 96}, {80, 96}, [](const auto &x, const auto &y) {
        return matmul(x.slice({{1, 70}, {8, 72}}), y.slice({{3, 67}, {0, 40}}));
    });
    check({80, 96}, {80, 96}, [](const auto &x, const auto &y) {
        return matmul(x.slice({{1, 70}, {3, 67}}), y.slice({{3, 67}, {5, 40}}));
    });
    check({2, 0}, {0, 3}, simple);
    check({0, 4}, {4, 3}, simple);

    // The same errors as for other types
    const auto x = Tensor<bfloat16_t, CUDA>::ones({4, 4, 2});
    throws_exception(std::invalid_argument, matmul(x.select(2, 0), x.select(2, 1)));
    throws_exception(std::invalid_argument, matmul(x, x));
}

/**
 * @brief Attention with products in BF16 is almost the same as in float, and so are the gradients
 */
void test_layers_in_bf16() {
    const auto x = Tensor<float>::randn({3, 20, 32}, gen);
    const auto weights = Tensor<float>::randn({3, 20, 32}, gen);
    const auto run = [&]<std::floating_point InProducts>(InProducts) {
        std::mt19937 model_gen(8);
        const CausalSelfAttention<float, CUDA, InProducts> attention(32, 4, model_gen);
        const auto out = attention(x.to<CUDA>(), Tensor<float, CUDA>::zeros({20, 20}));
        x.grad() = 0;
        out.backward(weights.to<CUDA>());
        const std::vector<Tensor<float, CUDA>> on_gpu = {out, attention.projection.weight.grad(),
                                                         attention.queries_keys_values.weight.grad()};
        std::vector<Tensor<float>> results = {x.grad().copy()};
        for (const auto &result : on_gpu) {
            results.push_back(result.to<CPU>());
        }
        return results;
    };
    const auto expected = run(float(0));
    const auto actual = run(std::bfloat16_t(0));
    for (size_t i = 0; i < expected.size(); ++i) {
        const auto error = (actual[i] - expected[i]).pow(2).sum().item() / expected[i].pow(2).sum().item();
        is_equal(error > 0 && std::sqrt(error) < 0.02f, true);
    }
}

/**
 * @brief Parameters are copied between types and devices, also after a graph has been recorded
 */
void test_copy_parameters() {
    using std::bfloat16_t;
    std::mt19937 model_gen(9);
    const Linear<float, CUDA, bfloat16_t> trained(20, 30, model_gen);
    const Linear<float, CUDA, bfloat16_t, bfloat16_t> writer(20, 30, model_gen);
    const Linear<float, CPU> on_cpu(20, 30, model_gen);
    const auto x = Tensor<float>::randn({7, 20}, gen).to<CUDA>();
    std::optional<Tensor<float, CUDA>> out;
    std::optional<CudaGraph> graph;
    {
        no_grad ng_;
        graph.emplace([&] { out = writer(x); });
    }
    writer.copy_parameters(trained);
    graph->run();
    is_equal(out->to<CPU>(), trained(x).to<CPU>());

    writer.copy_parameters(on_cpu);
    is_equal(writer.weight.to<CPU>().to<float>(), on_cpu.weight.to<bfloat16_t>().to<float>());
    on_cpu.copy_parameters(trained);
    is_equal(on_cpu.weight.copy(), trained.weight.to<CPU>());

    // Another view of the same elements
    const auto square = Tensor<float>::randn({9, 9}, gen);
    auto on_gpu = square.to<CUDA>() + 0;
    no_grad ng_;
    on_gpu.copy_from(on_gpu.transpose(0, 1));
    is_equal(on_gpu.to<CPU>(), square.transpose(0, 1).copy());
}

/**
 * @brief A model that was saved on the GPU can be loaded on the CPU, and the other way around
 */
void test_save() {
    using std::bfloat16_t;
    const auto path = std::filesystem::temp_directory_path() / ("lofi_cuda_" + std::to_string(getpid()));
    std::mt19937 model_gen(9);
    const Linear<float, CUDA, bfloat16_t> trained(20, 30, model_gen);
    const Linear<float, CUDA, bfloat16_t, bfloat16_t> writer(20, 30, model_gen);
    const Linear<float, CPU> on_cpu(20, 30, model_gen);

    save(trained, path);
    load(on_cpu, path);
    is_equal(on_cpu.weight.copy(), trained.weight.to<CPU>());
    load(writer, path);
    const auto rounded = trained.weight.to<CPU>().to<bfloat16_t>().to<float>();
    is_equal(writer.weight.to<CPU>().to<float>(), rounded);

    save(writer, path);
    load(on_cpu, path);
    is_equal(on_cpu.weight.copy(), rounded);
    save(on_cpu, path);
    load(trained, path);
    is_equal(trained.weight.to<CPU>(), rounded);
    std::filesystem::remove(path);
}

void test_layers() {
    const auto make_model = []<Device D>(std::integral_constant<Device, D>) {
        std::mt19937 model_gen(5);
        return Sequential{Linear<double, D>(4, 8, model_gen, 0.3), BatchNorm<double, D>(8), Tanh{},
                          LayerNorm<double, D>(8), Linear<double, D>(8, 3, model_gen, 0.3, Bias::False)};
    };
    auto cpu_model = make_model(std::integral_constant<Device, CPU>{});
    auto gpu_model = make_model(std::integral_constant<Device, CUDA>{});
    const auto cpu_parameters = cpu_model.parameters();
    const auto gpu_parameters = gpu_model.parameters();
    is_equal(gpu_parameters.size(), cpu_parameters.size());
    is_equal(gpu_parameters[0].to<CPU>(), cpu_parameters[0]);

    const auto x = Tensor<double>::randn({16, 4}, gen);
    const auto labels = Tensor<size_t>::randint(0, 3, {16}, gen);
    const auto train = [&]<Device D>(auto &model, const std::vector<Tensor<double, D>> &parameters) {
        Adam<double, D> adam(parameters);
        for (int i = 0; i < 10; ++i) {
            const auto loss = cross_entropy(model(x.to<D>()), labels.to<D>());
            loss.zero_grad();
            loss.backward();
            adam.step(0.01);
        }
        model.eval();
    };
    train(cpu_model, cpu_parameters);
    train(gpu_model, gpu_parameters);
    for (size_t i = 0; i < cpu_parameters.size(); ++i) {
        is_close(gpu_parameters[i].to<CPU>(), cpu_parameters[i]);
    }
    is_close(gpu_model(x.to<CUDA>()).to<CPU>(), cpu_model(x));
}

/**
 * @brief Rows with sizes around those of a team of threads, in both directions
 */
template <typename T>
void test_rows() {
    std::vector<extent_type> all_extents;
    for (const size_t n : {1, 7, 8, 9, 31, 32, 33, 200}) {
        all_extents.push_back({n, 5, n});
    }
    // Few long rows, which more threads share
    for (const size_t n : {63, 64, 65, 129, 255, 257, 3000}) {
        all_extents.push_back({2, 3, n});
        all_extents.push_back({1, 50, n});
    }
    for (const auto &extents : all_extents) {
        const auto x = Tensor<T>::randn(extents, gen);
        const auto weights = Tensor<T>::randn(extents, gen);
        const auto check = [&](const auto &func) {
            for (const size_t axis : {0, 1, 2}) {
                const auto on_gpu = func(x.template to<CUDA>(), axis);
                on_gpu.backward(weights.template to<CUDA>());
                const auto grad = x.grad().copy();
                x.zero_grad();
                const auto on_cpu = func(x, axis);
                on_cpu.backward(weights);
                is_close(on_gpu.template to<CPU>(), on_cpu);
                is_close(grad, x.grad());
                x.zero_grad();
            }
        };
        check([](const auto &x, const size_t axis) { return x.softmax(axis); });
        check([](const auto &x, const size_t axis) { return x.log_softmax(axis); });
        check([](const auto &x, const size_t axis) { return x.standardize(axis, T(0.01)).values; });
        is_close(x.template to<CUDA>().standardize(0, 1).stddev.template to<CPU>(), x.standardize(0, 1).stddev);
        is_close(x.template to<CUDA>().standardize(2, 1).mean.template to<CPU>(), x.standardize(2, 1).mean);
    }

    // Minus infinity, like in a mask, and NaN
    const T inf = std::numeric_limits<T>::infinity();
    const T nan = std::numeric_limits<T>::quiet_NaN();
    const auto masked = Tensor<T>({4, 3}, {1, -inf, 1, -inf, -inf, 5, -inf, -inf, -inf, 1, nan, 2});
    const auto result = masked.template to<CUDA>().softmax(1).template to<CPU>().copy();
    is_equal(result.slice({{0, 2}}), Tensor<T>({2, 3}, {0.5, 0, 0.5, 0, 0, 1}));
    is_equal(std::ranges::all_of(result.slice({{2, 4}}), [](const T x) { return std::isnan(x); }), true);
}

/**
 * @brief The operations in lofi/fused.hpp have to compute the same as the separate ones, which the CPU uses
 */
template <typename T>
void test_fused() {
    no_grad ng_;
    using Bf16 = std::bfloat16_t;
    // func(x, y, cos, type) gets the same tensors on both devices, and returns a tensor with this type
    const auto check = [](const auto &func, const auto &...x) {
        const auto on_gpu = func(std::type_identity<T>{}, x.template to<CUDA>()...);
        is_close(on_gpu.template to<CPU>(), func(std::type_identity<T>{}, x...));
        // Only the end is rounded, so this is exactly the same as rounding the result
        const auto rounded = func(std::type_identity<Bf16>{}, x.template to<CUDA>()...);
        is_equal(rounded.template to<CPU>(), on_gpu.template to<Bf16>().template to<CPU>());
        is_equal(rounded.view({rounded.size()}).size(), rounded.size()); // Throws if there are gaps
    };
    const auto random = [](const extent_type &extents) { return Tensor<T>::randn(extents, gen); };
    for (const size_t n : {2, 8, 34, 128, 600}) {
        for (const size_t rows : {1, 3, 70}) {
            const auto x = random({2, rows, 4, n});
            const auto weight = random({n});
            check([]<typename To>(std::type_identity<To>, const auto &x) { return copy_to<To>(x.transpose(1, 2)); }, x);
            check([]<typename To>(std::type_identity<To>, const auto &x,
                                  const auto &weight) { return rms_norm_to<To>(x, weight, T(0.01)); },
                  x, weight);
            // Like in attention, with a rotation for each row, and gaps between the rows
            check(
                []<typename To>(std::type_identity<To>, const auto &x, const auto &weight, const auto &cos,
                                const auto &sin) {
                    return rms_norm_and_rotate_to<To>(x.transpose(1, 2), weight, T(0.01), cos, sin);
                },
                x, weight, random({rows, n / 2}), random({rows, n / 2}));
            const auto mask = random({rows, 1, n});
            mask.slice({{0, rows}, {0, 1}, {n / 2, n - 1}}) = -std::numeric_limits<T>::infinity();
            check([]<typename To>(std::type_identity<To>, const auto &x,
                                  const auto &mask) { return masked_softmax_to<To>(x * 5, T(3), mask); },
                  x, mask);
            check([]<typename To>(std::type_identity<To>, const auto &x,
                                  const auto &y) { return silu_multiply_to<To>(x, y); },
                  x, random({4, 1}));
            check([]<typename To>(std::type_identity<To>, const auto &x,
                                  const auto &y) { return sigmoid_multiply_to<To>(x, y.template to<To>()); },
                  x, random({4, 1}).template to<Bf16>().template to<T>()); // So that y is the same in both types
            // Rows that are columns in memory
            check(
                []<typename To>(std::type_identity<To>, const auto &x, const auto &mask) {
                    return masked_softmax_to<To>(x.view({x.size() / 4, 4}).mT(), T(2), mask);
                },
                x, random({x.size() / 4}));
            check(
                []<typename To>(std::type_identity<To>, const auto &x, const auto &weight) {
                    return rms_norm_to<To>(x.view({x.size() / 4, 4}).mT(), weight, T(1));
                },
                x, random({x.size() / 4}));
        }
    }

    const auto x = random({2, 4}).template to<CUDA>();
    const auto two = random({2}).template to<CUDA>();
    const auto three = random({3}).template to<CUDA>();
    const auto four = random({4}).template to<CUDA>();
    throws_exception(std::invalid_argument, rms_norm_to<T>(x, three, T(1)));
    throws_exception(std::invalid_argument, rms_norm_and_rotate_to<T>(x, three, T(1), two, two));
    throws_exception(std::invalid_argument, rms_norm_and_rotate_to<T>(x, four, T(1), four, two));
    throws_exception(std::invalid_argument,
                     rms_norm_and_rotate_to<T>(x.slice({{0, 2}, {0, 3}}), three, T(1), two, two));
    throws_exception(std::invalid_argument, masked_softmax_to<T>(x, T(1), three));
    throws_exception(std::invalid_argument, masked_softmax_to<T>(four, T(1), x));
    throws_exception(std::invalid_argument, silu_multiply_to<T>(x, three));
}

/**
 * @brief Products with one row have their own kernel, but only for some layouts and sizes. All others have to work too.
 *
 * The numbers are small multiples of 1/8, so all sums are exact, and their order doesn't matter.
 */
void test_products_with_vector() {
    no_grad ng_;
    using Bf16 = std::bfloat16_t;
    const auto eighths = [](const extent_type &extents) {
        return (Tensor<size_t>::randint(0, 9, extents, gen).to<float>() / 8 - 0.5f).to<Bf16>();
    };
    const auto check_products = [&](const Tensor<Bf16> &x, const Tensor<Bf16> &a, const Tensor<Bf16> &b,
                                    const Tensor<Bf16> &c) {
        const auto [xa, xb, xc] = matmul_each(x.to<CUDA>(), a.to<CUDA>().mT(), b.to<CUDA>().mT(), c.to<CUDA>().mT());
        is_equal(xa.to<CPU>(), matmul(x, a.mT()));
        is_equal(xb.to<CPU>(), matmul(x, b.mT()));
        is_equal(xc.to<CPU>(), matmul(x, c.mT()));
        // With an addition, also of something that has to be broadcast
        const auto z = eighths(xa.extents()).to<float>();
        const auto last = z.select(0, 0);
        is_equal(matmul_add(x.to<CUDA>(), a.to<CUDA>().mT(), z.to<CUDA>()).to<CPU>(), matmul_add(x, a.mT(), z));
        is_equal(matmul_add(x.to<CUDA>(), a.to<CUDA>().mT(), last.copy().to<CUDA>()).to<CPU>(),
                 matmul_add(x, a.mT(), last));
        const auto gated = [&]<typename To>(std::type_identity<To>) {
            return gated_matmul_to<To>(x.to<CUDA>(), a.to<CUDA>().mT(), c.to<CUDA>().mT());
        };
        const auto on_gpu = gated(std::type_identity<float>{});
        is_close(on_gpu.to<CPU>(), silu(matmul(x, a.mT())) * matmul(x, c.mT()));
        is_equal(gated(std::type_identity<Bf16>{}).to<CPU>(), on_gpu.to<Bf16>().to<CPU>());
    };
    for (const size_t n : {8, 63, 64, 72, 256, 264, 512, 1000, 1024, 2048, 3072}) {
        for (const size_t rows : {1, 2}) {
            check_products(eighths({1, rows, n}), eighths({40, n}), eighths({1, n}), eighths({40, n}));
            check_products(eighths({rows, n}), eighths({1100, n}), eighths({7, n}), eighths({1100, n}));
        }
        // With more than 1,024 elements, several warps share each result, but only if the matrices fill whole blocks
        check_products(eighths({1, n}), eighths({40, n}), eighths({8, n}), eighths({40, n}));
    }
    // Views of larger matrices: rows with a distance of 80 elements, and starts that are aligned or aren't
    const auto x = eighths({3, 80}).to<CUDA>();
    const auto w = eighths({50, 80}).to<CUDA>();
    for (const size_t first : {0, 8, 3}) {
        const auto part = [first](const Tensor<Bf16, CUDA> &x, const size_t row, const size_t rows) {
            return x.slice({{row, row + rows}, {first, first + 72}});
        };
        const auto a = part(w, 1, 20);
        const auto b = part(w, 30, 20);
        const auto row = part(x, 2, 1);
        const auto expected = [&](const Tensor<Bf16, CUDA> &weight) {
            return matmul(row.to<CPU>().copy(), weight.to<CPU>().copy().mT());
        };
        is_equal(matmul(row, a.mT()).to<CPU>(), expected(a));
        const auto [xa, xb] = matmul_each(row, a.mT(), b.mT());
        is_equal(xa.to<CPU>(), expected(a));
        is_equal(xb.to<CPU>(), expected(b));
        is_close(gated_matmul_to<float>(row, a.mT(), b.mT()).to<CPU>(), silu(expected(a)) * expected(b));
    }
    // A matrix that isn't transposed
    const auto [xw] = matmul_each(x.slice({{0, 1}, {0, 50}}), w);
    is_equal(xw.to<CPU>(), matmul(x.to<CPU>().slice({{0, 1}, {0, 50}}), w.to<CPU>()));
    throws_exception(std::invalid_argument, matmul_each(x, w));
    throws_exception(std::invalid_argument, gated_matmul_to<float>(x, w.mT(), w.slice({{0, 9}, {0, 80}}).mT()));
}

/**
 * @brief Two products and SiLU with many rows are one kernel, if the result is in BF16. It has to round only once.
 *
 * The numbers are small multiples of 1/8, so all sums are exact, and their order doesn't matter.
 */
void test_gated_matmul() {
    no_grad ng_;
    using Bf16 = std::bfloat16_t;
    const auto eighths = [](const extent_type &extents) {
        return (Tensor<size_t>::randint(0, 9, extents, gen).to<float>() / 8 - 0.5f).to<Bf16>().to<CUDA>();
    };
    const auto check = [](const auto &x, const auto &gate, const auto &weight) {
        const auto expected = silu_multiply_to<Bf16>(matmul(x, gate), matmul(x, weight));
        is_equal(gated_matmul_to<Bf16>(x, gate, weight).template to<CPU>(), expected.template to<CPU>());
    };
    // Both weights as the halves of one, for one row and for more, which have different kernels
    for (const size_t rows : {1, 2, 47, 48, 100, 300}) {
        for (const size_t columns : {8, 33, 1200}) {
            const auto joined = eighths({2 * columns, 512});
            const auto gate = joined.slice({{0, columns}, {0, 512}}).mT();
            const auto weight = joined.slice({{columns, 2 * columns}, {0, 512}}).mT();
            for (const auto &x : {eighths({rows, 512}), eighths({1, rows, 512})}) {
                const auto expected = silu_multiply_to<Bf16>(matmul(x, gate), matmul(x, weight));
                const auto result = gated_matmul_to<Bf16>(x, joined.mT());
                is_equal(result.to<CPU>(), expected.to<CPU>());
            }
        }
    }
    // Whole tiles, parts of them, and enough rows for small and large tiles
    for (const size_t rows : {2, 16, 63, 64, 65, 128, 200, 256, 513}) {
        for (const auto &[columns, k] :
             {std::pair<size_t, size_t>{8, 8}, {33, 64}, {64, 72}, {200, 100}, {3072, 256}}) {
            const auto gate = eighths({columns, k});
            const auto weight = eighths({columns, k});
            check(eighths({rows, k}), gate.mT(), weight.mT());
            check(eighths({1, rows, k}), gate.mT(), weight.mT());
        }
    }
    // Parts of larger matrices, with starts that are aligned or aren't, weights that aren't transposed, and a batch
    const auto numbers = eighths({300, 400});
    for (const size_t first : {0, 8, 3}) {
        const auto x = numbers.slice({{5, 205}, {first, first + 96}});
        const auto gate = numbers.slice({{10, 150}, {first, first + 96}});
        const auto weight = numbers.slice({{160, 300}, {first + 96, first + 192}});
        check(x, gate.mT(), weight.mT());
        check(x, numbers.slice({{0, 96}, {first, first + 80}}), numbers.slice({{96, 192}, {first, first + 80}}));
    }
    check(eighths({3, 70, 96}), eighths({40, 96}).mT(), eighths({40, 96}).mT());
}

/**
 * @brief A product, a bias and GELU are one kernel. It has to round only once.
 *
 * The numbers are small multiples of 1/8, so all sums are exact, and their order doesn't matter.
 */
void test_matmul_add_gelu() {
    no_grad ng_;
    using Bf16 = std::bfloat16_t;
    std::mt19937 gen(42); // Its own, so that the tests after this one get the same numbers as without it
    const auto eighths = [&gen](const extent_type &extents) {
        return (Tensor<size_t>::randint(0, 9, extents, gen).to<float>() / 8 - 0.5f).to<Bf16>().to<CUDA>();
    };
    const auto check = [](const auto &x, const auto &weight, const auto &bias) {
        const auto expected = gelu(matmul_add(x, weight, bias));
        is_equal(matmul_add_gelu_to<Bf16>(x, weight, bias).template to<CPU>(),
                 expected.template to<Bf16>().template to<CPU>());
        is_equal(matmul_add_gelu_to<float>(x, weight, bias).template to<CPU>(), expected.template to<CPU>());
    };
    // Whole tiles, parts of them, and enough rows for small and large tiles
    for (const size_t rows : {1, 2, 63, 64, 65, 200, 513}) {
        for (const auto &[k, columns] :
             {std::pair<size_t, size_t>{8, 8}, {64, 33}, {72, 64}, {100, 200}, {256, 3072}, {1024, 130}}) {
            const auto weight = eighths({k, columns});
            const auto bias = eighths({columns}).to<float>();
            check(eighths({rows, k}), weight, bias);
            check(eighths({1, rows, k}), weight, bias);
        }
    }
    // A batch, whose rows are joined
    check(eighths({3, 70, 96}), eighths({96, 200}), eighths({200}).to<float>());
    // Parts of larger matrices, with starts that are aligned or aren't, and a bias with gaps
    const auto numbers = eighths({300, 400});
    const auto more = eighths({300, 2}).to<float>();
    for (const size_t first : {0, 8, 3}) {
        const auto x = numbers.slice({{5, 205}, {first, first + 96}});
        const auto weight = numbers.slice({{200, 296}, {first + 96, first + 296}});
        check(x, weight, more.slice({{first, first + 200}}).select(1, 0));
        check(x, weight, more.view({600}).slice({{first, first + 200}}));
        check(x, numbers.slice({{0, 200}, {first, first + 96}}).mT(), more.view({600}).slice({{0, 200}}));
    }
    // A batch whose rows can't be joined, a bias that has to be broadcast, and nothing at all
    check(numbers.view({3, 100, 400}).slice({{0, 3}, {0, 50}}), eighths({400, 40}), eighths({40}).to<float>());
    check(numbers, eighths({400, 40}), eighths({1}).to<float>());
    check(eighths({5, 0}), eighths({0, 40}), eighths({40}).to<float>());
    check(eighths({0, 8}), eighths({8, 40}), eighths({40}).to<float>());
    throws_exception(std::invalid_argument, matmul_add_gelu_to<Bf16>(numbers, numbers, more.view({600})));
}

/**
 * @brief Products that normalize their row first give the same as a norm and then a product
 *
 * Only the rounding errors can be different, because the kernels don't add up all sums in the same order, and some
 * divide by the size of the row after the product.
 */
void test_normalized_products() {
    no_grad ng_;
    using Bf16 = std::bfloat16_t;
    const auto randn = [](const extent_type &extents) { return Tensor<float>::randn(extents, gen).to<CUDA>(); };
    const auto are_near = [](const auto &x, const auto &y, const float error) {
        return std::ranges::equal(
            x.template to<float>().template to<CPU>(), y.template to<float>().template to<CPU>(),
            [&](const float a, const float b) { return a == b || std::abs(a - b) <= error + std::abs(b) / 128; });
    };
    const auto check = [&](const RmsNormed<float, CUDA> &x, const Tensor<Bf16, CUDA> &a, const Tensor<Bf16, CUDA> &b) {
        const auto normed = x.to<Bf16>();
        // The sums are about as large as the root of their number of terms, and a gate multiplies two of them
        const auto n = static_cast<float>(x.extents(x.x.rank() - 1));
        const float error = 0.01f * std::sqrt(n);
        const auto [xa, xb, xc] = matmul_each(x, a, b, a);
        const auto [ya, yb, yc] = matmul_each(normed, a, b, a);
        is_equal(are_near(xa, ya, error), true);
        is_equal(are_near(xb, yb, error), true);
        is_equal(are_near(xc, yc, error), true);
        is_equal(are_near(matmul_each(x, a)[0], ya, error), true);
        is_equal(are_near(gated_matmul_to<Bf16>(x, a, a), gated_matmul_to<Bf16>(normed, a, a), 0.05f * n), true);
        is_equal(are_near(gated_matmul_to<float>(x, b, b), gated_matmul_to<float>(normed, b, b), 0.05f * n), true);
    };
    // Rows with more than 4,096 elements are too long for this kernel, and the last sizes aren't a multiple of 8
    for (const size_t n : {8, 64, 512, 1000, 1024, 1032, 2048, 2560, 4096, 4104, 8192, 63, 1020}) {
        const auto a = randn({41, n}).to<Bf16>().mT();
        const auto b = randn({7, n}).to<Bf16>().mT();
        for (const size_t rows : {1, 3}) {
            check({randn({1, rows, n}), randn({n}), 0.01f}, a, b);
        }
        check({randn({1, n}) * 0, randn({n}), 1e-6f}, a, b);
    }
    // Views that start at a multiple of 16 bytes or not, and the wrong number of weights
    const auto a = randn({41, 1024}).to<Bf16>().mT();
    const auto numbers = randn({3000});
    for (const size_t first : {4, 5}) {
        const auto part = numbers.slice({{first, first + 1024}});
        check({part.view({1, 1024}), randn({1024}), 0.01f}, a, a);
        check({randn({1, 1024}), part, 0.01f}, a, a);
    }
    const RmsNormed<float, CUDA> wrong{randn({1, 1024}), randn({512}), 0.01f};
    throws_exception(std::invalid_argument, matmul_each(wrong, a));
    throws_exception(std::invalid_argument, gated_matmul_to<Bf16>(wrong, a, a));
}

/**
 * @brief Products of several rows with something before or after them, which are one kernel for up to 16 rows
 *
 * All numbers in a row have the same size, a power of 2, so that nothing is rounded: not even a norm. The results must
 * be the same on each device, no matter how many warps share a sum.
 */
void test_products_of_rows() {
    no_grad ng_;
    using Bf16 = std::bfloat16_t;
    const auto randint = [](const size_t end, const extent_type &extents) {
        return Tensor<size_t>::randint(0, end, extents, gen).to<float>();
    };
    const auto eighths = [&](const extent_type &extents) { return randint(9, extents) / 8 - 0.5f; };
    const auto check = [&](const size_t rows, const size_t n, const size_t columns) {
        const auto signs = randint(2, {1, rows, n}) * 2 - 1;
        const auto r = randint(3, {rows, 1});
        const auto x = signs * (r * (r + 1) / 2 + 1); // 1, 2 or 4 times as large
        const auto norm_weight = eighths({n});
        const auto normed = (signs * norm_weight).to<Bf16>();
        const auto weight = eighths({2 * columns, n}).to<Bf16>();
        const auto before = eighths({1, rows, 2 * columns});
        const auto gpu_weight = weight.to<CUDA>().mT();
        const RmsNormed<float, CUDA> gpu_x{x.to<CUDA>(), norm_weight.to<CUDA>(), 0};
        const auto product = matmul(normed, weight.mT());

        is_equal(matmul_each(gpu_x, gpu_weight)[0].to<CPU>(), product);
        is_equal(matmul_add(normed.to<CUDA>(), gpu_weight, before.to<CUDA>()).to<CPU>(), product + before);
        const auto half = [&](const size_t i) {
            return product.slice({{0, 1}, {0, rows}, {i * columns, (i + 1) * columns}}).copy().to<CUDA>();
        };
        const auto gated = silu_multiply_to<Bf16>(half(0), half(1)).to<CPU>();
        is_equal(gated_matmul_to<Bf16>(gpu_x, gpu_weight).to<CPU>(), gated);
        is_equal(gated_matmul_to<Bf16>(normed.to<CUDA>(), gpu_weight).to<CPU>(), gated);
    };
    for (const size_t rows : {1, 2, 8, 9, 16, 17, 64, 65, 300}) {
        for (const size_t n : {8, 64, 72, 1024, 2048, 3000}) {
            check(rows, n, 20);
            check(rows, n, 33);
        }
        check(rows, 1024, 512);
        check(rows, 1024, 3072);
    }
    // A gate and a weight with different distances between their columns
    const auto rows = eighths({8, 64}).to<Bf16>();
    const auto gate = eighths({40, 64}).to<Bf16>();
    const auto wide = eighths({40, 80}).to<Bf16>();
    const auto part = [](const auto &x) { return x.slice({{0, 40}, {8, 72}}); };
    is_equal(gated_matmul_to<Bf16>(rows.to<CUDA>(), gate.to<CUDA>().mT(), part(wide.to<CUDA>()).mT()).to<CPU>(),
             silu_multiply_to<Bf16>(matmul(rows, gate.mT()).to<CUDA>(), matmul(rows, part(wide).copy().mT()).to<CUDA>())
                 .to<CPU>());
    // The same in a graph, several times
    const auto x = eighths({8, 1024}).to<Bf16>().to<CUDA>();
    const auto weight = eighths({128, 1024}).to<Bf16>().to<CUDA>().mT();
    const auto before = eighths({8, 128}).to<CUDA>();
    const auto expected = matmul_add(x, weight, before).to<CPU>();
    Tensor<float, CUDA> result({8, 128});
    CudaGraph graph([&] { result = matmul_add(x, weight, before); });
    for (int i = 0; i < 20; ++i) {
        graph.run();
        is_equal(result.to<CPU>(), expected);
    }
}

/**
 * @brief A few long rows are divided into parts. The result must not depend on where the largest element is.
 */
void test_argmax_of_long_rows() {
    for (const size_t n : {255, 512, 513, 5000, 151936}) {
        auto x = Tensor<float>::randn({3, n}, gen);
        const auto check = [&] {
            const auto on_gpu = x.to<CUDA>();
            is_equal(on_gpu.argmax(1).to<CPU>(), x.argmax(1));
            is_equal(on_gpu.select(0, 1).argmax(0).item(), x.select(0, 1).argmax(0).item());
            is_equal(on_gpu.mT().copy().argmax(0).to<CPU>(), x.argmax(1)); // With gaps between the elements
        };
        check();
        for (const size_t i : {size_t{0}, n / 3, n / 2, n - 2, n - 1}) {
            auto one = x.copy();
            one.at(0, i) = one.at(2, n - 1 - i) = 100;
            is_equal(one.to<CUDA>().argmax(1).to<CPU>(), one.argmax(1));
        }
        // The first one of several counts, in the same part and in different ones
        x.at(0, 0) = x.at(0, n - 1) = 100;
        x.at(1, n - 2) = x.at(1, n - 1) = 100;
        x.at(2, n / 2) = x.at(2, n / 2 + 1) = 100;
        check();
        x.at(1, n / 3) = x.at(1, n - 1) = std::numeric_limits<float>::quiet_NaN();
        check();
        for (const float number : {-2.f, -std::numeric_limits<float>::infinity()}) {
            x = Tensor<float>::ones({3, n}) * number;
            check(); // All are the same
        }
    }
    // More rows than blocks that can run at once
    const auto many = Tensor<float>::randn({150, 20000}, gen);
    is_equal(many.to<CUDA>().argmax(1).to<CPU>(), many.argmax(1));
}

/**
 * @brief New tokens of several texts, one or many for each, compared with the CPU
 */
template <typename To, size_t n>
void test_attend_with_cache() {
    no_grad ng_;
    constexpr size_t context = 600;
    size_t num_different = 0; // Rows with large scores in BF16, see below
    const auto randn = [](const extent_type &extents) { return Tensor<float>::randn(extents, gen); };
    for (const auto &[heads, shared, num_places] :
         {std::array<size_t, 3>{16, 8, 1}, {16, 8, 5}, {2, 1, 1}, {2, 1, 40}, {12, 3, 2}}) {
        const auto keys = randn({num_places, shared, context, n}).template to<To>();
        const auto values = randn(keys.extents()).template to<To>();
        const auto gpu_keys = keys.template to<CUDA>();
        const auto gpu_values = values.template to<CUDA>();
        const auto check = [&](const std::vector<size_t> &positions, const std::vector<size_t> &places,
                               const float scale, const size_t num_single, const std::vector<size_t> &parts) {
            const size_t texts = positions.size();
            const TokenHeads<float, CPU> token{.queries = randn({texts, heads, n}),
                                               .keys = randn({texts, shared, n}),
                                               .values = randn({texts, shared, n}),
                                               .query_weight = randn({n}) * scale,
                                               .key_weight = randn({n}),
                                               .eps = 0.01f,
                                               .cos = randn({texts, n / 2}),
                                               .sin = randn({texts, n / 2}),
                                               .position = Tensor<size_t>({texts}, positions),
                                               .place = Tensor<size_t>({texts}, places),
                                               .groups = TokenGroups<CPU>(num_single, parts)};
            const TokenHeads<float, CUDA> on_gpu{.queries = token.queries.to<CUDA>(),
                                                 .keys = token.keys.to<CUDA>(),
                                                 .values = token.values.to<CUDA>(),
                                                 .query_weight = token.query_weight.to<CUDA>(),
                                                 .key_weight = token.key_weight.to<CUDA>(),
                                                 .eps = token.eps,
                                                 .cos = token.cos.to<CUDA>(),
                                                 .sin = token.sin.to<CUDA>(),
                                                 .position = token.position.to<CUDA>(),
                                                 .place = token.place.to<CUDA>(),
                                                 .groups = TokenGroups<CUDA>(num_single, parts)};
            const auto result = attend_with_cache(on_gpu, gpu_keys, gpu_values).template to<CPU>();
            const auto expected = attend_with_cache(token, keys, values);
            const auto are_near = [](const Tensor<To> &x, const Tensor<To> &y, const float error,
                                     const float relative) {
                return std::ranges::equal(
                    x.template to<float>(), y.template to<float>(),
                    [&](const float a, const float b) { return std::abs(a - b) <= error + relative * std::abs(b); });
            };
            // With BF16, a number can be rounded in the other direction, which is a step of at most 1 / 128 of it. The
            // CPU also rounds the shares, so the results are a bit more different.
            constexpr bool is_float = std::same_as<To, float>;
            constexpr float step = is_float ? 0 : 1.f / 128;
            // In float, larger scores have larger rounding errors, on both devices.
            const float float_error = scale > 1 ? 3e-4f : 1e-4f;
            if (is_float || scale == 1) {
                is_equal(are_near(result, expected, is_float ? float_error : 0.02f, step), true);
            } else {
                // If a number of a query is almost exactly between two numbers of BF16, the CPU and the GPU can round
                // it differently. Large scores magnify this, so that the whole row is different.
                const extent_type rows = {texts * heads, n};
                for (size_t row = 0; row < rows[0]; ++row) {
                    num_different +=
                        !are_near(result.view(rows).select(0, row), expected.view(rows).select(0, row), 0.02f, step);
                }
            }
            is_equal(are_near(gpu_keys.template to<CPU>(), keys, 1e-5, step), true);
            is_equal(gpu_values.template to<CPU>(), values);

            // The same tokens again, but now the queries, keys and values of each token are next to each other
            const Tensor<float, CUDA> all({texts, heads + 2 * shared, n});
            const auto part = [&](const size_t first, const size_t count) {
                return all.slice({{0, texts}, {first, first + count}, {0, n}});
            };
            auto joined = on_gpu;
            joined.queries = part(0, heads);
            joined.keys = part(heads, shared);
            joined.values = part(heads + shared, shared);
            joined.queries += on_gpu.queries;
            joined.keys += on_gpu.keys;
            joined.values += on_gpu.values;
            is_equal(attend_with_cache(joined, gpu_keys, gpu_values).template to<CPU>(), result);
            is_equal(gpu_values.template to<CPU>(), values);
        };
        const std::vector<size_t> interesting = {0, 1, 2, 7, 8, 9, 31, 63, 64, 65, 255, 256, 511, 598, 599};
        if (num_places == 1) {
            for (const size_t position : interesting) {
                check({position}, {0}, 1, 1, {});
                check({position}, {0}, 30, 1, {}); // One key gets almost everything
            }
            // A part of a prompt after some other tokens
            for (const auto &[before, count] : std::vector<std::array<size_t, 2>>{{0, 1},
                                                                                  {0, 2},
                                                                                  {0, 15},
                                                                                  {0, 16},
                                                                                  {0, 17},
                                                                                  {1, 63},
                                                                                  {47, 17},
                                                                                  {48, 16},
                                                                                  {63, 2},
                                                                                  {100, 200},
                                                                                  {0, 600},
                                                                                  {599, 1}}) {
                std::vector<size_t> positions(count);
                std::ranges::iota(positions, before);
                check(positions, std::vector<size_t>(count, 0), 1, 0, {count});
                check(positions, std::vector<size_t>(count, 0), 30, 0, {count});
            }
            continue;
        }
        // Two texts with one new token, and then parts of all others
        if (num_places > 2) {
            std::vector<size_t> positions = {37, 599};
            std::vector<size_t> places = {1, 0};
            std::vector<size_t> parts;
            for (size_t place = num_places - 1; place > 1; --place) {
                parts.push_back(1 + 23 * place % 50);
                for (size_t i = 0; i < parts.back(); ++i) {
                    positions.push_back(70 * (place % 7) + i);
                    places.push_back(place);
                }
            }
            check(positions, places, 1, 2, parts);
            check(positions, places, 30, 2, parts);
        }
        // Texts of different lengths, in places without any order
        std::vector<size_t> places(num_places);
        std::ranges::iota(places, 0);
        for (size_t texts = 1; texts <= num_places; texts = texts < 5 ? texts + 1 : 2 * texts) {
            std::ranges::shuffle(places, gen);
            std::vector<size_t> positions(texts);
            for (size_t &position : positions) {
                position = interesting[std::uniform_int_distribution<size_t>(0, interesting.size() - 1)(gen)];
            }
            const std::vector<size_t> used(places.begin(), places.begin() + static_cast<ssize_t>(texts));
            check(positions, used, 1, texts, {});
            check(positions, used, 30, texts, {});
        }
    }
    // So far, it was at most one row in a call of this function
    is_equal(num_different <= 3, true);
}

/**
 * @brief Everything that attend_with_cache() can't do is an error
 */
void test_attend_errors() {
    no_grad ng_;
    const auto attend = [](const size_t heads, const size_t shared, const size_t n, const std::vector<size_t> &position,
                           const std::vector<size_t> &place) {
        const auto zeros = [](const extent_type &extents) { return Tensor<float, CUDA>::zeros(extents); };
        const size_t texts = position.size();
        const TokenHeads<float, CUDA> token{.queries = zeros({texts, heads, n}),
                                            .keys = zeros({texts, shared, n}),
                                            .values = zeros({texts, shared, n}),
                                            .query_weight = zeros({n}),
                                            .key_weight = zeros({n}),
                                            .eps = 1,
                                            .cos = zeros({texts, n / 2}),
                                            .sin = zeros({texts, n / 2}),
                                            .position = Tensor<size_t>({texts}, position).to<CUDA>(),
                                            .place = Tensor<size_t>({place.size()}, place).to<CUDA>()};
        return attend_with_cache(token, zeros({3, shared, 20, n}), zeros({3, shared, 20, n})).to<CPU>();
    };
    is_equal(attend(4, 2, 128, {19}, {2}), Tensor<float>({1, 4, 128}));
    is_equal(attend(4, 2, 128, {19, 0}, {2, 1}), Tensor<float>({2, 4, 128}));
    throws_exception(std::out_of_range, attend(4, 2, 128, {20}, {0}));
    throws_exception(std::out_of_range, attend(4, 2, 128, {3, 20}, {0, 1}));
    throws_exception(std::out_of_range, attend(4, 2, 128, {0}, {3}));
    throws_exception(std::out_of_range, attend(4, 2, 128, {19, 19}, {1, SIZE_MAX}));
    throws_exception(std::invalid_argument, attend(4, 2, 128, {0, 0}, {0}));
    throws_exception(std::invalid_argument, attend(4, 2, 64, {0}, {0})); // No kernel for this size
    throws_exception(std::invalid_argument, attend(2, 2, 128, {0}, {0}));
    throws_exception(std::invalid_argument, attend(3, 2, 128, {0}, {0}));
}

/**
 * @brief A product, an addition and a norm, compared with separate kernels
 */
void test_matmul_add_normed() {
    no_grad ng_;
    using BF16 = std::bfloat16_t;
    for (const size_t rows : {1, 3, 20, 33}) {
        for (const size_t columns : {8, 12, 1024, 2560, 8192, 8196, 30}) {
            const auto randn = [](const extent_type &extents) { return Tensor<float>::randn(extents, gen); };
            const auto x = randn({1, rows, 64}).to<BF16>().to<CUDA>();
            const auto weight = randn({columns, 64}).to<BF16>().to<CUDA>().mT();
            const auto z = randn({1, rows, columns}).to<CUDA>();
            const auto norm_weight = randn({columns}).to<CUDA>();
            const auto normed = matmul_add_normed(x, weight, z, norm_weight, 0.01f);
            const auto sum = matmul_add(x, weight, z);
            const auto near = [](const auto &x, const auto &y, const float limit) {
                const auto difference =
                    x.template to<float>().template to<CPU>() - y.template to<float>().template to<CPU>();
                return (difference * difference).view({difference.size()}).max(0).values.item() < limit * limit;
            };
            is_equal(near(normed.x, sum, 1e-4f), true);
            is_equal(near(normed.to<BF16>(), rms_norm_to<BF16>(sum, norm_weight, 0.01f), 0.02f), true);
            const bool is_fused = rows > lofi::MAX_FEW_ROWS && columns % 4 == 0 && columns <= lofi::MAX_NORMALIZED_SUM;
            is_equal(normed.result.size() > 0, is_fused);
        }
    }
}

/**
 * @brief Linear attention for new tokens of several texts, compared with the CPU
 */
template <typename InProducts>
void test_linear_attention() {
    no_grad ng_;
    constexpr size_t n = lofi::LINEAR_HEAD_SIZE;
    constexpr size_t mixed_tokens = lofi::MIXED_TOKENS;
    constexpr size_t num_places = 5;
    const auto randn = [](const extent_type &extents) { return Tensor<float>::randn(extents, gen); };
    for (const auto &[key_heads, value_heads] : {std::array<size_t, 2>{2, 2}, {2, 6}, {1, 3}}) {
        const size_t channels = (2 * key_heads + value_heads) * n;
        const LinearMemory<float, CPU> memory(num_places, key_heads, value_heads, n, mixed_tokens);
        const LinearMemory<float, CUDA> gpu_memory(num_places, key_heads, value_heads, n, mixed_tokens);
        const auto mix = randn({channels, mixed_tokens});
        const auto rate = randn({value_heads}).exp();
        const auto rate_bias = randn({value_heads}) - 3.f;
        std::array<size_t, num_places> sizes{};
        // Each step reads some new tokens of each text. The first ones of all texts have a single one.
        const auto step = [&](const size_t num_single, const std::vector<size_t> &parts) {
            std::vector<size_t> positions;
            std::vector<size_t> places;
            for (size_t text = 0; text < num_single + parts.size(); ++text) {
                const size_t place = num_places - 1 - text;
                for (size_t i = 0; i < (text < num_single ? 1 : parts[text - num_single]); ++i) {
                    positions.push_back(sizes[place]++);
                    places.push_back(place);
                }
            }
            const size_t tokens = positions.size();
            // One product computes all of them
            const auto all = randn({tokens, channels + 2 * value_heads});
            const auto compute = [&]<Device D>(std::integral_constant<Device, D>,
                                               const LinearMemory<float, D> &memory) {
                const auto on_device = all.template to<D>();
                const auto part = [&](const size_t first, const size_t count) {
                    return on_device.slice({{0, tokens}, {first, first + count}});
                };
                return linear_attention<InProducts>(
                           LinearTokens<float, D>{.queries_keys_values = part(0, channels),
                                                  .key_heads = key_heads,
                                                  .head_size = n,
                                                  .mix = mix.template to<D>(),
                                                  .decay = part(channels, value_heads),
                                                  .step = part(channels + value_heads, value_heads),
                                                  .rate = rate.template to<D>(),
                                                  .rate_bias = rate_bias.template to<D>(),
                                                  .position = Tensor<size_t>({tokens}, positions).template to<D>(),
                                                  .place = Tensor<size_t>({tokens}, places).template to<D>(),
                                                  .groups = TokenGroups<D>(num_single, parts)},
                           memory)
                    .template to<CPU>();
            };
            const auto near = [](const Tensor<float> &x, const Tensor<float> &y) {
                if constexpr (std::is_same_v<InProducts, float>) {
                    return std::ranges::equal(x, y,
                                              [](const float a, const float b) { return std::abs(a - b) < 2e-5f; });
                } else { // The inputs of products are rounded
                    const auto difference = x - y;
                    return (difference * difference).sum().item() < 1e-4f * (y * y).sum().item();
                }
            };
            const auto expected = compute(std::integral_constant<Device, CPU>{}, memory);
            is_equal(near(compute(std::integral_constant<Device, CUDA>{}, gpu_memory), expected), true);
            is_equal(near(gpu_memory.matrices.to<CPU>(), memory.matrices), true);
            is_equal(gpu_memory.recent.to<CPU>(), memory.recent);
        };
        step(5, {});
        step(5, {});
        step(1, {2, 3});
        step(0, {1, 4, 5, 17});
        step(0, {16, 32});
        step(5, {});
        step(2, {100});
        sizes[4] = 0; // Another text in the same place
        step(3, {7});
        step(1, {});
    }
    // An index that is out of range is an error, and doesn't write anywhere
    const LinearMemory<float, CUDA> memory(2, 1, 1, n, mixed_tokens);
    const auto attend = [&](const size_t place) {
        const auto zeros = [](const extent_type &extents) { return Tensor<float, CUDA>::zeros(extents); };
        return linear_attention(LinearTokens<float, CUDA>{.queries_keys_values = zeros({1, 3 * n}),
                                                          .key_heads = 1,
                                                          .head_size = n,
                                                          .mix = zeros({3 * n, mixed_tokens}),
                                                          .decay = zeros({1, 1}),
                                                          .step = zeros({1, 1}),
                                                          .rate = zeros({1}),
                                                          .rate_bias = zeros({1}),
                                                          .position = Tensor<size_t, CUDA>({1}),
                                                          .place = Tensor<size_t>({1}, {place}).to<CUDA>()},
                                memory)
            .to<CPU>();
    };
    is_equal(attend(1), Tensor<float>({1, 1, n}));
    throws_exception(std::out_of_range, attend(2));
}

/**
 * @brief A graph has to compute the same as the function that was recorded, each time it runs
 */
void test_graph() {
    using Floats = Tensor<float, CUDA>;
    const auto random = [](const extent_type &extents) { return Tensor<float>::randn(extents, gen); };
    {
        no_grad ng_;
        std::mt19937 model_gen(6);
        const CausalSelfAttention<float, CUDA> attention(8, 2, model_gen);
        const Floats mask({5, 5});
        Floats x({3, 5, 8}); // Doesn't have memory yet. The graph must not set it to 0.
        std::optional<Floats> out;
        std::optional<CudaGraph> graph(std::in_place, [&] { out = gelu(attention(x, mask)).softmax(2); });
        for (int i = 0; i < 3; ++i) {
            const auto values = random({3, 5, 8});
            x.copy_from(values);
            graph->run();
            is_equal(out->to<CPU>(), gelu(attention(values.to<CUDA>(), mask)).softmax(2).to<CPU>());
        }
        // The result still exists without the graph, and new tensors don't use its memory
        const auto before = out->to<CPU>();
        graph.reset();
        const auto other = random({3, 5, 8}).to<CUDA>() + 1;
        is_equal(out->to<CPU>(), before);
    }
    {
        // Tensors from outside that the function replaces are kept for the graph
        no_grad ng_;
        const auto start = random({100});
        auto x = start.to<CUDA>() + 0;
        auto sum = Floats::zeros({});
        const CudaGraph graph([&] {
            x = x * 2;
            x = x + 1;
            sum += x.sum();
        });
        const auto other = random({100}).to<CUDA>() + 0;
        graph.run();
        graph.run();
        is_equal(x.to<CPU>(), start * 2 + 1);
        is_close(sum.item(), 2 * x.sum().item());
    }
    {
        // Training: the second and third step with a graph
        const auto input = random({6, 4});
        const auto train = [&](const bool use_graph) {
            std::mt19937 model_gen(7);
            const Linear<float, CUDA> model(4, 3, model_gen);
            Floats x({6, 4}); // Not input.to<CUDA>(), whose gradient would be copied to the CPU
            x.copy_from(input);
            const auto step = [&] {
                const auto loss = (model(x) - 1).pow(2).mean();
                loss.zero_grad();
                loss.backward();
                no_grad ng_;
                for (auto parameter : model.parameters()) {
                    parameter -= 0.1f * parameter.grad();
                }
            };
            if (use_graph) {
                throws_exception(std::logic_error, CudaGraph{step}); // There are no gradients yet
            }
            step();
            const auto second = use_graph ? std::optional<CudaGraph>(std::in_place, step) : std::nullopt;
            for (int i = 0; i < 2; ++i) {
                use_graph ? second->run() : step();
            }
            return std::pair{model.weight.to<CPU>(), model.bias->to<CPU>()};
        };
        auto [weight, bias] = train(false);
        auto [graph_weight, graph_bias] = train(true);
        is_equal(graph_weight, weight);
        is_equal(graph_bias, bias);
    }

    // Copies to and from the CPU can't be repeated. After an error, everything works as before.
    const auto x = Floats::ones({4});
    throws_exception(std::logic_error, CudaGraph([&] { x.sum().item(); }));
    throws_exception(std::logic_error, CudaGraph([&] { random({4}).to<CUDA>(); }));
    throws_exception(std::logic_error, CudaGraph([&] { CudaGraph([&] { x.sum(); }); }));
    is_equal(x.sum().item(), 4.f);

    // An index that is out of range is still reported
    no_grad ng_;
    Tensor<size_t, CUDA> index({2});
    std::optional<Floats> selected;
    const CudaGraph graph([&] { selected = x[index]; });
    index.copy_from(Tensor<size_t>({2}, {0, 4}));
    graph.run();
    throws_exception(std::out_of_range, selected->to<CPU>());
}

/**
 * @brief A kernel can't throw, so the next copy to the CPU does
 */
void test_wrong_index() {
    const auto x = Tensor<float>({3, 2}, {1, 2, 3, 4, 5, 6}).to<CUDA>();
    for (const size_t wrong : {size_t{3}, std::numeric_limits<size_t>::max()}) {
        const auto selected = x[Tensor<size_t>({2}, {1, wrong}).to<CUDA>()];
        throws_exception(std::out_of_range, selected.to<CPU>());
    }
    // It is only reported once, and later results are right
    is_equal(x[Tensor<size_t>({1}, {2}).to<CUDA>()].to<CPU>(), Tensor<float>({1, 2}, {5, 6}));
    throws_exception(std::invalid_argument, x.gather(0, Tensor<size_t>({2}, {0, 1}).to<CUDA>()));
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
    test_conversions<float>();
    test_conversions<double>();
    test_fill<float>();
    test_fill<double>();
    test_gradients<float>();
    test_gradients<double>();
    test_elementwise<float>();
    test_elementwise<double>();
    test_sums<float>();
    test_sums<double>();
    test_max<float>();
    test_max<double>();
    test_indexing<float>();
    test_indexing<double>();
    test_matmul<float>();
    test_matmul<double>();
    test_tensor_cores<float>();
    test_tensor_cores<double>();
    test_matmul_in_bf16();
    test_layers();
    test_copy_parameters();
    test_save();
    test_layers_in_bf16();
    test_rows<float>();
    test_rows<double>();
    test_fused<float>();
    test_fused<double>();
    test_products_with_vector();
    test_gated_matmul();
    test_matmul_add_gelu();
    test_normalized_products();
    test_products_of_rows();
    test_argmax_of_long_rows();
    test_attend_with_cache<float, 128>();
    test_attend_with_cache<float, 256>();
    test_attend_with_cache<std::bfloat16_t, 128>();
    test_attend_with_cache<std::bfloat16_t, 256>();
    test_attend_errors();
    test_matmul_add_normed();
    test_linear_attention<float>();
    test_linear_attention<std::bfloat16_t>();
    test_graph();
    test_wrong_index();
    test_in_place();
    test_changed_values();
    test_memory();
    test_errors();

    return report_results(argv[0]);
}
