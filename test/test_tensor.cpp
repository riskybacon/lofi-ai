#include <algorithm>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <stdfloat>
#include <vector>

#include <lofi/fused.hpp>
#include <lofi/tensor.hpp>
#include <lofi/test_helper.hpp>

// Fill a tensor with some values, must be deterministic between platforms
template <typename T>
void fill_tensor(Tensor<T> &tensor, const T offset = static_cast<T>(0)) {
    T val(offset);

    for (auto &t_i : tensor) {
        t_i = val;
        val += static_cast<T>(1);
    }
}

// `a.select(0, 1) = 5` changes a, but `a.select(0, 1) = b` would only change the temporary view
static_assert(std::is_assignable_v<Tensor<float>, float>);
static_assert(!std::is_assignable_v<Tensor<float>, Tensor<float>>);
static_assert(std::copyable<Tensor<float>>);

// These would lose everything after the decimal point
template <typename T>
concept has_functions = requires(Tensor<T> a) {
    a.exp();
    a.log();
    a.tanh();
    a.erf();
    gelu(a);
    a.pow(2);
};
static_assert(has_functions<float>);
static_assert(!has_functions<size_t>);

template <typename T>
void test_iterator_traits() {
    using elements_t = Tensor<T>;
    using iterator_t = typename elements_t::Iterator;
    static_assert(std::input_or_output_iterator<iterator_t>);
    static_assert(std::ranges::input_range<elements_t>);
}

/**
 * @brief Check each element of out against func(a, b), with a and b broadcast by hand
 */
template <typename T, typename Func>
void check_binary(const Tensor<T> &out, const Tensor<T> &a, const Tensor<T> &b, Func func) {
    Tensor<T> expected(or_throw(broadcast_extents(a.extents(), b.extents())));
    for (auto [expected_i, a_i, b_i] :
         zip(expected, a.broadcast(expected.extents()), b.broadcast(expected.extents()))) {
        expected_i = func(a_i, b_i);
    }
    is_close(out, expected);
}

template <typename T>
void test_math() {
    Tensor<T> a({3, 4, 5});
    fill_tensor(a, static_cast<T>(1));

    const std::vector<extent_type> others = {{3, 4, 5}, {5}, {4, 1}, {3, 1, 1}, {1}, {1, 4, 5}, {2, 1, 1, 1}, {}};
    for (const auto &extents : others) {
        Tensor<T> b(extents);
        fill_tensor(b, static_cast<T>(2));

        check_binary(a + b, a, b, std::plus{});
        check_binary(a - b, a, b, std::minus{});
        check_binary(a * b, a, b, std::multiplies{});
        check_binary(a / b, a, b, std::divides{});
        check_binary(b - a, b, a, std::minus{});
        check_binary(b / a, b, a, std::divides{});
    }

    // Views with gaps, and in another order
    const auto part = a.slice({{0, 3}, {1, 3}, {1, 4}});
    const auto swapped = a.view({3, 5, 4}).slice({{0, 3}, {0, 3}, {0, 2}}).transpose(1, 2);
    check_binary(part * swapped, part, swapped, std::multiplies{});
    check_binary(a.transpose(0, 2) + a.view({5, 4, 3}), a.transpose(0, 2), a.view({5, 4, 3}), std::plus{});

    throws_exception(std::invalid_argument, a + Tensor<T>({4}));
    is_equal((a.slice({{1, 1}}) * a.slice({{1, 1}})).size(), 0);
}

template <typename T>
void test_scalar_math() {
    Tensor<T> a({2, 3});
    fill_tensor(a, static_cast<T>(1));

    is_equal(a + 2, std::vector<T>({3, 4, 5, 6, 7, 8}));
    is_equal(2 + a, std::vector<T>({3, 4, 5, 6, 7, 8}));
    is_equal(a - 1, std::vector<T>({0, 1, 2, 3, 4, 5}));
    is_equal(1 - a, std::vector<T>({0, -1, -2, -3, -4, -5}));
    is_equal(a * 2, std::vector<T>({2, 4, 6, 8, 10, 12}));
    is_equal(2 * a, std::vector<T>({2, 4, 6, 8, 10, 12}));
    is_equal(a / 2, std::vector<T>({0.5, 1, 1.5, 2, 2.5, 3}));
    is_equal(6 / a.slice({{0, 1}}), std::vector<T>({6, 3, 2}));
    is_equal(-a, std::vector<T>({-1, -2, -3, -4, -5, -6}));
}

template <typename T>
void test_functions() {
    Tensor<T> a({2, 3});
    fill_tensor(a, static_cast<T>(1));

    for (auto [exp_i, log_i, tanh_i, erf_i, pow_i, a_i] : zip(a.exp(), a.log(), a.tanh(), a.erf(), a.pow(-2), a)) {
        is_close(exp_i, std::exp(a_i));
        is_close(log_i, std::log(a_i));
        is_close(tanh_i, std::tanh(a_i));
        is_close(erf_i, std::erf(a_i));
        is_close(pow_i, 1 / (a_i * a_i));
    }
}

template <typename T>
void test_copy() {
    Tensor<T> a({2, 3});
    fill_tensor(a);

    // In the order of the view, and stored in that order
    const auto swapped = a.transpose(0, 1);
    const auto copy = swapped.copy();
    is_equal(copy, std::vector<T>({0, 3, 1, 4, 2, 5}));
    is_equal(copy.layout(), Layout::create({3, 2}).value());
    throws_exception(std::invalid_argument, swapped.view({6}));
    is_equal(copy.view({6}), std::vector<T>({0, 3, 1, 4, 2, 5}));

    // Doesn't use the same elements
    a = 7;
    is_equal(copy.at(1, 0), static_cast<T>(1));
}

template <typename T>
void test_sum() {
    Tensor<T> a({2, 3});
    fill_tensor(a);

    is_equal(a.sum(), std::vector<T>({15}));
    is_equal(a.sum().rank(), 0);
    is_equal(a.sum(0), std::vector<T>({3, 5, 7}));
    is_equal(a.sum(1), std::vector<T>({3, 12}));
    is_equal(a.sum(1).extents(), std::vector<size_t>({2}));
    is_equal(a.sum(1, KeepDim::True).extents(), std::vector<size_t>({2, 1}));
    is_equal(a.mean(), std::vector<T>({2.5}));
    is_equal(a.mean(0), std::vector<T>({1.5, 2.5, 3.5}));
    throws_exception(std::out_of_range, a.sum(2));

    // Views, and more dimensions
    is_equal(a.transpose(0, 1).sum(0), std::vector<T>({3, 12}));
    is_equal(a.broadcast({4, 2, 3}).sum(0), std::vector<T>({0, 4, 8, 12, 16, 20}));
    is_equal(a.view({1, 2, 3, 1}).sum(2), std::vector<T>({3, 12}));

    // The sum of nothing is 0
    is_equal(Tensor<T>({2, 0}).sum(1), std::vector<T>({0, 0}));
    is_equal(Tensor<T>({2, 0}).sum(0).size(), 0);
    is_equal(Tensor<T>().sum(), std::vector<T>({0}));
}

template <typename T>
void test_select_with_indexes() {
    Tensor<T> a({3, 4});
    fill_tensor(a);

    // Rows, which can repeat
    is_equal(a[Tensor<size_t>({2}, {2, 0})], std::vector<T>({8, 9, 10, 11, 0, 1, 2, 3}));
    const auto rows = a[Tensor<size_t>({2, 3}, {0, 1, 2, 1, 1, 0})];
    is_equal(rows.extents(), std::vector<size_t>({2, 3, 4}));
    is_equal(rows.select(0, 1), std::vector<T>({4, 5, 6, 7, 4, 5, 6, 7, 0, 1, 2, 3}));
    is_equal(a[Tensor<size_t>({}, {1})], std::vector<T>({4, 5, 6, 7}));
    is_equal(a.select(1, 1)[Tensor<size_t>({2}, {2, 1})], std::vector<T>({9, 5}));
    is_equal(a.transpose(0, 1)[Tensor<size_t>({1}, {3})], std::vector<T>({3, 7, 11}));
    is_equal(a[Tensor<size_t>({0})].extents(), std::vector<size_t>({0, 4}));

    // One element for each position
    is_equal(a.gather(1, Tensor<size_t>({3, 1}, {3, 0, 2})), std::vector<T>({3, 4, 10}));
    is_equal(a.gather(1, Tensor<size_t>({2, 2}, {3, 0, 2, 2})), std::vector<T>({3, 0, 6, 6}));
    is_equal(a.gather(0, Tensor<size_t>({1, 4}, {2, 0, 1, 2})), std::vector<T>({8, 1, 6, 11}));

    // Never outside of a
    throws_exception(std::out_of_range, a[Tensor<size_t>({1}, {3})]);
    throws_exception(std::out_of_range, a.gather(1, Tensor<size_t>({3, 1}, {0, 4, 0})));
    throws_exception(std::invalid_argument, a.gather(1, Tensor<size_t>({4, 1}, {0, 0, 0, 0})));
    throws_exception(std::invalid_argument, a.gather(1, Tensor<size_t>({3}, {0, 0, 0})));
    throws_exception(std::out_of_range, a.gather(2, Tensor<size_t>({3, 1}, {0, 0, 0})));
}

template <typename T>
void test_max() {
    const Tensor<T> a({2, 3}, {4, 9, 9, 7, 5, 6});

    const auto [values, indices] = a.max(1);
    is_equal(values, std::vector<T>({9, 7}));
    is_equal(indices, std::vector<size_t>({1, 0}));
    is_equal(a.max(0).values, std::vector<T>({7, 9, 9}));
    is_equal(a.max(0).indices, std::vector<size_t>({1, 0, 0}));
    is_equal(a.max(1, KeepDim::True).values.extents(), std::vector<size_t>({2, 1}));
    is_equal(a.max(1).values.extents(), std::vector<size_t>({2}));
    is_equal(a.transpose(0, 1).argmax(0), std::vector<size_t>({1, 0}));
    is_equal(Tensor<T>({3}, {-5, -2, -3}).argmax(0), std::vector<size_t>({1}));

    // NaN is the largest, wherever it is
    const T nan = std::numeric_limits<T>::quiet_NaN();
    is_equal(Tensor<T>({3, 3}, {nan, 2, 3, 1, nan, 3, 1, nan, nan}).argmax(1), std::vector<size_t>({0, 1, 1}));

    throws_exception(std::out_of_range, a.max(2));
    throws_exception(std::invalid_argument, Tensor<T>({2, 0}).max(1));
}

/**
 * @brief Matrix multiplication without BLAS and with any layout
 */
template <typename T>
Tensor<T> matmul_reference(const Tensor<T> &x, const Tensor<T> &y) {
    // (..., m, k, 1) * (..., 1, k, n), summed over k
    const auto insert_axis = [](extent_type extents, const size_t from_end) {
        extents.resize(extents.size() + 1);
        std::rotate(extents.end() - from_end - 1, extents.end() - 1, extents.end());
        extents[extents.size() - from_end - 1] = 1;
        return extents;
    };
    const auto product = x.view(insert_axis(x.extents(), 0)) * y.view(insert_axis(y.extents(), 2));
    return product.sum(product.rank() - 2);
}

template <typename T>
void test_matmul() {
    Tensor<T> a({2, 3, 4});
    Tensor<T> b({2, 4, 5});
    fill_tensor(a);
    fill_tensor(b);

    is_equal(matmul(Tensor<T>({2, 2}, {1, 2, 3, 4}), Tensor<T>({2, 2}, {5, 6, 7, 8})),
             std::vector<T>({19, 22, 43, 50}));

    // The dimensions before the matrices are broadcast
    const auto check = [](const auto &x, const auto &y) { is_close(matmul(x, y), matmul_reference(x, y)); };
    check(a, b);
    check(a.select(0, 1), b);
    check(a, b.select(0, 1));
    check(a.view({2, 1, 3, 4}), b);
    is_equal(matmul(a.view({2, 1, 3, 4}), b).extents(), std::vector<size_t>({2, 2, 3, 5}));

    // Transposed matrices, parts of matrices, and single rows and columns
    check(a.mT(), a);
    check(a, a.mT());
    check(b.mT(), a.mT());
    check(a.slice({{0, 2}, {1, 3}, {1, 3}}), b.slice({{0, 2}, {2, 4}, {0, 4}}));
    check(b.slice({{0, 2}, {1, 3}, {1, 4}}).mT(), a.slice({{0, 2}, {0, 2}, {1, 3}}));
    check(a.slice({{0, 2}, {0, 3}, {1, 2}}), a.slice({{0, 2}, {2, 3}, {0, 4}}));
    check(a.slice({{0, 2}, {2, 3}, {0, 4}}), b.slice({{0, 2}, {0, 4}, {3, 4}}));
    check(a.slice({{0, 2}, {0, 3}, {1, 2}}).mT(), a);

    // The same matrix for a whole batch, which is one call of BLAS if the batch has no gaps
    const auto w = b.select(0, 1);
    check(a.slice({{0, 2}, {0, 3}, {0, 4}}), w);
    check(a.slice({{0, 2}, {0, 2}, {0, 4}}), w);                 // Gaps between the matrices
    check(a.slice({{0, 2}, {0, 3}, {1, 3}}), w.slice({{0, 2}})); // Gaps between all rows
    check(a.mT(), a.select(0, 1));                               // Columns
    check(a.view({2, 1, 3, 4}).broadcast({2, 2, 3, 4}), w);      // Repeated matrices
    check(a.view({2, 1, 3, 4}).broadcast({2, 2, 3, 4}).transpose(0, 1), w);

    // Matrices that BLAS can't read: gaps in both directions, and repeated rows
    const Tensor<T> c({3, 3, 2});
    throws_exception(std::invalid_argument, matmul(c.select(2, 0), c.select(0, 0)));
    throws_exception(std::invalid_argument, matmul(c.select(0, 0).mT(), c.select(2, 0)));
    throws_exception(std::invalid_argument, matmul(Tensor<T>({1, 3}).broadcast({2, 3}), c));
    is_equal(matmul(c.select(2, 0).copy(), c.select(0, 0)).extents(), std::vector<size_t>({3, 2}));

    // With an addition
    for (const auto &z : {Tensor<T>({2, 3, 5}), Tensor<T>({5}), Tensor<T>({3, 1}), Tensor<T>(extent_type())}) {
        Tensor<T> filled = z.copy();
        fill_tensor(filled, T{-3});
        is_equal(matmul_add(a, b, filled), matmul(a, b) + filled);
    }
    throws_exception(std::invalid_argument, matmul_add(a, b, Tensor<T>({4})));
    throws_exception(std::invalid_argument, matmul_add(a, b, Tensor<T>({2, 2, 3, 5}))); // More elements than a @ b

    // Extents that don't fit
    throws_exception(std::invalid_argument, matmul(a, a));
    throws_exception(std::invalid_argument, matmul(Tensor<T>({3, 2, 2}), Tensor<T>({2, 2, 2})));
    throws_exception(std::invalid_argument, matmul(Tensor<T>({4}), Tensor<T>({4, 4})));

    // Nothing to add up
    is_equal(matmul(Tensor<T>({2, 0}), Tensor<T>({0, 2})), std::vector<T>({0, 0, 0, 0}));
    is_equal(matmul(Tensor<T>({0, 2}), Tensor<T>({2, 3})).size(), 0);
}

/**
 * @brief Add a batch of products to one matrix, like the gradient of a matrix that a whole batch uses
 */
template <typename T>
void test_add_matmul() {
    std::vector<T> a_data(24);
    std::vector<T> b_data(24);
    std::iota(a_data.begin(), a_data.end(), T{1});
    std::iota(b_data.begin(), b_data.end(), T{-5});

    const auto create = [](const extent_type &extents) { return Layout::create(extents).value(); };
    const Layout out = create({2, 3}).broadcast({2, 2, 3}).value();
    const auto check = [&](const Layout &a, const Layout &b) {
        std::vector<T> actual(6, 1);
        std::vector<T> expected(6, 1);
        for (size_t batch = 0; batch < 2; ++batch) {
            for (size_t i = 0; i < 2; ++i) {
                for (size_t j = 0; j < 3; ++j) {
                    for (size_t k = 0; k < 2; ++k) {
                        expected[i * 3 + j] += a_data[*a.at(batch, i, k)] * b_data[*b.at(batch, k, j)];
                    }
                }
            }
        }
        add_matmul<T, T>({actual.data(), out}, {a_data.data(), a}, {b_data.data(), b});
        is_equal(actual, expected);
    };
    // Without gaps, and with gaps between the matrices
    const Layout a = create({2, 2, 2}).transpose(1, 2).value();
    const Layout a_gaps = create({2, 3, 2}).slice({{0, 2}, {0, 2}}).value().transpose(1, 2).value();
    const Layout b = create({2, 2, 3});
    const Layout b_gaps = create({2, 4, 3}).slice({{0, 2}, {0, 2}}).value();
    check(a, b);
    check(a_gaps, b);
    check(a, b_gaps);
    check(a_gaps, b_gaps);
    check(create({2, 2, 2}), b);
}

template <typename T>
void test_gelu() {
    // From PyTorch
    is_close(gelu(Tensor<T>({5}, {-3, -1, 0, 0.5, 2})),
             Tensor<T>({5}, {-0.00404969409489031, -0.15865525393145702, 0, 0.34573123063700656, 1.9544997361036416}));
}

void test_index_copy() {
    no_grad ng_;
    auto x = Tensor<float>::zeros({3, 2});
    x.index_copy(0, Tensor<size_t>({2}, {2, 0}), Tensor<float>({2, 2}, {1, 2, 3, 4}));
    is_equal(x.copy(), Tensor<float>({3, 2}, {3, 4, 0, 0, 1, 2}));
    x.transpose(0, 1).index_copy(0, Tensor<size_t>({1}, {1}), Tensor<float>({1, 3}, {5, 6, 7}));
    is_equal(x.copy(), Tensor<float>({3, 2}, {3, 5, 0, 6, 1, 7}));
    x.index_copy(1, Tensor<size_t>({2}, {1, 0}), x); // Its own columns in another order
    is_equal(x.copy(), Tensor<float>({3, 2}, {5, 3, 6, 0, 7, 1}));

    const Tensor<size_t> one({1}, {0});
    throws_exception(std::out_of_range, x.index_copy(0, Tensor<size_t>({1}, {3}), Tensor<float>({1, 2})));
    throws_exception(std::invalid_argument, x.index_copy(0, one, Tensor<float>({2, 2})));
    throws_exception(std::invalid_argument, x.index_copy(0, one, Tensor<float>({1, 3})));
    throws_exception(std::invalid_argument, x.index_copy(0, Tensor<size_t>({1, 1}), Tensor<float>({1, 2})));
    throws_exception(std::invalid_argument,
                     x.select(0, 0, KeepDim::True).broadcast({3, 2}).index_copy(0, one, Tensor<float>({1, 2})));
}

template <typename T>
void test_relu() {
    const T infinity = std::numeric_limits<T>::infinity();
    const T nan = std::numeric_limits<T>::quiet_NaN();
    const Tensor<T> x({6}, {-3, 0, 0.5, infinity, -infinity, nan});
    const auto y = relu(x);
    is_equal(y.slice({{0, 5}}).copy(), Tensor<T>({5}, {0, 0, 0.5, infinity, 0}));
    is_equal(std::isnan(y.at(5)), true);

    // The same as in PyTorch, also for 0 and NaN
    y.backward(Tensor<T>({6}, {1, 2, 3, 4, 5, 6}));
    is_equal(x.grad(), Tensor<T>({6}, {0, 0, 3, 4, 0, 6}));
}

/**
 * @brief Compare with the definition of a convolution, one number at a time
 */
template <typename T>
void test_conv2d() {
    std::mt19937 gen(7);
    const auto check = [](const Tensor<T> &x, const Tensor<T> &weight) {
        const auto y = conv2d(x, weight);
        const size_t rows = x.extents(2) - weight.extents(2) + 1;
        const size_t cols = x.extents(3) - weight.extents(3) + 1;
        auto expected = Tensor<T>::zeros({x.extents(0), weight.extents(0), rows, cols});
        for (size_t image = 0; image < x.extents(0); ++image) {
            for (size_t out = 0; out < weight.extents(0); ++out) {
                for (size_t row = 0; row < rows; ++row) {
                    for (size_t col = 0; col < cols; ++col) {
                        const Dims<Range> window = {{image, image + 1},
                                                    {0, x.extents(1)},
                                                    {row, row + weight.extents(2)},
                                                    {col, col + weight.extents(3)}};
                        const auto pattern = weight.select(0, out, KeepDim::True);
                        expected.at(image, out, row, col) = (x.slice(window) * pattern).sum().item();
                    }
                }
            }
        }
        is_close(y, expected);
    };
    const auto x = Tensor<T>::randn({3, 2, 6, 5}, gen);
    check(x, Tensor<T>::randn({4, 2, 3, 2}, gen));
    check(x, Tensor<T>::randn({1, 2, 1, 1}, gen));
    check(x, Tensor<T>::randn({2, 2, 6, 5}, gen));                                 // There is only one window
    check(x.slice({{1, 3}}), Tensor<T>::randn({3, 2, 2, 3}, gen).slice({{1, 3}})); // They start inside of their memory

    is_equal(conv2d(Tensor<T>({0, 2, 6, 5}), Tensor<T>({4, 2, 3, 2})).extents(), extent_type({0, 4, 4, 4}));
    is_equal(conv2d(Tensor<T>({1, 0, 2, 2}), Tensor<T>({1, 0, 2, 2})).item(), T(0)); // A sum without terms
    throws_exception(std::invalid_argument, conv2d(x, Tensor<T>({4, 3, 3, 2})));     // Other channels
    throws_exception(std::invalid_argument, conv2d(x, Tensor<T>({4, 2, 7, 2})));     // Larger than the images
    throws_exception(std::invalid_argument, conv2d(x, Tensor<T>({4, 2, 0, 2})));
    throws_exception(std::invalid_argument, conv2d(x.select(0, 0), Tensor<T>({4, 2, 3, 2})));
    throws_exception(std::invalid_argument, conv2d(x.transpose(2, 3), Tensor<T>({4, 2, 3, 2}))); // Needs a copy()
}

template <typename T>
void test_silu() {
    // From PyTorch
    is_close(silu(Tensor<T>({5}, {-3, -1, 0, 0.5, 2})),
             Tensor<T>({5}, {-0.14227761953270035, -0.2689414213699951, 0, 0.3112296656009273, 1.7615941559557646}));
}

/**
 * @brief The operations in lofi/fused.hpp. The CPU computes one part after the other, and
 * test_cuda_fused checks the GPU.
 */
void test_fused() {
    using Bf16 = std::bfloat16_t;
    const Tensor<float> x({2, 2}, {3, 4, 0, 1});
    const Tensor<float> one({2}, {1, 1});
    const Tensor<float> zero({1}, {0});
    throws_exception(std::logic_error, rms_norm_to<Bf16>(x, one, 0.f));
    throws_exception(std::logic_error, rms_norm_and_rotate_to<Bf16>(x, one, 0.f, zero, zero));
    throws_exception(std::logic_error, masked_softmax_to<Bf16>(x, 1.f, zero));
    throws_exception(std::logic_error, silu_multiply_to<Bf16>(x, x));
    throws_exception(std::logic_error, sigmoid_multiply_to<float>(x, x));
    throws_exception(std::logic_error, matmul_each(x, x));
    throws_exception(std::logic_error, gated_matmul_to<Bf16>(x, x, x));
    throws_exception(std::logic_error, gated_matmul_to<Bf16>(x, x));
    throws_exception(std::logic_error, matmul_add_gelu_to<Bf16>(x, x, one));

    no_grad ng_;
    is_equal(rms_norm_to<Bf16>(x, one, 0.f), rms_norm(x, one, 0.f).to<Bf16>());
    // By 90 degrees, so (x, y) becomes (-y, x)
    is_close(rms_norm_and_rotate_to<float>(x, one, 0.f, zero, one.slice({{0, 1}})),
             Tensor<float>({2, 2}, {-4 / std::sqrt(12.5f), 3 / std::sqrt(12.5f), -std::sqrt(2.f), 0}));
    is_close(masked_softmax_to<float>(x, 2.f, Tensor<float>({2, 1}, {0, 7})),
             Tensor<float>({2, 2}, {1 / (1 + std::exp(0.5f)), 1 / (1 + std::exp(-0.5f)), 1 / (1 + std::exp(0.5f)),
                                    1 / (1 + std::exp(-0.5f))}));
    is_equal(silu_multiply_to<Bf16>(x, x), (silu(x) * x).to<Bf16>());
    is_close(sigmoid_multiply_to<float>(x, one * 2.f),
             Tensor<float>({2, 2}, {2 / (1 + std::exp(-3.f)), 2 / (1 + std::exp(-4.f)), 1, 2 / (1 + std::exp(-1.f))}));
    const auto [xx, xy] = matmul_each(x, x, x.mT());
    is_equal(xx, matmul(x, x));
    is_equal(xy, matmul(x, x.mT()));
    is_equal(gated_matmul_to<Bf16>(x, x, x.mT()), (silu(xx) * xy).to<Bf16>());
    // Joined: the gate is the first half of the columns
    const Tensor<float> joined({2, 4}, {1, 2, 5, 6, 3, 4, 7, 8});
    const Tensor<float> gate({2, 2}, {1, 2, 3, 4});
    const Tensor<float> weight({2, 2}, {5, 6, 7, 8});
    is_equal(gated_matmul_to<Bf16>(x, joined), gated_matmul_to<Bf16>(x, gate, weight));
    is_equal(gated_matmul_to<Bf16>(x.view({2, 1, 2}), joined), gated_matmul_to<Bf16>(x.view({2, 1, 2}), gate, weight));
    throws_exception(std::invalid_argument, gated_matmul_to<Bf16>(x, joined.slice({{0, 2}, {0, 3}})));
    is_equal(matmul_add_gelu_to<Bf16>(x, x, one), gelu(matmul(x, x) + one).to<Bf16>());
    // A norm that belongs to the product
    const RmsNormed<float, Device::CPU> normed{x, one, 0.5f};
    const auto [nx] = matmul_each(normed, x);
    is_equal(nx, matmul(rms_norm(x, one, 0.5f), x));
    is_equal(gated_matmul_to<Bf16>(normed, x, x.mT()), gated_matmul_to<Bf16>(rms_norm(x, one, 0.5f), x, x.mT()));
    is_equal(copy_to<float>(x.mT()), Tensor<float>({2, 2}, {3, 0, 4, 1}));
    throws_exception(std::invalid_argument, masked_softmax_to<float>(one, 1.f, x));

    // Attention with two tokens in the cache. Two queries share the keys of one head.
    const Tensor<float> keys({1, 1, 3, 2}, {1, 1, 9, 9, 9, 9});
    const Tensor<float> values({1, 1, 3, 2}, {5, 6, 9, 9, 9, 9});
    TokenHeads<float, Device::CPU> token{.queries = Tensor<float>({1, 2, 2}, {1, 1, 2, 0}),
                                         .keys = Tensor<float>({1, 1, 2}, {3, -3}),
                                         .values = Tensor<float>({1, 1, 2}, {7, 8}),
                                         .query_weight = one,
                                         .key_weight = one,
                                         .eps = 0,
                                         .cos = Tensor<float>({1, 1}, {1}),
                                         .sin = zero.view({1, 1}),
                                         .position = Tensor<size_t>({1}, {1}),
                                         .place = Tensor<size_t>({1}, {0})};
    const auto collected = attend_with_cache(token, keys, values);
    is_equal(keys, Tensor<float>({1, 1, 3, 2}, {1, 1, 1, -1, 9, 9}));
    is_equal(values, Tensor<float>({1, 1, 3, 2}, {5, 6, 7, 8, 9, 9}));
    // The scores are 2 and 0 for the first query, and the same for the second one, each divided by sqrt(2)
    const float share = 1 / (1 + std::exp(-std::sqrt(2.f)));
    is_close(collected, Tensor<float>({1, 2, 2}, {5 * share + 7 * (1 - share), 6 * share + 8 * (1 - share), 6, 7}));
    token.position = Tensor<size_t>({1}, {3});
    throws_exception(std::out_of_range, attend_with_cache(token, keys, values));
    token.position = Tensor<size_t>({1}, {1});
    token.place = Tensor<size_t>({1}, {1});
    throws_exception(std::out_of_range, attend_with_cache(token, keys, values));
    token.query_weight = x;
    throws_exception(std::invalid_argument, attend_with_cache(token, keys, values));
}

/**
 * @brief Neighbors in a text get the same results at once as one after the other, next to a token of another text
 */
void test_attention_of_groups() {
    no_grad ng_;
    std::mt19937 gen(1);
    const auto randn = [&](const extent_type &extents) { return Tensor<float>::randn(extents, gen); };
    constexpr size_t count = 20;
    constexpr size_t before = 3;
    auto keys = randn({2, 2, 30, 4});
    auto values = randn({2, 2, 30, 4});
    std::vector<size_t> position = {7};
    std::vector<size_t> place = {0};
    for (size_t i = 0; i < count; ++i) {
        position.push_back(before + i);
        place.push_back(1);
    }
    constexpr size_t n = 1 + count;
    TokenHeads<float, Device::CPU> tokens{.queries = randn({n, 4, 4}),
                                          .keys = randn({n, 2, 4}),
                                          .values = randn({n, 2, 4}),
                                          .query_weight = randn({4}),
                                          .key_weight = randn({4}),
                                          .eps = 0.1f,
                                          .cos = randn({n, 2}),
                                          .sin = randn({n, 2}),
                                          .position = Tensor<size_t>({n}, position),
                                          .place = Tensor<size_t>({n}, place)};
    auto expected_keys = keys.copy();
    auto expected_values = values.copy();
    const auto expected = attend_with_cache(tokens, expected_keys, expected_values);
    tokens.groups = TokenGroups<Device::CPU>(1, std::array{count});
    is_equal(tokens.groups.first, Tensor<size_t>({3}, {1, 17, 21}));
    is_equal(tokens.groups.num_tokens(), count);
    is_close(attend_with_cache(tokens, keys, values), expected);
    is_equal(keys, expected_keys);
    is_equal(values, expected_values);
    tokens.groups = TokenGroups<Device::CPU>(2, std::array{count});
    throws_exception(std::invalid_argument, attend_with_cache(tokens, keys, values));
    is_equal(TokenGroups<Device::CPU>(5, {}).size(), 0UZ);
}

/**
 * @brief Linear attention against its formulas, number by number
 */
void test_linear_attention() {
    no_grad ng_;
    std::mt19937 gen(3);
    const auto randn = [&](const extent_type &extents) { return Tensor<double>::randn(extents, gen); };
    constexpr size_t n = 4;
    constexpr size_t key_heads = 2;
    constexpr size_t value_heads = 6;
    constexpr size_t channels = (2 * key_heads + value_heads) * n;
    constexpr size_t mixed_tokens = 3;
    constexpr size_t size = 9;
    const LinearTokens<double, Device::CPU> tokens{.queries_keys_values = randn({size, channels}),
                                                   .key_heads = key_heads,
                                                   .head_size = n,
                                                   .mix = randn({channels, mixed_tokens}),
                                                   .decay = randn({size, value_heads}),
                                                   .step = randn({size, value_heads}),
                                                   .rate = randn({value_heads}).exp(),
                                                   .rate_bias = randn({value_heads}),
                                                   .position = Tensor<size_t>({size}, {0, 1, 2, 3, 4, 5, 6, 7, 8}),
                                                   .place = Tensor<size_t>({size})};
    const auto input = [&](const size_t i, const size_t channel) {
        double sum = 0;
        for (size_t k = 0; k < mixed_tokens; ++k) {
            if (i + k + 1 >= mixed_tokens) {
                sum += tokens.queries_keys_values.at(i + k + 1 - mixed_tokens, channel) * tokens.mix.at(channel, k);
            }
        }
        return sum / (1 + std::exp(-sum));
    };
    Tensor<double> expected({size, value_heads, n});
    for (size_t head = 0; head < value_heads; ++head) {
        double matrix[n][n] = {};
        for (size_t i = 0; i < size; ++i) {
            const size_t key_head = head / (value_heads / key_heads);
            double query[n];
            double key[n];
            double query_size = 1e-6;
            double key_size = 1e-6;
            for (size_t k = 0; k < n; ++k) {
                query[k] = input(i, key_head * n + k);
                key[k] = input(i, (key_heads + key_head) * n + k);
                query_size += query[k] * query[k];
                key_size += key[k] * key[k];
            }
            const double softplus = std::log(1 + std::exp(tokens.decay.at(i, head) + tokens.rate_bias.at(head)));
            const double decay = std::exp(-tokens.rate.at(head) * softplus);
            const double step = 1 / (1 + std::exp(-tokens.step.at(i, head)));
            for (size_t column = 0; column < n; ++column) {
                double known = 0;
                for (size_t k = 0; k < n; ++k) {
                    matrix[k][column] *= decay;
                    known += key[k] / std::sqrt(key_size) * matrix[k][column];
                }
                const double missing = input(i, (2 * key_heads + head) * n + column) - known;
                double out = 0;
                for (size_t k = 0; k < n; ++k) {
                    matrix[k][column] += step * key[k] / std::sqrt(key_size) * missing;
                    out += query[k] / std::sqrt(query_size * n) * matrix[k][column];
                }
                expected.at(i, head, column) = out;
            }
        }
    }
    const auto new_memory = [&] {
        return LinearMemory<double, Device::CPU>(2, key_heads, value_heads, n, mixed_tokens);
    };
    const auto memory = new_memory();
    is_close(linear_attention(tokens, memory), expected);

    // Parts of two texts at once, after the memory was used for other texts
    auto parts = tokens;
    parts.position = Tensor<size_t>({size}, {0, 0, 1, 2, 3, 4, 0, 1, 2});
    parts.place = Tensor<size_t>({size}, {1, 0, 0, 0, 0, 0, 1, 1, 1});
    parts.groups = TokenGroups<Device::CPU>(1, std::array<size_t, 2>{5, 3});
    is_equal(parts.groups.parts, Tensor<size_t>({3}, {1, 6, 9}));
    const auto together = linear_attention(parts, memory);
    parts.groups = {};
    is_close(linear_attention(parts, new_memory()), together);

    parts.place = Tensor<size_t>({size}, {2, 0, 0, 0, 0, 0, 1, 1, 1});
    throws_exception(std::out_of_range, linear_attention(parts, memory));
    parts.groups = TokenGroups<Device::CPU>(2, std::array<size_t, 2>{5, 3});
    throws_exception(std::invalid_argument, linear_attention(parts, memory));
    parts = tokens;
    parts.mix = randn({channels, mixed_tokens + 1});
    throws_exception(std::invalid_argument, linear_attention(parts, memory));
    parts = tokens;
    parts.key_heads = 4;
    throws_exception(std::invalid_argument, linear_attention(parts, memory));
}

template <typename T>
void test_rotate() {
    // The points (1, 3) and (2, 4), by 90 degrees and by one with a sine of 0.6
    const Tensor<T> cos({2}, {0, 0.8});
    const Tensor<T> sin({2}, {1, 0.6});
    const Tensor<T> x({2, 4}, {1, 2, 3, 4, 0, 0, 0, 0});
    is_close(rotate(x, cos, sin), Tensor<T>({2, 4}, {-3, -0.8, 1, 4.4, 0, 0, 0, 0}));
    is_close(rotate(x.transpose(0, 1).copy().transpose(0, 1), cos.view({1, 2}), sin), rotate(x, cos, sin));
    throws_exception(std::invalid_argument, rotate(Tensor<T>({2, 3}), cos, sin));
    throws_exception(std::invalid_argument, rotate(Tensor<T>({2, 6}), cos, sin));
}

/**
 * @brief exp() of a Simd against std::exp() with double, for floats of all sizes, infinity and NaN
 */
void test_fast_exp() {
    const auto exp_of_one = [](const float x) { return exp(Simd<float, 1>(x)).values[0]; };
    const float inf = std::numeric_limits<float>::infinity();
    is_equal(exp_of_one(0), 1.0f);
    is_equal(exp_of_one(-0.0f), 1.0f);
    is_equal(exp_of_one(inf), inf);
    is_equal(exp_of_one(-inf), 0.0f);
    is_equal(exp_of_one(88.7228394f), std::numeric_limits<float>::infinity());
    is_equal(exp_of_one(-103.9f), std::numeric_limits<float>::denorm_min());
    is_equal(exp_of_one(-104), 0.0f);

    // Every 10007th float. The largest error of all floats is 0.94, and 1.23 if x * y + z is rounded twice.
    double max_error = 0;
    size_t num_wrong = 0;
    for (uint64_t first = 0; first < (uint64_t{1} << 32); first += 16 * 10007) {
        Simd<float, 16> x;
        for (size_t i = 0; i < 16; ++i) {
            x.values[i] = std::bit_cast<float>(static_cast<uint32_t>(first + i * 10007));
        }
        const auto y = exp(x);
        for (size_t i = 0; i < 16; ++i) {
            const double exact = std::exp(static_cast<double>(x.values[i]));
            const float rounded = static_cast<float>(exact);
            const float actual = y.values[i];
            if (std::isnan(rounded)) {
                num_wrong += !std::isnan(actual);
                continue;
            }
            num_wrong += actual != exp_of_one(x.values[i]);
            if (std::isinf(rounded) || std::isinf(actual)) {
                num_wrong += actual != rounded;
            } else {
                const double distance = std::nextafter(rounded, inf) - static_cast<double>(rounded);
                max_error = std::max(max_error, std::abs(actual - exact) / distance);
            }
        }
    }
    is_equal(num_wrong, size_t{0});
    is_equal(max_error < 1.25, true);
}

template <typename T>
void test_softmax() {
    const Tensor<T> a({2, 3}, {0, std::log(T{2}), std::log(T{5}), 1, 1, 1});
    const Tensor<T> expected({2, 3}, {0.125, 0.25, 0.625, 1. / 3, 1. / 3, 1. / 3});
    is_close(a.softmax(1), expected);
    is_close(a.log_softmax(1), expected.log());
    is_close(a.mT().softmax(0).mT(), expected);

    // Large numbers don't overflow, and -infinity has no effect on the others. Attention uses this as a mask.
    const T inf = std::numeric_limits<T>::infinity();
    is_equal(Tensor<T>({3}, {1000, 1000, -inf}).softmax(0), std::vector<T>({0.5, 0.5, 0}));
    is_equal(Tensor<T>({2}, {-1000, 0}).log_softmax(0), std::vector<T>({-1000, 0}));

    const Tensor<size_t> labels({2}, {2, 0});
    is_close(cross_entropy(a, labels).item(), -(std::log(T{0.625}) + std::log(T{1} / 3)) / 2);
    is_equal(std::signbit(cross_entropy(Tensor<T>({1, 1}), Tensor<size_t>({1})).item()), false); // Not -0
    throws_exception(std::out_of_range, cross_entropy(a, Tensor<size_t>({2}, {3, 0})));
    throws_exception(std::invalid_argument, cross_entropy(a, Tensor<size_t>({3})));
    throws_exception(std::invalid_argument, cross_entropy(a.view({1, 2, 3}), labels));
}

template <typename T>
void test_standardize() {
    const Tensor<T> a({4, 2}, {1, 10, 3, 10, 5, 10, 7, 10});

    const auto [values, mean, stddev] = a.standardize(0, 0.25);
    is_close(mean, Tensor<T>({1, 2}, {4, 10}));
    is_close(stddev, Tensor<T>({1, 2}, {std::sqrt(T{5.25}), 0.5}));
    is_close(values, (a - mean) / stddev);
    is_close(a.mT().standardize(1, 0.25).values.mT(), values);
}

template <typename T>
void test_in_place() {
    Tensor<T> a({2, 3});
    fill_tensor(a, static_cast<T>(1));
    Tensor<T> row({3});
    fill_tensor(row, static_cast<T>(1));

    // Not tracked by the graph, so not allowed while there is one
    throws_exception(std::logic_error, a += row);

    no_grad ng_;
    const auto view = a.transpose(0, 1);
    a += row;
    is_equal(a, std::vector<T>({2, 4, 6, 5, 7, 9}));
    is_equal(view, std::vector<T>({2, 5, 4, 7, 6, 9}));
    a -= row;
    a *= row;
    is_equal(a, std::vector<T>({1, 4, 9, 4, 10, 18}));
    a /= row;
    a += 1;
    a -= 2;
    a *= 4;
    a /= 2;
    is_equal(a, std::vector<T>({0, 2, 4, 6, 8, 10}));

    // Only part of the elements
    a.select(1, 0) += 100;
    is_equal(a, std::vector<T>({100, 2, 4, 106, 8, 10}));

    // Must use the values from before the change
    Tensor<T> b({3, 3});
    fill_tensor(b);
    b += b.transpose(0, 1);
    is_equal(b, std::vector<T>({0, 4, 8, 4, 8, 12, 8, 12, 16}));
    row.slice({{1, 3}}) += row.slice({{0, 2}});
    is_equal(row, std::vector<T>({1, 3, 5}));
    row += row;
    is_equal(row, std::vector<T>({2, 6, 10}));

    // Can't become larger, and repeated elements would change more than once
    throws_exception(std::invalid_argument, row += b);
    throws_exception(std::invalid_argument, row.broadcast({2, 3}) += 1);

    // Nothing to do, and nothing is repeated
    Tensor<T> empty({3, 0});
    empty += 1;
    is_equal(empty.size(), 0);

    // Two tensors can also use the same data without being views of each other
    auto data = std::make_shared<T[]>(4, static_cast<T>(1));
    Tensor<T> c(or_throw(Layout::create({4})), data, 4);
    c.slice({{1, 4}}) += Tensor<T>(or_throw(Layout::create({3})), data, 4);
    is_equal(c, std::vector<T>({1, 2, 2, 2}));
}

template <typename T>
void test_data_size() {
    auto data = std::make_shared<T[]>(6);
    for (size_t i = 0; i < 6; ++i) {
        data[i] = static_cast<T>(i);
    }

    const Tensor<T> a(or_throw(Layout::create({2, 3})), data, 6);
    is_equal(a.slice({{1, 2}}), std::vector<T>({3, 4, 5}));

    // A copy of the elements
    is_equal(Tensor<T>({2, 2}, {1, 2, 3, 4}).transpose(0, 1), std::vector<T>({1, 3, 2, 4}));
    throws_exception(std::invalid_argument, Tensor<T>({2, 2}, {1, 2, 3}));

    // Would read past the end of data
    throws_exception(std::invalid_argument, Tensor<T>(or_throw(Layout::create({2, 4})), data, 6));
    throws_exception(std::invalid_argument, Tensor<T>(or_throw(Layout::create({2, 3}, {3, 1}, 1)), data, 6));

    // The number of elements would overflow and look small
    const size_t large = size_t{1} << 32;
    throws_exception(std::invalid_argument, Tensor<T>({large, large}));
}

template <typename T>
void test_fill_view() {
    auto a = Tensor<T>::zeros({4, 3});

    auto row = a.slice({{2, 3}});
    row = static_cast<T>(7);
    is_equal(a, std::vector<T>({0, 0, 0, 0, 0, 0, 7, 7, 7, 0, 0, 0}));

    auto col = a.slice({{0, 4}, {1, 2}});
    col = static_cast<T>(5);
    is_equal(a, std::vector<T>({0, 5, 0, 0, 5, 0, 7, 5, 7, 0, 5, 0}));

    // Has more elements than the data
    auto b = Tensor<T>::zeros({3});
    auto b_bcast = b.broadcast({100, 3});
    b_bcast = static_cast<T>(2);
    is_equal(b, std::vector<T>({2, 2, 2}));
}

template <typename T>
void test_at() {
    Tensor<T> a({2, 3});
    fill_tensor(a);

    is_equal(a.at(1, 0), static_cast<T>(3));
    a.transpose(0, 1).at(2, 1) = static_cast<T>(42);
    is_equal(a.at(1, 2), static_cast<T>(42));
    throws_exception(std::out_of_range, a.at(2, 0));
}

template <typename T>
void test_empty() {
    const Tensor<T> a;
    is_equal(a.size(), 0);
    is_equal(a.squeeze().size(), 0);
    throws_exception(std::invalid_argument, a.item());

    // There is no element that could be repeated
    throws_exception(std::invalid_argument, a.broadcast({3}));
    is_equal((a + 1).size(), 0);

    const Tensor<T> b({0, 3});
    is_equal(b.extents(), std::vector<size_t>({0, 3}));
}

template <typename T>
void test_slices() {
    Tensor<T> a({2, 3});
    fill_tensor(a);

    std::vector<T> rows;
    for (const auto row : a.slices(0)) {
        is_equal(row.extents(), std::vector<size_t>({3}));
        rows.insert(rows.end(), row.begin(), row.end());
    }
    is_equal(rows, a);

    T i = 0;
    for (const auto column : a.slices(1, KeepDim::True)) {
        is_equal(column.extents(), std::vector<size_t>({2, 1}));
        is_equal(column, std::vector<T>({i, i + 3}));
        ++i;
    }
    is_equal(i, T{3});

    // The slices keep a temporary tensor alive
    const auto slices = (a + 1).slices(0);
    is_equal(slices[1], std::vector<T>({4, 5, 6}));

    throws_exception(std::out_of_range, a.slices(2));
}

template <typename T>
void test_temporaries() {
    // The tensor is gone before the results are used
    const auto &extents = Tensor<T>({2, 3}).transpose(0, 1).extents();
    is_equal(extents, std::vector<size_t>({3, 2}));
    const auto &value = Tensor<T>::ones({1}).item();
    is_equal(value, static_cast<T>(1));
}

Tensor<double> first_row(const Tensor<double> &x); // In other_file.cpp

void test_no_grad_in_other_file() {
    const auto x = Tensor<double>::ones({2, 3});
    is_equal(first_row(x).node()->prev.size(), 1);
    no_grad ng_;
    is_equal(first_row(x).node()->prev.size(), 0);
}

// Mistakes with devices must not compile. This doesn't need a GPU.
template <typename X, typename Y>
concept can_add = requires(X x, Y y) { x + y; };
template <typename X, typename Y>
concept can_matmul = requires(X x, Y y) { matmul(x, y); };
template <typename X, typename Index>
concept can_index = requires(X x, Index index) { x[index]; };
template <typename X>
concept has_at = requires(X x) { x.at(0); };
template <typename X>
concept has_iterator = requires(X x) { x.begin(); };
template <typename X, typename Y>
concept can_loop = requires(X x, Y y) { for_each_element([](auto &, auto &) {}, x.elements(), y.elements()); };

using OnCpu = Tensor<float>;
using OnGpu = Tensor<float, Device::CUDA>;
static_assert(can_add<OnCpu, OnCpu> && can_add<OnGpu, OnGpu> && !can_add<OnCpu, OnGpu> && !can_add<OnGpu, OnCpu>);
static_assert(can_matmul<OnCpu, OnCpu> && can_matmul<OnGpu, OnGpu> && !can_matmul<OnCpu, OnGpu>);
static_assert(can_index<OnGpu, Tensor<size_t, Device::CUDA>> && !can_index<OnGpu, Tensor<size_t>>);
static_assert(has_at<OnCpu> && !has_at<OnGpu> && has_iterator<OnCpu> && !has_iterator<OnGpu>);
static_assert(can_loop<OnCpu, OnCpu> && !can_loop<OnGpu, OnGpu> && !can_loop<OnCpu, OnGpu>);

void test_copy_from() {
    auto x = Tensor<float>({2, 3}, {1, 2, 3, 4, 5, 6});
    const auto row = x.select(0, 1);
    x.copy_from(Tensor<float>({3, 2}, {7, 8, 9, 10, 11, 12}).transpose(0, 1));
    is_equal(x, Tensor<float>({2, 3}, {7, 9, 11, 8, 10, 12}));
    is_equal(row, Tensor<float>({3}, {8, 10, 12})); // Views change as well
    x.select(0, 0).copy_from(Tensor<float>({3}, {1, 2, 3}));
    is_equal(x, Tensor<float>({2, 3}, {1, 2, 3, 8, 10, 12}));

    auto square = Tensor<float>({2, 2}, {1, 2, 3, 4});
    square.copy_from(square.transpose(0, 1));
    is_equal(square, Tensor<float>({2, 2}, {1, 3, 2, 4}));

    const Tensor<float> two({2}, {1, 2});
    throws_exception(std::invalid_argument, x.select(0, 0).copy_from(two)); // Other extents
    throws_exception(std::invalid_argument, x.select(1, 0).copy_from(two)); // Gaps
    auto result = two * 2;
    throws_exception(std::logic_error, result.copy_from(two));
}

void test_rows() {
    const Tensor<float> x({2, 2}, {1, 2, 3, 4});
    throws_exception(std::out_of_range, x.softmax(2));
    throws_exception(std::out_of_range, x.log_softmax(9));
    throws_exception(std::out_of_range, x.standardize(2, 1e-5f));
    throws_exception(std::out_of_range, Tensor<float>::zeros({}).softmax(0));

    // Without elements, there is nothing to compute, and a mean is 0 / 0
    const auto empty = Tensor<float>::zeros({2, 0});
    is_equal(empty.softmax(1).size(), size_t{0});
    is_equal(empty.softmax(0).size(), size_t{0});
    is_equal(std::isnan(empty.standardize(1, 1e-5f).mean.at(1, 0)), true);
    is_equal(empty.standardize(0, 1e-5f).mean.size(), size_t{0});

    // Different sizes, in both directions, because the loop adds up several numbers at the same time
    std::mt19937 gen(8);
    for (const size_t n : {1, 7, 8, 9, 17, 100}) {
        const auto y = Tensor<double>::randn({n, 3, n}, gen);
        for (const size_t axis : {0, 1, 2}) {
            const auto counts = (y - y.max(axis, KeepDim::True).values).exp();
            is_close(y.softmax(axis), counts / counts.sum(axis, KeepDim::True));
            is_close(y.log_softmax(axis), y.softmax(axis).log());
            const auto [values, mean, stddev] = y.standardize(axis, 0.1);
            is_close(mean, y.mean(axis, KeepDim::True));
            is_close(values * stddev + mean, y);

            // Several columns are computed at once, also if they aren't next to each other. This has to give the same
            // as for a copy where they are.
            const auto check = [&](const auto &func, const auto &view_of) {
                const auto expected = func(view_of(y).copy());
                // The gradient that comes in can be a view, too
                const auto weights = Tensor<double>::randn(expected.mT().extents(), gen).mT();
                expected.backward(weights);
                const auto expected_grad = y.grad().copy();
                y.zero_grad();
                const auto actual = func(view_of(y));
                actual.backward(weights);
                is_close(actual, expected);
                is_close(y.grad(), expected_grad);
                y.zero_grad();
            };
            const auto check_views = [&](const auto &func) {
                check(func, [](const auto &y) { return y.transpose(0, 2); });
                check(func, [](const auto &y) { return y.transpose(0, 1); });
                check(func, [n](const auto &y) { return y.slice({{0, n}, {1, 2}}).broadcast({n, 5, n}); });
            };
            check_views([axis](const auto &x) { return x.softmax(axis); });
            check_views([axis](const auto &x) { return x.log_softmax(axis); });
            check_views([axis](const auto &x) { return x.standardize(axis, 0.1).values; });
            is_close((values * values).mean(axis) * stddev.pow(2).squeeze({axis}), stddev.pow(2).squeeze({axis}) - 0.1);
        }
    }
}

int main(int argc, char **argv) {
    test_rows();
    test_copy_from();
    test_iterator_traits<float>();
    test_math<float>();
    test_scalar_math<float>();
    test_functions<float>();
    test_copy<float>();
    test_sum<float>();
    test_select_with_indexes<float>();
    test_max<float>();
    test_matmul<float>();
    test_matmul<double>();
    test_add_matmul<float>();
    test_add_matmul<double>();
    test_gelu<float>();
    test_gelu<double>();
    test_index_copy();
    test_fused();
    test_attention_of_groups();
    test_linear_attention();
    test_relu<float>();
    test_relu<double>();
    test_conv2d<float>();
    test_conv2d<double>();
    test_silu<float>();
    test_silu<double>();
    test_rotate<float>();
    test_rotate<double>();
    test_fast_exp();
    test_softmax<float>();
    test_softmax<double>();
    test_standardize<float>();
    test_in_place<float>();
    test_data_size<float>();
    test_fill_view<float>();
    test_at<float>();
    test_empty<float>();
    test_slices<float>();
    test_temporaries<float>();
    test_no_grad_in_other_file();

    return report_results(argv[0]);
}