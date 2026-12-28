#include <concepts>
#include <functional>
#include <iostream>
#include <memory>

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
    Tensor<T> expected(broadcast_extents(a.extents(), b.extents()));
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

    for (auto [exp_i, log_i, tanh_i, pow_i, a_i] : zip(a.exp(), a.log(), a.tanh(), a.pow(-2), a)) {
        is_close(exp_i, std::exp(a_i));
        is_close(log_i, std::log(a_i));
        is_close(tanh_i, std::tanh(a_i));
        is_close(pow_i, 1 / (a_i * a_i));
    }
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
    Tensor<T> c(Layout({4}), data, 4);
    c.slice({{1, 4}}) += Tensor<T>(Layout({3}), data, 4);
    is_equal(c, std::vector<T>({1, 2, 2, 2}));
}

template <typename T>
void test_data_size() {
    auto data = std::make_shared<T[]>(6);
    for (size_t i = 0; i < 6; ++i) {
        data[i] = static_cast<T>(i);
    }

    const Tensor<T> a(Layout({2, 3}), data, 6);
    is_equal(a.slice({{1, 2}}), std::vector<T>({3, 4, 5}));

    // Would read past the end of data
    throws_exception(std::invalid_argument, Tensor<T>(Layout({2, 4}), data, 6));
    throws_exception(std::invalid_argument, Tensor<T>(Layout({2, 3}, {3, 1}, 1), data, 6));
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

int main(int argc, char **argv) {
    test_iterator_traits<float>();
    test_math<float>();
    test_scalar_math<float>();
    test_functions<float>();
    test_in_place<float>();
    test_data_size<float>();
    test_fill_view<float>();
    test_at<float>();
    test_empty<float>();
    test_temporaries<float>();
    test_no_grad_in_other_file();

    return report_results(argv[0]);
}