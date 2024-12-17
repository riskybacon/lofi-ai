#pragma once

#include <iostream>
#include <memory>
#include <stdexcept>

#include <lofi/test_helper.hpp>

template<typename T>
using tensor_t = Tensor<T, Device::CPU>;

template <typename T> void print(std::ostream &os, const tensor_t<T> &t, const size_t indent) {
    const size_t n = t.extents(0);

    os << "[";
    os.flush();
    if (t.rank() == 1) {
        for (const auto [i, t_i] : zip(iota(static_cast<size_t>(0), n), t)) {
            os << std::fixed << std::setw(11) << std::setprecision(6) << t_i;
            os.flush();
            if (i < n - 1) {
                os << ", ";
                os.flush();
            }
        }
        os << "]";
        os.flush();
    } else {
        for (size_t i = 0; i < n; ++i) {
            const auto slice_i = t.slice({{i, i + 1}}).squeeze({0});
            print(os, slice_i, indent + 1);
            if (i < n - 1) {
                os << ",\n" << std::string(indent + 1, ' ');
                os.flush();
            }
        }
        os << "]";
        os.flush();
    }
}

template <typename T> std::ostream &operator<<(std::ostream &os, tensor_t<T> &t) {
    print(os, t, 0);
    return os;
}

template <typename T, typename Func>
void eltwise_unary_func(tensor_t<T> &z, const tensor_t<T> &x, Func func) {
    const auto x_bcast = x.broadcast(z.extents());
    for (auto [z_i, x_i] : zip(z, x_bcast)) {
        z_i = func(x_i);
    }
}

template <typename T, typename Func>
void eltwise_unary_func(tensor_t<T> &&z, const tensor_t<T> &x, Func func) {
    eltwise_unary_func(z, x, func);
}

template <typename T, typename Func>
void eltwise_unary_func(tensor_t<T> &z, const tensor_t<T> &&x, Func func) {
    eltwise_unary_func(z, x, func);
}

template <typename T, typename Func>
void eltwise_unary_func(tensor_t<T> &&z, const tensor_t<T> &&x, Func func) {
    eltwise_unary_func(z, x, func);
}

template <typename T, typename Func>
void eltwise_binary_func(tensor_t<T> &z, const tensor_t<T> &x, const tensor_t<T> &y,
                         Func func) {
    auto z_expected_extents = broadcast_extents(x.extents(), y.extents());
    assert_equal_extents(z.extents(), z_expected_extents);

    const auto x_bcast = x.broadcast(z.extents());
    const auto y_bcast = y.broadcast(z.extents());

    for (auto [z_i, x_i, y_i] : zip(z, x_bcast, y_bcast)) {
        z_i = func(x_i, y_i);
    }
}

template <typename T, typename Func>
void eltwise_binary_func(tensor_t<T> &&z, const tensor_t<T> &x, const tensor_t<T> &y,
                         Func func) {
    eltwise_binary_func(z, x, y, func);
}

template <typename T, typename Func>
void eltwise_binary_func(tensor_t<T> &z, const tensor_t<T> &&x, const tensor_t<T> &y,
                         Func func) {
    eltwise_binary_func(z, x, y, func);
}

template <typename T, typename Func>
void eltwise_binary_func(tensor_t<T> &z, const tensor_t<T> &x, const tensor_t<T> &&y,
                         Func func) {
    eltwise_binary_func(z, x, y, func);
}

template <typename T, typename Func>
void eltwise_binary_func(tensor_t<T> &&z, const tensor_t<T> &&x, const tensor_t<T> &y,
                         Func func) {
    eltwise_binary_func(z, x, y, func);
}

template <typename T, typename Func>
void eltwise_binary_func(tensor_t<T> &z, const tensor_t<T> &&x, const tensor_t<T> &&y,
                         Func func) {
    eltwise_binary_func(z, x, y, func);
}

template <typename T, typename Func>
void eltwise_binary_func(tensor_t<T> &&z, const tensor_t<T> &x, const tensor_t<T> &&y,
                         Func func) {
    eltwise_binary_func(z, x, y, func);
}

template <typename T, typename Func>
void eltwise_binary_func(tensor_t<T> &&z, const tensor_t<T> &&x, const tensor_t<T> &&y,
                         Func func) {
    eltwise_binary_func(z, x, y, func);
}

template <typename T>
void add(tensor_t<T> &z, const tensor_t<T> &x, const tensor_t<T> &y) {
    std::cout << "CPU add" << std::endl;
    eltwise_binary_func(z, x, y, [](const T &x_i, const T &y_i) { return x_i + y_i; });
}

template <typename T>
void add(tensor_t<T> &&z, const tensor_t<T> &x, const tensor_t<T> &y) {
    add(z, x, y);
}

template <typename T>
void add(tensor_t<T> &z, const tensor_t<T> &&x, const tensor_t<T> &y) {
    add(z, x, y);
}

template <typename T>
void add(tensor_t<T> &z, const tensor_t<T> &x, const tensor_t<T> &&y) {
    add(z, x, y);
}

template <typename T>
void add(tensor_t<T> &&z, const tensor_t<T> &&x, const tensor_t<T> &y) {
    add(z, x, y);
}

template <typename T>
void add(tensor_t<T> &z, const tensor_t<T> &&x, const tensor_t<T> &&y) {
    add(z, x, y);
}

template <typename T>
void add(tensor_t<T> &&z, const tensor_t<T> &x, const tensor_t<T> &&y) {
    add(z, x, y);
}

template <typename T>
void add(tensor_t<T> &&z, const tensor_t<T> &&x, const tensor_t<T> &&y) {
    add(z, x, y);
}

template <typename T> void add(tensor_t<T> &z, const tensor_t<T> &x, const T &y) {
    eltwise_unary_func(z, x, [&y](const T &x_i) { return x_i + y; });
}

template <typename T> void add(tensor_t<T> &&z, const tensor_t<T> &x, const T &y) {
    add(z, x, y);
}

template <typename T> void add(tensor_t<T> &z, const tensor_t<T> &&x, const T &y) {
    add(z, x, y);
}

template <typename T> void add(tensor_t<T> &z, const tensor_t<T> &x, const T &&y) {
    add(z, x, y);
}

template <typename T> void add(tensor_t<T> &&z, const tensor_t<T> &&x, const T &y) {
    add(z, x, y);
}

template <typename T> void add(tensor_t<T> &z, const tensor_t<T> &&x, const T &&y) {
    add(z, x, y);
}

template <typename T> void add(tensor_t<T> &&z, const tensor_t<T> &x, const T &&y) {
    add(z, x, y);
}

template <typename T> void add(tensor_t<T> &&z, const tensor_t<T> &&x, const T &&y) {
    add(z, x, y);
}

template <typename T> void subtract(tensor_t<T> &z, const tensor_t<T> &x, const T &y) {
    eltwise_unary_func(z, x, [&y](const T &x_i) { return x_i - y; });
}

template <typename T>
void subtract(tensor_t<T> &z, const tensor_t<T> &x, const tensor_t<T> &y) {
    eltwise_binary_func(z, x, y, [](const T &x_i, const T &y_i) { return x_i - y_i; });
}

template <typename T> void multiply(tensor_t<T> &z, const tensor_t<T> &x, const T &y) {
    eltwise_unary_func(z, x, [&y](const T &x_i) { return x_i * y; });
}

template <typename T>
void multiply(tensor_t<T> &z, const tensor_t<T> &x, const tensor_t<T> &y) {
    eltwise_binary_func(z, x, y, [](const T &x_i, const T &y_i) { return x_i * y_i; });
}

template <typename T> void divide(tensor_t<T> &z, const tensor_t<T> &x, const T &y) {
    eltwise_unary_func(z, x, [&y](const T &x_i) { return x_i / y; });
}

template <typename T>
void divide(tensor_t<T> &z, const tensor_t<T> &x, const tensor_t<T> &y) {
    eltwise_binary_func(z, x, y, [](const T &x_i, const T &y_i) { return x_i / y_i; });
}

template <typename T>
std::tuple<bool, std::string> is_close(const tensor_t<T> &a, const tensor_t<T> &b) {
    if (a.extents() != b.extents()) {
        std::stringstream ss;
        ss << "a.extents (" << a.extents() << ") != b.extents (" << b.extents() << ")";
        return {false, ss.str()};
    }

    bool close = true;
    T max_diff = 0;
    T max_a_i = 0;
    T max_b_i = 0;
    T max_i = 0;
    const size_t n = a.size();

    for (auto [i, a_i, b_i] : zip(iota(0u, n), a, b)) {
        if (!is_close(a_i, b_i)) {
            const T diff = std::abs(a_i - b_i);
            if (close || diff > max_diff) {
                max_diff = diff;
                max_a_i = a_i;
                max_b_i = b_i;
                max_i = i;
                close = false;
            }
        }
    }

    std::stringstream ss;

    if (!close) {
        std::vector<size_t> coord = unravel_index(max_i, a.extents());
        ss << std::fixed << std::setprecision(16);
        ss << "a" << coord << "(" << max_a_i << ") != b" << coord << "(" << max_b_i << ")";
    }

    return {close, ss.str()};
}