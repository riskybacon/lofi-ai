#pragma once

#include <iostream>
#include <memory>
#include <stdexcept>
#include <sstream>
#include <stdexcept>

#include <lofi/vector.hpp>

#include <lofi/test_helper.hpp>

constexpr auto CPU = Device::CPU;

// I can't get the template deduction to work
// All of this is defined within the iterator class itself already
// and at one point, that code worked, but now it doesn't.
//
// In the interest of actually getting things done, I'm writing the
// code out manually.
template <> struct std::iterator_traits<typename Vector<float, Device::CPU>::Iterator> {
    using iterator_category = std::forward_iterator_tag;
    using value_type = float;
    using difference_type = std::ptrdiff_t;
    using pointer = float *;
    using reference = float &;
};

void throw_unequal_extents(span<const size_t> &actual, span<const size_t> &expected, const char *file, const int line) {
    std::stringstream ss;
    ss << "[" << file << ":" << line << "]: Expected extents=" << expected << ", got " << actual;
    throw std::invalid_argument(ss.str());
}

void _assert_equal_extents(span<const size_t> &&actual, span<const size_t> &&expected, const char *file, const int line) {
    if (actual != expected) {
        throw_unequal_extents(actual, expected, file, line);
    }
}

#define assert_equal_extents(a, b) _assert_equal_extents(a, b, __FILE__, __LINE__)

CALLABLE_HOST size_t num_threads() { return 8; }

CALLABLE_HOST auto tile_descriptor(span<const size_t> &&layout_extents, const size_t size) {
    const size_t threads = num_threads();
    const size_t elems_per_thread = (size + threads - 1) / threads;
    return TileDescriptor(layout_extents, {elems_per_thread});
}

template <typename T>
CALLABLE_HOST void print(std::ostream &os, const Vector<T, Device::CPU> &t, const size_t indent) {
    const size_t n = t.extents()[0];

    os << "[";
    if (t.layout().rank() == 1) {
        auto t_i = t.begin();
        for (size_t i = 0; i < n; ++i, ++t_i) {
            os << std::fixed << std::setw(11) << std::setprecision(6) << *t_i;
            os.flush();
            if (i < n - 1) {
                os << ", ";
            }
        }
        os << "]";
    } else {
        for (size_t i = 0; i < n; ++i) {
            const auto slice_i = t.slice({{i, i + 1}}).squeeze_first();
            print(os, slice_i, indent + 1);
            if (i < n - 1) {
                os << ",\n" << std::string(indent + 1, ' ');
            }
        }
        os << "]";
    }
}

template <typename T> CALLABLE_HOST std::ostream &operator<<(std::ostream &os, Vector<T, Device::CPU> &t) {
    print(os, t, 0);
    return os;
}

template <typename T> CALLABLE_HOST void copy(Vector<T, Device::CPU> &dst, const Vector<T, Device::CPU> &src) {
    if (dst.size() != src.size()) {
        throw std::invalid_argument("size mismatch");
    }

    std::copy(std::begin(src), std::end(src), std::begin(dst));
}

template <typename T, typename Func>
void eltwise_unary_func(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &x, Func func) {
    const auto x_bcast = x.broadcast(z.extents());
    auto z_i = z.begin();
    auto x_i = x_bcast.begin();
    for (; z_i != z.end(); ++z_i, ++x_i) {
        *z_i = func(*x_i);
    }
}

template <typename T, typename Func>
void eltwise_binary_func(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &x, const Vector<T, Device::CPU> &y,
                         Func func) {
    auto z_expected_extents = broadcast_extents(x.extents(), y.extents());
    assert_equal_extents(z.extents(), z_expected_extents);

    const auto x_bcast = x.broadcast(z.extents()).view({z.size()});
    const auto y_bcast = y.broadcast(z.extents()).view({z.size()});
    const auto z_bcast = z.view({z.size()});

    auto tile_descr = tile_descriptor(z_bcast.extents(), z_bcast.size());

#pragma omp parallel for
    for (size_t tid = 0; tid < num_threads(); ++tid) {
        const auto [xt, xt_in_bounds] = x_bcast.slice(tid, tile_descr);
        const auto [yt, yt_in_bounds] = y_bcast.slice(tid, tile_descr);
        const auto [zt, zt_in_bounds] = z_bcast.slice(tid, tile_descr);

        if (!xt_in_bounds || !yt_in_bounds || !zt_in_bounds) {
            continue;
        }

        auto x_i = xt.begin();
        auto y_i = yt.begin();
        auto z_i = zt.begin();

        for (; z_i != zt.end(); ++z_i, ++x_i, ++y_i) {
            *z_i = func(*x_i, *y_i);
        }
    }
}

template <typename T, typename Func>
void eltwise_binary_func_acc(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &x,
                             const Vector<T, Device::CPU> &y, Func func) {
    auto z_expected_extents = broadcast_extents(x.extents(), y.extents());
    assert_equal_extents(z.extents(), z_expected_extents);

    const auto x_bcast = x.broadcast(z.extents()).view({z.size()});
    const auto y_bcast = y.broadcast(z.extents()).view({z.size()});
    const auto z_bcast = z.view({z.size()});

    auto tile_descr = tile_descriptor(z_bcast.extents(), z_bcast.size());

#pragma omp parallel for
    for (size_t tid = 0; tid < num_threads(); ++tid) {
        const auto [xt, xt_in_bounds] = x_bcast.slice(tid, tile_descr);
        const auto [yt, yt_in_bounds] = y_bcast.slice(tid, tile_descr);
        const auto [zt, zt_in_bounds] = z_bcast.slice(tid, tile_descr);

        if (!xt_in_bounds || !yt_in_bounds || !zt_in_bounds) {
            continue;
        }

        auto x_i = xt.begin();
        auto y_i = yt.begin();
        auto z_i = zt.begin();

        for (; z_i != zt.end(); ++z_i, ++x_i, ++y_i) {
            *z_i += func(*x_i, *y_i);
        }
    }
}

/**
 * @brief Touch each element in the tensor once. Broadcasted tensors may have some elements repeated.
 */
template <typename T>
CALLABLE_HOST void touch_elements_once(Vector<T, Device::CPU> &x, const array<size_t, MAX_RANK> &tile_dims) {
    const Layout &layout = x.layout();
    TileDescriptor tile_descr(layout.extents(), tile_dims);

    const unsigned int threads = 32;
    const unsigned int tile_size = tile_descr.size();
    const unsigned int blocks = (tile_size + threads - 1) / threads;

    for (size_t block = 0; block < blocks; ++block) {
        for (size_t thread = 0; thread < threads; ++thread) {
            const size_t tid = block * threads + thread;
            const auto [tile_layout, in_bounds] = layout.slice(tid, tile_descr);

            if (!in_bounds) {
                continue;
            }

            for (auto i : tile_layout) {
                x[i] += 1;
            }
        }
    }
}

template <typename T>
CALLABLE_HOST void fill_value(Vector<T, Device::CPU> &tensor, const T &v) {
    std::fill(std::begin(tensor), std::end(tensor), v);
}

template <typename T>
std::tuple<bool, std::string> is_close_helper(const Vector<T, Device::CPU> &a, const Vector<T, Device::CPU> &b, const char *file, const int line) {
    num_tests++;

    if (a.layout().extents() != b.layout().extents()) {
        std::cerr << "a.extents (" << a.layout().extents() << ") != b.extents (" << b.layout().extents() << ")"
                  << std::endl;
        num_failed++;
        return {false, ""};
    }

    bool close = true;
    T max_diff = 0;
    T max_a_i = 0;
    T max_b_j = 0;
    T max_idx = 0;
    const size_t n = a.size();

    auto i = a.layout().begin();
    auto j = b.layout().begin();

    for (size_t idx = 0; idx < n; ++i, ++j, ++idx) {
        const auto a_i = a[*i];
        const auto b_j = b[*j];
        if (!values_close(a_i, b_j)) {
            const T diff = std::abs(a_i - b_j);
            if (close || diff > max_diff) {
                max_diff = diff;
                max_a_i = a_i;
                max_b_j = b_j;
                max_idx = idx;
                close = false;
            }
        }
    }

    std::stringstream ss;

    if (!close) {
        std::vector<size_t> coord(a.layout().rank());
        unravel_index(coord, max_idx, a.layout().extents());
        std::cerr << std::fixed << std::setprecision(16);
        std::cerr << "[FAIL] (" << file << ":" << line << "): ";
        std::cerr << "a" << coord << "(" << max_a_i << ") != b" << coord << "(" << max_b_j << ")" << std::endl;
        num_failed++;
    } else {
        num_passed++;
    }

    return {close, ss.str()};
}

template <typename T>
void add(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &x, const T &y) {
    eltwise_unary_func(z, x, [&y](const T &x_i) { return x_i + y; });
}

template <typename T> void add(Vector<T, Device::CPU> &z, const T &x, Vector<T, Device::CPU> &y) {
    eltwise_unary_func(z, y, [&x](const T &y_i) { return x + y_i; });
}

template <typename T>
void add(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &x, const Vector<T, Device::CPU> &y) {
    eltwise_binary_func(z, x, y, [](const T &x_i, const T &y_i) { return x_i + y_i; });
}

template <typename T>
void subtract(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &x, const T &y) {
    eltwise_unary_func(z, x, [&y](const T &x_i) { return x_i - y; });
}

template <typename T> void subtract(Vector<T, Device::CPU> &z, const T &x, Vector<T, Device::CPU> &y) {
    eltwise_unary_func(z, y, [&x](const T &y_i) { return x - y_i; });
}

template <typename T>
void subtract(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &x, const Vector<T, Device::CPU> &y) {
    eltwise_binary_func(z, x, y, [](const T &x_i, const T &y_i) { return x_i - y_i; });
}

template <typename T>
void multiply(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &x, const T &y) {
    eltwise_unary_func(z, x, [&y](const T &x_i) { return x_i * y; });
}

template <typename T> void multiply(Vector<T, Device::CPU> &z, const T &x, Vector<T, Device::CPU> &y) {
    eltwise_unary_func(z, y, [&x](const T &y_i) { return x * y_i; });
}

template <typename T>
void multiply(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &x, const Vector<T, Device::CPU> &y) {
    eltwise_binary_func(z, x, y, [](const T &x_i, const T &y_i) { return x_i * y_i; });
}

template <typename T> void divide(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &x, const T &y) {
    eltwise_unary_func(z, x, [&y](const T &x_i) { return x_i / y; });
}

template <typename T> void divide(Vector<T, Device::CPU> &z, const T &x, Vector<T, Device::CPU> &y) {
    eltwise_unary_func(z, y, [&x](const T &y_i) { return x / y_i; });
}

template <typename T>
void divide(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &x, const Vector<T, Device::CPU> &y) {
    eltwise_binary_func(z, x, y, [](const T &x_i, const T &y_i) { return x_i / y_i; });
}

template <typename T> void log(Vector<T, Device::CPU> &y, const Vector<T, Device::CPU> &x) {
    eltwise_unary_func(y, x, [](const T &x_i) { return std::log(x_i); });
}

template <typename T>
void log_bwd(Vector<T, Device::CPU> &dx, const Vector<T, Device::CPU> &x, const Vector<T, Device::CPU> &dy) {
    // https://youtu.be/q8SA3rM6ckI?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ&t=1201
    eltwise_binary_func_acc(dx, dy, x, [](const T &dy_i, const T &x_i) { return dy_i / x_i; });
}

template <typename T> void tanh(Vector<T, Device::CPU> &y, const Vector<T, Device::CPU> &x) {
    return eltwise_unary_func(y, x, [](const T &x_i) { return std::tanh(x_i); });
}

template <typename T>
void tanh_bwd(Vector<T, Device::CPU> &dx, const Vector<T, Device::CPU> &y, const Vector<T, Device::CPU> &dy) {
    eltwise_binary_func_acc(dx, dy, y, [](const T &dy_i, const T &y_i) { return dy_i * (1 - y_i * y_i); });
}

template <typename T> void exp(Vector<T, Device::CPU> &y, const Vector<T, Device::CPU> &x) {
    return eltwise_unary_func(y, x, [](const T &x_i) { return std::exp(x_i); });
}

template <typename T>
void exp_bwd(Vector<T, Device::CPU> &dx, const Vector<T, Device::CPU> &y, const Vector<T, Device::CPU> &dy) {
    eltwise_binary_func_acc(dx, dy, y, [](const T &dy_i, const T &y_i) { return dy_i * y_i; });
}

template <typename T> void sum(Vector<T, Device::CPU> &y, const Vector<T, Device::CPU> &x, const size_t axis) {
    if (y.rank() != x.rank()) {
#ifdef __CUDA_ARCH__
        printf("y.rank() != x.rank() - 1\n");
        assert(false);
#else
        throw std::invalid_argument("y.rank() != x.rank()");
#endif
    }

    std::vector<size_t> expected_y_extents(x.rank());
    for (size_t i = 0; i < x.rank(); ++i) {
        expected_y_extents[i] = i == axis ? 1 : x.extents(i);
    }

    assert_equal_extents(y.extents(), expected_y_extents);

    const size_t size = y.layout().size();
    const size_t chunk_size = (size + num_threads() - 1) / num_threads();

    for (size_t tid = 0; tid < num_threads(); ++tid) {
        const size_t s_pos = std::min(tid * chunk_size, size);
        const size_t e_pos = std::min(s_pos + chunk_size, size);

        Layout::Iterator start(s_pos, y.layout().extents(), y.layout().strides(), y.layout().offset(), y.layout().mod());
        Layout::Iterator end(e_pos, y.layout().extents(), y.layout().strides(), y.layout().offset(), y.layout().mod());

        tuple<size_t, size_t> x_slice_data[MAX_RANK];
        span<tuple<size_t, size_t>> x_slice_params(x_slice_data, x.rank());

        // For each element in the output tensor
        for (auto y_itr = start; y_itr != end; ++y_itr) {
            // Slice the source tensor along axis, using the coordinate of the
            // output tensor element as the slice coordinate
            auto y_coord = y_itr.coord();

            for (size_t i = 0; i < y.rank(); ++i) {
                x_slice_params[i] = {y_coord[i], y_coord[i] + 1};
            }

            x_slice_params[axis] = {0, x.extents(axis)};

            auto x_slice = x.slice(x_slice_params);

            // Sum along the 1-D slice
            T sum = 0;
            for (auto x_i : x_slice) {
                sum += x_i;
            }

            // Store the sum in the output tensor
            const size_t offset = *y_itr;
            y[offset] = sum;
        }
    }
}

// TODO: Can this be reduced to lhs->grad += out->grad?
template <typename T> void sum_bwd(Vector<T, Device::CPU> &dw, const Vector<T, Device::CPU> &dy) {
    // https://youtu.be/q8SA3rM6ckI?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ&t=1746
    // lhs->grad += ones_like(lhs->data) * out->grad
    Vector<T, Device::CPU> tmp(dw.extents());
    fill_value(tmp, 1);
    multiply(tmp, tmp, dy);
    add(dw, dw, tmp);
}