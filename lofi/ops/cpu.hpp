#pragma once

#include <iostream>
#include <memory>
#include <stdexcept>
#include <sstream>
#include <stdexcept>

#include <lofi/test_helper.hpp>

constexpr auto CPU = Device::CPU;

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
    const size_t n = t.extents(0);

    os << "[";
    if (t.rank() == 1) {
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
            const auto slice_i_layout = t.layout().slice({{i, i + 1}}).squeeze_first();
            const auto slice_i = t.with_layout(slice_i_layout);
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
    const auto x_bcast_layout = x.layout().broadcast(z.layout().extents());
    const auto x_bcast = Vector<T, Device::CPU>(x_bcast_layout, x.size(), x.data());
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

    const auto x_bcast_layout = x.layout().broadcast(z.extents()).view({z.size()});
    const auto y_bcast_layout = y.layout().broadcast(z.extents()).view({z.size()});
    const auto &z_layout = z.layout();

    const auto x_bcast = x.with_layout(x_bcast_layout);
    const auto y_bcast = y.with_layout(y_bcast_layout);

    auto z_i = z.begin();
    auto x_i = x_bcast.begin();
    auto y_i = y_bcast.begin();

    for (; z_i != z.end(); ++z_i, ++x_i, ++y_i) {
        *z_i = func(*x_i, *y_i);
    }

    // auto tile_descr = tile_descriptor(z.extents(), num_threads());

    // for (size_t tid = 0; tid < num_threads(); ++tid) {
    //     const auto [xt_layout, xt_in_bounds] = x_bcast_layout.slice(tid, tile_descr);
    //     const auto [yt_layout, yt_in_bounds] = y_bcast_layout.slice(tid, tile_descr);
    //     const auto [zt_layout, zt_in_bounds] = z_layout.slice(tid, tile_descr);

    //     if (!xt_in_bounds || !yt_in_bounds || !zt_in_bounds) {
    //         continue;
    //     }

    //     auto x_tile = x_bcast.with_layout(xt_layout);
    //     auto y_tile = y_bcast.with_layout(yt_layout);
    //     auto z_tile = z.with_layout(zt_layout);
    //     auto x_i = x_tile.begin();
    //     auto y_i = y_tile.begin();
    //     auto z_i = z_tile.begin();

    //     for (; z_i != z_tile.end(); ++z_i, ++x_i, ++y_i) {
    //         *z_i = func(*x_i, *y_i);
    //     }
    // }
}

// template <typename T>
// CALLABLE_HOST void fillVector_with_layout_offsets(Vector<T,Device::CPU> &tensor) {

//     auto t_i = tensor.begin();
//     auto l_i = tensor.layout().begin();

//     while (t_i != tensor.end()) {
//         *t_i = *l_i;
//         ++t_i;
//         ++l_i;
//     }
// }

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

// template <typename T, typename Func>
// void eltwise_unary_func(Vector<T, Device::CPU> &&z, const Vector<T, Device::CPU> &x, Func func) {
//     eltwise_unary_func(z, x, func);
// }

// template <typename T, typename Func>
// void eltwise_unary_func(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &&x, Func func) {
//     eltwise_unary_func(z, x, func);
// }

// template <typename T, typename Func>
// void eltwise_unary_func(Vector<T, Device::CPU> &&z, const Vector<T, Device::CPU> &&x, Func func) {
//     eltwise_unary_func(z, x, func);
// }

// template <typename T, typename Func>
// void eltwise_binary_func(Vector<T, Device::CPU> &&z, const Vector<T, Device::CPU> &x, const Vector<T, Device::CPU> &y,
//                          Func func) {
//     eltwise_binary_func(z, x, y, func);
// }

// template <typename T, typename Func>
// void eltwise_binary_func(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &&x, const Vector<T, Device::CPU> &y,
//                          Func func) {
//     eltwise_binary_func(z, x, y, func);
// }

// template <typename T, typename Func>
// void eltwise_binary_func(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &x, const Vector<T, Device::CPU> &&y,
//                          Func func) {
//     eltwise_binary_func(z, x, y, func);
// }

// template <typename T, typename Func>
// void eltwise_binary_func(Vector<T, Device::CPU> &&z, const Vector<T, Device::CPU> &&x, const Vector<T, Device::CPU> &y,
//                          Func func) {
//     eltwise_binary_func(z, x, y, func);
// }

// template <typename T, typename Func>
// void eltwise_binary_func(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &&x, const Vector<T, Device::CPU> &&y,
//                          Func func) {
//     eltwise_binary_func(z, x, y, func);
// }

// template <typename T, typename Func>
// void eltwise_binary_func(Vector<T, Device::CPU> &&z, const Vector<T, Device::CPU> &x, const Vector<T, Device::CPU> &&y,
//                          Func func) {
//     eltwise_binary_func(z, x, y, func);
// }

// template <typename T, typename Func>
// void eltwise_binary_func(Vector<T, Device::CPU> &&z, const Vector<T, Device::CPU> &&x, const Vector<T, Device::CPU> &&y,
//                          Func func) {
//     eltwise_binary_func(z, x, y, func);
// }

// template <typename T>
// void add(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &x, const Vector<T, Device::CPU> &y) {
//     std::cout << "CPU add" << std::endl;
//     eltwise_binary_func(z, x, y, [](const T &x_i, const T &y_i) { return x_i + y_i; });
// }

// template <typename T>
// void add(Vector<T, Device::CPU> &&z, const Vector<T, Device::CPU> &x, const Vector<T, Device::CPU> &y) {
//     add(z, x, y);
// }

// template <typename T>
// void add(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &&x, const Vector<T, Device::CPU> &y) {
//     add(z, x, y);
// }

// template <typename T>
// void add(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &x, const Vector<T, Device::CPU> &&y) {
//     add(z, x, y);
// }

// template <typename T>
// void add(Vector<T, Device::CPU> &&z, const Vector<T, Device::CPU> &&x, const Vector<T, Device::CPU> &y) {
//     add(z, x, y);
// }

// template <typename T>
// void add(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &&x, const Vector<T, Device::CPU> &&y) {
//     add(z, x, y);
// }

// template <typename T>
// void add(Vector<T, Device::CPU> &&z, const Vector<T, Device::CPU> &x, const Vector<T, Device::CPU> &&y) {
//     add(z, x, y);
// }

// template <typename T>
// void add(Vector<T, Device::CPU> &&z, const Vector<T, Device::CPU> &&x, const Vector<T, Device::CPU> &&y) {
//     add(z, x, y);
// }

// template <typename T> void add(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &x, const T &y) {
//     eltwise_unary_func(z, x, [&y](const T &x_i) { return x_i + y; });
// }

// template <typename T> void add(Vector<T, Device::CPU> &&z, const Vector<T, Device::CPU> &x, const T &y) {
//     add(z, x, y);
// }

// template <typename T> void add(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &&x, const T &y) {
//     add(z, x, y);
// }

// template <typename T> void add(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &x, const T &&y) {
//     add(z, x, y);
// }

// template <typename T> void add(Vector<T, Device::CPU> &&z, const Vector<T, Device::CPU> &&x, const T &y) {
//     add(z, x, y);
// }

// template <typename T> void add(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &&x, const T &&y) {
//     add(z, x, y);
// }

// template <typename T> void add(Vector<T, Device::CPU> &&z, const Vector<T, Device::CPU> &x, const T &&y) {
//     add(z, x, y);
// }

// template <typename T> void add(Vector<T, Device::CPU> &&z, const Vector<T, Device::CPU> &&x, const T &&y) {
//     add(z, x, y);
// }

// template <typename T> void subtract(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &x, const T &y) {
//     eltwise_unary_func(z, x, [&y](const T &x_i) { return x_i - y; });
// }

// template <typename T>
// void subtract(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &x, const Vector<T, Device::CPU> &y) {
//     eltwise_binary_func(z, x, y, [](const T &x_i, const T &y_i) { return x_i - y_i; });
// }

// template <typename T> void multiply(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &x, const T &y) {
//     eltwise_unary_func(z, x, [&y](const T &x_i) { return x_i * y; });
// }

// template <typename T>
// void multiply(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &x, const Vector<T, Device::CPU> &y) {
//     eltwise_binary_func(z, x, y, [](const T &x_i, const T &y_i) { return x_i * y_i; });
// }

// template <typename T> void divide(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &x, const T &y) {
//     eltwise_unary_func(z, x, [&y](const T &x_i) { return x_i / y; });
// }

// template <typename T>
// void divide(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &x, const Vector<T, Device::CPU> &y) {
//     eltwise_binary_func(z, x, y, [](const T &x_i, const T &y_i) { return x_i / y_i; });
// }

template <typename T>
std::tuple<bool, std::string> is_close_helper(const Vector<T, Device::CPU> &a, const Vector<T, Device::CPU> &b, const char *file, const int line) {
    if (a.layout().extents() != b.layout().extents()) {
        std::stringstream ss;
        ss << "a.extents (" << a.layout().extents() << ") != b.extents (" << b.layout().extents() << ")";
        return {false, ss.str()};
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

    num_tests++;

    return {close, ss.str()};
}

template <typename T>
void add(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &x, const T &y) {
    eltwise_unary_func(z, x, [&y](const T &x_i) { return x_i + y; });
}

template <typename T>
void subtract(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &x, const T &y) {
    eltwise_unary_func(z, x, [&y](const T &x_i) { return x_i - y; });
}

template <typename T>
void multiply(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &x, const T &y) {
    eltwise_unary_func(z, x, [&y](const T &x_i) { return x_i * y; });
}

template <typename T>
void divide(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &x, const T &y) {
    eltwise_unary_func(z, x, [&y](const T &x_i) { return x_i / y; });
}

template <typename T>
void add(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &x, const Vector<T, Device::CPU> &y) {
    eltwise_binary_func(z, x, y, [](const T &x_i, const T &y_i) { return x_i + y_i; });
}

template <typename T>
void subtract(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &x, const Vector<T, Device::CPU> &y) {
    eltwise_binary_func(z, x, y, [](const T &x_i, const T &y_i) { return x_i - y_i; });
}

template <typename T>
void multiply(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &x, const Vector<T, Device::CPU> &y) {
    eltwise_binary_func(z, x, y, [](const T &x_i, const T &y_i) { return x_i * y_i; });
}

template <typename T>
void divide(Vector<T, Device::CPU> &z, const Vector<T, Device::CPU> &x, const Vector<T, Device::CPU> &y) {
    eltwise_binary_func(z, x, y, [](const T &x_i, const T &y_i) { return x_i / y_i; });
}