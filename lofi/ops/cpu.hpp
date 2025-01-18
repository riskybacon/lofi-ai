#pragma once

#include <iostream>
#include <memory>
#include <stdexcept>
#include <sstream>
#include <stdexcept>

#include <cblas.h>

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

size_t num_threads() { return 8; }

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

template <typename T> CALLABLE_HOST std::ostream &operator<<(std::ostream &os, const Vector<T, Device::CPU> &t) {
    print(os, t, 0);
    return os;
}

CALLABLE_HOST auto tile_descriptor(span<const size_t> &&layout_extents, const size_t size) {
    const size_t threads = num_threads();
    const size_t elems_per_thread = (size + threads - 1) / threads;
    return TileDescriptor(layout_extents, {elems_per_thread});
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

template <typename T>
void sum_impl(Vector<T, Device::CPU> &y, const Vector<T, Device::CPU> &x, const size_t axis) {
    T *y_data = y.data();
    const T *x_data = x.data();
    const Layout *y_layout = y.layout_ptr();
    const Layout *x_layout = x.layout_ptr();

    const size_t size = y.layout().size();
    const size_t chunk_size = (size + num_threads() - 1) / num_threads();

    for (size_t tid = 0; tid < num_threads(); ++tid) {
        sum_impl_kernel(y_data, y_layout, x_data, x_layout, axis, size, chunk_size, tid);
    }
}

/**
 * @brief Multiplies two matrices and returns the resulting matrix.
 *
 * This function performs matrix multiplication on two input matrices `lhs` and `rhs`.
 * The number of columns in the left-hand side matrix (`lhs`) must match the number of
 * rows in the right-hand side matrix (`rhs`) for the multiplication to be valid.
 *
 * The resulting matrix will have dimensions equal to the number of rows in `lhs`
 * and the number of columns in `rhs`.
 *
 * @param lhs The left-hand side matrix (vector of vectors of floats).
 *            Must have dimensions (m x n), where `m` is the number of rows and `n` is the number of columns.
 * @param rhs The right-hand side matrix (vector of vectors of floats).
 *            Must have dimensions (n x p), where `n` is the number of rows (matching `lhs` columns),
 *            and `p` is the number of columns.
 *
 * @return A matrix (vector of vectors of floats) that represents the product of `lhs` and `rhs`.
 *         The result will have dimensions (m x p), where `m` is the number of rows in `lhs`
 *         and `p` is the number of columns in `rhs`.
 *
 * @throws std::invalid_argument if the number of columns in `lhs` does not match the number of rows in `rhs`.
 */
template <typename T>
void matmul_ref_inner(Vector<T, Device::CPU> &out, const Vector<T, Device::CPU> &lhs,
                      const Vector<T, Device::CPU> &rhs) {
    const size_t lhs_rows = lhs.extents(0);
    const size_t lhs_cols = lhs.extents(1);
    const size_t rhs_rows = rhs.extents(0);
    const size_t rhs_cols = rhs.extents(1);

    if (out.id() == lhs.id()) {
        throw std::invalid_argument("out and lhs cannot point to the same data");
    }

    if (out.id() == rhs.id()) {
        throw std::invalid_argument("out and rhs cannot point to the same data");
    }

    if (lhs_cols != rhs_rows) {
        throw std::invalid_argument("Matrix dimensions do not match for multiplication.");
    }

    if (lhs_rows != out.extents(0)) {
        throw std::invalid_argument("Matrix dimensions do not match for multiplication.");
    }

    if (rhs_cols != out.extents(1)) {
        throw std::invalid_argument("Matrix dimensions do not match for multiplication.");
    }

    auto dot = [](const Vector<T, Device::CPU> &a, const Vector<T, Device::CPU> &b) {
        T sum = 0;
        auto a_itr = a.begin();
        auto b_itr = b.begin();
        for (; a_itr != a.end(); ++a_itr, ++b_itr) {
            sum += *a_itr * *b_itr;
        }
        return sum;
    };

    auto o_itr = out.begin();

    for (size_t i = 0; i < lhs_rows; ++i) {
        const auto lhs_i = lhs.slice({{i, i + 1}, {0, lhs_cols}});
        for (size_t j = 0; j < rhs_cols; ++j, ++o_itr) {
            const auto rhs_j = rhs.slice({{0, rhs_rows}, {j, j + 1}});
            *o_itr = dot(lhs_i, rhs_j);
        }
    }
}

template <typename T>
void matmul_ref(Vector<T, Device::CPU> &out, const Vector<T, Device::CPU> &lhs, const Vector<T, Device::CPU> &rhs) {
    if (out.rank() < 2) {
        throw std::invalid_argument("out must have rank >= 2");
    }

    if (lhs.rank() < 2) {
        throw std::invalid_argument("lhs must have rank >= 2");
    }

    if (rhs.rank() < 2) {
        throw std::invalid_argument("rhs must have rank >= 2");
    }

    auto out3 = out.to_rank(3);
    const auto lhs3 = lhs.to_rank(3);
    const auto rhs3 = rhs.to_rank(3);

    const auto out3_e0 = out3.extents(0);
    const auto lhs3_e0 = lhs3.extents(0);
    const auto rhs3_e0 = rhs3.extents(0);

    const auto bcast_e0 = std::max({out3_e0, lhs3_e0, rhs3_e0});

    if (out3_e0 != bcast_e0) {
        throw std::invalid_argument("out3_e0 != bcast_e0");
    }

    const auto lhs3_bcast = lhs3.broadcast({bcast_e0, lhs3.extents(1), lhs3.extents(2)});
    const auto rhs3_bcast = rhs3.broadcast({bcast_e0, rhs3.extents(1), rhs3.extents(2)});

    for (size_t i = 0; i < bcast_e0; ++i) {
        auto out3_i = out3.slice({{i, i + 1}}).squeeze_first();
        const auto lhs3_i = lhs3_bcast.slice({{i, i + 1}}).squeeze_first();
        const auto rhs3_i = rhs3_bcast.slice({{i, i + 1}}).squeeze_first();
        matmul_ref_inner(out3_i, lhs3_i, rhs3_i);
    }
}

/**
 * @brief Multiplies two rank 2 vectors and returns the resulting vector
 *
 * Assumes all vectors are rank 2, results undefined if not.
 */
template <typename T>
void gemm_2d(const enum CBLAS_TRANSPOSE trans_a, const enum CBLAS_TRANSPOSE trans_b, Vector<T, Device::CPU> &mat_c,
             const Vector<T, Device::CPU> &mat_a, const Vector<T, Device::CPU> &mat_b, T alpha, T beta) {
    size_t m = trans_a == CblasNoTrans ? mat_a.extents(0) : mat_a.extents(1);
    size_t n = trans_b == CblasNoTrans ? mat_b.extents(1) : mat_b.extents(0);
    size_t k = trans_a == CblasNoTrans ? mat_a.extents(1) : mat_a.extents(0);

    size_t lda = mat_a.extents(1);
    size_t ldb = mat_b.extents(1);
    size_t ldc = mat_c.extents(1);

    const T *a = mat_a.data();
    const T *b = mat_b.data();
    T *c = mat_c.data();

    if constexpr (std::is_same<T, float>::value) {
        cblas_sgemm(CblasRowMajor, trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    } else if constexpr (std::is_same<T, double>::value) {
        cblas_dgemm(CblasRowMajor, trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    } else {
        throw std::invalid_argument("Unsupported data type for CBLAS matmul.");
    }
}

template <typename T>
void gemm(const enum CBLAS_TRANSPOSE trans_a, const enum CBLAS_TRANSPOSE trans_b, Vector<T, Device::CPU> &c,
          const Vector<T, Device::CPU> &a, const Vector<T, Device::CPU> &b, T alpha, T beta) {

    if (c.rank() < 2) {
        throw std::invalid_argument("c must have rank >= 2");
    }

    if (a.rank() < 2) {
        throw std::invalid_argument("a must have rank >= 2");
    }

    if (b.rank() < 2) {
        throw std::invalid_argument("b must have rank >= 2");
    }

    auto c3 = c.to_rank(3);
    const auto a3 = a.to_rank(3);
    const auto b3 = b.to_rank(3);

    const auto c3_e0 = c3.extents(0);
    const auto a3_e0 = a3.extents(0);
    const auto b3_e0 = b3.extents(0);

    const auto bcast_e0 = std::max({c3_e0, a3_e0, b3_e0});

    if (c3_e0 != bcast_e0) {
        throw std::invalid_argument("c3_e0 != bcast_e0");
    }

    const auto a3_bcast = a3.broadcast({bcast_e0, a3.extents(1), a3.extents(2)});
    const auto b3_bcast = b3.broadcast({bcast_e0, b3.extents(1), b3.extents(2)});

    for (size_t i = 0; i < bcast_e0; ++i) {
        auto c3_i = c3.slice({{i, i + 1}}).squeeze_first();
        const auto a3_i = a3_bcast.slice({{i, i + 1}}).squeeze_first();
        const auto b3_i = b3_bcast.slice({{i, i + 1}}).squeeze_first();

        gemm_2d(trans_a, trans_b, c3_i, a3_i, b3_i, alpha, beta);
    }
}

template <typename T>
void matmul(Vector<T, Device::CPU> &out, const Vector<T, Device::CPU> &lhs, const Vector<T, Device::CPU> &rhs) {
    const size_t lhs_rows = lhs.extents(0);
    const size_t lhs_cols = lhs.extents(1);
    const size_t rhs_rows = rhs.extents(0);
    const size_t rhs_cols = rhs.extents(1);

    if (out.id() == lhs.id()) {
        throw std::invalid_argument("out and lhs cannot point to the same data");
    }

    if (out.id() == rhs.id()) {
        throw std::invalid_argument("out and rhs cannot point to the same data");
    }

    if (lhs_cols != rhs_rows) {
        throw std::invalid_argument("Matrix dimensions do not match for multiplication.");
    }

    if (lhs_rows != out.extents(0)) {
        throw std::invalid_argument("Matrix dimensions do not match for multiplication.");
    }

    if (rhs_cols != out.extents(1)) {
        throw std::invalid_argument("Matrix dimensions do not match for multiplication.");
    }

    gemm(CblasNoTrans, CblasNoTrans, out, lhs, rhs, static_cast<T>(1), static_cast<T>(0));
}
