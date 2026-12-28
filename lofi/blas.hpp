/**
 * @brief Matrix multiplication with BLAS. The last two dimensions of a layout are matrices, and there is one for each
 *        position in the other dimensions.
 */
#pragma once

#include <algorithm>
#include <climits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <utility>

#include <cblas.h>

#include <lofi/device.hpp>
#include <lofi/layout.hpp>
#include <lofi/loops.hpp>

/**
 * @brief Whether BLAS uses other threads than OpenMP
 *
 * This depends on how OpenBLAS was built. If it does, its threads keep a core busy for a while after
 * each matmul(). Using OpenMP at the same time is then much slower than using only one core.
 */
inline bool blas_has_own_threads() {
    return openblas_get_parallel() == OPENBLAS_THREAD && openblas_get_num_threads() > 1;
}

/**
 * @brief How BLAS can read a matrix
 */
struct BlasMatrix {
    CBLAS_TRANSPOSE order; //< CblasNoTrans if the rows have no gaps, CblasTrans if the columns have none
    int stride;            //< From one row to the next, or from one column to the next

    BlasMatrix transpose() const { return {order == CblasTrans ? CblasNoTrans : CblasTrans, stride}; }

    /**
     * @brief Whether the next matrix continues where this one ends, so that BLAS can read both as one
     *
     * @param join CblasNoTrans to join matrices with this number of rows, CblasTrans for columns
     * @param distance From the first element of this matrix to the first element of the next one
     */
    bool continues(const CBLAS_TRANSPOSE join, const size_t num, const ssize_t distance) const {
        return order == join && distance == static_cast<ssize_t>(num) * stride;
    }
};

/**
 * @brief How BLAS can read the matrices of a layout, if it can
 *
 * BLAS only knows one stride, so either the rows or the columns must have no gaps. That is the case
 * for new tensors, also after a transpose, and for a slice of them. It isn't the case if there are
 * gaps in both directions, for example after selecting an index of the last dimension, or if a row
 * or a column is repeated by a broadcast.
 */
inline std::optional<BlasMatrix> blas_matrix(const Layout &layout) {
    const auto rows = static_cast<ssize_t>(layout.extents(layout.rank() - 2));
    const auto cols = static_cast<ssize_t>(layout.extents(layout.rank() - 1));
    // The stride of a dimension with only one position has no meaning, so use one that fits
    const ssize_t row_stride = rows > 1 ? layout.strides(layout.rank() - 2) : std::max<ssize_t>(1, cols);
    const ssize_t col_stride = cols > 1 ? layout.strides(layout.rank() - 1) : 1;

    if (std::max({rows, cols, row_stride, col_stride}) > INT_MAX) {
        return std::nullopt;
    }
    if (col_stride == 1 && row_stride >= std::max<ssize_t>(1, cols)) {
        return BlasMatrix{CblasNoTrans, static_cast<int>(row_stride)};
    }
    if ((row_stride == 1 || rows <= 1) && col_stride >= std::max<ssize_t>(1, rows)) {
        return BlasMatrix{CblasTrans, static_cast<int>(col_stride)};
    }
    return std::nullopt;
}

inline void gemm(const BlasMatrix a_as, const BlasMatrix b_as, const int m, const int n, const int k, const float *a,
                 const float *b, float *out, const int out_stride) {
    cblas_sgemm(CblasRowMajor, a_as.order, b_as.order, m, n, k, 1, a, a_as.stride, b, b_as.stride, 1, out, out_stride);
}

inline void gemm(const BlasMatrix a_as, const BlasMatrix b_as, const int m, const int n, const int k, const double *a,
                 const double *b, double *out, const int out_stride) {
    cblas_dgemm(CblasRowMajor, a_as.order, b_as.order, m, n, k, 1, a, a_as.stride, b, b_as.stride, 1, out, out_stride);
}

/**
 * @brief Matrices on a device that BLAS can read, with the same distance from each one to the next
 */
template <typename T, Device D>
struct BlasMatrices {
    T *data;
    BlasMatrix as;
    ssize_t distance;

    BlasMatrices transpose() const { return {data, as.transpose(), distance}; }
};

/**
 * @brief out += a @ b for num matrices, one after the other. The rows of out must not have gaps.
 *
 * a has m rows, b has n columns, and k is the size that they share. The version for the GPU is in lofi/cuda.hpp.
 */
template <typename T>
void add_products(const BlasMatrices<T, Device::CPU> &out, const BlasMatrices<T, Device::CPU> &a,
                  const BlasMatrices<T, Device::CPU> &b, const int m, const int n, const int k, const size_t num) {
    for (size_t i = 0; i < num; ++i) {
        const auto matrix = [i](const auto &x) { return x.data + static_cast<ssize_t>(i) * x.distance; };
        gemm(a.as, b.as, m, n, k, matrix(a), matrix(b), matrix(out), out.as.stride);
    }
}

/**
 * @brief The extents without the last two dimensions, which are the matrices
 */
inline extent_type batch_extents(extent_type extents) {
    extents.resize(extents.size() - 2);
    return extents;
}

/**
 * @brief The extents of a @ b. Throws if they don't fit together.
 */
inline extent_type matmul_extents(const extent_type &a, const extent_type &b) {
    if (a.size() < 2 || b.size() < 2 || a[a.size() - 1] != b[b.size() - 2]) {
        std::stringstream ss;
        ss << "matmul: extents `" << a << "` and `" << b << "` don't fit together";
        throw std::invalid_argument(ss.str());
    }
    extent_type out = or_throw(broadcast_extents(batch_extents(a), batch_extents(b)));
    out.push_back(a[a.size() - 2]);
    out.push_back(b[b.size() - 1]);
    return out;
}

/**
 * @brief out += a @ b
 *
 * The dimensions before the last two are broadcast. If this repeats a matrix of out, all products
 * that belong to it are added up. out must not overlap with a or b.
 *
 * This calls BLAS as few times as it can, because small matrices are slow: each call has a fixed cost,
 * and only uses one core.
 */
template <typename T, Device D = Device::CPU>
void add_matmul(const Elements<T, D> &out, const Elements<T, D> &a, const Elements<T, D> &b) {
    const extent_type product = matmul_extents(a.layout.extents(), b.layout.extents());
    const extent_type batch = or_throw(broadcast_extents(batch_extents(out.layout.extents()), batch_extents(product)));
    const size_t m = product[product.size() - 2];
    const size_t n = product[product.size() - 1];
    const size_t k = a.layout.extents(a.layout.rank() - 1);
    if (num_elements(product) == 0 || k == 0) {
        return;
    }

    struct Matrices {
        BlasMatrix as;
        Layout firsts; //< The first element of each matrix
    };
    const auto get_matrices = [&batch](const Layout &layout, const size_t rows, const size_t cols) {
        const size_t rank = batch.size();
        extent_type extents = batch;
        extents.push_back(rows);
        extents.push_back(cols);
        const Layout matrices = or_throw(layout.broadcast(extents));
        const auto as = blas_matrix(matrices);
        if (!as) {
            std::stringstream ss;
            ss << "matmul: BLAS can't read matrices with extents `" << layout.extents() << "` and strides `"
               << layout.strides() << "`, because their rows and their columns have gaps or are repeated. Use copy() "
               << "first";
            throw std::invalid_argument(ss.str());
        }
        return Matrices{*as, or_throw(or_throw(matrices.select(rank + 1, 0)).select(rank, 0))};
    };
    const auto outs = get_matrices(out.layout, m, n);
    const auto lhs = get_matrices(a.layout, m, k);
    const auto rhs = get_matrices(b.layout, k, n);

    for_each_row({outs.firsts, lhs.firsts, rhs.firsts},
                 [&](const auto &offsets, const auto &strides, const size_t num) {
                     const BlasMatrices<T, D> out_i{out.data + offsets[0], outs.as, strides[0]};
                     const BlasMatrices<T, D> a_i{a.data + offsets[1], lhs.as, strides[1]};
                     const BlasMatrices<T, D> b_i{b.data + offsets[2], rhs.as, strides[2]};

                     // Each product has the same b: the rows of all a, one below the other, give the rows of all out
                     const bool join_rows = strides[2] == 0 && lhs.as.continues(CblasNoTrans, m, strides[1]) &&
                                            outs.as.continues(CblasNoTrans, m, strides[0]);
                     // All products are added to the same out: they are one product with a longer sum
                     const bool join_sums = strides[0] == 0 && outs.as.order == CblasNoTrans &&
                                            lhs.as.continues(CblasTrans, k, strides[1]) &&
                                            rhs.as.continues(CblasNoTrans, k, strides[2]);
                     if ((join_rows || join_sums) && num * std::max(m, k) <= INT_MAX) {
                         add_products(out_i, a_i, b_i, join_rows ? m * num : m, n, join_sums ? k * num : k, 1);
                     } else if (outs.as.order == CblasNoTrans) {
                         add_products(out_i, a_i, b_i, m, n, k, num);
                     } else {
                         // BLAS writes rows, so compute the transposed results: (a @ b).T = b.T @ a.T
                         add_products(out_i.transpose(), b_i.transpose(), a_i.transpose(), n, m, k, num);
                     }
                 });
}
