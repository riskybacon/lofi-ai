/**
 * @file
 * @brief The instructions of tensor cores, for kernels. Only nvcc can compile this.
 */
#pragma once

#include <cstddef>

#include <cuda_bf16.h>

#include <lofi/shared/tiles/tiles.hpp>

using bf16 = __nv_bfloat16; // The same bits as std::bfloat16_t

/**
 * @brief Products of matrices with 16 x 16 elements, which the 32 threads of a warp compute together
 *
 * The names of the instructions and which thread has which element are from the PTX reference of NVIDIA:
 * https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions
 * wmma in mma.h is simpler, but doesn't always use ldmatrix, which made this up to 2 times slower.
 *
 * Each thread has two neighbors in rows that are 8 apart. In all of these, lane is the number of the thread in its
 * warp.
 */
struct TensorCore {
    static constexpr size_t size = 16;

    /**
     * @brief The elements of one matrix that a thread has, always two in each number
     */
    struct Input {
        unsigned x[4];
    };

    float sums[2][4] = {}; //< For columns 0 to 7, and 8 to 15

    /**
     * @brief One instruction reads four matrices with 8 x 8 elements, and each thread gives it the address of one row
     *
     * @tparam Transpose Whether the instruction transposes each of the four
     * @tparam Swap Whether the second one is right of the first one, and not below it
     */
    template <bool Transpose, bool Swap>
    static __device__ Input load(const bf16 *first, const size_t stride) {
        const unsigned lane = threadIdx.x % 32;
        const unsigned matrix = lane / 8;
        const unsigned below = Swap ? matrix / 2 : matrix % 2;
        const unsigned right = Swap ? matrix % 2 : matrix / 2;
        const auto address =
            static_cast<unsigned>(__cvta_generic_to_shared(first + (lane % 8 + below * 8) * stride + right * 8));
        Input out;
        if constexpr (Transpose) {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                         : "=r"(out.x[0]), "=r"(out.x[1]), "=r"(out.x[2]), "=r"(out.x[3])
                         : "r"(address));
        } else {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                         : "=r"(out.x[0]), "=r"(out.x[1]), "=r"(out.x[2]), "=r"(out.x[3])
                         : "r"(address));
        }
        return out;
    }

    /**
     * @brief Read the first matrix of a product from shared memory
     *
     * @tparam Transposed Whether the transposed matrix is in memory
     * @param first The first element. The address, and the distance between rows, must be a multiple of 16 bytes.
     */
    template <bool Transposed>
    static __device__ Input load_a(const bf16 *first, const size_t stride) {
        return load<Transposed, Transposed>(first, stride);
    }

    /**
     * @brief The same for the second matrix. The instruction for products needs its columns, so this is the other way
     *        around.
     */
    template <bool Transposed>
    static __device__ Input load_b(const bf16 *first, const size_t stride) {
        return load<!Transposed, Transposed>(first, stride);
    }

    /**
     * @brief sum += a @ b for 16 x 8 results and 16 terms
     *
     * Each thread has two terms next to each other in each number: of a the rows lane / 4 and then 8 more, for the
     * terms lane % 4 * 2 and then 8 more, and of b the column lane / 4 for the same terms. See for_each() for the
     * results.
     */
    static __device__ void add_product(float (&sum)[4], const unsigned (&a)[4], const unsigned b0, const unsigned b1) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                     : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }

    /**
     * @brief sums += a @ b
     */
    __device__ void add_product(const Input &a, const Input &b) {
        add_product(sums[0], a.x, b.x[0], b.x[1]);
        add_product(sums[1], a.x, b.x[2], b.x[3]);
    }

    /**
     * @brief Call func(half, i, row, column) for each number sums[half][i], with its position in the matrix
     */
    static __device__ void for_each(const auto &func) {
        const unsigned lane = threadIdx.x % 32;
#pragma unroll
        for (unsigned half = 0; half < 2; ++half) {
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                func(half, i, lane / 4 + i / 2 * 8, lane % 4 * 2 + i % 2 + half * 8);
            }
        }
    }

    /**
     * @brief Write the sums of this thread. The other threads of the warp write the rest.
     */
    __device__ void store(lofi::TileBuffer<float, size, size> &out) const {
        for_each([&](const unsigned half, const unsigned i, const unsigned row, const unsigned column) {
            out[row, column] = sums[half][i];
        });
    }
};

/**
 * @brief Call func with each element of a product that this thread has, and its row and column
 */
template <typename Core>
__device__ void for_each_sum(Core &core, const auto func) {
    TensorCore::for_each([&](const unsigned half, const unsigned i, const unsigned row, const unsigned column) {
        func(core.sums[half][i], row, column);
    });
}
