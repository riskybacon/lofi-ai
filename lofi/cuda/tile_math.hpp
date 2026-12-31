/**
 * @file
 * @brief Math with whole tiles, for kernels that multiply matrices
 *
 * Each block of threads computes one tile of the result. Its kernel says what happens to the tiles, and the classes
 * here know which thread does it, where the numbers are meanwhile, and which instruction multiplies them:
 *
 *     InputTiles a_tiles(...), b_tiles(...);  // Go through shared memory, one after the other
 *     Sums<TILES> sums;
 *     for_each_tile([&] { sums.add_products(a_tiles, b_tiles); }, a_tiles, b_tiles);
 *     sums.store(...);                        // Can calculate something with each sum before it is written
 *
 * All threads of the block call these functions together, like in Triton. Other instructions for tensor cores need
 * another version of InputTiles, for_each_tile() and Sums, but the kernels can stay as they are.
 */
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <tuple>
#include <type_traits>
#include <utility>

#include <lofi/cuda/tensor_core.hpp>
#include <lofi/shared/tensor_view.hpp>

using lofi::MatmulTiles;
using lofi::TileBuffer;
using lofi::Tiles;
using lofi::View;

/**
 * @brief The elements of a tile that one thread copies from GPU memory to shared memory: a few neighbors in some rows
 *
 * Reading and writing are separate, so that a thread can start to read everything that it needs, and does something
 * else until the elements arrive. This made a matmul 2 times faster than reading one row after the other.
 *
 * @tparam Threads The number of threads in the block. Together, they copy the whole tile.
 * @tparam Aligned The result of MatrixView::has_aligned_rows(). Then one instruction reads 16 bytes, which is up to 4
 * times faster.
 */
template <typename T, size_t Rows, size_t Columns, unsigned Threads, bool Aligned>
class TileCopy {
    static constexpr unsigned size = sizeof(T) < 4 ? 16 / sizeof(T) : 4;
    static constexpr unsigned per_row = Columns / size; //< Threads
    static constexpr unsigned rows_per_thread = Rows * per_row / Threads;
    static_assert(Columns % size == 0 && Threads % per_row == 0 && rows_per_thread > 0);

    struct Elements {
        T x[size];
    };
    struct Words {
        unsigned x[sizeof(Elements) / 4];
    };

    // All loops over these are unrolled, so they are in registers. Words stay words until write(), because taking them
    // apart would wait for them.
    std::conditional_t<Aligned, Words, Elements> loaded_[rows_per_thread];
    unsigned num_columns_; //< Of the tile. Smaller at the end of the array.

    static __device__ unsigned column() { return threadIdx.x % per_row * size; }
    static __device__ unsigned row(const unsigned i) { return threadIdx.x / per_row + i * (Threads / per_row); }

    /**
     * @brief The bits of a word that belong to elements in the array
     */
    __device__ unsigned mask(const unsigned word) const {
        const int bytes = (static_cast<int>(num_columns_) - static_cast<int>(column())) * static_cast<int>(sizeof(T)) -
                          static_cast<int>(word) * 4;
        return bytes >= 4 ? ~0u : bytes <= 0 ? 0 : (1u << (bytes * 8)) - 1;
    }

  public:
    /**
     * @brief Start to read. Elements outside of the array become 0.
     */
    template <typename Tile>
    __device__ void read(const T *data, const Tile &tile) {
        const T *from = data + static_cast<ssize_t>(tile[row(0), column()]);
        const ssize_t next_row = tile.strides(0) * (Threads / per_row);
        const ssize_t next_column = tile.strides(1);
        num_columns_ = tile.extents(1);
        const unsigned num_rows = column() < num_columns_ ? tile.extents(0) : 0;
#pragma unroll
        for (unsigned i = 0; i < rows_per_thread; ++i, from += next_row) {
            auto &x = loaded_[i].x;
            if constexpr (Aligned) {
                // This can read a few elements after the end of a row, but only from the same 16 bytes as its last one.
                // Such memory always exists, see Memory<Device::CUDA>, and write() doesn't use them. With double, a
                // thread reads 16 bytes twice, and the second ones can be completely after the end.
#pragma unroll
                for (unsigned word = 0; word < sizeof(Words) / 4; word += 4) {
                    const size_t first = word * 4 / sizeof(T);
                    const bool exists = row(i) < num_rows && (word == 0 || column() + first < num_columns_);
                    const uint4 four = exists ? *reinterpret_cast<const uint4 *>(from + first) : uint4{};
                    x[word] = four.x;
                    x[word + 1] = four.y;
                    x[word + 2] = four.z;
                    x[word + 3] = four.w;
                }
            } else {
#pragma unroll
                for (unsigned j = 0; j < size; ++j) {
                    const bool exists = row(i) < num_rows && column() + j < num_columns_;
                    x[j] = exists ? from[j * next_column] : T(0);
                }
            }
        }
    }

    /**
     * @brief Wait for the elements, and write them with the element type of the buffer
     */
    template <typename Out, size_t Padding>
    __device__ void write(TileBuffer<Out, Rows, Columns, Padding> &out) const {
        // Two versions of the same loop, because removing elements takes many instructions
        if (Aligned && num_columns_ < Columns) {
            write<true>(out);
        } else {
            write<false>(out);
        }
    }

  private:
    /**
     * @tparam AtEnd Whether the tile is at the end of the array, so that some of the loaded elements aren't in it
     */
    template <bool AtEnd, typename Out, size_t Padding>
    __device__ void write(TileBuffer<Out, Rows, Columns, Padding> &out) const {
#pragma unroll
        for (unsigned i = 0; i < rows_per_thread; ++i) {
            auto loaded = loaded_[i];
            if constexpr (Aligned && AtEnd) {
#pragma unroll
                for (unsigned word = 0; word < sizeof(Words) / 4; ++word) {
                    loaded.x[word] &= mask(word);
                }
            }
            Out *const to = &out[row(i), column()];
            if constexpr (std::is_same_v<T, Out>) {
                *reinterpret_cast<uint4 *>(to) = std::bit_cast<uint4>(loaded);
            } else {
                const auto elements = std::bit_cast<Elements>(loaded);
#pragma unroll
                for (unsigned j = 0; j < size; ++j) {
                    to[j] = Out(elements.x[j]);
                }
            }
        }
    }
};

/**
 * @brief One matrix of a product, whose tiles are in shared memory one after the other
 *
 * A tile has the elements that a block needs for some terms of its sums. More terms at once are faster, because the
 * threads wait for each other less often, but each thread needs registers for the bytes that it reads ahead.
 *
 * @tparam In The element type in GPU memory. In shared memory, it is always BF16.
 * @tparam Size The number of rows of the first matrix, or columns of the second one, that the block needs
 * @tparam AlongRows Whether the terms of a sum are next to each other in memory. So the first matrix isn't transposed
 *                   in memory, or the second one is.
 * @tparam Aligned See MatrixView::has_aligned_rows()
 */
template <typename In, size_t Size, bool AlongRows, unsigned Threads, bool Aligned>
class InputTiles {
  public:
    static constexpr size_t terms = 128 / sizeof(In);

  private:
    static constexpr size_t rows = AlongRows ? Size : terms;
    static constexpr size_t columns = AlongRows ? terms : Size;
    static constexpr size_t axis = AlongRows ? 1 : 0; //< From one tile to the next
    using AllTiles = Tiles<rows, columns>;

  public:
    using Copy = TileCopy<In, rows, columns, Threads, Aligned>;
    using Buffer = TileBuffer<bf16, rows, columns, 8>; // With padding, see TileBuffer

    /**
     * @param buffer In shared memory
     * @param position Of the result, in tiles: the row for the first matrix, or the column for the second one
     */
    __device__ InputTiles(Buffer &buffer, const In *data, const View<2> &matrix, const size_t position)
        : buffer_(buffer), data_(data), tile_(AllTiles(matrix).template along<axis>(position).begin()) {}

    /**
     * @brief Whether there is a tile that wasn't written to shared memory yet
     */
    __device__ bool has_next() const { return tile_ != std::default_sentinel; }

    /**
     * @brief Start to read the next tile
     */
    __device__ void read(Copy &copy) const { copy.read(data_, *tile_); }

    /**
     * @brief Wait for it, and write it to shared memory
     */
    __device__ void write(const Copy &copy) {
        copy.write(buffer_);
        ++tile_;
    }

    /**
     * @brief Load 16 x 16 elements for a product, as its first or its second matrix
     *
     * @param position In the rows of the first matrix, or the columns of the second one
     * @param term The first term of the sums, in this tile
     */
    __device__ TensorCore::Input load_first(const size_t position, const size_t term) const {
        return TensorCore::load_a<!AlongRows>(address(position, term), Buffer::stride);
    }
    __device__ TensorCore::Input load_second(const size_t position, const size_t term) const {
        return TensorCore::load_b<AlongRows>(address(position, term), Buffer::stride);
    }

  private:
    Buffer &buffer_;
    const In *data_;
    typename AllTiles::template Iterator<axis> tile_;

    __device__ const bf16 *address(const size_t position, const size_t term) const {
        return AlongRows ? &buffer_[position, term] : &buffer_[term, position];
    }
};

/**
 * @brief Call func() for each tile of the inputs, while it is in shared memory
 *
 * The next tiles are on their way meanwhile.
 *
 * @param first, more The InputTiles of a product. All have the same number of tiles.
 */
template <typename First, typename... More>
__device__ void for_each_tile(const auto &func, First &first, More &...more) {
    // What each thread has loaded. This isn't a part of InputTiles, because an object that contains arrays is in
    // registers only after the loops over them are unrolled. This is late, and then the compiler calculates addresses
    // again for each tile, which took up to 7% of the time.
    typename First::Copy copy;
    std::tuple<typename More::Copy...> more_copies;
    const auto read = [&] {
        if (first.has_next()) {
            first.read(copy);
            std::apply([&](auto &...copies) { (more.read(copies), ...); }, more_copies);
        }
    };
    read();
    while (first.has_next()) {
        first.write(copy);
        std::apply([&](const auto &...copies) { (more.write(copies), ...); }, more_copies);
        __syncthreads();
        read();
        func();
        __syncthreads(); // Before the next tiles replace these
    }
}

/**
 * @brief Write the results of a warp to GPU memory
 *
 * They go through shared memory, so that the warp writes whole rows. That is faster.
 *
 * @tparam Whole Whether all of them belong to the array. This needs no checks, which made large tiles up to 1.3 times
 *               slower.
 * @param tile Where they belong
 * @param aligned Whether one instruction can write 16 bytes of a row, starting at the first element of the tile. Always
 *                true if Whole is.
 */
template <bool Whole, typename T, size_t PartRows, size_t PartColumns, typename Tile>
__device__ void write_products(T *out, const Tile &tile, const bool aligned,
                               const TensorCore (&products)[PartRows][PartColumns],
                               TileBuffer<float, TensorCore::size, TensorCore::size> &buffer) {
    constexpr unsigned size = TensorCore::size;
    const auto parts = tile.template divide<size, size>();
    const auto write = [&]<unsigned Neighbors>(const auto &part, std::integral_constant<unsigned, Neighbors>) {
#pragma unroll
        for (unsigned element = threadIdx.x % 32 * Neighbors; element < size * size; element += 32 * Neighbors) {
            const unsigned row = element / size;
            const unsigned column = element % size;
            if (!Whole && !part.contains(row, column)) {
                continue;
            }
            T *const to = &out[part[row, column]];
            if constexpr (Neighbors == 1) {
                *to = buffer[row, column];
            } else if constexpr (std::is_same_v<T, float>) {
                // As one value. The compiler split the write again if this read four numbers.
                *reinterpret_cast<uint4 *>(to) = *reinterpret_cast<const uint4 *>(&buffer[row, column]);
            } else {
                // Also as one value. This made gated_matmul() up to 1.5 times faster than a write for each number.
                alignas(16) T rounded[Neighbors];
#pragma unroll
                for (unsigned k = 0; k < Neighbors; ++k) {
                    rounded[k] = buffer[row, column + k];
                }
                *reinterpret_cast<uint4 *>(to) = *reinterpret_cast<const uint4 *>(rounded);
            }
        }
    };
#pragma unroll
    for (unsigned i = 0; i < PartRows; ++i) {
#pragma unroll
        for (unsigned j = 0; j < PartColumns; ++j) {
            const auto part = parts[i, j];
            products[i][j].store(buffer);
            __syncwarp();
            // At the end of the array, rows can be missing, but those that exist are written at once
            if (Whole || (aligned && part.extents(1) == size)) {
                write(part, std::integral_constant<unsigned, 16 / sizeof(T)>{});
            } else {
                write(part, std::integral_constant<unsigned, 1>{});
            }
            __syncwarp();
        }
    }
}

/**
 * @brief The sums of a block: its tile of a matrix product, or of several ones with the same first matrix
 *
 * Each warp has a part of the tile in its registers. If there are several products, it has the same part of all of
 * them, so that a thread can combine the sums that belong together.
 *
 * @tparam Sizes The tiles of each product
 * @tparam Count The number of products
 */
template <MatmulTiles Sizes, size_t Count = 1>
class Sums {
    static constexpr unsigned size = TensorCore::size;
    static constexpr unsigned part_rows = Sizes.warp_rows / size;
    static constexpr unsigned part_columns = Sizes.warp_columns / size;
    static constexpr unsigned warps_per_row = Sizes.columns / Sizes.warp_columns;
    static constexpr unsigned num_warps = Sizes.threads / 32;
    static_assert(Sizes.warp_rows % size == 0 && Sizes.warp_columns % size == 0 &&
                  num_warps * Sizes.warp_rows * Sizes.warp_columns == Sizes.rows * Sizes.columns);

    // All loops over these are unrolled, so they are in registers
    TensorCore products_[Count][part_rows][part_columns];

    // Which part this warp has. Calculated once, and not for each tile.
    const unsigned warp_ = threadIdx.x / 32;
    const unsigned first_row_ = warp_ / warps_per_row * static_cast<unsigned>(Sizes.warp_rows);
    const unsigned first_column_ = warp_ % warps_per_row * static_cast<unsigned>(Sizes.warp_columns);

  public:
    /**
     * @brief Shared memory for store()
     */
    using Memory = TileBuffer<float, size, size>[num_warps];

    /**
     * @brief Add the products of the tiles that are in shared memory now
     *
     * @param b One matrix for each of the products
     */
    template <typename A, typename... B>
        requires(sizeof...(B) == Count)
    __device__ void add_products(const A &a, const B &...b) {
#pragma unroll
        for (size_t term = 0; term < A::terms; term += size) {
            TensorCore::Input a_parts[part_rows];
            TensorCore::Input b_parts[Count][part_columns];
#pragma unroll
            for (unsigned i = 0; i < part_rows; ++i) {
                a_parts[i] = a.load_first(first_row_ + i * size, term);
            }
#pragma unroll
            for (unsigned j = 0; j < part_columns; ++j) {
                unsigned product = 0;
                ((b_parts[product++][j] = b.load_second(first_column_ + j * size, term)), ...);
            }
#pragma unroll
            for (unsigned i = 0; i < part_rows; ++i) {
#pragma unroll
                for (unsigned j = 0; j < part_columns; ++j) {
#pragma unroll
                    for (unsigned product = 0; product < Count; ++product) {
                        products_[product][i][j].add_product(a_parts[i], b_parts[product][j]);
                    }
                }
            }
        }
    }

    /**
     * @brief Write the tile to GPU memory, after calculating something with each of its elements
     *
     * @param tile Where it belongs in out
     * @param func Gets the sums of all products for an element, and then its row and column in the tile
     */
    template <typename T>
    __device__ void store(Memory &memory, T *out, const typename Tiles<Sizes.rows, Sizes.columns>::Tile &tile,
                          const auto &func) {
#pragma unroll
        for (unsigned i = 0; i < part_rows; ++i) {
#pragma unroll
            for (unsigned j = 0; j < part_columns; ++j) {
                TensorCore::for_each(
                    [&](const unsigned half, const unsigned k, const unsigned row, const unsigned column) {
                        products_[0][i][j].sums[half][k] = [&]<size_t... Product>(std::index_sequence<Product...>) {
                            return func(products_[Product][i][j].sums[half][k]..., first_row_ + i * size + row,
                                        first_column_ + j * size + column);
                        }(std::make_index_sequence<Count>{});
                    });
            }
        }
        const auto part =
            tile.template divide<Sizes.warp_rows, Sizes.warp_columns>()[warp_ / warps_per_row, warp_ % warps_per_row];
        const auto address = reinterpret_cast<uintptr_t>(out + static_cast<ssize_t>(part[0u, 0u]));
        const bool aligned = part.strides(1) == 1 && part.strides(0) * sizeof(T) % 16 == 0 && address % 16 == 0;
        if (aligned && part.extents(0) == Sizes.warp_rows && part.extents(1) == Sizes.warp_columns) {
            write_products<true>(out, part, true, products_[0], memory[warp_]);
        } else {
            write_products<false>(out, part, aligned, products_[0], memory[warp_]);
        }
    }

    /**
     * @brief The same without a calculation
     */
    template <typename T>
    __device__ void store(Memory &memory, T *out, const typename Tiles<Sizes.rows, Sizes.columns>::Tile &tile) {
        store(memory, out, tile, [](const float sum, unsigned, unsigned) { return sum; });
    }
};

/**
 * @brief The row and the column of a tile of a matrix
 */
struct TilePosition {
    unsigned row;
    unsigned column;
};

/**
 * @brief Which tile a block computes, so that blocks with neighboring numbers form squares
 *
 * They run at about the same time. They read the same tiles of the first matrix of a product if they are in the same
 * row, and the same tiles of the second one if they are in the same column. In a square, they read the fewest different
 * tiles, and find most of them in the cache.
 *
 * @param rows, columns The number of tiles
 * @param group_rows The number of rows of such a square
 */
__device__ inline TilePosition position_in_squares(const unsigned block, const unsigned rows, const unsigned columns,
                                                   const unsigned group_rows) {
    const unsigned first_row = block / (group_rows * columns) * group_rows;
    const unsigned rows_here = min(group_rows, rows - first_row); // The last group can have fewer
    const unsigned in_group = block % (group_rows * columns);
    return {first_row + in_group % rows_here, in_group / rows_here};
}
