/**
 * @file
 * @brief The classes of tile_math.hpp for the tensor cores of Hopper (sm_90a), with wgmma
 *
 * Four warps multiply together, and the tensor cores read both inputs from shared memory themselves. They do that in
 * the background, and other hardware (TMA) loads the next tiles meanwhile. The threads only start both, and need no
 * registers for the inputs.
 *
 * The rules are from the PTX reference of NVIDIA:
 * https://docs.nvidia.com/cuda/parallel-thread-execution/#asynchronous-warpgroup-level-matrix-multiply-accumulate-instructions
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <tuple>
#include <utility>

#include <lofi/cuda/tile_math.hpp>

namespace hopper {

inline constexpr unsigned GROUP_THREADS = 128; //< Four warps
inline constexpr unsigned GROUP_ROWS = 64;     //< Of the results of one instruction. Each warp has 16 of them.

/**
 * @brief A tile in shared memory, in the order that wgmma calls a swizzle of 128 bytes
 *
 * It consists of parts with 8 rows of 128 bytes. In each row, the pieces with 16 bytes are in another order, so that
 * eight rows can be read at once without two pieces from the same bank.
 */
template <size_t Rows, size_t Columns>
struct SwizzledBuffer {
    static constexpr size_t part_rows = 8;
    static constexpr size_t part_columns = 128 / sizeof(bf16);
    static constexpr size_t parts_down = Rows / part_rows;
    static constexpr size_t parts_right = (Columns + part_columns - 1) / part_columns;
    static constexpr size_t part_bytes = part_rows * 128;
    static_assert(Rows % part_rows == 0 && (Columns % part_columns == 0 || Columns < part_columns));

    alignas(part_bytes) bf16 data[parts_down * parts_right * part_rows * part_columns];

    /**
     * @brief What wgmma needs to know about the elements starting at this one. The row must be a multiple of 8, and the
     *        column of 8 inside of the first row of a part.
     */
    __device__ uint64_t descriptor(const unsigned row, const unsigned column) const {
        const unsigned part = column / part_columns * parts_down + row / part_rows;
        const auto address = static_cast<unsigned>(__cvta_generic_to_shared(data)) + part * part_bytes +
                             column % part_columns * sizeof(bf16);
        constexpr uint64_t right = parts_down * part_bytes; //< From a part to the one on its right. Only for M/N-major.
        constexpr uint64_t down = part_bytes;
        constexpr uint64_t swizzle = 1;
        return uint64_t{(address & 0x3FFFF) >> 4} | right >> 4 << 16 | down >> 4 << 32 | swizzle << 62;
    }
};

/**
 * @brief sums += a @ b for 64 x Columns results, in the background
 *
 * @param x The sums of this thread. They must not be used until wait() has returned.
 * @tparam TransposedA, TransposedB Whether the terms of a sum are not next to each other in shared memory
 */
template <size_t Columns, bool TransposedA, bool TransposedB>
__device__ __forceinline__ void start_product(TensorCore (&x)[Columns / TensorCore::size], const uint64_t a,
                                              const uint64_t b) {
    if constexpr (Columns == 32) {
        asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, "
                     "%10, %11, %12, %13, %14, %15}, "
                     "%16, %17, 1, 1, 1, %18, %19;"
                     : "+f"(x[0].sums[0][0]), "+f"(x[0].sums[0][1]), "+f"(x[0].sums[0][2]), "+f"(x[0].sums[0][3]),
                       "+f"(x[0].sums[1][0]), "+f"(x[0].sums[1][1]), "+f"(x[0].sums[1][2]), "+f"(x[0].sums[1][3]),
                       "+f"(x[1].sums[0][0]), "+f"(x[1].sums[0][1]), "+f"(x[1].sums[0][2]), "+f"(x[1].sums[0][3]),
                       "+f"(x[1].sums[1][0]), "+f"(x[1].sums[1][1]), "+f"(x[1].sums[1][2]), "+f"(x[1].sums[1][3])
                     : "l"(a), "l"(b), "n"(TransposedA), "n"(TransposedB));
    } else if constexpr (Columns == 64) {
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, "
            "%12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
            "%32, %33, 1, 1, 1, %34, %35;"
            : "+f"(x[0].sums[0][0]), "+f"(x[0].sums[0][1]), "+f"(x[0].sums[0][2]), "+f"(x[0].sums[0][3]),
              "+f"(x[0].sums[1][0]), "+f"(x[0].sums[1][1]), "+f"(x[0].sums[1][2]), "+f"(x[0].sums[1][3]),
              "+f"(x[1].sums[0][0]), "+f"(x[1].sums[0][1]), "+f"(x[1].sums[0][2]), "+f"(x[1].sums[0][3]),
              "+f"(x[1].sums[1][0]), "+f"(x[1].sums[1][1]), "+f"(x[1].sums[1][2]), "+f"(x[1].sums[1][3]),
              "+f"(x[2].sums[0][0]), "+f"(x[2].sums[0][1]), "+f"(x[2].sums[0][2]), "+f"(x[2].sums[0][3]),
              "+f"(x[2].sums[1][0]), "+f"(x[2].sums[1][1]), "+f"(x[2].sums[1][2]), "+f"(x[2].sums[1][3]),
              "+f"(x[3].sums[0][0]), "+f"(x[3].sums[0][1]), "+f"(x[3].sums[0][2]), "+f"(x[3].sums[0][3]),
              "+f"(x[3].sums[1][0]), "+f"(x[3].sums[1][1]), "+f"(x[3].sums[1][2]), "+f"(x[3].sums[1][3])
            : "l"(a), "l"(b), "n"(TransposedA), "n"(TransposedB));
    } else if constexpr (Columns == 128) {
        asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, "
                     "%10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, "
                     "%29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
                     "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, "
                     "%64, %65, 1, 1, 1, %66, %67;"
                     : "+f"(x[0].sums[0][0]), "+f"(x[0].sums[0][1]), "+f"(x[0].sums[0][2]), "+f"(x[0].sums[0][3]),
                       "+f"(x[0].sums[1][0]), "+f"(x[0].sums[1][1]), "+f"(x[0].sums[1][2]), "+f"(x[0].sums[1][3]),
                       "+f"(x[1].sums[0][0]), "+f"(x[1].sums[0][1]), "+f"(x[1].sums[0][2]), "+f"(x[1].sums[0][3]),
                       "+f"(x[1].sums[1][0]), "+f"(x[1].sums[1][1]), "+f"(x[1].sums[1][2]), "+f"(x[1].sums[1][3]),
                       "+f"(x[2].sums[0][0]), "+f"(x[2].sums[0][1]), "+f"(x[2].sums[0][2]), "+f"(x[2].sums[0][3]),
                       "+f"(x[2].sums[1][0]), "+f"(x[2].sums[1][1]), "+f"(x[2].sums[1][2]), "+f"(x[2].sums[1][3]),
                       "+f"(x[3].sums[0][0]), "+f"(x[3].sums[0][1]), "+f"(x[3].sums[0][2]), "+f"(x[3].sums[0][3]),
                       "+f"(x[3].sums[1][0]), "+f"(x[3].sums[1][1]), "+f"(x[3].sums[1][2]), "+f"(x[3].sums[1][3]),
                       "+f"(x[4].sums[0][0]), "+f"(x[4].sums[0][1]), "+f"(x[4].sums[0][2]), "+f"(x[4].sums[0][3]),
                       "+f"(x[4].sums[1][0]), "+f"(x[4].sums[1][1]), "+f"(x[4].sums[1][2]), "+f"(x[4].sums[1][3]),
                       "+f"(x[5].sums[0][0]), "+f"(x[5].sums[0][1]), "+f"(x[5].sums[0][2]), "+f"(x[5].sums[0][3]),
                       "+f"(x[5].sums[1][0]), "+f"(x[5].sums[1][1]), "+f"(x[5].sums[1][2]), "+f"(x[5].sums[1][3]),
                       "+f"(x[6].sums[0][0]), "+f"(x[6].sums[0][1]), "+f"(x[6].sums[0][2]), "+f"(x[6].sums[0][3]),
                       "+f"(x[6].sums[1][0]), "+f"(x[6].sums[1][1]), "+f"(x[6].sums[1][2]), "+f"(x[6].sums[1][3]),
                       "+f"(x[7].sums[0][0]), "+f"(x[7].sums[0][1]), "+f"(x[7].sums[0][2]), "+f"(x[7].sums[0][3]),
                       "+f"(x[7].sums[1][0]), "+f"(x[7].sums[1][1]), "+f"(x[7].sums[1][2]), "+f"(x[7].sums[1][3])
                     : "l"(a), "l"(b), "n"(TransposedA), "n"(TransposedB));
    } else if constexpr (Columns == 192) {
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, "
            "%12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, "
            "%33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, "
            "%54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, "
            "%75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, "
            "%96, %97, 1, 1, 1, %98, %99;"
            : "+f"(x[0].sums[0][0]), "+f"(x[0].sums[0][1]), "+f"(x[0].sums[0][2]), "+f"(x[0].sums[0][3]),
              "+f"(x[0].sums[1][0]), "+f"(x[0].sums[1][1]), "+f"(x[0].sums[1][2]), "+f"(x[0].sums[1][3]),
              "+f"(x[1].sums[0][0]), "+f"(x[1].sums[0][1]), "+f"(x[1].sums[0][2]), "+f"(x[1].sums[0][3]),
              "+f"(x[1].sums[1][0]), "+f"(x[1].sums[1][1]), "+f"(x[1].sums[1][2]), "+f"(x[1].sums[1][3]),
              "+f"(x[2].sums[0][0]), "+f"(x[2].sums[0][1]), "+f"(x[2].sums[0][2]), "+f"(x[2].sums[0][3]),
              "+f"(x[2].sums[1][0]), "+f"(x[2].sums[1][1]), "+f"(x[2].sums[1][2]), "+f"(x[2].sums[1][3]),
              "+f"(x[3].sums[0][0]), "+f"(x[3].sums[0][1]), "+f"(x[3].sums[0][2]), "+f"(x[3].sums[0][3]),
              "+f"(x[3].sums[1][0]), "+f"(x[3].sums[1][1]), "+f"(x[3].sums[1][2]), "+f"(x[3].sums[1][3]),
              "+f"(x[4].sums[0][0]), "+f"(x[4].sums[0][1]), "+f"(x[4].sums[0][2]), "+f"(x[4].sums[0][3]),
              "+f"(x[4].sums[1][0]), "+f"(x[4].sums[1][1]), "+f"(x[4].sums[1][2]), "+f"(x[4].sums[1][3]),
              "+f"(x[5].sums[0][0]), "+f"(x[5].sums[0][1]), "+f"(x[5].sums[0][2]), "+f"(x[5].sums[0][3]),
              "+f"(x[5].sums[1][0]), "+f"(x[5].sums[1][1]), "+f"(x[5].sums[1][2]), "+f"(x[5].sums[1][3]),
              "+f"(x[6].sums[0][0]), "+f"(x[6].sums[0][1]), "+f"(x[6].sums[0][2]), "+f"(x[6].sums[0][3]),
              "+f"(x[6].sums[1][0]), "+f"(x[6].sums[1][1]), "+f"(x[6].sums[1][2]), "+f"(x[6].sums[1][3]),
              "+f"(x[7].sums[0][0]), "+f"(x[7].sums[0][1]), "+f"(x[7].sums[0][2]), "+f"(x[7].sums[0][3]),
              "+f"(x[7].sums[1][0]), "+f"(x[7].sums[1][1]), "+f"(x[7].sums[1][2]), "+f"(x[7].sums[1][3]),
              "+f"(x[8].sums[0][0]), "+f"(x[8].sums[0][1]), "+f"(x[8].sums[0][2]), "+f"(x[8].sums[0][3]),
              "+f"(x[8].sums[1][0]), "+f"(x[8].sums[1][1]), "+f"(x[8].sums[1][2]), "+f"(x[8].sums[1][3]),
              "+f"(x[9].sums[0][0]), "+f"(x[9].sums[0][1]), "+f"(x[9].sums[0][2]), "+f"(x[9].sums[0][3]),
              "+f"(x[9].sums[1][0]), "+f"(x[9].sums[1][1]), "+f"(x[9].sums[1][2]), "+f"(x[9].sums[1][3]),
              "+f"(x[10].sums[0][0]), "+f"(x[10].sums[0][1]), "+f"(x[10].sums[0][2]), "+f"(x[10].sums[0][3]),
              "+f"(x[10].sums[1][0]), "+f"(x[10].sums[1][1]), "+f"(x[10].sums[1][2]), "+f"(x[10].sums[1][3]),
              "+f"(x[11].sums[0][0]), "+f"(x[11].sums[0][1]), "+f"(x[11].sums[0][2]), "+f"(x[11].sums[0][3]),
              "+f"(x[11].sums[1][0]), "+f"(x[11].sums[1][1]), "+f"(x[11].sums[1][2]), "+f"(x[11].sums[1][3])
            : "l"(a), "l"(b), "n"(TransposedA), "n"(TransposedB));
    } else {
        static_assert(Columns == 0, "there is no instruction for this number of columns yet");
    }
}

/**
 * @brief Wait until at most Pending calls of commit() aren't done
 */
template <int Pending>
__device__ __forceinline__ void wait() {
    asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(Pending) : "memory");
}
__device__ __forceinline__ void commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void before_products() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }

/**
 * @brief A barrier in shared memory that completes when all bytes of a tile have arrived. It is used again and again,
 *        and each use is a phase.
 */
struct LoadBarrier {
    uint64_t opaque;

    __device__ unsigned address() const { return static_cast<unsigned>(__cvta_generic_to_shared(&opaque)); }

    /**
     * @brief For one thread, before all others use it
     */
    __device__ void init() { asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(address()) : "memory"); }

    /**
     * @brief For the same thread, once in each phase
     */
    __device__ void expect(const unsigned bytes) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(address()), "r"(bytes) : "memory");
    }

    /**
     * @brief Wait for the end of a phase
     *
     * @param odd Whether its number is odd. The first one is 0.
     */
    __device__ void wait(const unsigned odd) const {
        unsigned done = 0;
        while (!done) {
            asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                         : "=r"(done)
                         : "r"(address()), "r"(odd)
                         : "memory");
        }
    }
};

__device__ __forceinline__ void after_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }

/**
 * @brief Start to load a part of a matrix with up to 256 rows of 128 bytes to shared memory, already swizzled
 *
 * The size is in the map. Elements outside of the matrix become 0. The hardware does this without any thread, and tells
 * the barrier when it is done.
 */
__device__ __forceinline__ void start_load(bf16 *to, const lofi::TensorMap &map, const unsigned row,
                                           const unsigned column, const LoadBarrier &barrier) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], "
                 "[%4];" ::"r"(static_cast<unsigned>(__cvta_generic_to_shared(to))),
                 "l"(&map), "r"(column), "r"(row), "r"(barrier.address())
                 : "memory");
}

/**
 * @brief Like ::InputTiles, but the tiles are loaded without the threads, and several are on their way at once
 *
 * @tparam Size, AlongRows See ::InputTiles
 * @tparam Stages The number of tiles in shared memory
 */
template <size_t Size, bool AlongRows, unsigned Stages>
class InputTiles {
  public:
    static constexpr size_t terms = 128 / sizeof(bf16);
    static constexpr bool along_rows = AlongRows;
    static constexpr unsigned stages = Stages;

  private:
    using Tile = SwizzledBuffer<AlongRows ? Size : terms, AlongRows ? terms : Size>;

  public:
    using Buffer = Tile[Stages];
    static constexpr unsigned bytes = sizeof(Tile);

    /**
     * @param map Of the matrix, for boxes with as many rows as a tile and 128 bytes in each
     * @param num_terms The number of terms in each sum of the product
     */
    __device__ InputTiles(Buffer &buffers, const lofi::TensorMap &map, const size_t num_terms, const unsigned position)
        : buffers_(buffers), map_(map), first_(position * static_cast<unsigned>(Size)),
          count_((static_cast<unsigned>(num_terms) + terms - 1) / terms) {}

    __device__ unsigned count() const { return count_; }

    __device__ void start_load(const unsigned tile, const unsigned stage, const LoadBarrier &barrier) const {
        const unsigned term = tile * terms;
#pragma unroll
        for (unsigned part = 0; part < Tile::parts_right; ++part) {
            bf16 *const to = buffers_[stage].data + part * Tile::parts_down * Tile::part_bytes / sizeof(bf16);
            const unsigned column = part * Tile::part_columns;
            hopper::start_load(to, map_, AlongRows ? first_ : term, AlongRows ? term : first_ + column, barrier);
        }
    }

    /**
     * @brief Which tile descriptor() is about
     */
    __device__ void use(const unsigned stage) { stage_ = stage; }

    /**
     * @brief Where the numbers for some of the results are
     */
    __device__ uint64_t descriptor(const unsigned position, const unsigned term) const {
        return AlongRows ? buffers_[stage_].descriptor(position, term) : buffers_[stage_].descriptor(term, position);
    }

  private:
    Buffer &buffers_;
    const lofi::TensorMap &map_;
    unsigned first_;
    unsigned count_;
    unsigned stage_ = 0;
};

/**
 * @brief Like ::for_each_tile(), but the next tiles are loaded while the products of this one are computed
 *
 * @param barriers In shared memory
 * @param func Has to start products and call commit() once. All of them are done when this returns.
 */
template <typename First, typename... More>
__device__ void for_each_tile(LoadBarrier (&barriers)[First::stages], const auto &func, First &first, More &...more) {
    constexpr unsigned stages = First::stages;
    const unsigned count = first.count();
    const auto load = [&](const unsigned tile, const unsigned stage) {
        if (threadIdx.x == 0 && tile < count) {
            barriers[stage].expect(First::bytes + (More::bytes + ...));
            first.start_load(tile, stage, barriers[stage]);
            (more.start_load(tile, stage, barriers[stage]), ...);
        }
    };
    if (threadIdx.x == 0) {
        for (LoadBarrier &barrier : barriers) {
            barrier.init();
        }
        after_init();
    }
    __syncthreads();
    for (unsigned stage = 0; stage < stages; ++stage) {
        load(stage, stage);
    }
    before_products();
    unsigned stage = 0;
    unsigned odd = 0;
    unsigned before = 0; //< The stage of the tile before this one
    for (unsigned tile = 0; tile < count; ++tile) {
        barriers[stage].wait(odd);
        first.use(stage);
        (more.use(stage), ...);
        func();
        wait<1>(); // For the products of the tile before this one. The next tile can replace it, if all warps are done.
        if (tile > 0 && tile - 1 + stages < count) {
            __syncthreads();
            load(tile - 1 + stages, before);
        }
        before = stage;
        if (++stage == stages) {
            stage = 0;
            odd ^= 1;
        }
    }
    wait<0>();
}

/**
 * @brief Like ::Sums. Four warps have a part of the tile together.
 *
 * @tparam Sizes Here, warp_rows and warp_columns are the part of four warps
 */
template <MatmulTiles Sizes, size_t Count = 1>
class Sums {
    static constexpr unsigned size = TensorCore::size;
    static constexpr unsigned part_columns = Sizes.warp_columns;
    static constexpr unsigned num_products = Sizes.warp_rows / GROUP_ROWS; //< Below each other
    static constexpr unsigned groups_per_row = Sizes.columns / part_columns;
    static_assert(Sizes.warp_rows % GROUP_ROWS == 0 && Sizes.threads % GROUP_THREADS == 0 &&
                  Sizes.threads / GROUP_THREADS * Sizes.warp_rows * Sizes.warp_columns == Sizes.rows * Sizes.columns);

    // All loops over these are unrolled, so they are in registers. wgmma gives each thread the same elements as
    // mma.sync, with 16 rows for each warp.
    TensorCore products_[Count][num_products][1][part_columns / size];

    const unsigned group_ = threadIdx.x / GROUP_THREADS;
    const unsigned first_row_ = group_ / groups_per_row * static_cast<unsigned>(Sizes.warp_rows);
    const unsigned first_column_ = group_ % groups_per_row * part_columns;
    const unsigned row_in_product_ = threadIdx.x % GROUP_THREADS / 32 * size;

  public:
    using Memory = TileBuffer<float, size, size>[Sizes.threads / 32];

    template <typename A, typename... B>
        requires(sizeof...(B) == Count)
    __device__ void add_products(const A &a, const B &...b) {
#pragma unroll
        for (unsigned term = 0; term < A::terms; term += size) {
#pragma unroll
            for (unsigned i = 0; i < num_products; ++i) {
                const uint64_t rows = a.descriptor(first_row_ + i * GROUP_ROWS, term);
                unsigned product = 0;
                (start_product<part_columns, !A::along_rows, !B::along_rows>(products_[product++][i][0], rows,
                                                                             b.descriptor(first_column_, term)),
                 ...);
            }
        }
        commit();
    }

    template <typename T>
    __device__ void store(Memory &memory, T *out, const typename Tiles<Sizes.rows, Sizes.columns>::Tile &tile,
                          const auto &func) {
        const auto parts = tile.template divide<size, part_columns>();
#pragma unroll
        for (unsigned i = 0; i < num_products; ++i) {
            const unsigned first_row = first_row_ + i * GROUP_ROWS + row_in_product_;
#pragma unroll
            for (unsigned j = 0; j < part_columns / size; ++j) {
                TensorCore::for_each(
                    [&](const unsigned half, const unsigned k, const unsigned row, const unsigned column) {
                        products_[0][i][0][j].sums[half][k] = [&]<size_t... Product>(std::index_sequence<Product...>) {
                            return func(products_[Product][i][0][j].sums[half][k]..., first_row + row,
                                        first_column_ + j * size + column);
                        }(std::make_index_sequence<Count>{});
                    });
            }
            const auto part = parts[first_row / size, first_column_ / part_columns];
            const auto address = reinterpret_cast<uintptr_t>(out + static_cast<ssize_t>(part[0u, 0u]));
            const bool aligned = part.strides(1) == 1 && part.strides(0) * sizeof(T) % 16 == 0 && address % 16 == 0;
            if (aligned && part.extents(0) == size && part.extents(1) == part_columns) {
                write_products<true>(out, part, true, products_[0][i], memory[threadIdx.x / 32]);
            } else {
                write_products<false>(out, part, aligned, products_[0][i], memory[threadIdx.x / 32]);
            }
        }
    }

    template <typename T>
    __device__ void store(Memory &memory, T *out, const typename Tiles<Sizes.rows, Sizes.columns>::Tile &tile) {
        store(memory, out, tile, [](const float sum, unsigned, unsigned) { return sum; });
    }
};

} // namespace hopper
