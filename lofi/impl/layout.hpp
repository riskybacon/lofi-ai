#pragma once
#include <sstream>
#include <stdexcept>
#include <sys/types.h>
#include <type_traits>
#include <vector>

#include <lofi/cuda_util.hpp>
#include <lofi/device.hpp>
#include <lofi/impl/span.hpp>
#include <lofi/util.hpp>

#ifdef __CUDACC__
#include <cuda/std/tuple>
using cuda::std::tuple;
#else
#include <tuple>
using std::tuple;
#endif

using extent_type = std::vector<size_t>;
using stride_type = std::vector<ssize_t>;

CALLABLE_ANY void _assert_size_eq(const size_t new_size, const size_t size, const char *file, const int line) {
    if (new_size != size) {
#ifdef __CUDA_ARCH__
        printf("[%s:%d]: Expected size=%zu, got %zu\n", file, line, size, new_size);
        assert(false);
#else
        std::stringstream ss;
        ss << "[" << file << ":" << line << "]: Expected size=" << size << ", got " << new_size;
        throw std::invalid_argument(ss.str());
#endif
    }
}

#define assert_size_eq(a, b) _assert_size_eq(a, b, __FILE__, __LINE__)

#ifdef __CUDA_ARCH__
CALLABLE_DEVICE void _assert_size_le(size_t a, size_t b, const char *file, int line) {
    if (a > b) {
        printf("%s:%d: %zu is not less than or equal to %zu\n", file, line, a, b);
        assert(false);
    }
}
#else
CALLABLE_HOST void _assert_size_le(size_t a, size_t b, const char *file, int line) {
    if (a > b) {
        std::stringstream ss;
        ss << file << ":" << line << ": " << a << " is not less than or equal to " << b << std::endl;
        std::abort();
    }
}
#endif

#define assert_size_le(a, b) _assert_size_le(a, b, __FILE__, __LINE__)

template <typename T>
    requires std::integral<T>
CALLABLE_HOST void copy(size_t *dst, std::initializer_list<T> src, size_t MAX_DST_SIZE) {
    assert_size_le(src.size(), MAX_DST_SIZE);

    size_t i = 0;

    for (auto itr = src.begin(); itr != src.end(); ++itr, ++i) {
        dst[i] = static_cast<size_t>(*itr);
    }
}

template <typename T>
    requires std::integral<T>
CALLABLE_HOST void copy(size_t *dst, const std::vector<T> &src, size_t MAX_DST_SIZE) {
    assert_size_le(src.size(), MAX_DST_SIZE);

    for (size_t i = 0; i < src.size(); ++i) {
        dst[i] = static_cast<size_t>(src[i]);
    }
}

template <typename T>
    requires std::integral<T>
CALLABLE_ANY void copy(size_t *dst, span<const T> &src, size_t MAX_DST_SIZE) {
    assert_size_le(src.size(), MAX_DST_SIZE);

    size_t i = 0;

    for (auto itr = src.begin(); itr != src.end(); ++itr, ++i) {
        dst[i] = static_cast<size_t>(*itr);
    }
}

template <typename T>
    requires std::integral<T>
CALLABLE_ANY void copy(size_t *dst, const T *src, size_t MAX_DST_SIZE) {
    for (size_t i = 0; i < MAX_DST_SIZE; ++i) {
        dst[i] = static_cast<size_t>(src[i]);
    }
}

template <typename T>
    requires std::integral<T>
CALLABLE_ANY void copy(ssize_t *dst, const T *src, size_t MAX_DST_SIZE) {
    for (size_t i = 0; i < MAX_DST_SIZE; ++i) {
        dst[i] = static_cast<size_t>(src[i]);
    }
}


enum class KeepDim { True, False };

CALLABLE_ANY void make_strides_row_major(ssize_t *strides, size_t *extents, const size_t n) {
    size_t next_stride = 1;
    for (size_t j = 0; j < n; ++j) {
        const size_t i = n - 1 - j;
        if (extents[i] == 1) {
            strides[i] = 0;
        } else {
            strides[i] = next_stride;
            next_stride *= extents[i];
        }
    }
}

CALLABLE_ANY size_t num_elements(size_t const *const extents, const size_t n) {
    size_t size = 1;
    for (size_t i = 0; i < n; ++i) {
        size *= extents[i];
    }
    return size;
}

CALLABLE_ANY void unravel_index(span<size_t> &out, size_t flat_idx, span<const size_t> &extents,
                                const size_t MAX_RANK) {
    const size_t n = extents.size();

    if (out.size() > MAX_RANK) {
#ifdef __CUDA_ARCH__
        printf("out.size() must be <= %llu, got %llu\n", MAX_RANK, out.size());
        assert(false);
#else
        std::stringstream ss;
        ss << "out.size() must be <= " << MAX_RANK << ", got " << out.size();
        throw std::invalid_argument(ss.str());
#endif
    }

    if (out.size() != extents.size()) {
#ifdef __CUDA_ARCH__
        printf("out.size() must be equal to extents.size(), got %llu and %llu\n", out.size(), n);
        assert(false);
#else
        std::stringstream ss;
        ss << "out.size() must be equal to extents.size(), got " << out.size() << " and " << n;
        throw std::invalid_argument(ss.str());
#endif
    }

    for (size_t i = 0; i < n; ++i) {
        size_t stride = 1;
        for (size_t j = i + 1; j < n; ++j) {
            stride *= extents[j];
        }
        out[i] = (flat_idx / stride) % extents[i];
    }
}

// Broadcast two shapes
CALLABLE_ANY void broadcast_extents(span<size_t> &bcast_exts, span<const size_t> &extent_a, span<const size_t> &extent_b) {
    size_t n = extent_a.size() > extent_b.size() ? extent_a.size() : extent_b.size();

    for (size_t i = 0; i < n; ++i) {
        size_t dim_a = (i < n - extent_a.size()) ? 1 : extent_a[i - (n - extent_a.size())];
        size_t dim_b = (i < n - extent_b.size()) ? 1 : extent_b[i - (n - extent_b.size())];
        if (dim_a != dim_b && dim_a != 1 && dim_b != 1) {
#ifdef __CUDA_ARCH__
            printf("extents %llu and %llu cannot be broadcast together.\n", dim_a, dim_b);
#else            
            std::stringstream ss;
            ss << "extents " << extent_a << " and " << extent_b << " cannot be broadcast together.";
            throw std::invalid_argument("extents cannot be broadcast together.");
#endif
        }
        bcast_exts[i] = dim_a > dim_b ? dim_a : dim_b;
    }
}

CALLABLE_ANY void broadcast_extents(span<size_t> &bcast_exts, span<const size_t> &&extent_a, span<const size_t> &extent_b) {
    return broadcast_extents(bcast_exts, extent_a, extent_b);
}

struct Layout {
    constexpr static size_t MAX_RANK = 5;

    size_t rank_ = 0;
    ssize_t offset_ = 0;
    size_t size_ = 0;
    size_t mod_ = 0;

    size_t extents_[MAX_RANK];
    ssize_t strides_[MAX_RANK];

  public:
    Layout() = default;

#ifdef __CUDA_ARCH__
    CALLABLE_DEVICE void initialize(const size_t rank) {
        rank_ = rank;

        make_strides_row_major(strides_, extents_, rank_);
        size_ = num_elements(extents_, rank_);

        offset_ = 0;
        mod_ = size_;
    }
#else
    CALLABLE_HOST void initialize(const size_t rank) {
        rank_ = rank;

        make_strides_row_major(strides_, extents_, rank_);
        size_ = num_elements(extents_, rank_);

        offset_ = 0;
        mod_ = size_;
    }
#endif

    template <typename T>
        requires std::integral<T>
    CALLABLE_HOST Layout(std::initializer_list<T> extents) {
        copy(extents_, extents, MAX_RANK);
        initialize(extents.size());
    }

    template <typename T>
        requires std::integral<T>
    CALLABLE_HOST Layout(const std::vector<T> &extents) {
        copy(extents_, extents, MAX_RANK);
        initialize(extents.size());
    }

    template <typename T>
        requires std::integral<T>
    CALLABLE_HOST Layout(std::vector<T> &&extents) {
        copy(extents_, extents, MAX_RANK);
        initialize(extents.size());
    }

    template <typename T>
        requires std::integral<T>
    CALLABLE_ANY Layout(span<const T> &extents) {
        copy(extents_, extents, MAX_RANK);
        initialize(extents.size());
    }

    template <typename T>
        requires std::integral<T>
    CALLABLE_ANY Layout(span<const T> &&extents) {
        copy(extents_, extents, MAX_RANK);
        initialize(extents.size());
    }

    template <typename T>
        requires std::integral<T>
    CALLABLE_ANY Layout(span<T> &extents) {
        copy(extents_, extents, MAX_RANK);
        initialize(extents.size());
    }

    template <typename T>
        requires std::integral<T>
    CALLABLE_ANY Layout(span<T> &&extents) {
        copy(extents_, extents, MAX_RANK);
        initialize(extents.size());
    }

    // CALLABLE_HOST Layout(const extent_type &extents) {
    //     if (extents.size() > MAX_RANK) {
    //         std::stringstream ss;
    //         ss << "Layout: extents.size() must be <= 5, got " << extents.size();
    //         throw std::invalid_argument(ss.str());
    //     }

    //     for (size_t i = 0; i < extents.size(); ++i) {
    //         extents_[i] = extents[i];
    //     }

    //     rank_ = extents.size();
    //     make_strides_row_major(strides_, extents_, rank_);

    //     offset_ = 0;
    //     size_ = num_elements(extents.data(), extents.size());
    //     mod_ = size_;
    // }

    // CALLABLE_HOST Layout(const extent_type &extents, const stride_type &strides, const ssize_t offset) {
    //     if (extents.size() > MAX_RANK) {
    //         std::stringstream ss;
    //         ss << "Layout: extents.size() must be <= 5, got " << extents.size();
    //         throw std::invalid_argument(ss.str());
    //     }

    //     if (strides.size() > MAX_RANK) {
    //         std::stringstream ss;
    //         ss << "Layout: extents.size() must be <= 5, got " << extents.size();
    //         throw std::invalid_argument(ss.str());
    //     }

    //     if (strides.size() != extents.size()) {
    //         std::stringstream ss;
    //         ss << "Layout: extents.size() must be equal to strides.size(), got " << extents.size() << " and "
    //            << strides.size();
    //         throw std::invalid_argument(ss.str());
    //     }

    //     for (size_t i = 0; i < extents.size(); ++i) {
    //         extents_[i] = extents[i];
    //         strides_[i] = strides[i];
    //     }

    //     rank_ = extents.size();
    //     offset_ = offset;
    //     size_ = num_elements(extents.data(), extents.size());
    //     mod_ = size_;
    // }

    CALLABLE_ANY Layout(const size_t extents[MAX_RANK], const ssize_t strides[MAX_RANK],
                       const size_t rank, const ssize_t offset, const size_t size, const size_t mod)
        : rank_(rank), offset_(offset), size_(size), mod_(mod) {
        // size_t *extents_ptr = extents_;
        // size_t *strides_ = strides_;
        copy(extents_, extents, MAX_RANK);
        copy(strides_, strides, MAX_RANK);
    }

    // CALLABLE_ANY Layout(const Layout &other) {
    //     copy(other);
    // }

    // CALLABLE_ANY Layout(Layout &&other) {
    //     copy(other);
    // }

    // CALLABLE_ANY Layout &operator=(const Layout &other) {
    //     if (this != &other) {
    //         copy(other);
    //     }
    //     return *this;
    // }

    // CALLABLE_ANY Layout &operator=(Layout &&other) {
    //     if (this != &other) {
    //         copy(other);
    //     }
    //     return *this;
    // }

    // CALLABLE_ANY void copy(const Layout &other) {
    //     rank_ = other.rank_;
    //     offset_ = other.offset_;
    //     size_ = other.size_;
    //     mod_ = other.mod_;

    //     for (size_t i = 0; i < rank_; ++i) {
    //         extents_[i] = other.extents_[i];
    //         strides_[i] = other.strides_[i];
    //     }
    // }

    CALLABLE_ANY size_t rank() const { return rank_; }
    CALLABLE_ANY ssize_t offset() const { return offset_; }
    CALLABLE_ANY size_t size() const { return size_; }
    CALLABLE_ANY size_t mod() const { return mod_; }

    CALLABLE_ANY auto extents(const size_t i) const { return extents_[i]; }
    CALLABLE_ANY auto extents() const { return span<const size_t>(extents_, rank_); }
    CALLABLE_ANY auto strides() const { return span<const ssize_t>(strides_, rank_); }

    bool operator==(const Layout &other) const {
        return extents() == other.extents() && strides() == other.strides() && offset() == other.offset();
    }

    bool operator!=(const Layout &other) const { return !(*this == other); }

    /**
     * Broadcast this layout to the given extents. Indexes returned by the iterator will be repeated
     */
    CALLABLE_ANY Layout broadcast(span<const size_t> &bcast_extents) const {
        const size_t src_size = extents().size();
        const size_t dst_size = bcast_extents.size();

        if (dst_size < src_size) {
#ifdef __CUDA_ARCH__
            // printf("cannot broadast from `%llu` to `%llu`\n", extents(), bcast_extents);
            assert(false);
#else
            std::stringstream ss;
            ss << "cannot broadast from `" << extents() << "` to `" << bcast_extents << "`";
            throw std::invalid_argument(ss.str());
#endif
        }

        Layout layout;

        size_t bcast_rank = src_size > dst_size ? src_size : dst_size;
        span<size_t> out_extents(layout.extents_, bcast_rank);

        // Check that these two extents can be broadcast throws std::invalid_argument on failure
        broadcast_extents(out_extents, extents(), bcast_extents);

        const size_t size_diff = dst_size - src_size;
        for (size_t i = 0; i < size_diff; ++i) {
            layout.strides_[i] = 0;
        }

        for (size_t i = 0, j = size_diff; i < src_size; ++i, ++j) {
            layout.strides_[j] = strides_[i];
        }

        const size_t new_size = num_elements(bcast_extents.data(), bcast_extents.size());

        layout.rank_ = dst_size;
        layout.offset_ = offset_;
        layout.size_ = new_size;
        layout.mod_ = mod_;

        return layout;
    }

    CALLABLE_HOST auto broadcast(const std::vector<size_t> &bcast_extents) const {
        span spn{std::as_const(bcast_extents)};
        return broadcast(spn);
    }

    CALLABLE_ANY Layout broadcast(span<const size_t> &&bcast_extents) const {
        return broadcast(bcast_extents);
    }

    CALLABLE_ANY auto slice(span<const tuple<size_t, size_t>> &params) const {
        if (params.size() > rank()) {
#ifdef __CUDA_ARCH__
            printf("too many parameters for tensor of rank %llu\n", rank());
            assert(false);
#else
            std::stringstream ss;
            ss << "too many parameters for tensor of rank " << rank();
            throw std::invalid_argument(ss.str());
#endif
        }

        Layout layout;

        for (size_t i = 0; i < rank(); ++i) {
            layout.extents_[i] = extents_[i];
            layout.strides_[i] = strides_[i];
        }

        for (size_t i = rank(); i < MAX_RANK; ++i) {
            layout.extents_[i] = 0;
            layout.strides_[i] = 0;
        }

        ssize_t new_offset = offset_;

        for (size_t i = 0; i < params.size(); ++i) {
            const auto [start, stop] = params[i];
            if (stop < start) {
#ifdef __CUDA_ARCH__
                printf("slice: stop index is less than start index, start=%llu, stop=%llu\n", start, stop);
                assert(false);
#else
                std::stringstream ss;
                ss << "slice: stop index is less than start index, start=" << start << ", stop=" << stop;
                throw std::invalid_argument(ss.str());
#endif
            }

            layout.extents_[i] = stop - start;
            new_offset += start * layout.strides_[i];
        }

        for (size_t i = params.size(); i < MAX_RANK; ++i) {
            layout.extents_[i] = extents_[i];
            layout.strides_[i] = strides_[i];
        }

        const size_t new_size = num_elements(layout.extents_, rank());

        layout.rank_ = rank();
        layout.offset_ = new_offset;
        layout.size_ = new_size;
        layout.mod_ = mod_;

        return layout;
    }

    CALLABLE_HOST auto slice(const std::vector<tuple<size_t, size_t>> &params) const {
        span spn{std::as_const(params)};
        return slice(spn);
    }

    CALLABLE_ANY auto view(const span<const size_t> &extents_vec) const {
        const size_t cur_rank = rank();
        const size_t new_rank = extents_vec.size();

        size_t extents[MAX_RANK];
        ssize_t strides[MAX_RANK];

        for (size_t i = 0; i < new_rank; ++i) {
            extents[i] = extents_vec[i];
        }

        const size_t new_size = num_elements(extents, new_rank);
        assert_size_eq(new_size, size());

        const size_t src_offset = cur_rank > new_rank ? cur_rank - new_rank : 0;
        const size_t dst_offset = cur_rank > new_rank ? 0 : new_rank - cur_rank;

        for (size_t i = src_offset, j = dst_offset; i < cur_rank; ++i, ++j) {
            strides[j] = strides_[i];
        }

        for (size_t i = dst_offset; i > 0; --i) {
            strides[i - 1] = strides[i] * extents[i];
        }

        return Layout{extents, strides, new_rank, offset(), new_size, mod()};
    }

    CALLABLE_HOST auto view(const std::vector<size_t> &extents_vec) const {
        return view(span<const size_t>(extents_vec));
    }

    /**
     * @brief squeeze the tensor extents by removing extent 0 if it is one.
     */
    CALLABLE_ANY Layout squeeze_first() const {
        if (rank() == 0) {
#ifdef __CUDA_ARCH__
            printf("cannot squeeze first axis of a scalar tensor\n");
            assert(false);
#else
            throw std::invalid_argument("cannot squeeze first axis of a scalar tensor");
#endif
        }

        Layout layout;
        layout.rank_ = rank();
        layout.offset_ = offset();
        layout.size_ = size();
        layout.mod_ = mod();

        size_t extent_offset = 0;
        if (extents_[0] == 1) {
            layout.rank_ -= 1;
            extent_offset = 1;
        }

        for (size_t i = extent_offset; i < rank(); ++i) {
            layout.extents_[i - extent_offset] = extents_[i];
            layout.strides_[i - extent_offset] = strides_[i];
        }

        return layout;
    }

    CALLABLE_ANY Layout squeeze() const {
        Layout layout;

        size_t size = 1;

        size_t dst = 0;
        for (size_t src = 0; src < rank(); ++src) {
            if (extents_[src] != 1) {
                layout.extents_[dst] = extents_[src];
                layout.strides_[dst] = strides_[src];
                size *= extents_[src];
                dst++;
            }
        }

        layout.rank_ = dst;
        layout.offset_ = offset();
        layout.size_ = size;
        layout.mod_ = mod();

        for (size_t i = dst; i < MAX_RANK; ++i) {
            layout.extents_[i] = 0;
            layout.strides_[i] = 0;
        }

        return layout;
    }

    class Iterator {
        size_t pos = 0;
        span<const size_t> extents;
        span<const ssize_t> strides;
        ssize_t offset = 0;
        size_t idxs[MAX_RANK];
        size_t mod = 0;

      public:
        using difference_type = int;
        using value_type = size_t;

        Iterator() = default;

        CALLABLE_ANY Iterator(size_t pos, span<const size_t> &&extents, span<const ssize_t> &&strides, ssize_t offset,
                              size_t mod)
            : pos{pos}, extents{extents}, strides{strides}, offset{offset}, mod{mod} {
            span<size_t> idxs_span(idxs, extents.size());
            unravel_index(idxs_span, pos % mod, extents, MAX_RANK);
        }

        CALLABLE_ANY bool operator==(Iterator const &other) const { return pos == other.pos; }

        CALLABLE_ANY bool operator!=(Iterator const &other) const { return !(*this == other); }

        CALLABLE_ANY Iterator &operator++() {
            inc();
            return *this;
        }

        CALLABLE_ANY Iterator operator++(int) {
            Iterator tmp = *this;
            inc();
            return tmp;
        }

        CALLABLE_ANY void inc() {
            ++pos;
            for (ssize_t i = extents.size() - 1; i >= 0; i--) {
                size_t &idx = idxs[i];
                const size_t next_offset = offset + strides[i];
                const size_t rewind_offset = offset - strides[i] * (extents[i] - 1);
                const size_t next_idx = idx + 1;
                const size_t rewind_idx = 0;
                const bool is_last = idx == extents[i] - 1;

                idx = is_last ? rewind_idx : next_idx;
                offset = is_last ? rewind_offset : next_offset;

                if (!is_last) {
                    break;
                }

                // if (idxs[i] < (*extents)[i] - 1) {
                //     idxs[i]++;
                //     offset += (*strides)[i];
                //     break;
                // } else {
                //     idxs[i] = 0;
                //     offset -= (*strides)[i] * ((*extents)[i] - 1);
                // }
            }
        }

        CALLABLE_ANY value_type operator*() const { return offset % mod; }
    };

    CALLABLE_ANY auto begin() const { return Iterator{static_cast<size_t>(0), extents(), strides(), offset(), mod()}; }
    CALLABLE_ANY auto end() const { return Iterator{size(), extents(), strides(), offset(), mod()}; }

    CALLABLE_ANY auto cbegin() const { return Iterator{static_cast<size_t>(0), extents(), strides(), offset(), mod()}; }
    CALLABLE_ANY auto cend() const { return Iterator{size(), extents(), strides(), offset(), mod()}; }
};

std::ostream &operator<<(std::ostream &os, const Layout &t) {
    os << "(extents=" << t.extents() << ", strides=" << t.strides() << ", offset=" << t.offset() << ", mod=" << t.mod()
       << ")";
    return os;
}