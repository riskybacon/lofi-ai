#pragma once

#include <random>
#include <sstream>
#include <stdexcept>
#include <type_traits>

#include <lofi/cuda_util.hpp>
#include <lofi/device.hpp>
#include <lofi/impl/layout.hpp>

#ifdef BOUNDS_CHECK
constexpr bool _BOUNDS_CHECK = true;
#else
constexpr bool _BOUNDS_CHECK = false;
#endif

CALLABLE_ANY bool vector_bounds_check(size_t idx, size_t n) {
    if (idx >= n) {
#ifdef __CUDA_ARCH__
        printf("Vector access out of bounds: idx=%u >= %u\n", static_cast<unsigned int>(idx),
               static_cast<unsigned int>(n));
        assert(false);
#else
        std::stringstream ss;
        ss << "idx=" << idx << " >= " << n << std::endl;
        throw std::out_of_range(ss.str());
#endif
    }
    return true;
}

/**
 * @brief Non-owning vector-like container base class with a layout
 */
template <typename T, Device D>
    requires std::integral<T> || std::floating_point<T>
class Vector {
    using value_type = T;
    const Layout &layout_;
    value_type *data_ = nullptr;

  public:
    CALLABLE_ANY Vector(const Layout &layout, T *data) : layout_(layout), data_(data) {};
    CALLABLE_ANY Vector(const Layout &layout, Vector &data) : layout_(layout), data_(data.data_) {};

    Vector(const Vector &) = delete;
    Vector &operator=(const Vector &) = delete;

    CALLABLE_ANY value_type *data() const { return data_; }
    CALLABLE_ANY size_t size() const { return layout_.size(); }

    CALLABLE_ANY const Layout &layout() const { return layout_; }
    CALLABLE_ANY auto extents() const { return layout_.extents(); }

    CALLABLE_ANY ~Vector() { data_ = nullptr; }

    CALLABLE_ANY const value_type &operator[](const size_t idx) const {
        if constexpr (_BOUNDS_CHECK) {
            vector_bounds_check(idx, size());
        }
        return data_[idx];
    }

    CALLABLE_ANY value_type &operator[](const size_t idx) {
        if constexpr (_BOUNDS_CHECK) {
            vector_bounds_check(idx, size());
        }
        return data_[idx];
    }

    CALLABLE_ANY auto begin() const { return data_; }
    CALLABLE_ANY auto end() const { return data_ + size(); }
};

#include <lofi/ops/cpu.hpp>
#include <lofi/ops/cuda.hpp>