#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <initializer_list>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <vector>

/**
 * @brief The largest number of dimensions that a layout can have
 */
constexpr size_t MAX_RANK = 5;

/**
 * @brief One value for each dimension of a layout, such as its extents or strides
 *
 * Works like a std::vector with a capacity of MAX_RANK, but keeps its values inside of the object.
 * Copying it never allocates memory, so layouts can be copied freely.
 */
template <typename T>
class Dims {
    std::array<T, MAX_RANK> values_{};
    size_t size_ = 0;

    template <typename Iter>
    void assign(Iter first, Iter last) {
        for (; first != last; ++first) {
            push_back(*first);
        }
    }

  public:
    using value_type = T;

    constexpr Dims() = default;
    explicit Dims(const size_t size) { resize(size); }
    Dims(std::initializer_list<T> values) { assign(values.begin(), values.end()); }
    Dims(const std::vector<T> &values) { assign(values.begin(), values.end()); }

    size_t size() const { return size_; }

    void push_back(const T &value) {
        resize(size_ + 1);
        values_[size_ - 1] = value;
    }

    /**
     * @brief Change the number of dimensions. New values are 0.
     */
    void resize(const size_t size) {
        if (size > MAX_RANK) {
            std::stringstream ss;
            ss << "a layout can have at most " << MAX_RANK << " dimensions, got " << size;
            throw std::invalid_argument(ss.str());
        }
        for (size_t i = size_; i < size; ++i) {
            values_[i] = T{};
        }
        size_ = size;
    }

    T &operator[](const size_t i) { return values_[i]; }
    const T &operator[](const size_t i) const { return values_[i]; }
    T &back() { return values_[size_ - 1]; }

    const T &at(const size_t i) const {
        if (i >= size_) {
            std::stringstream ss;
            ss << "axis " << i << " is out of range for " << size_ << " dimensions";
            throw std::out_of_range(ss.str());
        }
        return values_[i];
    }

    T *begin() { return values_.data(); }
    T *end() { return values_.data() + size_; }
    const T *begin() const { return values_.data(); }
    const T *end() const { return values_.data() + size_; }

    bool operator==(const Dims &other) const { return std::equal(begin(), end(), other.begin(), other.end()); }
};

template <typename T>
std::ostream &operator<<(std::ostream &out, const Dims<T> &dims) {
    out << "[";
    for (size_t i = 0; i < dims.size(); i++) {
        out << (i > 0 ? "," : "") << dims[i];
    }
    out << "]";
    return out;
}
