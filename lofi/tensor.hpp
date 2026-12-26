#pragma once
#include <array>
#include <cmath>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_set>
#include <utility>

#include <lofi/layout.hpp>
#include <lofi/loops.hpp>
#include <lofi/node.hpp>
#include <lofi/util.hpp>

template <typename T> class Tensor;

/**
 * @brief A new tensor with out = func(inputs...) for each element. The inputs are broadcast.
 */
template <typename T, typename Func, typename... Inputs>
Tensor<T> elementwise(Func func, const Tensor<T> &first, const Inputs &...others) {
    extent_type extents = first.extents();
    ((extents = broadcast_extents(extents, others.extents())), ...);

    Tensor<T> out(extents);
    T *out_data = out.node()->data->values();
    const std::array<const T *, 1 + sizeof...(others)> data = {first.node()->data->values(),
                                                               others.node()->data->values()...};
    const std::array<Layout, 2 + sizeof...(others)> layouts = {out.layout(), first.layout().broadcast(extents),
                                                               others.layout().broadcast(extents)...};

    [&]<size_t... I>(std::index_sequence<I...>) {
        for_each_row(layouts, [=](const auto &offsets, const auto &strides, const size_t n) {
            T *z = out_data + offsets[0];
            if (strides[0] == 1 && ((strides[I + 1] == 1) && ...)) {
                // The same loop, but the compiler can use vector instructions
                for (size_t i = 0; i < n; ++i) {
                    z[i] = func(data[I][offsets[I + 1] + i]...);
                }
            } else {
                for (size_t i = 0; i < n; ++i) {
                    z[i * strides[0]] = func(data[I][offsets[I + 1] + i * strides[I + 1]]...);
                }
            }
        });
    }(std::make_index_sequence<1 + sizeof...(others)>{});

    return out;
}

/**
 * @brief The backward pass of elementwise() for one of its inputs
 *
 * Adds func(g, values...) to the gradient of x for each element of out, where g is the gradient of
 * that element. If x was broadcast, its layout repeats elements, so this sums over their copies.
 *
 * @param values The operands whose values func needs, which can include out
 */
template <typename T, typename Func, typename... Values>
void add_to_grad(const Operand<T> &out, const Operand<T> &x, Func func, const Values &...values) {
    const auto &extents = out.layout().extents();
    T *x_grad = x.grad();
    const T *out_grad = out.grad();
    const std::array<const T *, sizeof...(values)> data = {values.data()...};
    const std::array<Layout, 2 + sizeof...(values)> layouts = {x.grad_layout().broadcast(extents), out.grad_layout(),
                                                               values.layout().broadcast(extents)...};

    [&]<size_t... I>(std::index_sequence<I...>) {
        for_each_row(layouts, [=](const auto &offsets, const auto &strides, const size_t n) {
            T *dx = x_grad + offsets[0];
            const T *g = out_grad + offsets[1];
            if (strides[0] == 1 && strides[1] == 1 && ((strides[I + 2] == 1) && ...)) {
                for (size_t i = 0; i < n; ++i) {
                    dx[i] += func(g[i], data[I][offsets[I + 2] + i]...);
                }
            } else {
                for (size_t i = 0; i < n; ++i) {
                    dx[i * strides[0]] += func(g[i * strides[1]], data[I][offsets[I + 2] + i * strides[I + 2]]...);
                }
            }
        });
    }(std::make_index_sequence<sizeof...(values)>{});
}

/**
 * @brief An array with up to MAX_RANK dimensions, which can be part of a graph of operations
 *
 * A tensor is a handle to a Node, so copying a tensor is cheap, and the copy has the same elements
 * and the same gradient. The graph keeps the nodes that it needs alive, so tensors can go out of
 * scope before backward() is called.
 */
template <typename T> class Tensor {
  public:
    using value_type = T;
    using node_type = Node<T>;
    using node_ptr_type = std::shared_ptr<node_type>;

  private:
    node_ptr_type node_;

    explicit Tensor(node_ptr_type node) : node_(node) {}

    /**
     * @brief Another view of the elements of this tensor
     *
     * The view also uses the gradient of this tensor, through the same kind of layout. Whatever is
     * added to the gradient of the view is then already in the right place, so views don't need a
     * backward function.
     *
     * @param change Makes the layout of the view from the layout of this tensor
     */
    template <typename Func> Tensor make_view(Func change) const {
        auto view = std::make_shared<node_type>(node_->data, change(node_->layout));
        if (!no_grad_) {
            view->grad = node_->grad;
            view->grad_layout = change(node_->grad_layout);
            view->shares_grad = true;
            view->op = "view";
            view->prev = {node_};
            node_->has_views = true;
        }
        return Tensor(view);
    }

    /**
     * @brief to[i] += from[i] for all elements
     */
    static void add_elements(T *to, const Layout &to_layout, const T *from, const Layout &from_layout) {
        for_each_row<2>({to_layout, from_layout}, [=](const auto &offsets, const auto &strides, const size_t n) {
            for (size_t i = 0; i < n; ++i) {
                to[offsets[0] + i * strides[0]] += from[offsets[1] + i * strides[1]];
            }
        });
    }

    /**
     * @brief x = func(x, y) for all elements x of this tensor
     */
    template <typename Func> Tensor &update(Func func, const Tensor &y) {
        if (!no_grad_) {
            throw std::logic_error("changing a tensor in place, for example with +=, is only possible inside of "
                                   "no_grad, because it isn't part of the graph");
        }
        if (layout().has_repeats()) {
            throw std::invalid_argument("can't change a broadcast tensor in place, because its elements are repeated");
        }

        // If y is another view of the same elements, some of them could change before they are used
        const bool same_data = node_->data == y.node_->data && layout() != y.layout();
        const Tensor from = same_data ? elementwise([](T y) { return y; }, y) : y;

        T *x_data = node_->data->values();
        const T *y_data = from.node_->data->values();
        for_each_row<2>({layout(), from.layout().broadcast(extents())},
                        [=](const auto &offsets, const auto &strides, const size_t n) {
                            for (size_t i = 0; i < n; ++i) {
                                T &x = x_data[offsets[0] + i * strides[0]];
                                x = func(x, y_data[offsets[1] + i * strides[1]]);
                            }
                        });
        node_->data->mark_changed();
        return *this;
    }

    static Tensor scalar(const T &value) {
        Tensor out{extent_type()};
        out.fill_value(value);
        return out;
    }

  public:
    Tensor() : Tensor(std::make_shared<node_type>(std::make_shared<Buffer<T>>(0), Layout())) {}

    /**
     * @brief A new tensor, filled with zeros
     */
    explicit Tensor(const extent_type &extents)
        : Tensor(std::make_shared<node_type>(std::make_shared<Buffer<T>>(num_elements(extents)), Layout(extents))) {}

    /**
     * @brief Use existing data
     *
     * @param data_size The number of elements in data. Must be enough for all indexes of layout.
     */
    Tensor(const Layout &layout, std::shared_ptr<T[]> data, const size_t data_size)
        : Tensor(std::make_shared<node_type>(std::make_shared<Buffer<T>>(data, data_size), layout)) {
        if (layout.required_size() > data_size) {
            std::stringstream ss;
            ss << "layout " << layout << " needs " << layout.required_size() << " elements, but there are only "
               << data_size;
            throw std::invalid_argument(ss.str());
        }
    }

    static Tensor zeros(const extent_type &extents) { return Tensor(extents); }

    static Tensor zeros_like(const Tensor &other) { return zeros(other.extents()); }

    static Tensor ones(const extent_type &extents) {
        Tensor t(extents);
        t.fill_value(static_cast<T>(1));
        return t;
    }

    static Tensor ones_like(const Tensor &other) { return ones(other.extents()); }

    static Tensor empty_like(const Tensor &t) { return Tensor(t.extents()); }

    const node_ptr_type &node() const { return node_; }
    std::string &label() { return node_->label; }
    const std::string &label() const { return node_->label; }
    const std::string &op() const { return node_->op; }

    size_t rank() const { return layout().rank(); }
    size_t size() const { return layout().size(); }

    const extent_type &extents() const { return layout().extents(); }
    const stride_type &strides() const { return layout().strides(); }
    const Layout &layout() const { return node_->layout; }

    size_t extents(size_t axis) const { return layout().extents(axis); }

    /**
     * @brief Set every element of this view, and no other elements of the data
     */
    void fill_value(const T &value) {
        T *data = node_->data->values();
        for_each_row<1>({layout()}, [=](const auto &offsets, const auto &strides, const size_t n) {
            for (size_t i = 0; i < n; ++i) {
                data[offsets[0] + i * strides[0]] = value;
            }
        });
        node_->data->mark_changed();
    }

    Tensor &operator=(const T &value) {
        fill_value(value);
        return *this;
    }

    // Math that changes the elements in place. All views of them change as well.

    Tensor &operator+=(const Tensor &y) { return update([](T x, T y) { return x + y; }, y); }
    Tensor &operator-=(const Tensor &y) { return update([](T x, T y) { return x - y; }, y); }
    Tensor &operator*=(const Tensor &y) { return update([](T x, T y) { return x * y; }, y); }
    Tensor &operator/=(const Tensor &y) { return update([](T x, T y) { return x / y; }, y); }

    Tensor &operator+=(const T &y) { return *this += scalar(y); }
    Tensor &operator-=(const T &y) { return *this -= scalar(y); }
    Tensor &operator*=(const T &y) { return *this *= scalar(y); }
    Tensor &operator/=(const T &y) { return *this /= scalar(y); }

    // Views. They never copy elements.

    Tensor broadcast(const extent_type &extents) const {
        return make_view([&](const Layout &layout) { return layout.broadcast(extents); });
    }

    Tensor slice(const Dims<std::tuple<size_t, size_t>> &params) const {
        return make_view([&](const Layout &layout) { return layout.slice(params); });
    }

    /**
     * @brief One index of an axis, for example one row (axis 0) or column (axis 1)
     */
    Tensor select(const size_t axis, const size_t index, KeepDim keepdim = KeepDim::False) const {
        return make_view([&](const Layout &layout) { return layout.select(axis, index, keepdim); });
    }

    auto slices(const size_t axis, KeepDim keepdim = KeepDim::False) const {
        // Capture a copy, because this tensor may be gone when the slices are used
        return iota(static_cast<size_t>(0), extents(axis)) |
            transform([tensor = *this, axis, keepdim](const size_t i) { return tensor.select(axis, i, keepdim); });
    }

    auto slices(KeepDim keepdim = KeepDim::False) const { return slices(0u, keepdim); }

    Tensor view(const extent_type &extents) const {
        return make_view([&](const Layout &layout) { return layout.view(extents); });
    }

    Tensor transpose(const size_t axis0, const size_t axis1) const {
        return make_view([&](const Layout &layout) { return layout.transpose(axis0, axis1); });
    }

    Tensor squeeze() const {
        return make_view([](const Layout &layout) { return layout.squeeze(); });
    }

    Tensor squeeze(const std::unordered_set<size_t> &axes) const {
        return make_view([&](const Layout &layout) { return layout.squeeze(axes); });
    }

    // Gradients

    /**
     * @brief The gradient, as a tensor that isn't part of the graph
     */
    Tensor grad() const {
        if (node_->shares_grad) {
            throw std::logic_error("grad: a view has no gradient of its own, call retain_grad() before backward()");
        }
        return Tensor(std::make_shared<node_type>(node_->grad, node_->grad_layout));
    }

    /**
     * @brief Give a view its own gradient, so that it can be inspected with grad()
     *
     * This has no effect on the other gradients, but it takes memory and time. It isn't needed for
     * tensors that aren't views.
     *
     * If this is a broadcast tensor, each copy of an element gets its own gradient. A view() of it
     * can then be refused although it was possible before.
     */
    void retain_grad() {
        if (!node_->shares_grad) {
            return;
        }
        if (node_->has_views) {
            throw std::logic_error("retain_grad: must be called before making views of this view, because they "
                                   "already use another gradient");
        }

        const Layout in_parent = node_->grad_layout;
        if (in_parent.has_repeats()) {
            // Each copy of an element has its own gradient
            node_->grad = std::make_shared<Buffer<T>>(size());
            node_->grad_layout = Layout(extents());
        } else {
            // Keep the layout, so that the same views of this view are possible as before
            node_->grad = std::make_shared<Buffer<T>>(node_->grad->size());
        }
        node_->shares_grad = false;
        node_->backward = [in_parent](node_type &out) {
            add_elements(out.prev[0]->grad->values(), in_parent, out.grad->values(), out.grad_layout);
        };
    }

    /**
     * @brief Set the gradients of all tensors that this tensor depends on to zero
     */
    void zero_grad() const {
        bfs(node_, [](const auto &node) { node->grad->set_zero(); });
    }

    /**
     * @brief Add the gradient of this tensor with respect to all tensors that it depends on
     *
     * Tensors that weren't computed keep the gradient that they have, and the new one is added to it.
     * The gradients of results start from zero every time.
     *
     * @param gradient The gradient of the final result with respect to this tensor
     */
    void backward(const Tensor &gradient) const {
        if (gradient.extents() != extents()) {
            std::stringstream ss;
            ss << "backward: gradient has extents `" << gradient.extents() << "`, expected `" << extents() << "`";
            throw std::invalid_argument(ss.str());
        }

        bfs(node_, [](const auto &node) {
            if (node->backward) {
                node->grad->set_zero();
            }
        });

        add_elements(node_->grad->values(), node_->grad_layout, gradient.node_->data->values(), gradient.layout());

        topo(node_, [](const auto &node) {
            if (node->backward) {
                node->backward(*node);
            }
        });
    }

    /**
     * @brief The same, for a tensor with one element, such as a loss
     */
    void backward() const {
        if (size() != 1) {
            std::stringstream ss;
            ss << "backward: a tensor with extents `" << extents() << "` needs a gradient as an argument";
            throw std::invalid_argument(ss.str());
        }
        backward(ones_like(*this));
    }

    // Elements

    class Iterator {
        node_ptr_type node; // Keeps the layout alive, which offsets refers to
        T *data = nullptr;
        Layout::Iterator offsets;

      public:
        using difference_type = int;
        using value_type = T;

        Iterator() = default;

        Iterator(const node_ptr_type &node, Layout::Iterator offsets)
            : node(node), data(node->data->values()), offsets(offsets) {}

        bool operator==(Iterator const &other) const { return offsets == other.offsets; }

        bool operator!=(Iterator const &other) const { return !(*this == other); }

        Iterator &operator++() {
            ++offsets;
            return *this;
        }

        Iterator operator++(int) {
            Iterator tmp = *this;
            ++offsets;
            return tmp;
        }

        value_type &operator*() const { return data[*offsets]; }
    };

    auto begin() const { return Iterator{node_, layout().begin()}; }

    auto end() const { return Iterator{node_, layout().end()}; }

    auto cbegin() const { return begin(); }

    auto cend() const { return end(); }

    /**
     * @brief One element, for example at(row, col). Always checked.
     */
    template <std::integral... Idx> const T &at(const Idx... idx) const {
        return node_->data->values()[layout().at(idx...)];
    }
    template <std::integral... Idx> T &at(const Idx... idx) { return node_->data->values()[layout().at(idx...)]; }

    const T &item() const {
        if (size() != 1) {
            throw std::runtime_error("item() requires a single element tensor");
        }

        return node_->data->values()[layout().item()];
    }

    T &item() { return const_cast<T &>(std::as_const(*this).item()); }

    // Element-wise math. Operands are broadcast to the same extents.

    friend Tensor operator+(const Tensor &x, const Tensor &y) {
        auto out = elementwise([](T x, T y) { return x + y; }, x, y);
        record(out.node_, "+", [](const auto &out, const auto &x, const auto &y) {
            add_to_grad(out, x, [](T g) { return g; });
            add_to_grad(out, y, [](T g) { return g; });
        }, x.node_, y.node_);
        return out;
    }

    friend Tensor operator-(const Tensor &x, const Tensor &y) {
        auto out = elementwise([](T x, T y) { return x - y; }, x, y);
        record(out.node_, "-", [](const auto &out, const auto &x, const auto &y) {
            add_to_grad(out, x, [](T g) { return g; });
            add_to_grad(out, y, [](T g) { return -g; });
        }, x.node_, y.node_);
        return out;
    }

    friend Tensor operator*(const Tensor &x, const Tensor &y) {
        auto out = elementwise([](T x, T y) { return x * y; }, x, y);
        record(out.node_, "*", [](const auto &out, const auto &x, const auto &y) {
            add_to_grad(out, x, [](T g, T y) { return g * y; }, y);
            add_to_grad(out, y, [](T g, T x) { return g * x; }, x);
        }, x.node_, y.node_);
        return out;
    }

    friend Tensor operator/(const Tensor &x, const Tensor &y) {
        auto out = elementwise([](T x, T y) { return x / y; }, x, y);
        record(out.node_, "/", [](const auto &out, const auto &x, const auto &y) {
            add_to_grad(out, x, [](T g, T y) { return g / y; }, y);
            add_to_grad(out, y, [](T g, T x, T y) { return -g * x / (y * y); }, x, y);
        }, x.node_, y.node_);
        return out;
    }

    friend Tensor operator+(const Tensor &x, const T &y) {
        auto out = elementwise([y](T x) { return x + y; }, x);
        record(out.node_, "+", [](const auto &out, const auto &x) {
            add_to_grad(out, x, [](T g) { return g; });
        }, x.node_);
        return out;
    }

    friend Tensor operator*(const Tensor &x, const T &y) {
        auto out = elementwise([y](T x) { return x * y; }, x);
        record(out.node_, "*", [y](const auto &out, const auto &x) {
            add_to_grad(out, x, [y](T g) { return g * y; });
        }, x.node_);
        return out;
    }

    friend Tensor operator/(const Tensor &x, const T &y) {
        auto out = elementwise([y](T x) { return x / y; }, x);
        record(out.node_, "/", [y](const auto &out, const auto &x) {
            add_to_grad(out, x, [y](T g) { return g / y; });
        }, x.node_);
        return out;
    }

    friend Tensor operator-(const T &x, const Tensor &y) {
        auto out = elementwise([x](T y) { return x - y; }, y);
        record(out.node_, "-", [](const auto &out, const auto &y) {
            add_to_grad(out, y, [](T g) { return -g; });
        }, y.node_);
        return out;
    }

    friend Tensor operator/(const T &x, const Tensor &y) {
        auto out = elementwise([x](T y) { return x / y; }, y);
        record(out.node_, "/", [x](const auto &out, const auto &y) {
            add_to_grad(out, y, [x](T g, T y) { return -g * x / (y * y); }, y);
        }, y.node_);
        return out;
    }

    friend Tensor operator-(const Tensor &x, const T &y) { return x + (-y); }
    friend Tensor operator+(const T &x, const Tensor &y) { return y + x; }
    friend Tensor operator*(const T &x, const Tensor &y) { return y * x; }
    friend Tensor operator-(const Tensor &x) { return x * static_cast<T>(-1); }

    Tensor exp() const {
        auto out = elementwise([](T x) { return std::exp(x); }, *this);
        record(out.node_, "exp", [](const auto &out, const auto &x) {
            add_to_grad(out, x, [](T g, T out) { return g * out; }, out);
        }, node_);
        return out;
    }

    Tensor log() const {
        auto out = elementwise([](T x) { return std::log(x); }, *this);
        record(out.node_, "log", [](const auto &out, const auto &x) {
            add_to_grad(out, x, [](T g, T x) { return g / x; }, x);
        }, node_);
        return out;
    }

    Tensor tanh() const {
        auto out = elementwise([](T x) { return std::tanh(x); }, *this);
        record(out.node_, "tanh", [](const auto &out, const auto &x) {
            add_to_grad(out, x, [](T g, T out) { return g * (1 - out * out); }, out);
        }, node_);
        return out;
    }

    Tensor pow(const T &p) const {
        auto out = elementwise([p](T x) { return std::pow(x, p); }, *this);
        record(out.node_, "pow", [p](const auto &out, const auto &x) {
            add_to_grad(out, x, [p](T g, T x) { return g * p * std::pow(x, p - 1); }, x);
        }, node_);
        return out;
    }
};

template <typename T> void print(std::ostream &os, const Tensor<T> &t, const size_t indent) {
    if (t.rank() == 0) {
        os << std::fixed << std::setprecision(6) << t.item();
        return;
    }

    const size_t n = t.extents(0);

    os << "[";
    os.flush();
    if (t.rank() == 1) {
        for (const auto [i, t_i] : zip(iota(static_cast<size_t>(0), n), t)) {
            os << std::fixed << std::setw(11) << std::setprecision(6) << t_i;
            os.flush();
            if (i < n - 1) {
                os << ", ";
                os.flush();
            }
        }
        os << "]";
        os.flush();
    } else {
        for (size_t i = 0; i < n; ++i) {
            print(os, t.select(0, i), indent + 1);
            if (i < n - 1) {
                os << ",\n" << std::string(indent + 1, ' ');
                os.flush();
            }
        }
        os << "]";
        os.flush();
    }
}

template <typename T> std::ostream &operator<<(std::ostream &os, const Tensor<T> &t) {
    no_grad ng_; // Printing makes views, which must not become part of the graph
    print(os, t, 0);
    return os;
}

template <typename T> std::tuple<bool, std::string> is_close(const Tensor<T> &a, const Tensor<T> &b) {
    if (a.extents() != b.extents()) {
        std::stringstream ss;
        ss << "a.extents (" << a.extents() << ") != b.extents (" << b.extents() << ")";
        return {false, ss.str()};
    }

    bool close = true;
    T max_diff = 0;
    T max_a_i = 0;
    T max_b_i = 0;
    T max_i = 0;
    const size_t n = a.size();

    for (auto [i, a_i, b_i] : zip(iota(0u, n), a, b)) {
        if (!is_close(a_i, b_i)) {
            const T diff = std::abs(a_i - b_i);
            if (close || diff > max_diff) {
                max_diff = diff;
                max_a_i = a_i;
                max_b_i = b_i;
                max_i = i;
                close = false;
            }
        }
    }

    std::stringstream ss;

    if (!close) {
        extent_type coord = unravel_index(max_i, a.extents());
        ss << std::fixed << std::setprecision(16);
        ss << "a" << coord << "(" << max_a_i << ") != b" << coord << "(" << max_b_i << ")";
    }

    return {close, ss.str()};
}