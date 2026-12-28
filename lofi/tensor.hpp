#pragma once
#include <array>
#include <cmath>
#include <concepts>
#include <functional>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_set>
#include <utility>

#include <lofi/graph.hpp>
#include <lofi/layout.hpp>
#include <lofi/loops.hpp>
#include <lofi/node.hpp>
#include <lofi/util.hpp>

template <typename T>
class Tensor;

/**
 * @brief A new tensor with func(x, others...) for each element. The inputs are broadcast to the same extents.
 *
 * This is only the computation. It isn't added to the graph.
 */
template <typename Func, typename T, typename... Others>
Tensor<T> elementwise(Func func, const Tensor<T> &x, const Others &...others) {
    extent_type extents = x.extents();
    ((extents = broadcast_extents(extents, others.extents())), ...);

    const auto out = Tensor<T>::empty(extents);
    for_each_element([func](T &out, const auto &...x) { out = func(x...); }, out.elements(),
                     x.elements().broadcast(extents), others.elements().broadcast(extents)...);
    return out;
}

/**
 * @brief An array with up to MAX_RANK dimensions, which can be part of a graph of operations
 *
 * A tensor is a handle to a Node, so copying a tensor is cheap, and the copy has the same elements
 * and the same gradient. The graph keeps the nodes that it needs alive, so tensors can go out of
 * scope before backward() is called.
 */
template <typename T>
class Tensor {
  public:
    using value_type = T;
    using node_type = Node<T>;
    using node_ptr_type = std::shared_ptr<node_type>;

  private:
    node_ptr_type node_;

    Tensor(std::shared_ptr<Buffer<T>> data, const Layout &layout)
        : node_(std::make_shared<node_type>(std::move(data), layout)) {}

    /**
     * @brief Another view of the elements of this tensor
     *
     * The view also uses the gradient of this tensor, with a layout that is changed in the same way.
     * Whatever is added to the gradient of the view is then already in the right place, so views
     * don't need a backward function.
     *
     * @param change Makes the layout of the view from the layout of this tensor
     */
    template <typename Func>
    Tensor make_view(Func change) const {
        Tensor view(node_->data, change(node_->layout));
        if (!no_grad_) {
            view.node_->grad = node_->grad;
            view.node_->grad_layout = change(node_->grad_layout);
            view.node_->shares_grad = true;
            view.node_->op = "view";
            view.node_->prev = {node_};
            node_->has_views = true;
        }
        return view;
    }

    /**
     * @brief What a backward function can access of its result or of one of its inputs
     */
    class Operand {
        node_type &node_;
        size_t version_;

      public:
        Operand(node_type &node, const size_t version) : node_(node), version_(version) {}

        /**
         * @brief The values that the operation used. Throws if they were changed since then.
         */
        Tensor data() const {
            if (node_.data->version() != version_) {
                throw std::runtime_error("backward: values that are needed for a gradient were changed in place");
            }
            return Tensor(node_.data, node_.layout);
        }

        Tensor grad() const { return Tensor(node_.grad, node_.grad_layout); }

        /**
         * @brief Add g to the gradient. If this operand was broadcast, the copies of each element are added up.
         */
        void add_grad(const Tensor &g) const {
            node_.grad->add(node_.grad_layout.broadcast(g.extents()), g.elements());
        }
    };

    /**
     * @brief Add an operation to the graph
     *
     * @param out The result of the operation
     * @param backward Called as backward(out, inputs...) with an Operand for each, to add to the
     *                 gradients of the inputs. It must not capture out, because out owns it, so
     *                 neither of them would ever be freed.
     * @return out
     */
    template <typename Backward, typename... Inputs>
    static Tensor record(const std::string &op, const Tensor &out, Backward backward, const Inputs &...inputs) {
        if (!no_grad_) {
            const std::array versions = {out.node_->data->version(), inputs.node_->data->version()...};
            out.node_->op = op;
            out.node_->prev = {inputs.node_...};
            out.node_->data->mark_result();
            out.node_->backward = [backward, versions](node_type &out) {
                [&]<size_t... I>(std::index_sequence<I...>) {
                    backward(Operand(out, versions[0]), Operand(*out.prev[I], versions[I + 1])...);
                }(std::index_sequence_for<Inputs...>{});
            };
        }
        return out;
    }

    /**
     * @brief x = func(x, y) for each element x of this tensor
     */
    template <typename Func>
    Tensor &update(Func func, const Tensor &y) {
        if (!no_grad_) {
            throw std::logic_error("changing a tensor in place, for example with +=, is only possible inside of "
                                   "no_grad, because it isn't part of the graph");
        }
        if (layout().has_repeats()) {
            throw std::invalid_argument("can't change a broadcast tensor in place, because its elements are repeated");
        }

        // If y is another view of the same elements, some of them could change before they are used
        const bool same_data = node_->data->values() == y.node_->data->values() && layout() != y.layout();
        const Tensor from = same_data ? elementwise(std::identity{}, y) : y;

        for_each_element([func](T &x, const T &y) { x = func(x, y); }, elements(),
                         from.elements().broadcast(extents()));
        node_->data->mark_changed();
        return *this;
    }

    template <typename Func>
    Tensor &update(Func func, const T &y) {
        return update([func, y](T x, T) { return func(x, y); }, *this);
    }

  public:
    /**
     * @brief An empty tensor, with one dimension of size 0
     */
    Tensor() : Tensor(extent_type{0}) {}

    /**
     * @brief A new tensor, filled with zeros
     */
    explicit Tensor(const extent_type &extents)
        : Tensor(std::make_shared<Buffer<T>>(num_elements(extents)), Layout(extents)) {}

    /**
     * @brief Use existing data
     *
     * @param data_size The number of elements in data. Must be enough for all indexes of layout.
     */
    Tensor(const Layout &layout, std::shared_ptr<T[]> data, const size_t data_size)
        : Tensor(std::make_shared<Buffer<T>>(std::move(data), data_size), layout) {
        if (layout.required_size() > data_size) {
            std::stringstream ss;
            ss << "layout " << layout << " needs " << layout.required_size() << " elements, but there are only "
               << data_size;
            throw std::invalid_argument(ss.str());
        }
    }

    // Copies are names for the same tensor, so `a = b` doesn't change any elements. The & makes
    // `a.select(0, 1) = b` an error, because that would only give the temporary view another name.
    Tensor(const Tensor &) = default;
    Tensor &operator=(const Tensor &) & = default;

    static Tensor zeros(const extent_type &extents) { return Tensor(extents); }

    static Tensor zeros_like(const Tensor &other) { return zeros(other.extents()); }

    static Tensor ones(const extent_type &extents) {
        Tensor t(extents);
        t.fill_value(static_cast<T>(1));
        return t;
    }

    static Tensor ones_like(const Tensor &other) { return ones(other.extents()); }

    /**
     * @brief A new tensor with undefined values, for when all of them will be set anyway
     */
    static Tensor empty(const extent_type &extents) {
        const size_t size = num_elements(extents);
        return Tensor(Layout(extents), std::make_shared_for_overwrite<T[]>(size), size);
    }

    static Tensor empty_like(const Tensor &other) { return empty(other.extents()); }

    const node_ptr_type &node() const { return node_; }
    std::string &label() { return node_->label; }
    const std::string &label() const { return node_->label; }
    const std::string &op() const { return node_->op; }

    size_t rank() const { return layout().rank(); }
    size_t size() const { return layout().size(); }

    // By value, so that they are still valid if this tensor is a temporary, like in x.view({6}).extents()
    extent_type extents() const { return layout().extents(); }
    stride_type strides() const { return layout().strides(); }
    const Layout &layout() const { return node_->layout; }

    size_t extents(size_t axis) const { return layout().extents(axis); }

    // For for_each_element()
    Elements<T> elements() const { return {node_->data->values(), layout()}; }

    /**
     * @brief Set every element of this view, and no other elements of the data
     */
    void fill_value(const T &value) {
        if (!no_grad_ && node_->data->is_result()) {
            throw std::logic_error("filling the result of an operation is only possible inside of no_grad, because it "
                                   "isn't part of the graph");
        }
        for_each_element([value](T &x) { x = value; }, elements());
        node_->data->mark_changed();
    }

    Tensor &operator=(const T &value) {
        fill_value(value);
        return *this;
    }

    // Math that changes the elements in place, so all views of them change as well. y is a tensor or a number.

    Tensor &operator+=(const auto &y) { return update(std::plus{}, y); }
    Tensor &operator-=(const auto &y) { return update(std::minus{}, y); }
    Tensor &operator*=(const auto &y) { return update(std::multiplies{}, y); }
    Tensor &operator/=(const auto &y) { return update(std::divides{}, y); }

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
        return Tensor(node_->grad, node_->grad_layout);
    }

    /**
     * @brief Give a view its own gradient, so that it can be inspected with grad()
     *
     * This has no effect on the other gradients, but it takes memory and time. It isn't needed for
     * tensors that aren't views.
     *
     * If this is a broadcast tensor, each copy of an element gets its own gradient. A view() of a
     * view of this tensor can then be refused although it was possible before.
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
            node_->grad = std::make_shared<Buffer<T>>(size());
            node_->grad_layout = Layout(extents());
        } else {
            // Keep the layout, so that the same views of this view are possible as before
            node_->grad = std::make_shared<Buffer<T>>(node_->grad->size());
        }
        node_->shares_grad = false;
        node_->backward = [in_parent](node_type &out) {
            out.prev[0]->grad->add(in_parent, {out.grad->values(), out.grad_layout});
        };
    }

    /**
     * @brief Set the gradients of all tensors that this tensor depends on to zero
     */
    void zero_grad() const {
        for (const auto *node : topological_order(node_)) {
            // A view that shares its gradient only has a part of one that is set to zero anyway
            if (!node->shares_grad) {
                node->grad->set_zero();
            }
        }
    }

    /**
     * @brief Compute the gradients of all tensors that this tensor depends on
     *
     * They are added to the gradients that these tensors already have. Only the gradients of results
     * start from zero every time.
     *
     * @param gradient The gradient of the final result with respect to this tensor
     */
    void backward(const Tensor &gradient) const
        requires std::floating_point<T>
    {
        if (gradient.extents() != extents()) {
            std::stringstream ss;
            ss << "backward: gradient has extents `" << gradient.extents() << "`, expected `" << extents() << "`";
            throw std::invalid_argument(ss.str());
        }

        // A copy, because gradient can be a gradient that changes below, like in y.backward(y.grad())
        const Tensor start(extents());
        start.node_->data->add(start.layout(), gradient.elements());

        const auto nodes = topological_order(node_);
        for (const auto *node : nodes) {
            if (node->backward) {
                node->grad->set_zero();
            }
        }

        node_->grad->add(node_->grad_layout, start.elements());

        no_grad ng_; // The math in backward functions must not become part of the graph
        for (auto *node : nodes) {
            if (node->backward) {
                node->backward(*node);
            }
        }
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
        using difference_type = std::ptrdiff_t;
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
     *
     * backward() doesn't notice changes that are made with at() or with an iterator.
     */
    template <std::integral... Idx>
    const T &at(const Idx... idx) const {
        return node_->data->values()[layout().at(idx...)];
    }
    template <std::integral... Idx>
    T &at(const Idx... idx) {
        return node_->data->values()[layout().at(idx...)];
    }

    /**
     * @brief The value of a tensor with one element
     */
    T item() const { return node_->data->values()[layout().item()]; }

    // Element-wise math. Operands are broadcast to the same extents.

    friend Tensor operator+(const Tensor &x, const Tensor &y) {
        return record(
            "+", elementwise(std::plus{}, x, y),
            [](auto out, auto x, auto y) {
                x.add_grad(out.grad());
                y.add_grad(out.grad());
            },
            x, y);
    }

    friend Tensor operator-(const Tensor &x, const Tensor &y) {
        return record(
            "-", elementwise(std::minus{}, x, y),
            [](auto out, auto x, auto y) {
                x.add_grad(out.grad());
                y.add_grad(-out.grad());
            },
            x, y);
    }

    friend Tensor operator*(const Tensor &x, const Tensor &y) {
        return record(
            "*", elementwise(std::multiplies{}, x, y),
            [](auto out, auto x, auto y) {
                x.add_grad(out.grad() * y.data());
                y.add_grad(out.grad() * x.data());
            },
            x, y);
    }

    friend Tensor operator/(const Tensor &x, const Tensor &y) {
        return record(
            "/", elementwise(std::divides{}, x, y),
            [](auto out, auto x, auto y) {
                x.add_grad(out.grad() / y.data());
                y.add_grad(-out.grad() * (x.data() / y.data() / y.data()));
            },
            x, y);
    }

    friend Tensor operator+(const Tensor &x, const T &y) {
        return record(
            "+", elementwise([y](T x) { return x + y; }, x), [](auto out, auto x) { x.add_grad(out.grad()); }, x);
    }

    friend Tensor operator*(const Tensor &x, const T &y) {
        return record(
            "*", elementwise([y](T x) { return x * y; }, x), [y](auto out, auto x) { x.add_grad(out.grad() * y); }, x);
    }

    friend Tensor operator/(const Tensor &x, const T &y) {
        return record(
            "/", elementwise([y](T x) { return x / y; }, x), [y](auto out, auto x) { x.add_grad(out.grad() / y); }, x);
    }

    friend Tensor operator-(const T &x, const Tensor &y) {
        return record(
            "-", elementwise([x](T y) { return x - y; }, y), [](auto out, auto y) { y.add_grad(-out.grad()); }, y);
    }

    friend Tensor operator/(const T &x, const Tensor &y) {
        return record(
            "/", elementwise([x](T y) { return x / y; }, y),
            [x](auto out, auto y) { y.add_grad(-out.grad() * (x / y.data() / y.data())); }, y);
    }

    friend Tensor operator-(const Tensor &x, const T &y) { return x + (-y); }
    friend Tensor operator+(const T &x, const Tensor &y) { return y + x; }
    friend Tensor operator*(const T &x, const Tensor &y) { return y * x; }
    friend Tensor operator-(const Tensor &x) { return x * static_cast<T>(-1); }

    Tensor exp() const
        requires std::floating_point<T>
    {
        return record(
            "exp", elementwise([](T x) { return std::exp(x); }, *this),
            [](auto out, auto x) { x.add_grad(out.grad() * out.data()); }, *this);
    }

    Tensor log() const
        requires std::floating_point<T>
    {
        return record(
            "log", elementwise([](T x) { return std::log(x); }, *this),
            [](auto out, auto x) { x.add_grad(out.grad() / x.data()); }, *this);
    }

    Tensor tanh() const
        requires std::floating_point<T>
    {
        return record(
            "tanh", elementwise([](T x) { return std::tanh(x); }, *this),
            [](auto out, auto x) { x.add_grad(out.grad() * (1 - out.data() * out.data())); }, *this);
    }

    Tensor pow(const T &p) const
        requires std::floating_point<T>
    {
        return record(
            "pow", elementwise([p](T x) { return std::pow(x, p); }, *this),
            [p](auto out, auto x) {
                // x^0 is always 1, so its gradient is 0, even where x^-1 is infinite
                if (p != 0) {
                    x.add_grad(out.grad() * (p * x.data().pow(p - 1)));
                }
            },
            *this);
    }
};

template <typename T>
void print(std::ostream &os, const Tensor<T> &t, const size_t indent) {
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

template <typename T>
std::ostream &operator<<(std::ostream &os, const Tensor<T> &t) {
    no_grad ng_; // Printing makes views, which must not become part of the graph
    print(os, t, 0);
    return os;
}

template <typename T>
std::tuple<bool, std::string> is_close(const Tensor<T> &a, const Tensor<T> &b) {
    if (a.extents() != b.extents()) {
        std::stringstream ss;
        ss << "a.extents (" << a.extents() << ") != b.extents (" << b.extents() << ")";
        return {false, ss.str()};
    }

    bool close = true;
    T max_diff = 0;
    T max_a_i = 0;
    T max_b_i = 0;
    size_t max_i = 0;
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