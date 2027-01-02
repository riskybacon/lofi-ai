#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <format>
#include <functional>
#include <iostream>
#include <memory>
#include <numbers>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <lofi/blas.hpp>
#include <lofi/convolution.hpp>
#include <lofi/device.hpp>
#include <lofi/graph.hpp>
#include <lofi/layout.hpp>
#include <lofi/loops.hpp>
#include <lofi/node.hpp>
#include <lofi/shared/functions.hpp>
#include <lofi/shared/random.hpp>
#include <lofi/util.hpp>

template <typename T, Device D = Device::CPU>
class Tensor;

template <typename T, Device D>
struct ValuesAndIndices;

template <typename T, Device D>
struct Standardized;

/**
 * @brief A new tensor with func(x, others...) for each element. The inputs are broadcast to the same extents.
 *
 * This is only the computation. It isn't added to the graph.
 *
 * @param func One of the formulas in lofi/shared/functions.hpp. The CPU can use any other function as well.
 */
template <typename Func, typename T, Device D, typename... Others>
Tensor<T, D> elementwise(Func func, const Tensor<T, D> &x, const Others &...others) {
    extent_type extents = x.extents();
    ((extents = or_throw(broadcast_extents(extents, others.extents()))), ...);

    const auto out = Tensor<T, D>::empty(extents);
    compute_elements(func, out.elements(), x.elements().broadcast(extents), others.elements().broadcast(extents)...);
    return out;
}

/**
 * @brief The same as compute_elements(), but on all cores, unless OpenBLAS has threads of its own
 */
template <typename Func, typename Out, typename... In>
void compute_elements_parallel(Func func, const Elements<Out> &out, const Elements<In> &...x) {
    if (blas_has_own_threads()) {
        compute_elements(func, out, x...);
    } else {
        for_each_element_parallel([func](Out &out, const In &...x) { out = func(x...); }, out, x...);
    }
}

/**
 * @brief The same as elementwise(), but uses all cores of the CPU if there are many elements. Only faster if func
 *        is slow. There is no difference on the GPU.
 */
template <typename Func, typename T, Device D, typename... Others>
Tensor<T, D> elementwise_parallel(Func func, const Tensor<T, D> &x, const Others &...others) {
    extent_type extents = x.extents();
    ((extents = or_throw(broadcast_extents(extents, others.extents()))), ...);

    const auto out = Tensor<T, D>::empty(extents);
    compute_elements_parallel(func, out.elements(), x.elements().broadcast(extents),
                              others.elements().broadcast(extents)...);
    return out;
}

/**
 * @brief A new tensor from a formula in lofi/shared/row_functions.hpp
 *
 * The others have the same extents as x, or only one element along the axis.
 */
template <typename Func, typename T, Device D, typename... Others>
Tensor<T, D> rowwise(const Func func, const size_t axis, const Tensor<T, D> &x, const Others &...others) {
    static_cast<void>(x.extents(axis)); // Throws if there is no such axis
    const auto out = Tensor<T, D>::empty(x.extents());
    compute_rows(func, axis, out.elements(), x.elements(), others.elements()...);
    return out;
}

/**
 * @brief An array with up to MAX_RANK dimensions, which can be part of a graph of operations
 *
 * A tensor is a handle to a Node, so copying a tensor is cheap, and the copy has the same elements
 * and the same gradient. The graph keeps the nodes that it needs alive, so tensors can go out of
 * scope before backward() is called.
 *
 * T is the type of the elements, and D is where they are. Tensors on different devices can't be used in
 * one operation. That doesn't compile. to() copies them to another device.
 */
template <typename T, Device D>
class Tensor {
  public:
    using value_type = T;

  private:
    // Tensors with other element types and on other devices, for to()
    template <typename, Device>
    friend class Tensor;

    std::shared_ptr<Node> node_;

    Tensor(std::shared_ptr<Buffer> data, const Layout &layout)
        : node_(std::make_shared<Node>(std::move(data), layout)) {}

    /**
     * @param values Existing memory, or nullptr to allocate it when it is first used, filled with zeros
     */
    static std::shared_ptr<Buffer> make_buffer(const size_t size, std::shared_ptr<T[]> values = nullptr) {
        return std::make_shared<Buffer>(std::move(values), size, sizeof(T), Memory<D>::set_zero);
    }

    T *values() const { return node_->data->values<T, D>(); }

    /**
     * @brief The formula for x / y, with the same rounding as PyTorch on this device
     */
    static auto divide_by(const T &y) {
        if constexpr (D == Device::CUDA) {
            return lofi::MultiplyNumber<T>{1 / y};
        } else {
            return lofi::DivideNumber<T>{y};
        }
    }

    /**
     * @brief Another view of the elements of this tensor
     *
     * The view also uses the gradient of this tensor, with a layout that is changed in the same way.
     * Whatever is added to the gradient of the view is then already in the right place, so views
     * don't need a backward function.
     *
     * @param change Makes the layout of the view from the layout of this tensor, or an error
     */
    template <typename Func>
    Tensor make_view(Func change) const {
        Tensor view(node_->data, or_throw(change(node_->layout)));
        if (!no_grad_) {
            view.node_->grad = node_->grad;
            view.node_->grad_layout = or_throw(change(node_->grad_layout));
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
        Node &node_;
        size_t version_;

      public:
        Operand(Node &node, const size_t version) : node_(node), version_(version) {}

        /**
         * @brief The values that the operation used. Throws if they were changed since then.
         */
        Tensor data() const {
            node_.data->check_version(version_);
            return Tensor(node_.data, node_.layout);
        }

        Tensor grad() const { return Tensor(node_.grad, node_.grad_layout); }

        /**
         * @brief Add g to the gradient. If this operand was broadcast, the copies of each element are added up.
         *
         * g can have another type, because converting it here saves a temporary tensor.
         */
        template <typename From>
        void add_grad(const Tensor<From, D> &g) const {
            node_.grad->template add<T>(or_throw(node_.grad_layout.broadcast(g.extents())), g.elements());
        }

        /**
         * @brief Add g to the elements of the gradient that index selects
         */
        void add_grad(const Tensor &g, const size_t axis, const Tensor<size_t, D> &index) const {
            if constexpr (std::same_as<product_type<T>, T>) {
                scatter_add_elements(grad().elements(), g.elements(), axis, index.elements());
            } else {
                // 16 bits would lose many small terms, and the GPU can't add them from several threads. The sums have
                // the same layout as the gradient, so that repeated elements don't need more memory.
                using Sums = Tensor<product_type<T>, D>;
                const Sums sums(node_.grad_layout, nullptr, node_.grad->size());
                scatter_add_elements(sums.elements(), g.template to<product_type<T>>().elements(), axis,
                                     index.elements());
                const Layout all = or_throw(Layout::create({node_.grad->size()}));
                node_.grad->template add<T>(all, Elements<product_type<T>, D>{sums.values(), all});
            }
            node_.grad->mark_changed();
        }

        /**
         * @brief Add the matrix product a @ b to the gradient, without a temporary tensor if possible
         */
        void add_matmul(const Tensor &a, const Tensor &b) const {
            if constexpr (std::same_as<product_type<T>, T>) {
                const bool overlaps = a.node_->data == node_.grad || b.node_->data == node_.grad;
                if (overlaps || !blas_matrix(node_.grad_layout)) {
                    add_grad(matmul(a, b));
                    return;
                }
                ::add_matmul(grad().elements(), a.elements(), b.elements());
                node_.grad->mark_changed();
            } else {
                // Everything is added up before it is rounded to the type of the gradient
                if (node_.layout.extents() == matmul_extents(a.extents(), b.extents())) {
                    add_grad(a.product(b));
                    return;
                }
                const Tensor<product_type<T>, D> sums(node_.layout.extents());
                ::add_matmul(sums.elements(), a.elements(), b.elements());
                add_grad(sums);
            }
        }
    };

    /**
     * @brief Add an operation to the graph
     *
     * @param out The result of the operation
     * @param backward Called as backward(out, inputs...) with an Operand for each, to add to the
     *                 gradients of the inputs. It must not capture out, because out owns it, so
     *                 neither of them would ever be freed.
     * @param inputs Tensors, which can have other element types than out
     * @return out
     */
    template <typename Backward, typename... Inputs>
    static Tensor record(const std::string &op, const Tensor &out, Backward backward, const Inputs &...inputs) {
        if (!no_grad_) {
            const std::array versions = {out.node_->data->version(), inputs.node_->data->version()...};
            out.node_->op = op;
            out.node_->prev = {inputs.node_...};
            out.node_->data->mark_result();
            out.node_->backward = [backward, versions](Node &out) {
                [&]<size_t... I>(std::index_sequence<I...>) {
                    backward(Operand(out, versions[0]), typename Inputs::Operand(*out.prev[I], versions[I + 1])...);
                }(std::index_sequence_for<Inputs...>{});
            };
        }
        return out;
    }

    /**
     * @brief x = func(x, y...) for each element x of this tensor. y is nothing or one tensor.
     */
    template <typename Func, std::same_as<Tensor>... Y>
    Tensor &update(Func func, const Y &...y) {
        if (!no_grad_) {
            throw std::logic_error("changing a tensor in place, for example with +=, is only possible inside of "
                                   "no_grad, because it isn't part of the graph");
        }
        if (layout().has_repeats()) {
            throw std::invalid_argument("can't change a broadcast tensor in place, because its elements are repeated");
        }

        // If y is another view of the same elements, some of them could change before they are used
        [[maybe_unused]] const auto unchanged = [&](const Tensor &y) {
            const bool same_data = values() == y.values() && layout() != y.layout();
            return same_data ? elementwise(lofi::Copy{}, y) : y;
        };
        update_elements(func, elements(), unchanged(y).elements().broadcast(extents())...);
        node_->data->mark_changed();
        return *this;
    }

    /**
     * @brief This tensor @ y, or this tensor @ y + z, without adding it to the graph
     */
    template <std::same_as<Tensor<product_type<T>, D>>... Z>
    Tensor<product_type<T>, D> product(const Tensor &y, const Z &...z) const {
        using Out = Tensor<product_type<T>, D>;
        const extent_type extents = matmul_extents(this->extents(), y.extents());
        if (y.extents(y.rank() - 2) == 0) {
            const Out out(extents); // Sums without terms are 0
            (out.node_->data->template add<product_type<T>>(out.layout(), z.elements().broadcast(extents)), ...);
            return out;
        }
        const Out out = Out::empty(extents);
        if constexpr (sizeof...(Z) == 0) {
            ::add_matmul(out.elements(), elements(), y.elements(), Before::Overwrite);
        } else {
            matmul_plus(out.elements(), elements(), y.elements(), z.elements()...);
        }
        return out;
    }

    /**
     * @brief This tensor @ y, or this tensor @ y + z, see matmul() and matmul_add()
     */
    template <std::same_as<Tensor<product_type<T>, D>>... Z>
    Tensor<product_type<T>, D> recorded_product(const Tensor &y, const Z &...z) const {
        const auto out = product(y, z...);
        return Tensor<product_type<T>, D>::record(
            sizeof...(Z) == 0 ? "@" : "@+", out,
            [](auto out, auto x, auto y, auto... z) {
                const auto g = out.grad().template to<T>();
                x.add_matmul(g, y.data().mT());
                y.add_matmul(x.data().mT(), g);
                (z.add_grad(out.grad()), ...);
            },
            *this, y, z...);
    }

    /**
     * @brief The extents after an operation such as sum() has joined all elements along an axis
     */
    extent_type reduced_extents(const size_t axis, const KeepDim keepdim) const {
        extent_type out;
        for (size_t i = 0; i < rank(); ++i) {
            if (i != axis) {
                out.push_back(extents(i));
            } else if (keepdim == KeepDim::True) {
                out.push_back(1);
            }
        }
        return out;
    }

    /**
     * @brief Sum over the dimensions that have size 1 in kept
     *
     * @param out_extents The extents of the result: kept, or kept without some dimensions of size 1
     */
    Tensor sum_to(const extent_type &kept, const extent_type &out_extents) const {
        Tensor out(out_extents);
        // Broadcast to the extents of this tensor, out contains each sum once for each of its elements
        out.node_->data->template add<T>(or_throw(or_throw(Layout::create(kept)).broadcast(extents())), elements());
        return record(
            "sum", out,
            [kept, extents = extents()](auto out, auto x) { x.add_grad(out.grad().view(kept).broadcast(extents)); },
            *this);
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
        : Tensor(make_buffer(num_elements(extents)), or_throw(Layout::create(extents))) {}

    /**
     * @brief A new tensor with these elements, row by row
     */
    Tensor(const extent_type &extents, const std::vector<T> &values)
        requires(D == Device::CPU)
        : Tensor(empty(extents)) {
        if (values.size() != size()) {
            std::stringstream ss;
            ss << "extents `" << extents << "` need " << size() << " elements, got " << values.size();
            throw std::invalid_argument(ss.str());
        }
        std::ranges::copy(values, this->values());
    }

    /**
     * @brief Use existing data
     *
     * @param data_size The number of elements in data. Must be enough for all indexes of layout.
     */
    Tensor(const Layout &layout, std::shared_ptr<T[]> data, const size_t data_size)
        : Tensor(make_buffer(data_size, std::move(data)), layout) {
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
        const Layout layout = or_throw(Layout::create(extents));
        return Tensor(layout, Memory<D>::template allocate<T>(layout.size()), layout.size());
    }

    static Tensor empty_like(const Tensor &other) { return empty(other.extents()); }

    /**
     * @brief Random numbers with a normal distribution around 0
     *
     * They are drawn on the CPU, so the same seed gives the same numbers on every device.
     */
    static Tensor randn(const extent_type &extents, std::mt19937 &gen, const T &stddev = 1)
        requires std::floating_point<T>
    {
        if constexpr (D != Device::CPU) {
            no_grad ng_;
            return Tensor<T>::randn(extents, gen, stddev).template to<D>();
        } else {
            // The standard library only supports float and larger types. With 16 bits, it can return NaN.
            using Drawn = std::conditional_t<sizeof(T) < sizeof(float), float, T>;
            const Tensor out = empty(extents);
            std::normal_distribution<Drawn> dist(0, static_cast<Drawn>(stddev));
            std::ranges::generate(out, [&]() { return static_cast<T>(dist(gen)); });
            return out;
        }
    }

    /**
     * @brief Random numbers from low up to high, without high
     */
    static Tensor randint(const T &low, const T &high, const extent_type &extents, std::mt19937 &gen)
        requires(std::integral<T> && D == Device::CPU)
    {
        if (low >= high) {
            throw std::invalid_argument(std::format("randint: there are no numbers from {} up to {}", low, high));
        }
        const Tensor out = empty(extents);
        std::uniform_int_distribution<T> dist(low, high - 1);
        std::ranges::generate(out, [&]() { return dist(gen); });
        return out;
    }

    const std::shared_ptr<Node> &node() const { return node_; }
    std::string &label() { return node_->label; }
    const std::string &label() const { return node_->label; }
    const std::string &op() const { return node_->op; }

    size_t rank() const { return layout().rank(); }
    size_t size() const { return layout().size(); }

    // By value, so that they are still valid if this tensor is a temporary, like in x.view({6}).extents()
    extent_type extents() const { return layout().extents(); }
    stride_type strides() const { return layout().strides(); }
    const Layout &layout() const { return node_->layout; }

    size_t extents(const size_t axis) const {
        if (axis >= rank()) {
            throw std::out_of_range(std::format("axis {} is out of range for {} dimensions", axis, rank()));
        }
        return layout().extents(axis);
    }

    // For for_each_element()
    Elements<T, D> elements() const { return {values(), layout()}; }

    /**
     * @brief Set every element of this view, and no other elements of the data
     */
    void fill_value(const T &value) {
        if (!no_grad_ && node_->data->is_result()) {
            throw std::logic_error("filling the result of an operation is only possible inside of no_grad, because it "
                                   "isn't part of the graph");
        }
        fill_elements(elements(), value);
        node_->data->mark_changed();
    }

    Tensor &operator=(const T &value) {
        fill_value(value);
        return *this;
    }

    /**
     * @brief Replace all elements by those of another tensor, on any device, like copy_() in PyTorch
     *
     * The address stays the same, which a CudaGraph needs. This tensor must not have gaps.
     */
    template <Device From>
    void copy_from(const Tensor<T, From> &x) {
        if (x.extents() != extents() || !layout().is_compact()) {
            std::stringstream ss;
            ss << "copy_from: can't copy extents `" << x.extents() << "` to `" << extents() << "`"
               << (layout().is_compact() ? "" : ", because the elements have gaps");
            throw std::invalid_argument(ss.str());
        }
        if (!no_grad_ && node_->data->is_result()) {
            throw std::logic_error("copy_from: changing the result of an operation is only possible inside of no_grad");
        }
        const Elements<T, D> elements{values() + layout().offset(), layout().compact()};
        if constexpr (From == D) {
            // x can be a view of the same elements in another order
            const auto source = x.values() == values() ? x.copy() : x;
            compute_elements(lofi::Copy{}, elements, source.elements());
        } else {
            copy_elements(elements, x.elements());
        }
        node_->data->mark_changed();
    }

    /**
     * @brief Replace the parts that index selects along an axis: part index[i] becomes part i of x, like index_copy_()
     *
     * For example, this writes rows of a matrix if the axis is 0. The graph doesn't know about it, so this is only
     * possible inside of no_grad. An index must not be repeated.
     *
     * @param index One dimension, with one number for each part of x
     */
    void index_copy(const size_t axis, const Tensor<size_t, D> &index, const Tensor &x) {
        if (!no_grad_) {
            throw std::logic_error("index_copy: changing a tensor in place is only possible inside of no_grad");
        }
        extent_type expected = extents();
        extents(axis); // Throws if there is no such axis
        expected[axis] = index.size();
        if (index.rank() != 1 || x.extents() != expected || layout().has_repeats()) {
            std::stringstream ss;
            ss << "index_copy: can't copy extents `" << x.extents() << "` to `" << extents() << "` with index extents `"
               << index.extents() << "`";
            throw std::invalid_argument(ss.str());
        }
        extent_type along_axis;
        for (size_t i = 0; i < rank(); ++i) {
            along_axis.push_back(i == axis ? index.size() : 1);
        }
        const auto source = x.node_->data == node_->data ? x.copy() : x;
        index_copy_elements(elements(), source.elements(), axis, index.view(along_axis).broadcast(expected).elements());
        node_->data->mark_changed();
    }

    // Math that changes the elements in place, so all views of them change as well. y is a tensor or a number.

    Tensor &operator+=(const Tensor &y) { return update(lofi::Add{}, y); }
    Tensor &operator-=(const Tensor &y) { return update(lofi::Subtract{}, y); }
    Tensor &operator*=(const Tensor &y) { return update(lofi::Multiply{}, y); }
    Tensor &operator/=(const Tensor &y) { return update(lofi::Divide{}, y); }
    Tensor &operator+=(const T &y) { return update(lofi::AddNumber<T>{y}); }
    Tensor &operator-=(const T &y) { return update(lofi::AddNumber<T>{static_cast<T>(-y)}); }
    Tensor &operator*=(const T &y) { return update(lofi::MultiplyNumber<T>{y}); }
    Tensor &operator/=(const T &y) { return update(divide_by(y)); }

    // Views. They never copy elements.

    Tensor broadcast(const extent_type &extents) const {
        return make_view([&](const Layout &layout) { return layout.broadcast(extents); });
    }

    Tensor slice(const Dims<Range> &ranges) const {
        return make_view([&](const Layout &layout) { return layout.slice(ranges); });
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

    /**
     * @brief Transpose the matrices in the last two dimensions
     */
    Tensor mT() const {
        if (rank() < 2) {
            throw std::invalid_argument("mT: needs at least two dimensions");
        }
        return transpose(rank() - 2, rank() - 1);
    }

    Tensor squeeze() const {
        return make_view([](const Layout &layout) -> lofi::Result<Layout> { return layout.squeeze(); });
    }

    Tensor squeeze(const Dims<size_t> &axes) const {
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
            node_->grad = make_buffer(size());
            node_->grad_layout = layout().compact();
        } else {
            // Keep the layout, so that the same views of this view are possible as before
            node_->grad = make_buffer(node_->grad->size());
        }
        node_->shares_grad = false;
        node_->backward = [in_parent](Node &out) {
            out.prev[0]->grad->template add<T>(in_parent, Elements<T, D>{out.grad->values<T, D>(), out.grad_layout});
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
        start.node_->data->template add<T>(start.layout(), gradient.elements());

        const auto nodes = topological_order(node_);
        for (const auto *node : nodes) {
            if (node->backward) {
                node->grad->set_zero();
            }
        }

        node_->grad->template add<T>(node_->grad_layout, start.elements());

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

    // Elements. Only the CPU can access them one by one.

    class Iterator {
        std::shared_ptr<Node> node; // Keeps the layout alive, which offsets refers to
        T *data = nullptr;
        Layout::Iterator offsets;

      public:
        using difference_type = std::ptrdiff_t;
        using value_type = T;

        Iterator() = default;

        Iterator(const std::shared_ptr<Node> &node, Layout::Iterator offsets)
            : node(node), data(node->data->values<T, D>()), offsets(offsets) {}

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

    auto begin() const
        requires(D == Device::CPU)
    {
        return Iterator{node_, layout().begin()};
    }

    auto end() const
        requires(D == Device::CPU)
    {
        return Iterator{node_, layout().end()};
    }

    auto cbegin() const
        requires(D == Device::CPU)
    {
        return begin();
    }

    auto cend() const
        requires(D == Device::CPU)
    {
        return end();
    }

    /**
     * @brief One element, for example at(row, col). Always checked.
     *
     * backward() doesn't notice changes that are made with at() or with an iterator.
     */
    template <std::integral... Idx>
    const T &at(const Idx... idx) const
        requires(D == Device::CPU)
    {
        return values()[or_throw(layout().at(idx...))];
    }
    template <std::integral... Idx>
    T &at(const Idx... idx)
        requires(D == Device::CPU)
    {
        return values()[or_throw(layout().at(idx...))];
    }

    /**
     * @brief The value of a tensor with one element. If it is on the GPU, this waits for it.
     */
    T item() const {
        if constexpr (D == Device::CPU) {
            return values()[or_throw(layout().item())];
        } else {
            no_grad ng_;
            return to<Device::CPU>().item();
        }
    }

    /**
     * @brief A new tensor with the same elements, stored row by row and without gaps
     *
     * This is the only operation whose purpose is to copy. For example, it makes a view() possible
     * after a transpose().
     */
    Tensor copy() const {
        return record(
            "copy", elementwise(lofi::Copy{}, *this), [](auto out, auto x) { x.add_grad(out.grad()); }, *this);
    }

    /**
     * @brief The elements as another type, for example x.to<std::float16_t>()
     *
     * This tensor itself if it already has the type, like in PyTorch. Otherwise a copy, whose gradient
     * is converted back. There is no gradient if one of the types is an integer.
     */
    template <typename To>
    Tensor<To, D> to() const {
        if constexpr (std::same_as<To, T>) {
            return *this;
        } else {
            const auto out = Tensor<To, D>::empty(extents());
            convert_elements(out.elements(), elements());
            if constexpr (std::floating_point<To> && std::floating_point<T>) {
                return Tensor<To, D>::record("to", out, [](auto out, auto x) { x.add_grad(out.grad()); }, *this);
            } else {
                return out;
            }
        }
    }

    /**
     * @brief The elements on another device, for example x.to<Device::CUDA>()
     *
     * This tensor itself if it is already there. Otherwise a copy, whose gradient is copied back.
     */
    template <Device To>
    Tensor<T, To> to() const {
        if constexpr (To == D) {
            return *this;
        } else {
            const auto out = Tensor<T, To>::empty(extents());
            copy_elements(out.elements(), elements());
            if constexpr (std::floating_point<T>) {
                return Tensor<T, To>::record(
                    "to", out, [](auto out, auto x) { x.add_grad(out.grad().template to<D>()); }, *this);
            } else {
                return out;
            }
        }
    }

    /**
     * @brief The sum along an axis
     */
    Tensor sum(const size_t axis, const KeepDim keepdim = KeepDim::False) const {
        extents(axis); // Throws if there is no such axis
        return sum_to(reduced_extents(axis, KeepDim::True), reduced_extents(axis, keepdim));
    }

    /**
     * @brief The sum of all elements
     */
    Tensor sum() const { return sum_to({}, {}); }

    Tensor mean(const size_t axis, const KeepDim keepdim = KeepDim::False) const
        requires std::floating_point<T>
    {
        return sum(axis, keepdim) / static_cast<T>(extents(axis));
    }

    Tensor mean() const
        requires std::floating_point<T>
    {
        return sum() / static_cast<T>(size());
    }

    /**
     * @brief A new tensor with the elements that index selects along an axis
     *
     * With two dimensions and axis 1, out[i][j] = a[i][index[i][j]]. The result has the extents of index.
     */
    Tensor gather(const size_t axis, const Tensor<size_t, D> &index) const {
        const auto out = empty(index.extents());
        gather_elements(out.elements(), elements(), axis, index.elements());
        return record(
            "gather", out,
            [axis, index, version = index.node()->data->version()](auto out, auto x) {
                index.node()->data->check_version(version);
                x.add_grad(out.grad(), axis, index);
            },
            *this);
    }

    /**
     * @brief A new tensor with a[i] for each i in index. If a is a matrix, this selects rows.
     *
     * The result has the extents of index, followed by the extents of a row. For example, if a has one
     * row for each token, and index is (batch, tokens), the result is (batch, tokens, columns of a).
     */
    Tensor operator[](const Tensor<size_t, D> &index) const {
        // Make this a gather() by repeating the rows for each index, and each index for the whole row.
        // These are views, so nothing is copied.
        extent_type rows = {extents(0)};
        extent_type indexes = {1};
        extent_type all = {extents(0)};
        for (const size_t extent : index.extents()) {
            rows.push_back(1);
            indexes.push_back(extent);
            all.push_back(extent);
        }
        for (size_t axis = 1; axis < rank(); ++axis) {
            rows.push_back(extents(axis));
            indexes.push_back(1);
            all.push_back(extents(axis));
        }
        const auto repeated = view(rows).broadcast(all);
        all[0] = 1;
        return repeated.gather(0, index.view(indexes).broadcast(all)).select(0, 0);
    }

    /**
     * @brief The index of the largest element along an axis, and the first one if there are several
     *
     * Like in PyTorch, NaN counts as the largest.
     */
    Tensor<size_t, D> argmax(const size_t axis, const KeepDim keepdim = KeepDim::False) const {
        if (extents(axis) == 0) {
            throw std::invalid_argument(std::format("max: axis {} has no elements", axis));
        }
        const auto out = Tensor<size_t, D>::empty(reduced_extents(axis, KeepDim::True));
        argmax_elements(out.elements(), elements(), axis);
        return keepdim == KeepDim::True ? out : out.squeeze({axis});
    }

    /**
     * @brief The largest element along an axis, and its index. The gradient goes only to this element.
     */
    ValuesAndIndices<T, D> max(const size_t axis, const KeepDim keepdim = KeepDim::False) const {
        const auto indices = argmax(axis, KeepDim::True);
        const auto values = gather(axis, indices);
        if (keepdim == KeepDim::True) {
            return {values, indices};
        }
        return {values.squeeze({axis}), indices.squeeze({axis})};
    }

    /**
     * @brief The matrix product x @ y
     *
     * The last two dimensions are the matrices, and the others are broadcast. BLAS has to be able to
     * read the matrices. It is an error if it can't, and then copy() helps.
     *
     * The product of matrices in std::bfloat16_t is in float, because the sums need more bits.
     */
    friend Tensor<product_type<T>, D> matmul(const Tensor &x, const Tensor &y)
        requires std::floating_point<T>
    {
        return x.recorded_product(y);
    }

    /**
     * @brief x @ y + z, but without a temporary tensor for x @ y
     *
     * z can be broadcast to the extents of x @ y, like the bias of a linear layer.
     */
    friend Tensor<product_type<T>, D> matmul_add(const Tensor &x, const Tensor &y, const Tensor<product_type<T>, D> &z)
        requires std::floating_point<T>
    {
        return x.recorded_product(y, z);
    }

    /**
     * @brief Multiply each window of the images with the weight and add it up, like F.conv2d(x, weight)
     *
     * Each channel of the result has its own weights for a window. It shows where the images look like them.
     *
     * @param x Images, channels, rows and columns. Stored row by row, or it is an error, and then copy() helps.
     * @param weight Channels of the result, channels of x, and the rows and columns of a window
     * @return Images, channels, and a row and a column for each window. There are no windows that leave the image, so
     *         a window of 3 x 3 makes it smaller by 2.
     */
    friend Tensor conv2d(const Tensor &x, const Tensor &weight)
        requires std::floating_point<T>
    {
        const extent_type extents = convolution_extents(x.layout(), weight.layout());
        if (num_elements(extents) == 0 || weight.size() == 0) {
            return record("conv2d", zeros(extents), [](auto, auto, auto) {}, x, weight);
        }
        const auto y = empty(extents);
        convolve(Convolution::Result, y.elements(), x.elements(), weight.elements());
        return record(
            "conv2d", y,
            [](auto y, auto x, auto weight) {
                const auto x_grad = empty(x.data().extents());
                convolve(Convolution::GradientOfX, y.grad().elements(), x_grad.elements(), weight.data().elements());
                x.add_grad(x_grad);
                const auto weight_grad = empty(weight.data().extents());
                convolve(Convolution::GradientOfWeight, y.grad().elements(), x.data().elements(),
                         weight_grad.elements());
                weight.add_grad(weight_grad);
            },
            x, weight);
    }

    /**
     * @brief exp(x) / sum(exp(x)) along an axis, so the results are positive and add up to 1
     */
    Tensor softmax(const size_t axis) const
        requires std::floating_point<T>
    {
        return record(
            "softmax", rowwise(lofi::Softmax{}, axis, *this),
            [axis](auto out, auto x) { x.add_grad(rowwise(lofi::SoftmaxGradient{}, axis, out.grad(), out.data())); },
            *this);
    }

    /**
     * @brief The logarithm of softmax(), but more accurate, because small results don't become 0 first
     */
    Tensor log_softmax(const size_t axis) const
        requires std::floating_point<T>
    {
        return record(
            "log_softmax", rowwise(lofi::LogSoftmax{}, axis, *this),
            [axis](auto out, auto x) { x.add_grad(rowwise(lofi::LogSoftmaxGradient{}, axis, out.grad(), out.data())); },
            *this);
    }

    /**
     * @brief (x - mean) / sqrt(variance + eps), so that the mean along an axis is 0 and the variance is 1
     *
     * This is the main part of batch norm if the axis is the batch, and of layer norm if it is the
     * last one. Like there, the variance is the mean of the squared distances, without a correction.
     */
    Standardized<T, D> standardize(const size_t axis, const T &eps) const
        requires std::floating_point<T>
    {
        const auto values = empty(extents());
        const auto mean = empty(reduced_extents(axis, KeepDim::True));
        const auto stddev = empty_like(mean);
        if (extents(axis) == 0) {
            no_grad ng_;
            Tensor(mean).fill_value(std::numeric_limits<T>::quiet_NaN()); // Like 0 / 0
            Tensor(stddev).fill_value(std::numeric_limits<T>::quiet_NaN());
        }
        compute_rows(lofi::Standardize<T>{eps}, axis, values.elements(), mean.elements(), stddev.elements(),
                     elements());
        const auto out = record(
            "standardize", values,
            [axis, stddev, version = stddev.node()->data->version()](auto out, auto x) {
                stddev.node()->data->check_version(version);
                x.add_grad(rowwise(lofi::StandardizeGradient{}, axis, out.grad(), out.data(), stddev));
            },
            *this);
        return {out, mean, stddev};
    }

    /**
     * @brief x / sqrt(mean of x^2 + eps) * weight, where the mean is over the last dimension. Like F.rms_norm().
     *
     * @param weight One number for each element of the last dimension
     */
    friend Tensor rms_norm(const Tensor &x, const Tensor &weight, const T &eps)
        requires std::floating_point<T>
    {
        if (x.rank() == 0 || weight.extents() != extent_type{x.extents(x.rank() - 1)}) {
            throw std::invalid_argument("rms_norm: needs one weight for each element of the last dimension");
        }
        const size_t axis = x.rank() - 1;
        const auto out = empty(x.extents());
        compute_rows(lofi::RmsNormalize<T>{eps}, axis, out.elements(), x.elements(),
                     weight.elements().broadcast(x.extents()));
        return record(
            "rms_norm", out,
            [axis, eps](auto out, auto x, auto weight) {
                const auto size = ((x.data() * x.data()).mean(axis, KeepDim::True) + eps).pow(T(0.5));
                const auto normed = x.data() / size;
                const auto g = out.grad() * weight.data();
                x.add_grad((g - normed * (g * normed).mean(axis, KeepDim::True)) / size);
                weight.add_grad(out.grad() * normed);
            },
            x, weight);
    }

    // Element-wise math. Operands are broadcast to the same extents.

    friend Tensor operator+(const Tensor &x, const Tensor &y) {
        return record(
            "+", elementwise(lofi::Add{}, x, y),
            [](auto out, auto x, auto y) {
                x.add_grad(out.grad());
                y.add_grad(out.grad());
            },
            x, y);
    }

    friend Tensor operator-(const Tensor &x, const Tensor &y) {
        return record(
            "-", elementwise(lofi::Subtract{}, x, y),
            [](auto out, auto x, auto y) {
                x.add_grad(out.grad());
                y.add_grad(-out.grad());
            },
            x, y);
    }

    friend Tensor operator*(const Tensor &x, const Tensor &y) {
        return record(
            "*", elementwise(lofi::Multiply{}, x, y),
            [](auto out, auto x, auto y) {
                x.add_grad(out.grad() * y.data());
                y.add_grad(out.grad() * x.data());
            },
            x, y);
    }

    friend Tensor operator/(const Tensor &x, const Tensor &y) {
        return record(
            "/", elementwise(lofi::Divide{}, x, y),
            [](auto out, auto x, auto y) {
                x.add_grad(out.grad() / y.data());
                y.add_grad(-out.grad() * (x.data() / y.data() / y.data()));
            },
            x, y);
    }

    friend Tensor operator+(const Tensor &x, const T &y) {
        return record("+", elementwise(lofi::AddNumber<T>{y}, x), [](auto out, auto x) { x.add_grad(out.grad()); }, x);
    }

    friend Tensor operator*(const Tensor &x, const T &y) {
        return record(
            "*", elementwise(lofi::MultiplyNumber<T>{y}, x), [y](auto out, auto x) { x.add_grad(out.grad() * y); }, x);
    }

    friend Tensor operator/(const Tensor &x, const T &y) {
        return record("/", elementwise(divide_by(y), x), [y](auto out, auto x) { x.add_grad(out.grad() / y); }, x);
    }

    friend Tensor operator-(const T &x, const Tensor &y) {
        return record(
            "-", elementwise(lofi::NumberSubtract<T>{x}, y), [](auto out, auto y) { y.add_grad(-out.grad()); }, y);
    }

    friend Tensor operator/(const T &x, const Tensor &y) {
        return record(
            "/", elementwise(lofi::NumberDivide<T>{x}, y),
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
            "exp", elementwise_parallel(lofi::Exp{}, *this),
            [](auto out, auto x) { x.add_grad(out.grad() * out.data()); }, *this);
    }

    Tensor log() const
        requires std::floating_point<T>
    {
        return record(
            "log", elementwise_parallel(lofi::Log{}, *this),
            [](auto out, auto x) { x.add_grad(out.grad() / x.data()); }, *this);
    }

    Tensor tanh() const
        requires std::floating_point<T>
    {
        return record(
            "tanh", elementwise_parallel(lofi::Tanh{}, *this),
            [](auto out, auto x) { x.add_grad(out.grad() * (1 - out.data() * out.data())); }, *this);
    }

    Tensor erf() const
        requires std::floating_point<T>
    {
        return record(
            "erf", elementwise_parallel(lofi::Erf{}, *this),
            [](auto out, auto x) {
                const T scale = 2 * std::numbers::inv_sqrtpi_v<T>;
                x.add_grad(out.grad() * (-x.data() * x.data()).exp() * scale);
            },
            *this);
    }

    /**
     * @brief max(x, 0), like F.relu(x)
     */
    friend Tensor relu(const Tensor &x)
        requires std::floating_point<T>
    {
        return record(
            "relu", elementwise(lofi::Relu{}, x),
            [](auto out, auto x) { x.add_grad(elementwise(lofi::ReluGradient{}, out.grad(), out.data())); }, x);
    }

    /**
     * @brief x, times the probability that a normally distributed number is smaller than x. Like F.gelu(x).
     *
     * This is similar to max(x, 0), but smooth.
     */
    friend Tensor gelu(const Tensor &x)
        requires std::floating_point<T>
    {
        return record(
            "gelu", elementwise_parallel(lofi::Gelu{}, x),
            [](auto out, auto x) { x.add_grad(elementwise_parallel(lofi::GeluGradient{}, out.grad(), x.data())); }, x);
    }

    /**
     * @brief x * sigmoid(x), like F.silu(x). Similar to gelu(), and also called swish.
     */
    friend Tensor silu(const Tensor &x)
        requires std::floating_point<T>
    {
        return record(
            "silu", elementwise_parallel(lofi::Silu{}, x),
            [](auto out, auto x) { x.add_grad(elementwise_parallel(lofi::SiluGradient{}, out.grad(), x.data())); }, x);
    }

    /**
     * @brief Set each element to 0 with the probability p, and multiply the others by 1 / (1 - p), like F.dropout()
     *
     * A model that loses other numbers in each step can't rely on a few of them, so it memorizes less. The mean stays
     * the same. The same gen gives the same result on every device. Only use this for training, see Dropout.
     */
    friend Tensor dropout(const Tensor &x, const double p, std::mt19937 &gen)
        requires std::floating_point<T>
    {
        if (!(p >= 0 && p <= 1)) {
            throw std::invalid_argument(std::format("dropout: {} isn't a probability", p));
        }
        if (p == 0) {
            return x;
        }
        const auto mask = p == 1 ? zeros(x.extents()) : empty(x.extents());
        if (p < 1) {
            const uint64_t high = gen();
            const lofi::DropoutMask<T> func{static_cast<uint32_t>(p * 0x1p32), static_cast<T>(1 / (1 - p))};
            fill_with_random(func, high << 32 | gen(), mask.elements());
        }
        return record(
            "dropout", elementwise(lofi::Multiply{}, x, mask),
            [mask](auto out, auto x) { x.add_grad(elementwise(lofi::Multiply{}, out.grad(), mask)); }, x);
    }

    /**
     * @brief Rotate pairs of numbers in the last dimension: number i of its first half with number i of the second one
     *
     * This is how a rotary position embedding (https://arxiv.org/abs/2104.09864) tells a model where a token is.
     *
     * @param cos, sin The cosine and sine of the angle for each pair, or fewer that are broadcast. They have no
     * gradient.
     */
    friend Tensor rotate(const Tensor &x, const Tensor &cos, const Tensor &sin)
        requires std::floating_point<T>
    {
        if (x.rank() == 0 || x.extents(x.rank() - 1) % 2 != 0) {
            throw std::invalid_argument("rotate: the last dimension needs an even size");
        }
        const auto rotated = [](const Tensor &x, const Tensor &cos, const Tensor &sin) {
            const auto out = empty(x.extents());
            const size_t axis = x.rank() - 1;
            const auto half = [axis](const Tensor &x, const size_t i) { return x.elements().part(axis, i, 2); };
            const extent_type extents = half(x, 0).layout.extents();
            for_each_element(lofi::Rotate{}, half(out, 0), half(out, 1), half(x, 0), half(x, 1),
                             cos.elements().broadcast(extents), sin.elements().broadcast(extents));
            return out;
        };
        return record(
            "rotate", rotated(x, cos, sin),
            [rotated, cos, sin, cos_version = cos.node_->data->version(),
             sin_version = sin.node_->data->version()](auto out, auto x) {
                cos.node_->data->check_version(cos_version);
                sin.node_->data->check_version(sin_version);
                x.add_grad(rotated(out.grad(), cos, sin * T(-1))); // Back by the same angle
            },
            x);
    }

    Tensor pow(const T &p) const
        requires std::floating_point<T>
    {
        return record(
            "pow", elementwise_parallel(lofi::Pow<T>{p}, *this),
            [p](auto out, auto x) {
                // x^0 is always 1, so its gradient is 0, even where x^-1 is infinite
                if (p != 0) {
                    x.add_grad(out.grad() * (p * x.data().pow(p - 1)));
                }
            },
            *this);
    }
};

/**
 * @brief The result of max(). Can be used like `auto [values, indices] = a.max(1);`
 */
template <typename T, Device D>
struct ValuesAndIndices {
    Tensor<T, D> values;
    Tensor<size_t, D> indices;
};

/**
 * @brief The result of standardize()
 */
template <typename T, Device D>
struct Standardized {
    Tensor<T, D> values;
    Tensor<T, D> mean;   //< Before the change. Not part of the graph.
    Tensor<T, D> stddev; //< The same, and includes eps
};

/**
 * @brief How far predictions are from the right labels: the mean of -log(probability of the label)
 *
 * @param logits One row for each prediction, with a score for each class. Softmax turns them into probabilities.
 * @param labels The index of the right class for each row
 */
template <std::floating_point T, Device D>
Tensor<T, D> cross_entropy(const Tensor<T, D> &logits, const Tensor<size_t, D> &labels) {
    if (logits.rank() != 2 || labels.extents() != extent_type{logits.extents(0)}) {
        std::stringstream ss;
        ss << "cross_entropy: needs logits with extents [n,classes] and labels with extents [n], got `"
           << logits.extents() << "` and `" << labels.extents() << "`";
        throw std::invalid_argument(ss.str());
    }
    const auto log_probabilities = logits.log_softmax(1).gather(1, labels.view({labels.size(), 1}));
    return (-log_probabilities).mean();
}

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

template <typename T, Device D>
std::ostream &operator<<(std::ostream &os, const Tensor<T, D> &t) {
    no_grad ng_; // Printing makes views, which must not become part of the graph
    print(os, t.template to<Device::CPU>(), 0);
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