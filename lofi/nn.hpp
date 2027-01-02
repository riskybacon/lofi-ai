/**
 * @brief Layers, the building blocks of a model
 *
 * A layer is called like a function, and parameters() returns the tensors that it learns. See Module.
 */
#pragma once

#include <cmath>
#include <concepts>
#include <cstddef>
#include <format>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <lofi/tensor.hpp>

/**
 * @brief Like F.one_hot(): a new last dimension with a 1 at the position that index gives, and 0 elsewhere
 */
template <typename T>
Tensor<T> one_hot(const Tensor<size_t> &index, const size_t num_classes) {
    extent_type extents = index.extents();
    extents.push_back(1);
    const auto positions = index.view(extents);
    extents.back() = num_classes;

    const Tensor<T> out(extents);
    for_each_selected([](const size_t &, T &x) { x = 1; }, positions.elements(), out.elements(), index.rank(),
                      positions.elements());
    return out;
}

/**
 * @brief The largest number of each square with size x size pixels, like F.max_pool2d(x, size)
 *
 * @param x Images, channels, rows and columns. Rows and columns at the end that don't fill a square are left out.
 */
template <std::floating_point T, Device D>
Tensor<T, D> max_pool2d(const Tensor<T, D> &x, const size_t size) {
    if (x.rank() != 4 || size == 0) {
        throw std::invalid_argument("max_pool2d: needs images with extents (images, channels, rows, columns), and "
                                    "squares with at least one pixel");
    }
    const size_t rows = x.extents(2) / size;
    const size_t cols = x.extents(3) / size;
    const auto whole = x.slice({{0, x.extents(0)}, {0, x.extents(1)}, {0, rows * size}, {0, cols * size}});
    // First the rows of each square, and then the columns
    const auto columns = whole.view({x.extents(0), x.extents(1), rows, size, cols * size}).max(3).values;
    return columns.view({x.extents(0), x.extents(1), rows, cols, size}).max(4).values;
}

/**
 * @brief A part of a module with its name: a tensor, a layer, or a std::vector or std::optional of these
 *
 * @tparam Trained Whether the model learns it
 */
template <typename T, bool Trained>
struct Member {
    std::string name;
    T &value;
};

/**
 * @brief Something that the model learns, for the list in members(). See Module.
 */
template <typename T>
Member<T, true> named(std::string name, T &value) {
    return {std::move(name), value};
}

/**
 * @brief A tensor that belongs to the model, but isn't changed by its gradient, like the averages of BatchNorm
 */
template <typename T>
Member<T, false> not_trained(std::string name, T &value) {
    return {std::move(name), value};
}

/**
 * @brief The base of all layers and models, like torch.nn.Module
 *
 * It finds the tensors of a model, and switches all of its layers between training and evaluation.
 * For that, each layer lists what it consists of, with names: tensors that it learns, other layers, and a
 * std::vector or std::optional of these. Whatever isn't in the list isn't trained.
 *
 *     template <std::floating_point T>
 *     struct Model : Module {
 *         Linear<T> first;
 *         Linear<T> second;
 *
 *         auto members(this auto &self) {
 *             return std::tuple{named("first", self.first), named("second", self.second)};
 *         }
 *         Tensor<T> operator()(const Tensor<T> &x) const { return second(first(x).tanh()); }
 *     };
 *
 * There are no virtual functions, so layers can have any inputs, for example a mask.
 *
 * The layers below take the device as a second argument, as in Linear<float, Device::CUDA>. With the same seed,
 * a model has the same start values on every device.
 */
struct Module {
    bool training = true;

    /**
     * @brief Call func with each tensor as a Member, whose name is its path in the model, like `blocks.1.shrink.bias`
     *
     * Also with those that are not_trained(). They can have different element types.
     */
    template <typename Func>
    void for_each_tensor(this const auto &self, const Func &func) {
        for_each_member(self, [&func]<typename T, bool Trained>(const Member<T, Trained> &member) {
            if constexpr (std::derived_from<T, Module>) {
                static_assert(Trained, "not_trained() is only for tensors");
                member.value.for_each_tensor([&]<typename U, bool InnerTrained>(const Member<U, InnerTrained> &inner) {
                    func(Member<U, InnerTrained>{member.name + "." + inner.name, inner.value});
                });
            } else {
                func(member);
            }
        });
    }

    /**
     * @brief Call func with each tensor that the model learns. They can have different element types.
     */
    template <typename Func>
    void for_each_parameter(this const auto &self, const Func &func) {
        self.for_each_tensor([&func]<typename T, bool Trained>(const Member<T, Trained> &member) {
            if constexpr (Trained) {
                func(member.value);
            }
        });
    }

    /**
     * @brief All tensors that the model learns, in the order of members()
     */
    template <typename Self>
    auto parameters(this const Self &self) {
        using Parameter = decltype(parameter_type<Self>())::type;
        static_assert(!std::is_void_v<Parameter>, "This has no parameters");
        std::vector<Parameter> out;
        self.for_each_parameter([&out](const Parameter &parameter) { out.push_back(parameter); });
        return out;
    }

    /**
     * @brief Copy the values of all parameters from a model with the same layers
     *
     * The two models can have different element types and be on different devices. All parameters of `from` need the
     * same type. What isn't a parameter isn't copied, like the averages of BatchNorm.
     */
    void copy_parameters(this const auto &self, const auto &from) {
        no_grad ng_;
        const auto values = from.parameters();
        size_t count = 0;
        self.for_each_parameter([&count](const auto &) { ++count; });
        if (count != values.size()) {
            throw std::invalid_argument("copy_parameters: the models have different numbers of parameters");
        }
        size_t i = 0;
        self.for_each_parameter(
            [&]<typename T, Device D>(Tensor<T, D> parameter) { parameter.copy_from(values[i++].template to<T>()); });
    }

    /**
     * @brief Some layers, like BatchNorm, do something else in training than afterwards. This changes all of them.
     */
    void train(this auto &self, const bool training = true) {
        self.training = training;
        for_each_member(self, [training]<typename T, bool Trained>(const Member<T, Trained> &member) {
            if constexpr (std::derived_from<T, Module>) {
                member.value.train(training);
            }
        });
    }

    void eval(this auto &self) { self.train(false); }

  private:
    template <typename>
    static constexpr bool is_vector = false;
    template <typename T>
    static constexpr bool is_vector<std::vector<T>> = true;
    template <typename>
    static constexpr bool is_optional = false;
    template <typename T>
    static constexpr bool is_optional<std::optional<T>> = true;

    static void for_each_member(auto &module, const auto &func) {
        std::apply([&func](const auto &...members) { (visit(members, func), ...); }, module.members());
    }

    template <typename T, bool Trained>
    static void visit(const Member<T, Trained> &member, const auto &func) {
        if constexpr (is_vector<std::remove_const_t<T>>) {
            size_t i = 0;
            for (auto &element : member.value) {
                using Element = std::remove_reference_t<decltype(element)>;
                visit(Member<Element, Trained>{std::format("{}.{}", member.name, i++), element}, func);
            }
        } else if constexpr (is_optional<std::remove_const_t<T>>) {
            if (member.value) {
                using Value = std::remove_reference_t<decltype(*member.value)>;
                visit(Member<Value, Trained>{member.name, *member.value}, func);
            }
        } else {
            func(member);
        }
    }

    /**
     * @brief The type of all parameters, like Tensor<float>, as a std::type_identity, with void if there are none
     */
    template <typename T, bool Trained = true>
    static consteval auto parameter_type() {
        if constexpr (!Trained) {
            return std::type_identity<void>{};
        } else if constexpr (std::derived_from<T, Module>) {
            using Members = decltype(std::declval<const T &>().members());
            return
                []<typename... M, bool... MemberTrained>(std::type_identity<std::tuple<Member<M, MemberTrained>...>>) {
                    return common_type(parameter_type<std::remove_const_t<M>, MemberTrained>()...);
                }(std::type_identity<Members>{});
        } else if constexpr (is_vector<T> || is_optional<T>) {
            return parameter_type<typename T::value_type>();
        } else {
            return std::type_identity<T>{};
        }
    }

    static consteval auto common_type() { return std::type_identity<void>{}; }

    template <typename First, typename... Others>
    static consteval auto common_type(std::type_identity<First> first, Others... others) {
        const auto rest = common_type(others...);
        using Rest = decltype(rest)::type;
        if constexpr (std::is_void_v<First>) {
            return rest;
        } else {
            static_assert(std::is_void_v<Rest> || std::same_as<First, Rest>,
                          "The parameters have different element types or devices, so use for_each_parameter()");
            return first;
        }
    }
};

/**
 * @brief Layers that are called one after the other, each with the result of the one before
 *
 * Their names are their positions, as in PyTorch. Create it with braces, like `Sequential{Linear<float>(2, 3, gen),
 * Tanh{}}`. Unlike with parentheses, C++ then creates the layers from left to right, so that they get their random
 * numbers in this order.
 */
template <std::derived_from<Module>... Layers>
struct Sequential : Module {
    std::tuple<Layers...> layers;

    explicit Sequential(Layers... layers) : layers(std::move(layers)...) {}

    auto members(this auto &self) {
        return [&self]<size_t... I>(std::index_sequence<I...>) {
            return std::tuple{named(std::to_string(I), std::get<I>(self.layers))...};
        }(std::index_sequence_for<Layers...>{});
    }

    auto operator()(this auto &self, const auto &x) { return call<0>(self.layers, x); }

  private:
    template <size_t I>
    static auto call(auto &layers, const auto &x) {
        if constexpr (I == sizeof...(Layers)) {
            return x;
        } else {
            return call<I + 1>(layers, std::get<I>(layers)(x));
        }
    }
};

struct Tanh : Module {
    auto members(this auto &) { return std::tuple<>{}; }

    template <std::floating_point T, Device D>
    Tensor<T, D> operator()(const Tensor<T, D> &x) const {
        return x.tanh();
    }
};

/**
 * @brief A learned row of numbers for each token
 */
template <std::floating_point T, Device D = Device::CPU, std::floating_point InWeight = T>
struct Embedding : Module {
    Tensor<InWeight, D> weight;

    /**
     * @brief Use existing numbers, for example from a file
     */
    explicit Embedding(Tensor<InWeight, D> weight) : weight(std::move(weight)) {}

    Embedding(const size_t num_tokens, const size_t channels, std::mt19937 &gen, const T stddev = 1)
        : weight(Tensor<InWeight, D>::randn({num_tokens, channels}, gen, static_cast<InWeight>(stddev))) {}

    auto members(this auto &self) { return std::tuple{named("weight", self.weight)}; }

    /**
     * @brief The rows for tokens with any extents. The result has one more dimension.
     */
    Tensor<T, D> operator()(const Tensor<size_t, D> &tokens) const { return weight[tokens].template to<T>(); }
};

enum class Bias { True, False };

/**
 * @brief x @ weight + bias. The start values are small, like in GPT-2.
 *
 * @tparam InProducts The type that the inputs of the matrix product are converted to. std::bfloat16_t is faster on the
 *         GPU.
 * @tparam InWeight The type of the weight. Training needs T, because it changes the weight in small steps, which 16
 * bits would lose. Without training, InProducts is faster, because the weight isn't converted for each product.
 */
template <std::floating_point T, Device D = Device::CPU, std::floating_point InProducts = T,
          std::floating_point InWeight = T>
struct Linear : Module {
    Tensor<InWeight, D> weight;
    std::optional<Tensor<T, D>> bias;

    /**
     * @brief Use existing numbers, for example from a file
     */
    explicit Linear(Tensor<InWeight, D> weight, std::optional<Tensor<T, D>> bias = std::nullopt)
        : weight(std::move(weight)), bias(std::move(bias)) {}

    Linear(const size_t in, const size_t out, std::mt19937 &gen, const T stddev = 0.02,
           const Bias use_bias = Bias::True)
        : weight(Tensor<InWeight, D>::randn({in, out}, gen, static_cast<InWeight>(stddev))) {
        if (use_bias == Bias::True) {
            bias = Tensor<T, D>::zeros({out});
        }
    }

    auto members(this auto &self) { return std::tuple{named("weight", self.weight), named("bias", self.bias)}; }

    /**
     * @param x In T, or already in InProducts, which is faster if several layers use it
     */
    template <std::floating_point In>
    Tensor<T, D> operator()(const Tensor<In, D> &x) const {
        const auto x_in = x.template to<InProducts>();
        const auto weight_in = weight.template to<InProducts>();
        return bias ? matmul_add(x_in, weight_in, *bias) : matmul(x_in, weight_in);
    }
};

/**
 * @brief Searches images for small patterns that it learns, like torch.nn.Conv2d without padding. See conv2d().
 */
template <std::floating_point T, Device D = Device::CPU>
struct Conv2d : Module {
    Tensor<T, D> weight; //< One pattern for each channel of the result
    Tensor<T, D> bias;

    /**
     * @param in, out The channels of the images and of the result
     * @param size The rows and the columns of a pattern
     *
     * The start values are about as large as in PyTorch, but with a normal distribution.
     */
    Conv2d(const size_t in, const size_t out, const size_t size, std::mt19937 &gen)
        : weight(Tensor<T, D>::randn({out, in, size, size}, gen, 1 / std::sqrt(static_cast<T>(3 * in * size * size)))),
          bias(Tensor<T, D>::zeros({out})) {}

    Tensor<T, D> operator()(const Tensor<T, D> &x) const { return conv2d(x, weight) + bias.view({bias.size(), 1, 1}); }

    auto members(this auto &self) { return std::tuple{named("weight", self.weight), named("bias", self.bias)}; }
};

/**
 * @brief Gives the channels of each token the mean 0 and the variance 1, then a learned mean and scale
 */
template <std::floating_point T, Device D = Device::CPU>
struct LayerNorm : Module {
    Tensor<T, D> weight;
    Tensor<T, D> bias;

    explicit LayerNorm(const size_t channels)
        : weight(Tensor<T, D>::ones({channels})), bias(Tensor<T, D>::zeros({channels})) {}

    Tensor<T, D> operator()(const Tensor<T, D> &x) const {
        return weight * x.standardize(x.rank() - 1, 1e-5).values + bias;
    }

    auto members(this auto &self) { return std::tuple{named("weight", self.weight), named("bias", self.bias)}; }
};

/**
 * @brief Divides the channels of each token by the root of their mean square, then scales each with a learned number
 *
 * Like layer norm, but it doesn't change the mean. See https://arxiv.org/abs/1910.07467
 */
template <std::floating_point T, Device D = Device::CPU>
struct RmsNorm : Module {
    Tensor<T, D> weight;
    T eps; //< Prevents a division by zero

    explicit RmsNorm(Tensor<T, D> weight, const T eps = 1e-6) : weight(std::move(weight)), eps(eps) {}

    Tensor<T, D> operator()(const Tensor<T, D> &x) const { return rms_norm(x, weight, eps); }

    auto members(this auto &self) { return std::tuple{named("weight", self.weight)}; }
};

/**
 * @brief Gives each channel the mean 0 and the variance 1 over a batch, then a learned mean and scale
 *
 * Like torch.nn.BatchNorm1d, for x with extents (batch, channels). See https://arxiv.org/abs/1502.03167
 *
 * A prediction must not depend on what else is in the batch. After training, this therefore uses
 * averages of the means and variances that it has seen. Call eval() for that.
 */
template <std::floating_point T, Device D = Device::CPU>
struct BatchNorm : Module {
    Tensor<T, D> weight;
    Tensor<T, D> bias;
    Tensor<T, D> running_mean;     //< Not a parameter, because it isn't changed by its gradient
    Tensor<T, D> running_variance; //< The same
    T momentum;                    //< How much of the averages each batch replaces
    T eps;                         //< Prevents a division by zero

    explicit BatchNorm(const size_t channels, const T momentum = 0.1, const T eps = 1e-5)
        : weight(Tensor<T, D>::ones({channels})), bias(Tensor<T, D>::zeros({channels})),
          running_mean(Tensor<T, D>::zeros({channels})), running_variance(Tensor<T, D>::ones({channels})),
          momentum(momentum), eps(eps) {}

    Tensor<T, D> operator()(const Tensor<T, D> &x) {
        if (x.rank() != 2 || x.extents(1) != weight.size()) {
            throw std::invalid_argument("BatchNorm: needs extents (batch, channels)");
        }
        if (!training) {
            return (x - running_mean) * (weight / (running_variance + eps).pow(0.5)) + bias;
        }
        if (x.extents(0) < 2) {
            throw std::invalid_argument("BatchNorm: needs at least two rows for training");
        }

        const auto [values, mean, stddev] = x.standardize(0, eps);
        update_averages(mean.squeeze({0}), stddev.squeeze({0}), static_cast<T>(x.extents(0)));
        return weight * values + bias;
    }

    auto members(this auto &self) {
        return std::tuple{named("weight", self.weight), named("bias", self.bias),
                          not_trained("running_mean", self.running_mean),
                          not_trained("running_variance", self.running_variance)};
    }

  private:
    void update_averages(const Tensor<T, D> &mean, const Tensor<T, D> &stddev, const T n) {
        no_grad ng_;
        // The variance of a few samples is too small on average, and n / (n - 1) corrects that. PyTorch
        // also does this for the average, but not for the values.
        const auto variance = (stddev * stddev - eps) * (n / (n - 1));
        running_mean += momentum * (mean - running_mean);
        running_variance += momentum * (variance - running_variance);
    }
};

/**
 * @brief Sets numbers to 0 at random in training, so that a model memorizes less. Like torch.nn.Dropout.
 *
 * A prediction needs all of them. Call eval() for that, which only reaches layers that are in members().
 */
struct Dropout : Module {
    double p;          //< How likely each number becomes 0
    std::mt19937 *gen; //< Must exist as long as this layer is used

    Dropout(const double p, std::mt19937 &gen) : p(p), gen(&gen) {}

    template <std::floating_point T, Device D>
    Tensor<T, D> operator()(const Tensor<T, D> &x) const {
        return training ? dropout(x, p, *gen) : x;
    }

    auto members(this auto &) { return std::tuple{}; }
};

/**
 * @brief Lets each token collect information from itself and the tokens before it
 *
 * Each token has a query (what it looks for), a key (what it offers) and a value (what it tells the
 * others). A token gets the average of the values, weighted by how well its query fits to their keys.
 * Each head does this with its own part of the channels.
 *
 * @tparam InProducts, InWeight See Linear
 */
template <std::floating_point T, Device D = Device::CPU, std::floating_point InProducts = T,
          std::floating_point InWeight = T>
struct CausalSelfAttention : Module {
    size_t heads;
    Linear<T, D, InProducts, InWeight> queries_keys_values;
    Linear<T, D, InProducts, InWeight> projection;
    Dropout dropout; //< Hides some tokens from others, like in torch.nn.MultiheadAttention

    CausalSelfAttention(const size_t channels, const size_t heads, std::mt19937 &gen, const double dropout = 0)
        : heads(heads), queries_keys_values(channels, 3 * channels, gen), projection(channels, channels, gen),
          dropout(dropout, gen) {}

    /**
     * @param x (batch, tokens, channels)
     * @param mask (tokens, tokens), with 0 where a row may use a column, and -infinity where not
     */
    Tensor<T, D> operator()(const Tensor<T, D> &x, const Tensor<T, D> &mask) const {
        const size_t batch = x.extents(0);
        const size_t tokens = x.extents(1);
        const size_t channels = x.extents(2);
        const size_t head_size = channels / heads;

        // For each head, all queries, then all keys, then all values. After the copy, the matrices of all heads
        // have the same distance, so that BLAS needs only one call for all texts of a batch on the GPU.
        const auto all = queries_keys_values(x)
                             .view({batch, tokens, 3, heads, head_size})
                             .transpose(1, 3)
                             .copy()
                             .template to<InProducts>();
        const auto queries = all.select(2, 0); // (batch, heads, tokens, head_size)
        const auto keys = all.select(2, 1);
        const auto values = all.select(2, 2);

        const auto scores = matmul(queries, keys.mT()) / std::sqrt(static_cast<T>(head_size));
        const auto weights = dropout((scores + mask).softmax(3));
        const auto collected = matmul(weights.template to<InProducts>(), values);
        return projection(collected.transpose(1, 2).copy().view({batch, tokens, channels}));
    }

    auto members(this auto &self) {
        return std::tuple{named("queries_keys_values", self.queries_keys_values), named("projection", self.projection),
                          named("dropout", self.dropout)};
    }
};
