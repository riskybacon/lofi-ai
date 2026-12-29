/**
 * @brief Layers, the building blocks of a model
 *
 * A layer is called like a function, and parameters() returns the tensors that it learns. See Module.
 */
#pragma once

#include <cmath>
#include <concepts>
#include <optional>
#include <random>
#include <stdexcept>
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
 * @brief The base of all layers and models, like torch.nn.Module
 *
 * It finds the parameters of a model, and switches all of its layers between training and evaluation.
 * For that, each layer lists what it consists of: tensors that it learns, other layers, and a
 * std::vector or std::optional of these. Whatever isn't in the list isn't trained.
 *
 *     template <std::floating_point T>
 *     struct Model : Module {
 *         Linear<T> first;
 *         Linear<T> second;
 *
 *         auto members(this auto &self) { return std::tie(self.first, self.second); }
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
     * @brief Call func with each tensor that the model learns. They can have different element types.
     */
    template <typename Func>
    void for_each_parameter(this const auto &self, const Func &func) {
        for_each_member(self, [&func]<typename Member>(const Member &member) {
            if constexpr (std::derived_from<Member, Module>) {
                member.for_each_parameter(func);
            } else {
                func(member);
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
        for_each_member(self, [training]<typename Member>(Member &member) {
            if constexpr (std::derived_from<Member, Module>) {
                member.train(training);
            }
        });
    }

    void eval(this auto &self) { self.train(false); }

  private:
    template <typename>
    static constexpr bool is_vector = false;
    template <typename Member>
    static constexpr bool is_vector<std::vector<Member>> = true;
    template <typename>
    static constexpr bool is_optional = false;
    template <typename Member>
    static constexpr bool is_optional<std::optional<Member>> = true;

    static void for_each_member(auto &module, const auto &func) {
        std::apply([&func](auto &...members) { (visit(members, func), ...); }, module.members());
    }

    template <typename Member>
    static void visit(Member &member, const auto &func) {
        if constexpr (is_vector<std::remove_const_t<Member>>) {
            for (auto &element : member) {
                visit(element, func);
            }
        } else if constexpr (is_optional<std::remove_const_t<Member>>) {
            if (member) {
                visit(*member, func);
            }
        } else {
            func(member);
        }
    }

    /**
     * @brief The type of all parameters, like Tensor<float>, as a std::type_identity, with void if there are none
     */
    template <typename Member>
    static consteval auto parameter_type() {
        if constexpr (std::derived_from<Member, Module>) {
            using Members = decltype(std::declval<const Member &>().members());
            return []<typename... M>(std::type_identity<std::tuple<M...>>) {
                return common_type(parameter_type<std::remove_cvref_t<M>>()...);
            }(std::type_identity<Members>{});
        } else if constexpr (is_vector<Member> || is_optional<Member>) {
            return parameter_type<typename Member::value_type>();
        } else {
            return std::type_identity<Member>{};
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
 * Create it with braces, like `Sequential{Linear<float>(2, 3, gen), Tanh{}}`. Unlike with parentheses,
 * C++ then creates the layers from left to right, so that they get their random numbers in this order.
 */
template <std::derived_from<Module>... Layers>
struct Sequential : Module {
    std::tuple<Layers...> layers;

    explicit Sequential(Layers... layers) : layers(std::move(layers)...) {}

    auto members(this auto &self) {
        return std::apply([](auto &...layers) { return std::tie(layers...); }, self.layers);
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

    auto members(this auto &self) { return std::tie(self.weight); }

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

    auto members(this auto &self) { return std::tie(self.weight, self.bias); }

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

    auto members(this auto &self) { return std::tie(self.weight, self.bias); }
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

    auto members(this auto &self) { return std::tie(self.weight); }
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

    auto members(this auto &self) { return std::tie(self.weight, self.bias); }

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

    CausalSelfAttention(const size_t channels, const size_t heads, std::mt19937 &gen)
        : heads(heads), queries_keys_values(channels, 3 * channels, gen), projection(channels, channels, gen) {}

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
        const auto collected = matmul((scores + mask).softmax(3).template to<InProducts>(), values);
        return projection(collected.transpose(1, 2).copy().view({batch, tokens, channels}));
    }

    auto members(this auto &self) { return std::tie(self.queries_keys_values, self.projection); }
};
