/**
 * @brief Compares Qwen3 with the version of Hugging Face
 *
 * Usage: compare_qwen FOLDER [names of texts]
 *
 * FOLDER needs a folder `model` with config.json and model.safetensors, and the files that Hugging Face's version has
 * computed: the outputs of its layers for some texts, and the tokens that it writes next.
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <iostream>
#include <span>
#include <stdexcept>
#include <stdfloat>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <examples/device.hpp>
#include <examples/qwen.hpp>
#include <examples/qwen_generator.hpp>
#include <lofi/safetensors.hpp>
#include <lofi/test_helper.hpp>

using Outputs = std::vector<std::pair<std::string, Tensor<float>>>;

/**
 * @brief The size of the difference, divided by the size of what is right
 */
double relative_error(const Tensor<float> &actual, const Tensor<float> &expected) {
    if (actual.extents() != expected.extents()) {
        std::cerr << "extents " << actual.extents() << " instead of " << expected.extents() << std::endl;
        return INFINITY;
    }
    double difference = 0;
    double size = 0;
    for (auto [x, y] : zip(actual, expected)) {
        difference += (double{x} - y) * (double{x} - y);
        size += double{y} * y;
    }
    return std::sqrt(difference / size);
}

/**
 * @brief Whether the loader reads the same numbers as the one for Python
 */
void test_weights(const std::filesystem::path &folder) {
    const SafetensorsFile model(folder / "model" / "model.safetensors");
    const SafetensorsFile checksums(folder / "weights.safetensors");
    const auto names = model.names();
    is_equal(names == checksums.names(), true);
    for (const auto &name : names) {
        const auto values = model.read<std::bfloat16_t>(name);
        const auto *words = reinterpret_cast<const uint16_t *>(values.elements().data);
        uint64_t checksum = 0;
        for (size_t i = 0; i < values.size(); ++i) {
            checksum += (i + 1) * words[i];
        }
        const auto expected = checksums.read<int64_t>(name);
        is_equal(static_cast<int64_t>(checksum) == expected.at(0), true);
        extent_type extents;
        for (size_t i = 1; i < expected.size(); ++i) {
            extents.push_back(static_cast<size_t>(expected.at(i)));
        }
        is_equal(values.extents() == extents, true);
    }
    std::cout << names.size() << " tensors read" << std::endl;
}

/**
 * @brief The output of each layer, and of the parts of the first one, with the names in the files
 */
template <typename InProducts>
Outputs run_layers(const QwenModel<float, device, InProducts> &model, const Tensor<size_t, device> &tokens) {
    Outputs out;
    const auto keep = [&out](const std::string &name, const Tensor<float, device> &x) {
        out.emplace_back(name, x.squeeze({0}).template to<Device::CPU>());
    };
    auto positions = make_rotations<float, device>(model.config, tokens.extents(1));
    positions.mask = make_mask<float, device>(tokens.extents(1));
    auto h = model.embeddings(tokens);
    keep("embeddings", h);

    const auto &first = model.blocks[0];
    const auto normed = first.attention_norm(h);
    keep("first.input_layernorm", normed);
    const auto divide = [&](const Tensor<float, device> &x) {
        const size_t head_size = model.config.head_size;
        return x.view({1, x.extents(1), x.extents(2) / head_size, head_size});
    };
    const auto queries = first.attention.queries(normed);
    const auto keys = first.attention.keys(normed);
    keep("first.self_attn.q_proj", queries);
    keep("first.self_attn.k_proj", keys);
    keep("first.self_attn.v_proj", first.attention.values(normed));
    keep("first.self_attn.q_norm", first.attention.query_norm(divide(queries)));
    keep("first.self_attn.k_norm", first.attention.key_norm(divide(keys)));
    const auto nothing = Tensor<float, device>::zeros(normed.extents()); // To add the results to
    const auto collected = first.attention(nothing, normed.template to<InProducts>(), positions);
    keep("first.self_attn.o_proj", collected);
    const auto second_norm = first.mlp_norm(h + collected);
    keep("first.post_attention_layernorm", second_norm);
    keep("first.mlp", first.mlp(nothing, second_norm.template to<InProducts>()));

    for (size_t i = 0; i < model.blocks.size(); ++i) {
        h = model.blocks[i](h, positions);
        keep(std::format("layer.{}", i), h);
    }
    h = model.norm(h);
    keep("norm", h);
    keep("logits", model.logits(h));
    return out;
}

std::vector<size_t> to_vector(const Tensor<size_t> &x) { return {x.begin(), x.end()}; }

/**
 * @brief The most likely next token, again and again
 */
template <typename Model>
std::vector<size_t> write_tokens(const Model &model, std::vector<size_t> tokens, const size_t count) {
    std::vector<size_t> out;
    for (size_t i = 0; i < count; ++i) {
        const auto h = model(Tensor<size_t>({1, tokens.size()}, tokens).template to<device>());
        const auto last = h.slice({{0, 1}, {tokens.size() - 1, tokens.size()}});
        out.push_back(model.logits(last).argmax(2).item());
        tokens.push_back(out.back());
    }
    return out;
}

/**
 * @brief The same with a cache, where each step only computes the new token
 */
template <typename T, Device D, typename InProducts>
std::vector<size_t> write_tokens(QwenGenerator<T, D, InProducts> &generator, const std::vector<size_t> &tokens,
                                 const size_t count) {
    std::vector<size_t> out;
    auto logits = generator.append(tokens);
    while (true) {
        out.push_back(generator.most_likely());
        is_equal(out.back(), logits.argmax(0).item());
        if (out.size() == count) {
            return out;
        }
        logits = generator.append({&out.back(), 1});
    }
}

size_t count_same(const std::vector<size_t> &x, const std::vector<size_t> &y) {
    return static_cast<size_t>(std::ranges::mismatch(x, y).in1 - x.begin());
}

/**
 * @brief A text gives the same result if it is read in pieces, and it can't be longer than the context
 */
template <typename Model>
void test_generator(const Model &model, const std::vector<size_t> &tokens) {
    const std::span<const size_t> all(tokens);
    QwenGenerator generator(model, all.size());
    const auto expected = generator.append(all).template to<Device::CPU>().copy();
    throws_exception(std::length_error, generator.append(all.first(1)));
    generator.clear();
    throws_exception(std::length_error, generator.append({}));
    throws_exception(std::logic_error, generator.most_likely());
    generator.append(all.first(3));
    generator.append(all.subspan(3, 1));
    generator.append(all.subspan(4, 1));
    generator.append(all.subspan(5, all.size() - 6));
    const auto in_pieces = generator.append(all.last(1)).template to<Device::CPU>().copy();
    is_equal(relative_error(in_pieces, expected) < 1e-4, true);
    is_equal(generator.size(), all.size());
}

/**
 * @brief Tokens one by one give the same as all at once, also for a long text
 */
template <typename Model>
void test_long_text(const Model &model, const std::vector<size_t> &tokens) {
    std::vector<size_t> text;
    while (text.size() < 700) {
        text.insert(text.end(), tokens.begin(), tokens.end());
    }
    QwenGenerator generator(model, text.size());
    QwenGenerator at_once(model, text.size());
    for (int round = 0; round < 2; ++round) { // The second time, the cache has another text
        for (size_t i = 0; i < text.size(); ++i) {
            const auto logits = generator.append({&text[i], 1});
            if (i == 0 || (i >= 254 && i <= 257) || i == 512 || i + 1 == text.size()) {
                at_once.clear();
                const auto expected = at_once.append(std::span(text).first(i + 1));
                is_equal(relative_error(logits.template to<Device::CPU>().copy(),
                                        expected.template to<Device::CPU>().copy()) < 1e-4,
                         true);
            }
        }
        generator.clear();
    }
}

void test_float(const std::filesystem::path &folder, const std::vector<std::string> &texts) {
    no_grad ng_;
    constexpr double max_error = 1e-4;
    const QwenModel<float, device> model(folder / "model");
    QwenGenerator generator(model, 200);
    for (const auto &text : texts) {
        const SafetensorsFile file(folder / ("float_" + text + ".safetensors"));
        const auto tokens = file.read<int64_t>("tokens").to<size_t>();
        double largest = 0;
        for (const auto &[name, actual] : run_layers(model, tokens.view({1, tokens.size()}).to<device>())) {
            const auto expected = file.read<float>(name);
            const double error = relative_error(actual, expected);
            if (!(error < max_error)) {
                std::cerr << std::format("{}, {}: relative error {:.2g}", text, name, error) << std::endl;
            }
            is_equal(error < max_error, true);
            largest = std::max(largest, error);
            if (name == "logits") {
                is_equal(actual.argmax(1), expected.argmax(1));
            }
        }
        if (tokens.size() > 10) {
            test_generator(model, to_vector(tokens));
            if constexpr (device == Device::CUDA) { // Only the GPU uses graphs
                test_long_text(model, to_vector(tokens));
            }
        }
        const auto expected = to_vector(file.read<int64_t>("written").to<size_t>());
        // Without a cache, this is slow on the CPU
        const size_t count = device == Device::CPU ? 20 : expected.size();
        const auto written = write_tokens(model, to_vector(tokens), count);
        is_equal(count_same(written, expected) == count, true);
        generator.clear();
        const auto with_cache = write_tokens(generator, to_vector(tokens), expected.size());
        is_equal(with_cache == expected, true);
        std::cout << std::format("{:<8} {:3} tokens: largest relative error {:.2g}, {} of {} written tokens are the "
                                 "same, and {} with a cache",
                                 text, tokens.size(), largest, count_same(written, expected), count,
                                 count_same(with_cache, expected))
                  << std::endl;
    }
}

/**
 * @brief With BF16, the results are rounded more often. The error must not be larger than the one of the version of
 *        Hugging Face with BF16.
 */
void test_bf16(const std::filesystem::path &folder, const std::vector<std::string> &texts) {
    no_grad ng_;
    const QwenModel<float, device, std::bfloat16_t> model(folder / "model");
    for (const auto &text : texts) {
        const SafetensorsFile exact(folder / ("float_" + text + ".safetensors"));
        const SafetensorsFile rounded(folder / ("bf16_" + text + ".safetensors"));
        const auto tokens = exact.read<int64_t>("tokens").to<size_t>();
        for (const auto &[name, actual] : run_layers(model, tokens.view({1, tokens.size()}).to<device>())) {
            const double error = relative_error(actual, exact.read<float>(name));
            const double allowed = relative_error(rounded.read<float>(name), exact.read<float>(name));
            if (!(error <= allowed)) {
                std::cerr << std::format("{}, {}: relative error {:.2g}, but {:.2g} in PyTorch", text, name, error,
                                         allowed)
                          << std::endl;
            }
            is_equal(error <= allowed, true);
            if (name == "logits") {
                std::cout << std::format("{:<8} with BF16: relative error of the logits {:.2g}, and {:.2g} in PyTorch",
                                         text, error, allowed)
                          << std::endl;
            }
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 2 || !std::filesystem::exists(std::filesystem::path(argv[1]) / "weights.safetensors")) {
        std::cerr << "Usage: " << argv[0] << " FOLDER [names of texts], see the comment in the code" << std::endl;
        return 77; // Skipped
    }
    const std::filesystem::path folder = argv[1];
    std::vector<std::string> texts(argv + 2, argv + argc);
    if (texts.empty()) {
        texts = {"one", "capital", "code", "story", "chinese"};
    }
    test_weights(folder);
    test_float(folder, texts);
    if constexpr (device == Device::CUDA) { // The CPU is slow with BF16
        test_bf16(folder, texts);
    }
    return report_results(argv[0]);
}
