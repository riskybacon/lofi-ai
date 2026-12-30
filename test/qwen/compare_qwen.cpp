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
#include <map>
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
    const auto [queries, keys, values] = first.attention.divide_heads(first.attention.queries_keys_values(normed));
    keep("first.self_attn.q_proj", queries);
    keep("first.self_attn.k_proj", keys);
    keep("first.self_attn.v_proj", values);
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

size_t count_same(const std::vector<size_t> &x, const std::vector<size_t> &y) {
    return static_cast<size_t>(std::ranges::mismatch(x, y).in1 - x.begin());
}

/**
 * @brief A text gives the same result if it is read in pieces, and everything that isn't possible is an error
 */
template <typename Model>
void test_generator(const Model &model, const std::vector<size_t> &tokens) {
    const std::span<const size_t> all(tokens);
    QwenGenerator generator(model, {.max_texts = 2, .context_size = all.size()});
    is_equal(generator.decode().empty(), true);
    throws_exception(std::out_of_range, generator.append(0, all));
    throws_exception(std::length_error, generator.add({}));
    throws_exception(std::out_of_range, generator.add(std::vector<size_t>{1, model.config.vocab_size}));
    is_equal(generator.num_texts(), 0UZ);
    const size_t other = generator.add(all.first(1));
    const size_t text = generator.add(all.first(2));
    throws_exception(std::length_error, generator.add(all));
    is_equal(generator.size(text), 2UZ);
    const auto expected = generator.append(other, all.subspan(1)).template to<Device::CPU>().copy();
    throws_exception(std::length_error, generator.append(other, all.first(1)));
    throws_exception(std::length_error, generator.decode()); // The other text is full
    is_equal(generator.size(text), 2UZ);

    generator.append(text, all.subspan(2, 1));
    generator.append(text, all.subspan(3, 1));
    generator.append(text, all.subspan(4, all.size() - 5));
    const auto in_pieces = generator.append(text, all.last(1)).template to<Device::CPU>().copy();
    is_equal(relative_error(in_pieces, expected) < 1e-4, true);
    is_equal(generator.most_likely(text), generator.most_likely(other));
    is_equal(generator.most_likely(text), expected.argmax(0).item());
    is_equal(generator.size(text), all.size());
    generator.remove(text);
    throws_exception(std::out_of_range, generator.size(text));
    throws_exception(std::out_of_range, generator.remove(text));
    throws_exception(std::out_of_range, generator.most_likely(text));
    throws_exception(std::out_of_range, generator.size(2));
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
    const std::span<const size_t> all(text);
    QwenGenerator generator(model, {.max_texts = 2, .context_size = text.size()});
    const size_t one_by_one = generator.add(all.first(1));
    for (size_t i = 1; i < text.size(); ++i) {
        const auto logits = generator.append(one_by_one, all.subspan(i, 1)).template to<Device::CPU>().copy();
        if (i == 1 || (i >= 254 && i <= 257) || i == 512 || i + 1 == text.size()) {
            const size_t at_once = generator.add(all.first(1));
            const auto expected = generator.append(at_once, all.subspan(1, i)).template to<Device::CPU>().copy();
            is_equal(relative_error(logits, expected) < 1e-4, true);
            generator.remove(at_once);
        }
    }
}

/**
 * @brief Texts that are written together get the same tokens as alone, also if others join and leave in between, and if
 *        prompts are read in parts
 */
template <typename Model>
void test_several_texts(const Model &model, const std::vector<std::vector<size_t>> &prompts,
                        const std::vector<std::vector<size_t>> &expected, const size_t max_texts,
                        const size_t prompt_tokens) {
    QwenGenerator generator(model, {.max_texts = max_texts, .context_size = 200, .prompt_tokens = prompt_tokens});
    struct Written {
        size_t prompt;
        std::vector<size_t> tokens;
    };
    std::map<size_t, Written> texts;
    size_t num_finished = 0;
    // Each prompt twice, and a new one joins every third step, so that they are at different positions
    for (size_t step = 0, num_added = 0; num_finished < 2 * prompts.size(); ++step) {
        if (step % 3 == 0 && num_added < 2 * prompts.size() && texts.size() < max_texts) {
            const size_t prompt = num_added++ % prompts.size();
            texts[generator.add(prompts[prompt])] = {prompt, {}};
        }
        const auto new_tokens = generator.decode();
        is_equal(!new_tokens.empty() && new_tokens.size() <= texts.size(), true);
        is_equal(generator.num_texts(), texts.size());
        for (const auto &[text, token] : new_tokens) {
            auto &[prompt, tokens] = texts.at(text);
            tokens.push_back(token);
            if (tokens.size() == expected[prompt].size()) {
                is_equal(tokens == expected[prompt], true);
                generator.remove(text);
                texts.erase(text);
                ++num_finished;
            }
        }
    }
}

void test_float(const std::filesystem::path &folder, const std::vector<std::string> &texts) {
    no_grad ng_;
    constexpr double max_error = 1e-4;
    const QwenModel<float, device> model(folder / "model");
    std::vector<std::vector<size_t>> prompts;
    std::vector<std::vector<size_t>> all_expected;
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
        QwenGenerator generator(model, {.context_size = tokens.size() + expected.size()});
        generator.add(to_vector(tokens));
        std::vector<size_t> with_cache;
        while (with_cache.size() < expected.size()) {
            with_cache.push_back(generator.decode().front().token);
        }
        prompts.push_back(to_vector(tokens));
        all_expected.emplace_back(expected.begin(), expected.begin() + static_cast<ssize_t>(count));
        is_equal(with_cache == expected, true);
        std::cout << std::format("{:<8} {:3} tokens: largest relative error {:.2g}, {} of {} written tokens are the "
                                 "same, and {} with a cache",
                                 text, tokens.size(), largest, count_same(written, expected), count,
                                 count_same(with_cache, expected))
                  << std::endl;
    }
    test_several_texts(model, prompts, all_expected, 3, 256);
    test_several_texts(model, prompts, all_expected, 8, 5); // Most prompts need several parts
}

/**
 * @brief With BF16, the results are rounded more often. The error must not be larger than the one of the version of
 *        Hugging Face with BF16.
 *
 * For a layer, that is only checked for all texts together. With a single text, the error can be twice as large or half
 * as large if a kernel only rounds in another order.
 */
void test_bf16(const std::filesystem::path &folder, const std::vector<std::string> &texts) {
    no_grad ng_;
    const QwenModel<float, device, std::bfloat16_t> model(folder / "model");
    std::map<std::string, std::pair<double, double>> sums; // Of the errors for all texts, and of the allowed ones
    const auto check = [](const std::string &text, const std::string &name, const double error, const double allowed) {
        if (!(error <= allowed)) {
            std::cerr << std::format("{}, {}: relative error {:.2g}, but only {:.2g} is allowed", text, name, error,
                                     allowed)
                      << std::endl;
        }
        is_equal(error <= allowed, true);
    };
    for (const auto &text : texts) {
        const SafetensorsFile exact(folder / ("float_" + text + ".safetensors"));
        const SafetensorsFile rounded(folder / ("bf16_" + text + ".safetensors"));
        const auto tokens = exact.read<int64_t>("tokens").to<size_t>();
        for (const auto &[name, actual] : run_layers(model, tokens.view({1, tokens.size()}).to<device>())) {
            const double error = relative_error(actual, exact.read<float>(name));
            const double allowed = relative_error(rounded.read<float>(name), exact.read<float>(name));
            check(text, name, error, name == "logits" ? allowed : 2 * allowed);
            sums[name].first += error;
            sums[name].second += allowed;
            if (name == "logits") {
                std::cout << std::format("{:<8} with BF16: relative error of the logits {:.2g}, and {:.2g} in PyTorch",
                                         text, error, allowed)
                          << std::endl;
            }
        }
    }
    double largest = 0;
    for (const auto &[name, sum] : sums) {
        const auto [error, allowed] = sum;
        check("all texts", name, error, allowed);
        largest = std::max(largest, allowed > 0 ? error / allowed : 0);
    }
    std::cout << std::format("The error of each layer with BF16 is at most {:.2g} of the one in PyTorch", largest)
              << std::endl;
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
