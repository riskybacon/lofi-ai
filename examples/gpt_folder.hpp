/**
 * @brief The folder of a trained GPT, with the same files as a model on Hugging Face
 *
 *     config.json           The sizes of the model, and its vocabulary
 *     model.safetensors     The weights
 *     training.safetensors  Only to continue the training, see TrainingState
 */
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <examples/gpt.hpp>
#include <lofi/json.hpp>
#include <lofi/safetensors.hpp>

/**
 * @brief The tokens of a GPT: each different character of a text has a number
 */
class Vocabulary {
    std::string characters_;
    std::array<size_t, 256> tokens_{};

  public:
    explicit Vocabulary(std::string text) : characters_(std::move(text)) {
        std::ranges::sort(characters_);
        const auto rest = std::ranges::unique(characters_);
        characters_.erase(rest.begin(), rest.end());
        for (size_t i = 0; i < characters_.size(); ++i) {
            tokens_[static_cast<unsigned char>(characters_[i])] = i;
        }
    }

    size_t size() const { return characters_.size(); }

    /**
     * @brief The character of each token, in the order of the tokens
     */
    const std::string &characters() const { return characters_; }

    char decode(const size_t token) const { return characters_.at(token); }

    std::vector<size_t> encode(const std::string_view text) const {
        std::vector<size_t> out;
        std::ranges::transform(text, std::back_inserter(out),
                               [this](const char c) { return tokens_[static_cast<unsigned char>(c)]; });
        return out;
    }
};

class GptFolder {
    std::filesystem::path path_;

  public:
    explicit GptFolder(std::filesystem::path path) : path_(std::move(path)) {}

    const std::filesystem::path &path() const { return path_; }
    std::filesystem::path config() const { return path_ / "config.json"; }
    std::filesystem::path model() const { return path_ / "model.safetensors"; }
    std::filesystem::path training() const { return path_ / "training.safetensors"; }

    void write_config(const GptConfig &config, const Vocabulary &vocabulary) const {
        // A byte that isn't a character on its own becomes the one with the same number, because JSON only has text
        std::string characters;
        for (const char c : vocabulary.characters()) {
            const bool is_simple = c >= ' ' && c <= '~' && c != '"' && c != '\\';
            characters += is_simple ? std::string(1, c) : std::format("\\u{:04x}", static_cast<unsigned char>(c));
        }
        const std::string json = std::format(R"({{
  "vocab_size": {},
  "context_size": {},
  "channels": {},
  "heads": {},
  "layers": {},
  "dropout": {},
  "vocabulary": "{}"
}}
)",
                                             config.vocab_size, config.context_size, config.channels, config.heads,
                                             config.layers, config.dropout, characters);
        replace_file(this->config(), [&](const auto &write) { write(json.data(), json.size()); });
    }

    std::pair<GptConfig, Vocabulary> read_config() const {
        std::ifstream file(config(), std::ios::binary);
        if (!file) {
            throw std::runtime_error(std::format("`{}`: can't read the file", config().string()));
        }
        const Json json = Json::parse(std::string(std::istreambuf_iterator<char>(file), {}));
        const GptConfig out{.vocab_size = json["vocab_size"].size_value(),
                            .context_size = json["context_size"].size_value(),
                            .channels = json["channels"].size_value(),
                            .heads = json["heads"].size_value(),
                            .layers = json["layers"].size_value(),
                            .dropout = json.contains("dropout") ? json["dropout"].number() : 0}; // Not in old files

        // In UTF-8, a number from 128 to 255 has two bytes: its first 2 bits are in one, and the other 6 in the next
        std::string characters;
        const std::string &text = json["vocabulary"].string();
        for (size_t i = 0; i < text.size(); ++i) {
            const auto byte = static_cast<unsigned char>(text[i]);
            characters += byte < 128 ? text[i] : static_cast<char>((byte & 3) << 6 | (text.at(++i) & 63));
        }
        Vocabulary vocabulary(characters);
        if (vocabulary.size() != out.vocab_size) {
            throw std::runtime_error(std::format("`{}`: the vocabulary has another size", config().string()));
        }
        return {out, std::move(vocabulary)};
    }
};
