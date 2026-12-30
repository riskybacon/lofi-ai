/**
 * @brief Divides a text into the tokens of Qwen3, and puts it together again
 */
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <iterator>
#include <queue>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <examples/unicode.hpp>
#include <lofi/json.hpp>

/**
 * @brief Byte pair encoding: a token starts as one byte, and pairs of neighbors are merged in a fixed order
 *
 * A text is first divided into pieces, which are about words, and pairs are only merged inside of them. Each byte is a
 * token, so every text can be written with tokens.
 */
class QwenTokenizer {
    struct Merge {
        size_t rank; //< Smaller ones come first
        size_t token;
    };

    std::vector<std::string> texts_;                             //< The bytes of each token
    std::array<size_t, 256> bytes_{};                            //< The token of each byte
    std::unordered_map<uint64_t, Merge> merges_;                 //< By the two tokens
    std::vector<std::pair<std::string, size_t>> special_tokens_; //< Like <|endoftext|>, which aren't divided
    bool joins_marks_ = false;                                   //< See next_piece()

    static uint64_t pair_key(const size_t x, const size_t y) { return uint64_t{x} << 32 | y; }

    /**
     * @brief The file writes each byte as a visible character: some as themselves, and the others as 256, 257, ...
     */
    static std::unordered_map<char32_t, char> characters_of_bytes() {
        std::unordered_map<char32_t, char> out;
        char32_t next = 256;
        for (unsigned byte = 0; byte < 256; ++byte) {
            const bool is_visible = (byte >= '!' && byte <= '~') || (byte >= 0xa1 && byte <= 0xac) || byte >= 0xae;
            out.emplace(is_visible ? static_cast<char32_t>(byte) : next++, static_cast<char>(byte));
        }
        return out;
    }

    /**
     * @brief The size of the next piece of a text that isn't empty
     *
     * This is the regular expression in tokenizer.json. The first of these that fits is used:
     *
     *     (?i:'s|'t|'re|'ve|'m|'ll|'d)     The end of words like I'm
     *     [^\r\n\p{L}\p{N}]?\p{L}+         Letters, and one character before them, like a space
     *     \p{N}                            One digit
     *      ?[^\s\p{L}\p{N}]+[\r\n]*        Other characters, with a space before them and line breaks after them
     *     \s*[\r\n]+                       Spaces that end with a line break
     *     \s+(?!\S)                        Spaces, but the last one belongs to the next word
     *     \s+
     *
     * Since Qwen3.5, marks like accents (\p{M}) count as letters.
     */
    size_t next_piece(const std::u32string_view text) const {
        using namespace unicode;
        const auto count = [text](size_t begin, const auto &func) {
            const size_t first = begin;
            while (begin < text.size() && func(text[begin])) {
                ++begin;
            }
            return begin - first;
        };
        const auto is_letter = [this](const char32_t c) {
            return unicode::is_letter(c) || (joins_marks_ && is_mark(c));
        };
        const auto is_line_break = [](const char32_t c) { return c == '\r' || c == '\n'; };
        const auto is_other = [&](const char32_t c) { return !is_space(c) && !is_letter(c) && !is_number(c); };

        if (text[0] == '\'') {
            for (const std::u32string_view end : {U"s", U"t", U"re", U"ve", U"m", U"ll", U"d"}) {
                const auto is_same = [](const char32_t x, const char32_t y) {
                    return (x >= 'A' && x <= 'Z' ? x + ('a' - 'A') : x == 0x17f ? U's' : x) == y; // 0x17f is a long s
                };
                if (std::ranges::equal(text.substr(1, end.size()), end, is_same)) {
                    return 1 + end.size();
                }
            }
        }
        const size_t before = is_letter(text[0]) || is_number(text[0]) || is_line_break(text[0]) ? 0 : 1;
        if (const size_t letters = count(before, is_letter); letters > 0) {
            return before + letters;
        }
        if (is_number(text[0])) {
            return 1;
        }
        const size_t space = text[0] == ' ' ? 1 : 0;
        if (const size_t others = count(space, is_other); others > 0) {
            return space + others + count(space + others, is_line_break);
        }
        const size_t spaces = count(0, is_space);
        const size_t last_break = text.substr(0, spaces).find_last_of(U"\r\n");
        if (last_break != std::u32string_view::npos) {
            return last_break + 1;
        }
        return spaces == text.size() || spaces == 1 ? spaces : spaces - 1;
    }

    /**
     * @brief Add the tokens of a piece
     */
    void encode_piece(const std::string_view piece, std::vector<size_t> &out) const {
        // The tokens are a list, in which a merge removes the second one
        struct Entry {
            size_t token;
            size_t before;
            size_t after;
            bool removed = false;
        };
        const size_t n = piece.size();
        std::vector<Entry> entries(n);
        for (size_t i = 0; i < n; ++i) {
            entries[i] = {bytes_[static_cast<unsigned char>(piece[i])], i - 1, i + 1};
        }

        // The next merge is the one with the smallest rank, and the first one of these in the text
        using Candidate = std::tuple<size_t, size_t, uint64_t>; // The rank, the first token, and the pair
        std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> candidates;
        const auto add_candidate = [&](const size_t i) {
            if (i < n && entries[i].after < n) {
                const uint64_t key = pair_key(entries[i].token, entries[entries[i].after].token);
                if (const auto found = merges_.find(key); found != merges_.end()) {
                    candidates.emplace(found->second.rank, i, key);
                }
            }
        };
        for (size_t i = 0; i < n; ++i) {
            add_candidate(i);
        }
        while (!candidates.empty()) {
            const auto [rank, i, key] = candidates.top();
            candidates.pop();
            Entry &first = entries[i];
            if (first.removed || first.after >= n || pair_key(first.token, entries[first.after].token) != key) {
                continue; // Another merge has changed this pair
            }
            Entry &second = entries[first.after];
            first.token = merges_.at(key).token;
            second.removed = true;
            first.after = second.after;
            if (first.after < n) {
                entries[first.after].before = i;
            }
            add_candidate(first.before); // Does nothing for the first token, because 0 - 1 is larger than n
            add_candidate(i);
        }
        for (size_t i = 0; i < n; i = entries[i].after) {
            out.push_back(entries[i].token);
        }
    }

    /**
     * @brief Add the tokens of a text without special tokens
     */
    void encode_text(const std::string_view text, std::vector<size_t> &out) const {
        const std::u32string normal = unicode::normalize(unicode::decode_utf8(text));
        for (std::u32string_view rest = normal; !rest.empty();) {
            const size_t size = next_piece(rest);
            encode_piece(unicode::encode_utf8(rest.substr(0, size)), out);
            rest.remove_prefix(size);
        }
    }

  public:
    /**
     * @param path tokenizer.json of a model from Hugging Face
     */
    explicit QwenTokenizer(const std::filesystem::path &path) {
        std::ifstream file(path, std::ios::binary);
        if (!file) {
            throw std::runtime_error(std::format("`{}`: can't open the file", path.string()));
        }
        const Json json = Json::parse(std::string(std::istreambuf_iterator<char>(file), {}));
        const auto fail = [&path](const std::string_view reason) {
            throw std::runtime_error(std::format("`{}`: {}", path.string(), reason));
        };
        if (json["model"]["type"].string() != "BPE" || json["normalizer"]["type"].string() != "NFC") {
            fail("this kind of tokenizer isn't supported");
        }

        const std::string &pattern = json["pre_tokenizer"]["pretokenizers"].array().at(0)["pattern"]["Regex"].string();
        joins_marks_ = pattern.contains("[\\p{L}\\p{M}]+");

        const auto characters = characters_of_bytes();
        const auto to_bytes = [&](const std::string_view text) {
            std::string out;
            for (const char32_t c : unicode::decode_utf8(text)) {
                const auto found = characters.find(c);
                if (found == characters.end()) {
                    fail("a token has an unknown character");
                }
                out += found->second;
            }
            return out;
        };
        const auto set_text = [this, &fail](const size_t token, std::string text) {
            if (token >= 10'000'000) {
                fail("the number of a token is too large");
            }
            texts_.resize(std::max(texts_.size(), token + 1));
            texts_[token] = std::move(text);
        };
        std::unordered_map<std::string, size_t> tokens;
        for (const auto &[text, number] : json["model"]["vocab"].object()) {
            const size_t token = number.size_value();
            const std::string bytes = to_bytes(text);
            set_text(token, bytes);
            tokens.emplace(bytes, token);
        }
        const auto find_token = [&](const std::string &bytes) {
            const auto found = tokens.find(bytes);
            if (found == tokens.end()) {
                fail("a merge needs a token that doesn't exist");
            }
            return found->second;
        };
        for (size_t byte = 0; byte < bytes_.size(); ++byte) {
            bytes_[byte] = find_token(std::string(1, static_cast<char>(byte)));
        }
        for (const Json &merge : json["model"]["merges"].array()) {
            const std::string &pair = merge.string();
            const size_t space = pair.find(' ');
            if (space == std::string::npos) {
                fail("a merge needs two tokens");
            }
            const std::string first = to_bytes(std::string_view(pair).substr(0, space));
            const std::string second = to_bytes(std::string_view(pair).substr(space + 1));
            merges_.emplace(pair_key(find_token(first), find_token(second)),
                            Merge{.rank = merges_.size(), .token = find_token(first + second)});
        }
        for (const Json &special : json["added_tokens"].array()) {
            special_tokens_.emplace_back(special["content"].string(), special["id"].size_value());
            if (special_tokens_.back().first.empty()) {
                fail("a special token is empty");
            }
            set_text(special_tokens_.back().second, special_tokens_.back().first);
        }
    }

    /**
     * @brief The tokens of a text in UTF-8
     *
     * Special tokens like <|endoftext|> are also found in the text.
     */
    std::vector<size_t> encode(std::string_view text) const {
        std::vector<size_t> out;
        while (true) {
            // The first special token, and the longest one if several start there
            size_t position = std::string_view::npos;
            const std::pair<std::string, size_t> *next = nullptr;
            for (const auto &special : special_tokens_) {
                const size_t found = text.find(special.first);
                if (found < position || (next && found == position && special.first.size() > next->first.size())) {
                    position = found;
                    next = &special;
                }
            }
            encode_text(text.substr(0, position), out);
            if (!next) {
                return out;
            }
            out.push_back(next->second);
            text.remove_prefix(position + next->first.size());
        }
    }

    /**
     * @brief The bytes of a token. A character can be divided between tokens, so this doesn't have to be valid UTF-8.
     */
    const std::string &decode(const size_t token) const {
        if (token >= texts_.size()) {
            throw std::out_of_range(std::format("there is no token {}", token));
        }
        return texts_[token];
    }

    std::string decode(const std::vector<size_t> &tokens) const {
        std::string out;
        for (const size_t token : tokens) {
            out += decode(token);
        }
        return out;
    }

    /**
     * @brief The special token with this name
     */
    size_t special_token(const std::string_view name) const {
        for (const auto &[text, token] : special_tokens_) {
            if (text == name) {
                return token;
            }
        }
        throw std::invalid_argument(std::format("there is no special token `{}`", name));
    }
};
