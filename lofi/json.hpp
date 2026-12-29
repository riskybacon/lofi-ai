/**
 * @brief Reads JSON, for the files that come with a model
 */
#pragma once

#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

/**
 * @brief A value: null, a boolean, a number, a string, an array or an object
 *
 *     const Json config = Json::parse(text);
 *     config["layers"].size_value();
 *
 * Everything that isn't as expected throws std::runtime_error, for example a missing name or a wrong type.
 */
class Json {
  public:
    using Array = std::vector<Json>;
    using Object = std::map<std::string, Json, std::less<>>;

  private:
    std::variant<std::nullptr_t, bool, double, std::string, Array, Object> value_ = nullptr;

    class Parser;

    template <typename T>
    const T &get(const std::string_view expected) const {
        if (const T *value = std::get_if<T>(&value_)) {
            return *value;
        }
        throw std::runtime_error(std::format("JSON: expected {}", expected));
    }

  public:
    Json() = default;

    static Json parse(std::string_view text);

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(value_); }
    bool boolean() const { return get<bool>("true or false"); }
    double number() const { return get<double>("a number"); }
    const std::string &string() const { return get<std::string>("a string"); }
    const Array &array() const { return get<Array>("an array"); }
    const Object &object() const { return get<Object>("an object"); }

    /**
     * @brief A number that can be a size: a whole one that isn't negative, and that a double represents exactly
     */
    size_t size_value() const {
        const double x = number();
        if (!(x >= 0 && x <= 0x1p53) || x != std::floor(x)) {
            throw std::runtime_error(std::format("JSON: {} is not a size", x));
        }
        return static_cast<size_t>(x);
    }

    bool contains(const std::string_view name) const { return object().contains(name); }

    const Json &operator[](const std::string_view name) const {
        const auto found = object().find(name);
        if (found == object().end()) {
            throw std::runtime_error(std::format("JSON: there is no `{}`", name));
        }
        return found->second;
    }
};

class Json::Parser {
    static constexpr size_t max_depth = 100; //< A file with more brackets could use up the stack

    std::string_view text_;
    size_t position_ = 0;
    size_t depth_ = 0;

    [[noreturn]] void fail(const std::string_view reason) const {
        throw std::runtime_error(std::format("JSON: {} at position {}", reason, position_));
    }

    bool at_end() const { return position_ == text_.size(); }
    char peek() const { return at_end() ? '\0' : text_[position_]; }

    void skip_space() {
        while (!at_end() && std::string_view(" \t\n\r").contains(text_[position_])) {
            ++position_;
        }
    }

    bool accept(const std::string_view expected) {
        if (!text_.substr(position_).starts_with(expected)) {
            return false;
        }
        position_ += expected.size();
        return true;
    }

    void expect(const std::string_view expected) {
        if (!accept(expected)) {
            fail(std::format("expected `{}`", expected));
        }
    }

    unsigned parse_hex() {
        const auto digits = text_.substr(position_, 4);
        unsigned out = 0;
        const auto [end, error] = std::from_chars(digits.data(), digits.data() + digits.size(), out, 16);
        if (digits.size() < 4 || error != std::errc{} || end != digits.data() + 4) {
            fail("expected 4 hexadecimal digits");
        }
        position_ += 4;
        return out;
    }

    /**
     * @brief The character after \u, as UTF-8. Characters above 0xffff are written as two numbers.
     */
    void parse_unicode(std::string &out) {
        uint32_t code = parse_hex();
        if (code >= 0xd800 && code < 0xdc00) {
            expect("\\u");
            const uint32_t second = parse_hex();
            if (second < 0xdc00 || second >= 0xe000) {
                fail("the second half of a character is missing");
            }
            code = 0x10000 + ((code - 0xd800) << 10) + (second - 0xdc00);
        } else if (code >= 0xdc00 && code < 0xe000) {
            fail("the first half of a character is missing");
        }
        append_utf8(out, code);
    }

    static void append_utf8(std::string &out, const uint32_t code) {
        const auto rest = [&](const int shift) { out += static_cast<char>(0x80 | ((code >> shift) & 0x3f)); };
        if (code < 0x80) {
            out += static_cast<char>(code);
        } else if (code < 0x800) {
            out += static_cast<char>(0xc0 | (code >> 6));
            rest(0);
        } else if (code < 0x10000) {
            out += static_cast<char>(0xe0 | (code >> 12));
            rest(6);
            rest(0);
        } else {
            out += static_cast<char>(0xf0 | (code >> 18));
            rest(12);
            rest(6);
            rest(0);
        }
    }

    std::string parse_string() {
        expect("\"");
        std::string out;
        while (true) {
            if (at_end()) {
                fail("a string doesn't end");
            }
            const char c = text_[position_++];
            if (c == '"') {
                return out;
            }
            if (static_cast<unsigned char>(c) < 0x20) {
                fail("a string contains a control character");
            }
            if (c != '\\') {
                out += c;
                continue;
            }
            constexpr std::string_view names = "\"\\/bfnrt";
            constexpr std::string_view characters = "\"\\/\b\f\n\r\t";
            const char name = peek();
            ++position_;
            if (const size_t i = names.find(name); i != std::string_view::npos) {
                out += characters[i];
            } else if (name == 'u') {
                parse_unicode(out);
            } else {
                fail("unknown character after a backslash");
            }
        }
    }

    double parse_number() {
        double out = 0;
        const char *begin = text_.data() + position_;
        const auto [end, error] = std::from_chars(begin, text_.data() + text_.size(), out);
        if (error != std::errc{} || !std::isfinite(out)) {
            fail("expected a value");
        }
        position_ += static_cast<size_t>(end - begin);
        return out;
    }

    /**
     * @brief Call parse_element for each part of a list that ends with `end`
     */
    template <typename Func>
    void parse_list(const std::string_view end, const Func parse_element) {
        if (++depth_ > max_depth) {
            fail("too many brackets inside of each other");
        }
        ++position_; // The opening bracket
        skip_space();
        if (!accept(end)) {
            do {
                skip_space();
                parse_element();
                skip_space();
            } while (accept(","));
            expect(end);
        }
        --depth_;
    }

    Json parse_value() {
        Json out;
        skip_space();
        if (peek() == '{') {
            Object object;
            parse_list("}", [&] {
                std::string name = parse_string();
                skip_space();
                expect(":");
                object.insert_or_assign(std::move(name), parse_value());
            });
            out.value_ = std::move(object);
        } else if (peek() == '[') {
            Array array;
            parse_list("]", [&] { array.push_back(parse_value()); });
            out.value_ = std::move(array);
        } else if (peek() == '"') {
            out.value_ = parse_string();
        } else if (accept("true")) {
            out.value_ = true;
        } else if (accept("false")) {
            out.value_ = false;
        } else if (!accept("null")) {
            out.value_ = parse_number();
        }
        return out;
    }

  public:
    explicit Parser(const std::string_view text) : text_(text) {}

    Json parse() {
        Json out = parse_value();
        skip_space();
        if (!at_end()) {
            fail("something follows after the value");
        }
        return out;
    }
};

inline Json Json::parse(const std::string_view text) { return Parser(text).parse(); }
