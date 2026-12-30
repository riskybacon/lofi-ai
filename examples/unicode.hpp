/**
 * @brief Text as Unicode characters: UTF-8, kinds of characters, and normalization
 */
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

#include <examples/unicode_tables.hpp>

namespace unicode {

/**
 * @brief The number of bytes of a character in UTF-8, from its first byte, or 0 if no character starts like this
 */
inline size_t utf8_size(const char first) {
    const auto byte = static_cast<unsigned char>(first);
    return byte < 0x80 ? 1 : byte < 0xc2 ? 0 : byte < 0xe0 ? 2 : byte < 0xf0 ? 3 : byte < 0xf5 ? 4 : 0;
}

/**
 * @brief The characters of a text in UTF-8. Throws if it isn't valid.
 */
inline std::u32string decode_utf8(const std::string_view text) {
    std::u32string out;
    for (size_t i = 0; i < text.size();) {
        const size_t size = utf8_size(text[i]);
        bool valid = size > 0 && size <= text.size() - i;
        uint32_t code = static_cast<unsigned char>(text[i]) & (size == 1 ? 0x7f : 0xff >> (size + 1));
        for (size_t k = 1; valid && k < size; ++k) {
            const auto byte = static_cast<unsigned char>(text[i + k]);
            valid = (byte & 0xc0) == 0x80;
            code = code << 6 | (byte & 0x3f);
        }
        const uint32_t smallest = size == 3 ? 0x800 : size == 4 ? 0x10000 : 0;
        if (!valid || code < smallest || code > 0x10ffff || (code >= 0xd800 && code < 0xe000)) {
            throw std::invalid_argument("the text isn't valid UTF-8");
        }
        out += static_cast<char32_t>(code);
        i += size;
    }
    return out;
}

inline void append_utf8(std::string &out, const char32_t c) {
    const auto code = static_cast<uint32_t>(c);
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

inline std::string encode_utf8(const std::u32string_view text) {
    std::string out;
    for (const char32_t c : text) {
        append_utf8(out, c);
    }
    return out;
}

/**
 * @brief The range in a table that contains a character, or nullptr
 */
template <typename Range, size_t N>
const Range *find_range(const Range (&table)[N], const char32_t c) {
    const auto *range = std::ranges::lower_bound(table, static_cast<uint32_t>(c), {}, &Range::last);
    return range != std::end(table) && range->first <= c ? range : nullptr;
}

inline bool is_letter(const char32_t c) { return find_range(LETTERS, c) != nullptr; }
inline bool is_mark(const char32_t c) { return find_range(MARKS, c) != nullptr; }
inline bool is_number(const char32_t c) { return find_range(NUMBERS, c) != nullptr; }

inline bool is_space(const char32_t c) {
    return (c >= 0x9 && c <= 0xd) || c == 0x20 || c == 0x85 || c == 0xa0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200a) || c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f || c == 0x3000;
}

inline int combining_class(const char32_t c) {
    const auto *range = find_range(COMBINING_CLASSES, c);
    return range ? range->value : 0;
}

// A Korean syllable has up to three parts, and its number follows from theirs
namespace korean {
inline constexpr char32_t SYLLABLES = 0xac00;
inline constexpr char32_t FIRST = 0x1100;
inline constexpr char32_t SECOND = 0x1161;
inline constexpr char32_t THIRD = 0x11a7; //< The number 0 means that there is no third part
inline constexpr char32_t NUM_FIRST = 19;
inline constexpr char32_t NUM_SECOND = 21;
inline constexpr char32_t NUM_THIRD = 28;
inline constexpr char32_t NUM_SYLLABLES = NUM_FIRST * NUM_SECOND * NUM_THIRD;
} // namespace korean

/**
 * @brief Add a character to a text, or the ones that it consists of, like e and an accent for é
 */
inline void append_decomposed(std::u32string &out, const char32_t c) {
    using namespace korean;
    if (c >= SYLLABLES && c < SYLLABLES + NUM_SYLLABLES) {
        const char32_t syllable = c - SYLLABLES;
        out += FIRST + syllable / (NUM_SECOND * NUM_THIRD);
        out += SECOND + syllable / NUM_THIRD % NUM_SECOND;
        if (syllable % NUM_THIRD != 0) {
            out += THIRD + syllable % NUM_THIRD;
        }
        return;
    }
    const auto *found = std::ranges::lower_bound(DECOMPOSITIONS, static_cast<uint32_t>(c), {}, &Decomposition::code);
    if (found == std::end(DECOMPOSITIONS) || found->code != c) {
        out += c;
        return;
    }
    append_decomposed(out, found->first);
    if (found->second != 0) {
        append_decomposed(out, found->second);
    }
}

/**
 * @brief The character that two others are together, or 0
 */
inline char32_t compose(const char32_t x, const char32_t y) {
    using namespace korean;
    if (x >= FIRST && x < FIRST + NUM_FIRST && y >= SECOND && y < SECOND + NUM_SECOND) {
        return SYLLABLES + ((x - FIRST) * NUM_SECOND + (y - SECOND)) * NUM_THIRD;
    }
    if (x >= SYLLABLES && x < SYLLABLES + NUM_SYLLABLES && (x - SYLLABLES) % NUM_THIRD == 0 && y > THIRD &&
        y < THIRD + NUM_THIRD) {
        return x + (y - THIRD);
    }
    const auto key = [](const uint64_t x, const uint64_t y) { return x << 32 | y; };
    static const auto pairs = [&key] {
        std::unordered_map<uint64_t, char32_t> out;
        for (const auto &decomposition : DECOMPOSITIONS) {
            if (decomposition.composes) {
                out.emplace(key(decomposition.first, decomposition.second), decomposition.code);
            }
        }
        return out;
    }();
    const auto found = pairs.find(key(x, y));
    return found == pairs.end() ? 0 : found->second;
}

/**
 * @brief The normal form NFC. The same text can be written in several ways, like é as one or as two characters.
 *
 * See https://www.unicode.org/reports/tr15/
 */
inline std::u32string normalize(const std::u32string_view text) {
    if (std::ranges::all_of(text, [](const char32_t c) { return c < 0x300; })) {
        return std::u32string(text); // Accents that are characters of their own start here
    }
    std::u32string parts;
    for (const char32_t c : text) {
        append_decomposed(parts, c);
    }
    // Several accents of the same character have a fixed order
    for (auto begin = parts.begin(); begin != parts.end();) {
        if (combining_class(*begin) == 0) {
            ++begin;
            continue;
        }
        const auto end = std::find_if(begin, parts.end(), [](const char32_t c) { return combining_class(c) == 0; });
        std::stable_sort(begin, end,
                         [](const char32_t x, const char32_t y) { return combining_class(x) < combining_class(y); });
        begin = end;
    }

    std::u32string out;
    size_t start = std::u32string::npos; //< The last character with the class 0, which can get accents
    int last_class = 0;                  //< Of the character before this one, if it stayed on its own
    for (const char32_t c : parts) {
        const int this_class = combining_class(c);
        if (start != std::u32string::npos) {
            const bool is_next = start + 1 == out.size();
            const char32_t together = is_next || last_class < this_class ? compose(out[start], c) : 0;
            if (together != 0) {
                out[start] = together;
                continue;
            }
        }
        if (this_class == 0) {
            start = out.size();
        }
        last_class = this_class;
        out += c;
    }
    return out;
}

} // namespace unicode
