"""Creates unicode_tables.hpp, for the tokenizer of Qwen3, from the files of the Unicode Consortium

    python3 examples/make_unicode_tables.py > examples/unicode_tables.hpp

The tokenizers library of Hugging Face (0.23) finds letters, marks and numbers with version 16, but normalizes with version 9.
With other versions, characters that were added later would get other tokens.
"""
import urllib.request

VERSION = "16.0.0"
NORMALIZATION_VERSION = "9.0.0"


def read(name, version):
    with urllib.request.urlopen(f"https://www.unicode.org/Public/{version}/ucd/{name}") as file:
        for line in file.read().decode().splitlines():
            line = line.split("#")[0].strip()
            if line:
                yield [field.strip() for field in line.split(";")]


def ranges(values):
    """(first, last, value) for neighbors with the same value"""
    out = []
    for code, value in sorted(values.items()):
        if out and out[-1][1] == code - 1 and out[-1][2] == value:
            out[-1][1] = code
        else:
            out.append([code, code, value])
    return out


def print_table(comment, declaration, rows):
    print(f"\n/**\n * @brief {comment}\n */\ninline constexpr {declaration}[] = {{")
    line = "   "
    for row in rows:
        entry = " {" + ", ".join(hex(x) if x > 9 else str(x) for x in row) + "},"
        if len(line) + len(entry) > 119:
            print(line)
            line = "   "
        line += entry
    print(line + "\n};")


letters, marks, numbers, classes, decompositions = {}, {}, {}, {}, {}
first = None
for fields in read("UnicodeData.txt", VERSION):
    code = int(fields[0], 16)
    if fields[1].endswith("First>"):  # A large range has only two lines
        first = code
        continue
    for c in range(code if first is None else first, code + 1):
        if fields[2][0] == "L":
            letters[c] = 0
        elif fields[2][0] == "M":
            marks[c] = 0
        elif fields[2][0] == "N":
            numbers[c] = 0
    first = None
for fields in read("UnicodeData.txt", NORMALIZATION_VERSION):
    code = int(fields[0], 16)
    if fields[3] != "0":
        classes[code] = int(fields[3])
    if fields[5] and not fields[5].startswith("<"):
        decompositions[code] = [int(c, 16) for c in fields[5].split()]
excluded = {int(fields[0], 16) for fields in read("CompositionExclusions.txt", NORMALIZATION_VERSION)}

print(f"""/**
 * @brief Properties of characters, for the tokenizer of Qwen3
 *
 * Created by make_unicode_tables.py from the Unicode Character Database, so don't change it here.
 * Letters, marks and numbers are from version {VERSION}, and what normalization needs from version {NORMALIZATION_VERSION}.
 * Copyright 1991-2024 Unicode, Inc., see https://www.unicode.org/license.txt
 */
#pragma once

#include <cstdint>

// clang-format off
namespace unicode {{

struct Range {{
    uint32_t first;
    uint32_t last;
}};

struct CombiningClass {{
    uint32_t first;
    uint32_t last;
    uint8_t value;
}};

/**
 * @brief A character that is the same as one or two others. If there is only one, second is 0.
 */
struct Decomposition {{
    uint32_t code;
    uint32_t first;
    uint32_t second;
    bool composes; //< Whether normalization also replaces the two by this one
}};""")
print_table("Letters, the general category L", "Range LETTERS", [r[:2] for r in ranges(letters)])
print_table("Marks like accents, the general category M", "Range MARKS", [r[:2] for r in ranges(marks)])
print_table("Numbers, the general category N", "Range NUMBERS", [r[:2] for r in ranges(numbers)])
print_table("The order of characters that change the one before them. All others have the class 0.",
            "CombiningClass COMBINING_CLASSES", ranges(classes))
print_table("Canonical decompositions, sorted by the character. The ones of Korean syllables are calculated.", "Decomposition DECOMPOSITIONS",
            [(code, x[0], x[1] if len(x) > 1 else 0,
              int(len(x) > 1 and code not in excluded and code not in classes and x[0] not in classes))
             for code, x in sorted(decompositions.items())])
print("\n} // namespace unicode\n// clang-format on")
