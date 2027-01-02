/**
 * @brief Random numbers that many threads can make at once
 *
 * std::mt19937 calculates each number from the ones before, so threads would have to wait for each other. Here, a
 * number only depends on a key and on its position. Each thread can therefore start anywhere, and the CPU and the GPU
 * get the same numbers.
 *
 * A std::mt19937 still draws the keys. It is all that a program has to save to get the same numbers again.
 */
#pragma once

#include <array>
#include <cstdint>

namespace lofi {

/**
 * @brief Four random numbers for each counter, from 0 to 2^32 - 1
 *
 * This is Philox4x32-10, which PyTorch also uses on the GPU. In each round, a multiplication mixes the bits of two
 * numbers, and its halves go to other places. See https://www.thesalmons.org/john/random123/papers/random123sc11.pdf
 *
 * @param key Chooses one of 2^64 sequences
 */
constexpr std::array<uint32_t, 4> philox(std::array<uint32_t, 4> counter, const uint64_t key) {
    const auto high = [](const uint64_t x) { return static_cast<uint32_t>(x >> 32); };
    const auto low = [](const uint64_t x) { return static_cast<uint32_t>(x); };
    uint32_t key_0 = low(key);
    uint32_t key_1 = high(key);
    for (int round = 0; round < 10; ++round) {
        const uint64_t a = uint64_t{0xD2511F53} * counter[0];
        const uint64_t b = uint64_t{0xCD9E8D57} * counter[2];
        counter = {high(b) ^ counter[1] ^ key_0, low(b), high(a) ^ counter[3] ^ key_1, low(a)};
        key_0 += 0x9E3779B9;
        key_1 += 0xBB67AE85;
    }
    return counter;
}

/**
 * @brief The random numbers for the elements 4 * i to 4 * i + 3 of an array
 */
constexpr std::array<uint32_t, 4> random_numbers(const uint64_t key, const uint64_t i) {
    return philox({static_cast<uint32_t>(i), static_cast<uint32_t>(i >> 32), 0, 0}, key);
}

// Formulas for one element, which get one of these numbers. See lofi/shared/functions.hpp.

/**
 * @brief 0 for some elements, and the same number for the others
 */
template <typename T>
struct DropoutMask {
    static constexpr const char *name = "dropout_mask";

    uint32_t num_dropped; //< How many of the 2^32 random numbers become 0
    T scale;
    constexpr T operator()(const uint32_t random) const { return random < num_dropped ? T(0) : scale; }
};

} // namespace lofi
