/**
 * @file
 * @brief For results that several blocks of threads compute together: each has a part, and the last block that is done
 *        adds them up. A second kernel for that would have to wait for all blocks, and takes a few us more.
 */
#pragma once

#include <lofi/shared/tensor_view.hpp>

/**
 * @brief Whether this block is the last one that calls this for a result. It can then read what the others have
 * written.
 *
 * All threads of all blocks have to call this once, after writing their part.
 *
 * @param finished In GPU memory, with 0 at the start. It is 0 again when all parts are done, for the next kernel.
 * @param num_parts The number of blocks for this result
 */
__device__ inline bool is_last_part(unsigned &finished, const unsigned num_parts) {
    __threadfence(); // The others see what this thread has written before they see the new number
    __syncthreads();
    const int is_last = __syncthreads_or(threadIdx.x == 0 && atomicInc(&finished, num_parts - 1) == num_parts - 1);
    __threadfence(); // This thread sees what they have written
    return is_last != 0;
}
