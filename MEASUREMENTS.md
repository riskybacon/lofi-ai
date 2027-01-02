# Measurements

What was measured, and what it led to. The rules that came from it are in `AGENTS.md`, without the numbers. Read this file
before you tune a kernel, or change a rule that chooses one, and add new results here.

The numbers of whole language models are in lofi-llm.

An "Orin" is a Jetson AGX Orin with 64 GB. "A of the time" compares two versions on the same computer: 0.8 means that the
new one takes 0.8 times as long.

## How to measure

- Warm up the GPU first. It runs at a quarter of its clock when it was idle, also after the CPU has prepared the next
  input. Compare only direct neighbors in a measurement, because the clock changes.
- Use random numbers and not zeros, which take a slow path in divisions. Zeros made the kernels for small rows look up to
  1.5 times slower than they are.
- Use the sizes of real models, which are multiples of 64. Random ones hid at first that rows should start at multiples of
  32 bytes on an H100, and led to a worse rule for choosing the kernel.
- Measure products with few rows with many different weights, more than 200 MB. An H100 keeps 50 MB in its cache, and the
  same weights again made a kernel look faster than it is in a model.

## Memory and starting kernels

- The pool of CUDA (`cudaMallocAsync`) takes 1.3 µs for a tensor, and `cudaMalloc` 270 µs or more. Unified memory made a
  kernel almost 3 times slower on an Orin.
- The CPU needs 10 to 20 µs to start a kernel, including the work for the graph. Adding a gradient in another type with one
  kernel, and not two, made a training step with BF16 1.1 times faster.
- In a CUDA graph, a small kernel costs about 1 µs and what it computes. 500 fewer of them made a token of Qwen3 only
  0.5 ms faster, and the next 364 fewer 0.5 ms.
- A loop on the GPU, as a CUDA graph with a condition, took 25 µs in a test. Kernels that start
  kernels (dynamic parallelism) were slower than a graph.

## Kernels in general

- Arrays in slow local memory made the first kernels for rows 3 times slower.
- Several threads for each result (`Team`) made sums over a dimension up to 5 times faster.
- If a row only has a few elements, one thread for each row is faster. The largest of each of a million pairs takes 0.10
  instead of 3.6 ms, and with 32 elements in a row 0.22 instead of 0.32 ms. So far, only `argmax()` does this.
- Reading neighbors with one instruction, like `float4`, was up to 4 times faster.
- Copying 16 bytes as one `uint4` made `gated_matmul()` up to 1.5 times faster.
- `LD` instead of `LDG`, from an array of pointers with an index, made loads up to 2 times slower.
- Moving the barrier of `multiply_with_vector()` behind its three branches made it 8 to 14% slower on an H100, and on an Orin
  about the same: the compiler then started some loads only after it had used the first ones. So the CPU makes sure that a
  block only has rows of one matrix. Three matrices with 41 rows of 4,096 numbers take 3.7 instead of 2.1 µs because of
  this, and sizes like the ones of Qwen as long as before.
- `divide_fast()` made `silu_multiply_to()` 1.35 times faster. Dividing each element by the same root took a third of the
  time that attention needs for a new token without earlier ones.
- `argmax` of the logits had only one block, and took 415 instead of 27 µs.
- A block that computes the norm of a row while its weights are on their way needs less than 1 µs for it. A kernel for it
  took 3.4 µs.
- A row with 4,096 numbers times a matrix took 0.76 of the time on an H100 when more threads shared the sum.
- The first shared formulas for rows made batch norm up to 5 times slower on the CPU.

## Products with tensor cores

- Rows in shared memory that are a multiple of 128 bytes apart made the loads 7 times slower.
- Reading the next tile while the tensor cores work on this one made a matmul up to 2 times faster.
- Every GPU so far has 65,536 registers per core. A block with 128 threads that fill them was up to 1.5 times faster for
  large matrices than one with 512.
- An array in the same object as what the main loop calculates addresses from made large matmuls up to 1.07 times slower.
- Going through the results in squares and not in rows made large matmuls up to 1.1 times faster.
- For the sizes of the GPT, `matmul_bf16()` takes 0.7 to 1.1 of the time of cuBLAS with BF16. For large matrices, cuBLAS is
  1.2 times faster.
- The rule for products in BF16 uses our kernels for sums with up to 512 terms, or 1,024 if there are at least 128 rows. For
  10,000 random sizes, it was 5% slower than the best choice on average, and always using cuBLAS 34%. On an
  A100, cuBLAS was faster for 244 of 250 sizes, so a program measures both, see `prefers_tiled_products()`.
- On an H100, rows that don't start at multiples of 32 bytes made `gated_matmul()` up to 1.5 times slower.
- With `wgmma` and TMA on an H100, matmul with bias and GELU takes 0.63 of the time of cuBLAS and separate kernels, and the
  gated product 0.82 to 0.89, from 33 rows on if it is large. With 240 requests at once, Qwen3-0.6B writes 17,360 instead
  of 16,510 tokens per second. A single text doesn't get faster.
- For the gated product of larger models on an H100, compared with cuBLAS and a kernel for SiLU:

  | Weights | 48 rows | 128 rows | 256 rows | 512 rows | 1,024 rows |
  | --- | --- | --- | --- | --- | --- |
  | 1024 x 6144 | 0.73 | 0.77 | 0.74 | 0.72 | 0.73 |
  | 2048 x 12288 | 0.87 | 0.81 | 0.77 | 0.86 | 0.69 |
  | 2560 x 18432 | 0.87 | 0.86 | 1.01 | 0.89 | 0.75 |
  | 4096 x 24576 (Qwen3.5-9B) | 0.93 | 0.89 | 0.93 | 0.77 | 0.84 |
  | 5120 x 34816 (Qwen3.8-27B) | 1.02 | 1.09 | 1.10 | 0.97 | 0.91 |

- For few rows, enough cores have to read the weights: `multiply_few_rows()` has 8 columns in each block. Our tiles for
  `wgmma` have 32 or more, and for 8 rows, they were slower than cuBLAS and separate kernels in three of
  four products of Qwen3. That `wgmma` always computes 64 rows isn't the reason, because 64 rows took the same time.
  Narrower tiles aren't tested yet.

## Attention and products of Qwen3

- One product for the queries, keys and values took 0.9 of the time of three on an Orin, for up to 64 rows.
- The products with the cache as one matrix, instead of a batch of them, took 1.0 instead of 3.2 ms per token.
- Attention for one token that reads each key and value once was 1.3 to 1.5 times faster than two products and a softmax.
- On an H100, attention for one token of one text took 7.9 instead of 13.1 µs with one block for each core, and not two.

## Convolution

64 images with 32 channels and 26 x 26 pixels, and 64 patterns of 3 x 3, in `float` on an Orin. The times are for the result
and both gradients together.

- With cuDNN, they take 1.5 ms. The first time takes 0.2 s longer, because cuDNN then makes a plan for these extents.
- In PyTorch, a training step of a whole model with cuDNN took 6.6 ms. With copied windows and a matrix product in cuBLAS,
  it took 9.9 ms.
- On the CPU, copied windows and a product with OpenBLAS take 30 ms with 12 threads and 143 ms with one. PyTorch takes 23 and
  181 ms. Images on different threads would be a bit faster (0.8 of the time), but not for the gradient of the weight.
- cuDNN's ways with tensor cores have a relative error of 3e-4, because they round the inputs to TF32. The others are as
  precise as the CPU. Without them (`allow_tf32 = False` in PyTorch), the error is the one of `float`.
- A training step of the model for digits takes 7.4 ms on the GPU, and 118 ms on the CPU with 12 threads. On the CPU, the
  convolutions are the largest part, and the rest is spread over many passes through 2 million numbers.

## Steps

How long everything took before and after a step of the plan. Times on a GPU without another name are from an Orin.

| Step | Result |
| --- | --- |
| A small GPT on the names | Test loss 1.99 on average, `mlp` 2.05 |
| CUDA graphs | A character of Shakespeare: 0.8 instead of 2.3 ms |
| Fused kernels for softmax, layer norm and `Adam` | A training step with Shakespeare: 7.6 instead of 11.9 ms, and on 2 CPU cores 119 instead of 192 ms |
| `exp` with vector instructions | Softmax on the CPU: 0.6 to 0.9 of the time for `float`. It was slower than `std::exp` for `double`. |
| Products in BF16 | A training step with Shakespeare: 7.0 instead of 7.6 ms |
| Weights in BF16 | A character: 0.42 instead of 0.53 ms. With 768 channels, 12 layers and a context of 256: 8.3 instead of 19.9 ms |
| Matmul with bias and GELU as one kernel | The same large GPT: 8.3 instead of 9.5 ms per token |

## Linear attention

- A core only has room for one block of 256 threads if each needs more than 128 registers. The kernel for single tokens
  first needed 168, compiled for an H100. With 127, a token of 32 texts takes 19.8 instead of 21.2 ms on an Orin.
- Linear attention that computes 16 tokens of a prompt at once took 49 instead of 147 µs for 128 tokens on an H100, with 48
  heads. Its first version took 81 µs: the rows of its tiles were a multiple of 128 bytes apart, and it calculated and
  checked the address of each input separately.
- Now one kernel prepares all groups of 16 tokens at the same time, and only what needs the matrix is done for one group
  after the other. Linear attention of one layer on an Orin, in BF16 and without the rest of the model:

  | Tokens | 8 key and 24 value heads | 16 key and 48 value heads |
  | --- | --- | --- |
  | 128 | 141 instead of 225 µs | 272 instead of 428 µs |
  | 512 | 363 instead of 735 µs | 686 instead of 1,488 µs |
  | 4 texts with 128 | 441 instead of 831 µs | 819 instead of 1,607 µs |

  Up to 16 tokens are only one group. They take about as long as before, but these measurements vary by 30 µs.

  On an H100, with 48 heads, 128 tokens take 31 instead of 55 µs, 512 tokens 82 instead of 181 µs, and 4 texts with 128
  tokens 81 instead of 155 µs.
- One kernel adds the result of a layer and normalizes the sum, instead of two. On an Orin, this makes at most 1% of a
  difference, which is about as much as the measurements vary. On an H100, it takes 3.6 µs for 128 tokens, 128 times for each
  step, and makes a token of 8 to 64 texts of Qwen3.8-27B 0.5 to 0.6 ms faster.

## How well models learn

- Weight decay, for the GPT that writes Shakespeare. The validation loss after all steps, for two seeds, on an Orin:

  | Weight decay | Seed 0 | Seed 1 |
  | --- | --- | --- |
  | None | 1.556 | 1.551 |
  | 0.1 for all parameters | 1.553 | 1.548 |
  | 0.1 only for the matrices, like in nanoGPT | 1.546 | 1.541 |
- A limit of 1 for the length of the gradient, for the same GPT with weight decay. The validation loss was 1.534 instead of
  1.546 for seed 0, and 1.543 instead of 1.541 for seed 1. Two runs with the same seed can differ by 0.004, so this doesn't
  show whether it helps. After the first 100 steps, no gradient was much more than twice as long as usual, so there are no
  outliers. `clip_grad_norm()` starts three small kernels for each tensor, and one more if the gradient is too long. A step
  took 9.2 instead of 7.8 ms, and the GPT therefore doesn't use it.
- Dropout, for the same GPT, and for one with 3.2 instead of 0.8 million parameters. This was measured with PyTorch on an
  Orin, before we had dropout. The losses are for a part of the text that it trained on, and for the rest. Two numbers
  are for two seeds.

  | Parameters | Dropout | Training text | Validation |
  | --- | --- | --- | --- |
  | 0.8 million | None | 1.31, 1.32 | 1.531, 1.540 |
  | | 0.1 | 1.41, 1.41 | 1.590, 1.594 |
  | | 0.2 | 1.49 | 1.671 |
  | 3.2 million | None | 0.90 | 1.707, but 1.531 after 3,000 of the 5,000 steps |
  | | 0.2 | 1.27 | 1.503 |

  The small one can't memorize much of the text, so dropout only makes it learn less. The large one memorizes it in the last
  2,000 steps, unless dropout prevents that. Our own training of the large one with a dropout of 0.2 ends with 1.50.
  A step takes about 58 ms on the GPU, with products in BF16. On 12 CPU cores it takes 1.05 s, also without dropout.
- The random numbers for dropout: on the GPU of an Orin, a mask for 2 million elements takes 0.08 ms, and multiplying with it
  0.14 ms. On one core of its CPU, they take 7.7 and 1.5 ms. `randn()` takes about 40 ms for as many numbers.
