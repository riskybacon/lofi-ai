# Measurements

What was measured, and what it led to. The rules that came from it are in `AGENTS.md`, without the numbers. Read this file
before you tune a kernel, or change a rule that chooses one, and add new results here.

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
| A cache for Qwen3-0.6B | A token: 10.7 ms with a context of 1,024. The products with weights need 7.8 ms of that. |
| Fused kernels between the products | 12 small kernels for each layer instead of 25. A token: 10.7 instead of 11.2 ms, a prompt with 128 tokens: 20 instead of 24 ms |
| Only read the used part of the cache | A token at 700 tokens: 10.3 ms, and in short texts 9.9 ms |
| Our own kernel for one row times a matrix | A token at 1,024 tokens: 9.8 instead of 10.6 ms, and 9.2 ms at 256 |
| Attention for a token as one operation, `argmax` on the whole GPU | A token at 1,024 tokens: 8.3 instead of 9.8 ms |
| Products and attention normalize and rotate their inputs | 176 instead of 261 kernels for a token, and 8.1 instead of 8.3 ms |
| Several texts at once | 64 texts with 1,024 tokens: 1,284 tokens per second together, a single one: 123 |
| Prompts and tokens in one pass | A prompt with 128 tokens: 13.3 instead of 18.4 ms. 120 texts at once: 1,670 instead of 1,200 tokens per second. With 8 new texts per second, half of them get their first token within 27 instead of 90 ms |
| Joined products | A prompt with 128 tokens: 12.4 instead of 13.2 ms, a token of 8 texts: 13.6 instead of 14.1 ms |
| Less work for each text in attention | A token of 64 texts: 48.2 instead of 49.4 ms. 120 texts at once: 1,790 instead of 1,730 tokens per second |
| Fewer kernels for 1 to 16 texts | On an H100, a token of one text: 0.87 instead of 1.10 ms, and of 8 texts: 1.34 instead of 1.56 ms. The same as before with 64 texts, and on an Orin |

## Qwen3.5

- Qwen3.5-0.8B on an Orin: a token takes 9.5 ms with 1,024 tokens and 9.8 ms with 4,096, because linear attention doesn't
  depend on the length of the text. A prompt with 128 tokens takes 16.9 ms, and a token of 32 texts 19.8 ms.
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

  Up to 16 tokens are only one group. They take about as long as before, but these measurements vary by 30 µs. A prompt of
  Qwen3.5-0.8B with 128 tokens takes 15.8 instead of 16.9 ms.

  On an H100, with 48 heads, 128 tokens take 31 instead of 55 µs, 512 tokens 82 instead of 181 µs, and 4 texts with 128
  tokens 81 instead of 155 µs.
- One kernel adds the result of a layer and normalizes the sum, instead of two. On an Orin, this makes at most 1% of a
  difference, which is about as much as the measurements vary. On an H100, it takes 3.6 µs for 128 tokens, 128 times for each
  step, and makes a token of 8 to 64 texts 0.5 to 0.6 ms faster, see below.

## Qwen3.8-27B

On one H100 (80 GB, HBM3) in BF16, on 2026-12-30. vLLM 0.36.0 ran on the same GPU in the same session, with only the text
part of the model and without its cache for prompts.

- **The same results:** compared with Hugging Face in BF16, 299 of 300 written tokens are the same. The relative error of
  the layers is up to 0.016, and of the logits up to 0.009.

| | First version | Now | vLLM |
| --- | --- | --- | --- |
| A prompt with 128 tokens | 32.9 ms | 28.1 ms | 25.8 ms |
| A token of one text with 1,024 tokens | 19.31 ms | 19.31 ms | 19.99 ms |
| The same with 4,096 tokens | 19.46 ms | 19.45 ms | 20.07 ms |
| A token of 8 texts | 21.82 ms | 21.76 ms | 21.15 ms |
| A token of 32 texts | 26.30 ms | 25.49 ms | 24.72 ms |
| A token of 64 texts | 32.61 ms | 30.86 ms | 30.11 ms |
| 96 requests at once, at most 32 running | 783 tokens/s | 832 tokens/s | 877 tokens/s |
| 4 new requests per second: median time to the first token | 52 ms | 47 ms | 63 ms |
| The same: 99% of the times between two tokens are below | 87 ms | 60 ms | 35 ms |

- "Now" is before the rule that uses cuBLAS for the gated product, except for the requests. By the profile, that rule
  should make the prompt about 1 ms faster, but this isn't measured.
- For one text, the matrix products with weights take 18.1 of 19.4 ms. They read 54 GB for each token, so this is close to
  the limit of the memory.
- For 32 texts in the first version, products took 19.5 of 26.4 ms, linear attention 4.2 ms and normal attention 1.2 ms. The
  products take as long as in vLLM. What is left are small kernels: vLLM adds and normalizes in one.
- For 128 tokens of a prompt, linear attention takes 49 µs for each layer, and 17 µs in vLLM. Most of the rest is preparing
  the queries, keys and values: 3,600 of 8,100 clock cycles for each 16 tokens, on an Orin.

After linear attention got a kernel that prepares all groups, and one kernel adds and normalizes, all three ran on another
H100 on the same day. This GPU was about 2% faster, so don't compare these numbers with the table above:

| | Before | After | vLLM |
| --- | --- | --- | --- |
| A prompt with 128 tokens | 26.4 ms | 24.4 ms | 24.8 ms |
| A token of one text with 1,024 tokens | 18.92 ms | 18.92 ms | 19.02 ms |
| The same with 4,096 tokens | 19.06 ms | 19.06 ms | 19.10 ms |
| A token of 8 texts | 20.87 ms | 20.41 ms | 20.23 ms |
| A token of 32 texts | 24.59 ms | 24.13 ms | 23.79 ms |
| A token of 64 texts | 29.81 ms | 29.17 ms | 29.06 ms |
| 96 requests at once, at most 32 running | 860 tokens/s | 888 tokens/s | 908 tokens/s |
| 4 new requests per second: median time to the first token | 45 ms | 40 ms | 60 ms |
| The same: 99% of the times between two tokens are below | 60 ms | 54 ms | 32 ms |

- "Before" has the rule that uses cuBLAS for the gated product. The requests ran once, everything else twice, except for vLLM.
- Of the 24.6 ms for a prompt with 128 tokens in a profile, the GPU is idle for 1.5 ms. The two kernels of linear attention
  take 1.1 ms, and the products of the gates, which are kernels of their own next to cuBLAS, 1.0 ms.

### Breaks between tokens while new prompts come in

A third H100 on the same day, with at most 32 texts, and with at most 1,024 or 256 tokens of prompts in a step. Two runs,
except where it says one. "99%" means that this part of the times is below:

| | 1,024 | 256 | vLLM |
| --- | --- | --- | --- |
| 4 new requests per second: between two tokens, 99% | 55 ms | 34 ms | 38 to 40 ms |
| The same: longest step while texts wait | 71 to 73 ms | 40 ms | 83 to 86 ms |
| The same: median time to the first token | 40 to 42 ms | 41 to 42 ms | 61 ms |
| The same: time to the first token, 99% | 81 to 84 ms | 113 to 121 ms | 104 to 120 ms |
| 96 requests at once: between two tokens, 99% | 72 ms (one run) | 38 ms | 66 ms |
| 96 requests at once: tokens per second | 885 | 890 | 903 to 905 |

- So 256 is the default. A limit of 512 didn't help, in one run. With Qwen3.5-0.8B on an Orin and one run each, 256 made the
  99% between two tokens 38 instead of 65 ms for 96 requests at once. It didn't help with 4 per second, where 99% of the
  first tokens took up to 100 instead of 60 ms.
- vLLM 0.36.0 reads whole prompts in one step here, because its limit is 16,384 tokens. It starts the next step before it
  hands out the tokens of the last one, on the same thread. So the token before a prompt comes late, and the one after it
  early. To compare, add both: 80 ms with vLLM and 86 ms with ours for more than 400 tokens, and 57 and 60 ms for 256 to 400.
