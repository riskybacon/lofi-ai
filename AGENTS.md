# lofi-ai

A C++23 machine learning library that I write to learn how frameworks work. It should
read like [micrograd](https://github.com/karpathy/micrograd), behave like PyTorch, and later run on
CUDA. A `Tensor` has up to five dimensions.

`README.md` describes the project. `PYTORCH.md` lists every difference from PyTorch.

If there is a file `LOCAL.md`, read it first. It describes the computers that you can use for tests,
and isn't committed, because this repository is public.

## How we work

- Work in small steps. Each step is one commit that builds, passes all tests and is formatted.
- Each review gets its own branch. I review it, and then you squash-merge it into `main`.
- **Never merge into `main` or push to it unless I say so for that branch.**
- A branch in review may be rewritten to keep it easy to read. Fix a mistake in the commit that made
  it, with `git commit --fixup` and `git rebase --autosquash`, and not in a new commit at the end.
  Push with `--force-with-lease`.
- Don't change or delete branches that you didn't create. `gpu` is my old CUDA attempt.
- Discuss a change to one of the design decisions below with me before you write it.
- Say what you measured and what you only assume.
- `CLAUDE.md` only imports this file, for Claude Code. Change the rules here.

## Build and test

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++-14 \
  -DOpenBLAS_DIR=/usr/lib/$(uname -m)-linux-gnu/openblas-openmp/cmake/openblas
cmake --build build -j
ctest --test-dir build -LE pytorch --output-on-failure  # Before every commit
ctest --test-dir build -L pytorch --output-on-failure   # Before every push, needs torch and numpy
```

- On an Arm computer with Linux, like a Jetson Orin, `pixi.toml` adds what Ubuntu 24.04 doesn't have:
  an `nvcc` with C++23, cuBLAS, PyTorch with CUDA and numpy. Start each command with `pixi run`. The compiler, OpenBLAS, CMake and clang-format still
  come from Ubuntu: `sudo apt install g++-14 cmake libopenblas-openmp-dev clang-format`.
- If you call this `nvcc` yourself for code that runs on an Orin, add `-arch=sm_87`. Without it, the
  driver of JetPack 7.2 can't start the kernel, and only `cudaGetLastError()` tells you.
- Needs g++ 14 or newer, and `libopenblas-openmp-dev` on Ubuntu. The default OpenBLAS of Ubuntu has
  its own threads, which compete with OpenMP and can make training several times slower.
- The `format` test fails if clang-format would change a file. To fix it, run `clang-format -i` on
  the `.hpp` and `.cpp` files that you changed.
- To check each commit of a branch, starting after `BASE`:
  `git rebase --exec 'cmake --build build -j && ctest --test-dir build -LE pytorch' BASE`
- `ctest --test-dir build -L qwen` compares Qwen3 with the version of Hugging Face. It needs the model and the outputs of
  that version, in a folder that `-DQWEN_ORACLE=...` gives to CMake, and is skipped without it. `test/qwen/compare_qwen.cpp`
  says what is in it.
- For memory errors, compile one test with sanitizers:

  ```bash
  g++-14 -std=c++23 -O1 -g -fsanitize=address,undefined -fopenmp -I. \
    -I/usr/include/$(uname -m)-linux-gnu/openblas-openmp \
    test/test_tensor_gradients.cpp -lopenblas -o /tmp/test && /tmp/test
  ```

  Code that reads large JSON files is then more than 100 times slower. `ASAN_OPTIONS=detect_stack_use_after_return=0`
  disables the one check that causes this.

- `compile_kernels` compiles code of `lofi/shared` for the GPU, and `compare_overhead` checks that tiles
  need about as few instructions as code by hand. They are disabled without `nvcc` 13.3, or if the compiler
  isn't g++ 14 or newer, because `nvcc` only supports C++23 with those. They need no GPU:
  `pip install "cuda-toolkit[nvcc,cudart,cccl]"` is enough, with `-DNVCC=...` for its path.
- `build/benchmark/training_step` measures a training step of `mlp` and its parts, and
  `build/benchmark/tiled_matmul` the speed of tiles, code by hand and OpenBLAS.
- `build/benchmark/row_operations` measures softmax, `standardize` and `Adam` on the CPU, along rows, columns and
  views. Run it before and after a change to their formulas or to `compute_rows()`.
- `build/benchmark/qwen_tokens` measures how fast Qwen3 reads a prompt and writes tokens on the GPU. It needs the folder
  of the model. With `8 64` after it, it also writes 8 and then 64 texts at once.
- `build/benchmark/qwen_requests` measures Qwen3 while texts of different lengths come and go, like in a server. It needs the
  folder of the model, and a file that says when each text comes and how long it is.
- `build/benchmark/tensor_cores` compares our `matmul_bf16()` on the GPU with cuBLAS, and `build/benchmark/matmul_tiles`
  compares tiles of different shapes for it. Run the second one on a new GPU, to choose the shapes for it.
- `build/examples/mlp` and `mlp_bn` train on names. The last loss that they print is the test loss,
  2.056 and 2.070. Changes to the code must not make it worse. It depends on the random numbers: with
  other seeds, both get between 2.03 and 2.07, and 2.05 on average. If a change draws other random
  numbers, compare the averages of several seeds.
- `build/examples/names_gpt` also trains on names. Its test loss is 1.983, and 1.99 on average over five
  seeds. The arguments `6000 1` set the number of steps and the seed.
- `build/examples/gpt` trains on a text file, see `README.md`. With Shakespeare, the validation loss
  after all steps is about 1.56.
- `gpt_on_gpu` and `names_gpt_on_gpu` do the same on the GPU, with the same start values and batches. Because
  of rounding errors, the losses are only about the same. Two runs on the GPU also differ a
  little: threads add up the gradient of the token embeddings in a random order.
- `gpt_on_gpu_bf16` and `names_gpt_on_gpu_bf16` multiply matrices in BF16. In training, the weights and everything
  else stay `float`. To write text, they copy the weights to BF16. The losses are about the same again.

## Where things are

| File | Contents |
| --- | --- |
| `lofi/shared/` | Code that runs on the CPU and in CUDA kernels |
| `lofi/shared/functions.hpp` | Formulas for one element, for operations that run as one loop or one kernel |
| `lofi/shared/row_functions.hpp` | Formulas for a row, like softmax, that need a sum over it |
| `lofi/simd.hpp` | `Simd`: several numbers that the CPU computes at once, for formulas of rows. `fast_exp()` for them. |
| `lofi/shared/tensor_view.hpp` | `TensorView`: what a kernel gets instead of a `Tensor` |
| `lofi/shared/tiles/` | `Layout`: extents, strides and offset, with views and broadcasting. `Tiles`: parts of an array for fast loops and kernels. Without any data. Will become `lofi-tiles`. |
| `lofi/layout.hpp` | The same layouts on the CPU: `or_throw()` makes exceptions from their errors. Printing. |
| `lofi/device.hpp` | `Device`, and how to get memory on it |
| `lofi/loops.hpp` | All loops over elements. New operations should use these. |
| `lofi/blas.hpp` | `matmul` with BLAS, and which layouts BLAS can read. The plan for both devices, and the calls on the CPU. |
| `lofi/graph.hpp` | The order for `backward()`, and `no_grad` |
| `lofi/node.hpp` | `Buffer` (values or gradients, shared by views) and `Node` |
| `lofi/tensor.hpp` | `Tensor` and its operations |
| `lofi/fused.hpp` | Several operations of a model as one kernel, without gradients |
| `lofi/optim.hpp` | `Adam` |
| `lofi/nn.hpp` | `Module`, `Sequential` and the layers |
| `lofi/cuda.hpp` | What `Device::CUDA` needs: memory, copies, how to start kernels, and calls of cuBLAS |
| `lofi/cuda_graph.hpp` | `CudaGraph`: records the kernels of a function, to start all of them at once |
| `lofi/cuda/kernels.cu` | The kernels, except the ones for products of large matrices |
| `lofi/cuda/matmul.cu` | The kernels for those, with tensor cores |
| `lofi/cuda/matmul_hopper.cu` | Some of them again for an H100, whose tensor cores have other instructions. `nvcc` compiles only these three files. |
| `lofi/cuda/tile_math.hpp` | Math with whole tiles: reads the inputs of a product ahead, adds it up and writes it. The kernels in `matmul.cu` only say what happens to the tiles. |
| `lofi/cuda/warpgroup_math.hpp` | The same for an H100: `wgmma` for the products, and hardware (TMA) that loads tiles without the threads |
| `lofi/cuda/tensor_core.hpp` | The instructions of tensor cores, for both |
| `lofi/cuda/parts.hpp` | For a result that several blocks compute together: finds the last block, which adds up the parts |
| `lofi/graphviz.hpp` | Draws the graph of a tensor |
| `lofi/json.hpp`, `lofi/safetensors.hpp` | Read the files of a model from Hugging Face |
| `examples/gpt.hpp`, `examples/gpt.cpp` | A GPT that only uses `Tensor`, and a program that trains it on a text |
| `examples/names.hpp` | The names, and the training of `mlp` and `mlp_bn`, which make up new ones |
| `examples/names_gpt.cpp` | A small GPT that does the same |
| `examples/qwen.hpp` | Qwen3, a language model whose weights come from Hugging Face |
| `examples/qwen_generator.hpp` | Continues several texts at once with Qwen3. It remembers the keys and values, and uses a `CudaGraph` on the GPU. |
| `examples/qwen_tokenizer.hpp`, `examples/unicode.hpp` | Divides a text into the tokens of Qwen3 |
| `examples/unicode_tables.hpp` | Kinds of characters. Created by `examples/make_unicode_tables.py`, so don't change it by hand. |
| `examples/qwen.cpp` | A program that continues a text with Qwen3 |
| `examples/predictor.hpp` | Predicts the next token for both GPTs, with a `CudaGraph` on the GPU |
| `examples/device.hpp` | The device of a program, and the type for its matrix products. CMake compiles the GPTs again for the GPU, with `float` and with BF16. |
| `test/shared/` | Checks that `lofi/shared` can be used in CUDA kernels |
| `test/test_cuda.cpp` | Tensors on the GPU. Only built if there are an `nvcc` with C++23 and cuBLAS. |
| `test/test_tensor_gradients.cpp` | The gradient of every operation, compared with a numerical one |
| `test/pytorch/compare_random_programs.py` | Random programs, compared with PyTorch |
| `test/pytorch/compare_training.py` | The training of a small GPT, compared with PyTorch |
| `test/qwen/compare_qwen.cpp` | Each layer of Qwen3, and the text that it writes, compared with Hugging Face |
| `test/qwen/compare_tokenizer.cpp` | The tokens of many texts, with every Unicode character, compared with Hugging Face |

## Design decisions

- **PyTorch is the reference.** If something behaves differently, it is either a bug or a line in
  `PYTORCH.md`. Check what PyTorch really does by running it.
- **Nothing copies elements silently.** `slice`, `view`, `transpose`, `broadcast` and so on only
  change the layout. If a `view` or a `matmul` would need a copy, it is an error, and the user calls
  `copy()`.
- **`lofi/shared/` works on the CPU and the GPU.** Its functions are `constexpr`, and don't throw or
  allocate, because kernels can't. A function that can fail returns a `Result`, which is a value or a
  `LayoutError`. The rest of the library calls `or_throw()`, so that users get exceptions like in
  PyTorch. `lofi/shared/tiles/` uses nothing outside of its folder, so that it can move to its own
  repository, `lofi-tiles`.
- **Tiles cost almost nothing.** Loops and kernels that have to be fast use `Tiles`, whose shape and number
  of dimensions are known at compile time. A `Layout` is for the code around them.
- **Views share their gradient** with the tensor that they are a view of, so they need no backward
  function. `grad()` of a view is an error, unless `retain_grad()` gave it a gradient of its own.
- **Nodes have no element type.** A graph can contain several types, for example weights in `float` and
  math with 16 bits. `Buffer` is memory that knows how to free itself, but not what is in it. Only
  `Tensor<T, D>` knows that. `to()` converts, and nothing else mixes types, with two exceptions: `matmul` of matrices
  in BF16 gives a result in `float`. Tensor cores add up like that anyway, and nothing is rounded again. And the
  operations in `lofi/fused.hpp` can round their result, if the caller names its type, like `masked_softmax_to<To>()`.
- **Fused operations are only for predictions.** The ones in `lofi/fused.hpp` have no gradients, so they throw outside of
  `no_grad`. On the CPU, they are the same as the separate operations. A training that needs them has to add the
  gradients first.
- **Backward functions capture no nodes.** `record()` passes the result and the inputs to them by
  name. A captured result would own itself and never be freed.
- **Gradients are formulas with tensors**, like in micrograd. This creates temporary tensors, which
  is slower for some operations. Readable code is worth that here. If a measurement shows that they
  cost a lot, give the whole formula a name in `lofi/shared/functions.hpp`, like `GeluGradient`. It then
  runs as one loop on the CPU, and can be one kernel on the GPU.
- **Values only change in place inside of `no_grad`.** Each change increases a version number, and
  `backward()` throws if values that it needs were changed. It can't notice changes made with `at()`
  or an iterator.
- **`sum`, `mean` and `max` remove the dimension**, unless `KeepDim::True` is given.
- **An index is never out of range.** Layouts are checked when they are created, and indexes from
  outside before they are used. Extents that are so large that a number would overflow are an error.
- **Layers have no virtual functions.** A `Module` lists its parts in `members()`, and `parameters()`,
  `train()` and `eval()` use that list. Layers can therefore have any inputs and element types.
- **The element type and the device are known at compile time**, as in `Tensor<T, Device::CUDA>`. The
  default is `Device::CPU`. Mixing devices, or reading elements of a GPU tensor with `at()` or an
  iterator, doesn't compile. `item()` waits for the GPU and copies one value. A model on another
  device has another type, so it is a new model that gets a copy of the parameters.
- **`nvcc` only compiles kernels.** They are in the `.cu` files of `lofi/cuda/`, which only include that folder and
  `lofi/shared/`. g++ compiles everything else, and starts the kernels by name with the CUDA runtime
  API (`cudaLibraryLoadFromFile()`, `cudaLibraryGetKernel()`, `cudaLaunchKernel()`). A kernel therefore has to
  exist for each formula and element type that is used on the GPU. `kernel_operations` has all of them, so
  using another one doesn't compile. The first kernel that starts loads all of them, and throws if one
  is missing. Everything else of the library is still in headers, but doesn't have to be.
- **An H100 has kernels of its own**, compiled for `sm_90a`, which no other GPU can run. CMake adds them if it finds an
  H100, or with `-DLOFI_GPU=sm_90`, and defines `LOFI_HOPPER_KERNELS`. The CPU describes each matrix for the hardware that
  loads it, with one function of the driver, see `describe_matrix()`. If it can't load a matrix, the other kernels do the
  work. So far, only fused products have such a kernel, because cuBLAS is faster for a product alone.
- **Kernels get layouts as arguments.** This was as fast as reading them from GPU memory, or faster,
  unless a CUDA graph is replayed with other layouts.
- **GPU tensors are in device memory** from the pool of CUDA (`cudaMallocAsync`). The graph creates
  many temporary tensors, and this takes 1.3 µs instead of 270 µs or more with `cudaMalloc`. Unified
  memory made a kernel almost 3 times slower on the Orin. Pinned memory is for what the CPU and the GPU exchange, like tokens and predictions. Tensors on the
  CPU and the GPU never share memory, because one could change it while the other reads it.
- **A change for the GPU must not make the CPU slower.** Measure both, also with other sizes and layouts than the
  ones in the examples. The first shared formulas for rows made batch norm up to 5 times slower on the CPU.
- **One thread by default.** Only add threads where a measurement shows that they help.

## Adding an operation

An operation is its value, and a formula for the gradient of each input:

```cpp
friend Tensor operator*(const Tensor &x, const Tensor &y) {
    return record(
        "*", elementwise(lofi::Multiply{}, x, y),
        [](auto out, auto x, auto y) {
            x.add_grad(out.grad() * y.data());
            y.add_grad(out.grad() * x.data());
        },
        x, y);
}
```

- `add_grad()` also handles inputs that were broadcast.
- Combine existing operations if that is fast enough. They already have gradients. If it isn't, see
  `gelu()` for an operation with named formulas.
- An element-wise formula needs a name in `lofi/shared/functions.hpp`. For the GPU, add it to `KERNELS` in
  `lofi/cuda/kernels.cu`, to `kernel_operations` in `lofi/cuda.hpp` and to `test/test_cuda.cpp`.
- A formula that needs a sum or a maximum over a row, like softmax, is in `lofi/shared/row_functions.hpp`. The
  same code runs as a loop on the CPU, and with several threads for each row on the GPU. Along columns, the CPU
  computes 16 of them at once: a number in the formula is then a `Simd`.
- In a kernel, don't use arrays with an index that is only known at run time. They end up in slow local
  memory. This made the first version of these kernels 3 times slower.
- In a CUDA graph, small kernels cost little, about 1 µs and what they compute: 500 fewer of them made a token of Qwen3
  only 0.5 ms faster, and the next 364 fewer 0.5 ms. Measure the parts before fusing. Without a graph, the CPU limits how
  many can start, see below.
- A kernel with only a few hundred threads leaves most of the GPU idle. If there are few results, like in a sum
  over a dimension, let several threads share each one, see `Team` in `lofi/cuda/kernels.cu`. This made sums up
  to 5 times faster.
- Rows in shared memory must not be a multiple of 128 bytes apart if tensor cores load them, because they then
  start in the same bank. Give the `TileBuffer` a padding. This made the loads 7 times faster.
- Read neighbors in GPU memory with one instruction, like `float4`, if their address allows it. This was up to 4
  times faster.
- Start all loads from GPU memory before using the first result, because a thread waits at the first use. Reading
  the next tile while the tensor cores work on this one, see `TileCopy` in `lofi/cuda/tile_math.hpp`, made a matmul up
  to 2 times faster. If a kernel is slow, look at the generated code with `cuobjdump -sass`.
- Registers decide how many threads a matmul with tensor cores should have: every GPU so far has 65,536 of them per
  core. A block with 128 threads that fill them was up to 1.5 times faster for large matrices than one with 512.
- In a kernel, don't put an array and what the main loop calculates addresses from into the same object. The compiler then
  calculates them again in each step. This made large matmuls up to 1.07 times slower, see `for_each_tile()`.
- Go through tiles with `tiles.along<1>(row)`, and not with an index. An index calculates each address again with 64-bit
  multiplications, and the iterator only adds.
- Don't take loaded numbers apart before they are needed, because that also waits for them. Count the instructions of
  the main loop: calculating addresses and masks took longer than the tensor cores.
- Blocks that run at the same time should read the same tiles, see `matmul()` in `lofi/cuda/matmul.cu`. Going through the
  results in squares and not in rows made large matmuls up to 1.1 times faster.
- If several products have the same input, join their weights, and use slices of the result. One product for the queries,
  keys and values of Qwen3 took 0.9 of the time of three on an Orin, for up to 64 rows.
- Divide once, and then multiply with the reciprocal. A division in a kernel is a call of a slow function. Dividing each
  element by the same root took a third of the time that attention needs for a new token without earlier ones.
- On an H100, start rows at multiples of 32 bytes. The hardware that loads tiles reads that much at once, and other rows
  made `gated_matmul()` up to 1.5 times slower. Measure with the sizes of real models, which are multiples of 64. Random
  ones hid this at first, and led to a worse rule for choosing the kernel.
- With few rows, a product takes about as long as reading its weights from GPU memory. Read them straight into registers,
  and not into tiles in shared memory, and compute what comes before and after the product meanwhile, see
  `multiply_few_rows()`. Enough cores have to read: this kernel has 8 columns in each block. Our tiles for `wgmma` have 32
  or more, and were slower for 8 rows than cuBLAS and separate kernels in three of four products of Qwen3. That
  `wgmma` always computes 64 rows isn't the reason, because 64 rows took the same time. Narrower tiles aren't tested yet.
- Measure products with few rows with many different weights, more than 200 MB. An H100 keeps 50 MB in its cache, and the
  same weights again made a kernel look faster than it is in a model.
- Look for `FCHK` in the generated code: it is the check before a division, and most jumps in the main loops came from it. If
  the divisor is different for each element and the last digit doesn't matter, use `divide_fast()`. This made
  `silu_multiply_to()` 1.35 times faster.
- Unroll short loops that read shared memory, with a number of steps that the compiler knows. A thread then asks for all
  numbers before it waits for the first one. Look at what a kernel needs for empty inputs, too: attention for short texts
  spent most of its time on that.
- Copy 16 bytes as one `uint4`. If four numbers are read and then put together, the compiler can split the write again.
  Eight BF16 numbers also have to be put together first. This made `gated_matmul()` up to 1.5 times faster.
- Warm up the GPU before each measurement. It runs at a quarter of its clock when it was idle, also after the CPU has
  prepared the next input.
- A batch of matrices only needs one kernel if its layout allows it. If several matrices are multiplied with the same one,
  make them rows of one matrix. The products with the cache of Qwen3 then took 1.0 instead of 3.2 ms per token.
- A single row times a matrix, like for the next token of a text, only has to be read fast. One warp for each result, with
  four loads of 16 bytes at once in each thread, was better than tensor cores and cuBLAS, see `dot_product()`. Several
  products with the same row are faster in one kernel, because the GPU isn't busy at the end of each one.
- A thread that needs more numbers than it can load at once waits several times, one after the other. If the GPU has room
  for more threads, let them share the sum. On an H100, a row with 4,096 numbers times a matrix then took 0.76 of the
  time.
- Give a kernel each pointer as an argument of its own, or in a struct, but not in an array with an index that is only
  known at run time. The compiler then uses `LD` instead of `LDG`, which made loads up to 2 times slower.
- `__shfl_sync()` waits for all threads in its mask. If some of them have left the loop already, the kernel never ends,
  and only stopping the program helps. If a part of a warp works on its own, give it a mask of its own, see
  `sum_of_lanes()`.
- Look at the number of blocks in a profile: `nsys profile --trace=cuda --cuda-graph-trace=node`. A kernel with one block
  uses one core. `argmax` of the logits had only one, and took 415 instead of 27 us.
- A block can compute a small input itself, like the norm of a row, while its first weights are on their way. This took
  less than 1 us, and a kernel for it 3.4 us. Ask for the small things first, because they would wait behind the
  weights, see `with_row()`.
- Measure kernels with random numbers and not with zeros, which take a slow path in divisions. Zeros made the kernels for
  small rows look up to 1.5 times slower than they are.
- Don't write intermediate results that only the next kernel needs. Attention for one token reads each key and value once
  and keeps the scores in registers, see `attention_parts()`. This was 1.3 to 1.5 times faster than two products and
  a softmax. A kernel can read numbers that change, like a position, from GPU memory. A graph then works for all of them.
- If several blocks share a result, let the last one that is done add up the parts, and not a second kernel, see
  `is_last_part()`. More blocks aren't always better, because there are more parts to add up. On an H100, attention for
  one token of one text took 7.9 instead of 13.1 us, with one block for each core and not two.
- Count the kernels. The CPU needs 10 to 20 µs for each one, including the work for the graph, so a training step with many small ones is limited by
  the CPU. Adding a gradient in another type with one kernel, and not two, made a step with BF16 1.1 times faster.
- `LOFI_MATMUL=tiles` or `LOFI_MATMUL=cublas` chooses between our matmul in BF16 and cuBLAS. Without it, each program measures
  which one is faster on its GPU. Compare only direct neighbors in such a measurement, because the clock of the GPU changes.
- Don't write numbers of one GPU into the code, like its cores. Ask CUDA for them, see `max_active_blocks()`. Shapes of
  tiles have to be known when the kernels are compiled, so compile several and choose one when the program runs.
- Test the values in `test/test_tensor.cpp` and the gradients with `check_gradient()` in
  `test/test_tensor_gradients.cpp`, also on views. `view_of()` runs a check with shared and with
  separate gradients.
- Add it to `test/pytorch/compare_random_programs.py` and `run_programs.cpp`, which compare random
  programs with PyTorch. Run a few seeds with 10,000 programs. A difference is a bug, or a line in
  `PYTORCH.md` that explains it.

## Plan

CPU first, then CUDA. Update this list when a step is done.

- [x] Correct tests and gradients of `Matrix`, safe layouts
- [x] `tensor-graph`: graph, views and element-wise math for `Tensor`
- [x] `tensor-ops`: sums, indexing, `matmul`, softmax, cross entropy, batch norm, threads, benchmark
- [x] `gpt`: layer norm, attention, Adam, and a GPT that writes Shakespeare
- [x] `gelu`: `erf`, and the exact GELU, which is faster
- [x] `layout`: layouts and tiles that work on the CPU and the GPU, and a tiled matmul
- [x] `fused`: GELU, and matmul with an addition, as one operation each
- [x] Switch: everything uses `Tensor`, and `Matrix` is gone
- [x] Train a small GPT on the names. Its test loss is 1.99 on average, and the one of `mlp` is 2.05.
- [x] `Node` doesn't depend on the element type or the device, so that a graph can contain several of
      them. Conversions like `x.to<std::bfloat16_t>()`. Only on the CPU, and all losses stay the same.
- [x] Devices: the pool, and copies like `x.to<Device::CUDA>()`, whose gradient is the copy back.
      `Elements` gets the device in its type, like `Vector` in the `gpu` branch, so that a loop on the CPU
      can't use GPU memory. CUDA errors become exceptions with the file and the line.
- [x] Kernels for element-wise operations: one template for all formulas
- [x] Kernels for indexing, `max` and `sum`
- [x] `matmul` on the GPU with cuBLAS
- [x] `matmul` on the GPU with tiles, on tensor cores: `matmul_bf16()` reads BF16, or rounds `float` to it while it copies
      tiles to shared memory. For the sizes of the GPT, it takes 0.7 to 1.1 of the time of cuBLAS with BF16. For large
      matrices, cuBLAS is 1.2 times faster.
- [x] `matmul` of tensors in BF16, with gradients. It uses our kernels for sums with up to 512 terms, or 1,024 if there are
      at least 128 rows, and cuBLAS for longer ones. For 10,000 random sizes, this was 5% slower than the best choice on
      average, and always using cuBLAS 34%. On an A100, cuBLAS was faster for 244 of 250 sizes, so a program measures
      both when it uses them for the first time, see `prefers_tiled_products()`.
- [x] Fuse it with what comes after it, like adding the bias and GELU. This is why we have our own `matmul`: cuBLAS
      can't do that. On an Orin, writing text with 768 channels, 12 layers and a context of 256 takes 8.3 instead of 9.5 ms
      per token. Training doesn't use it, because it has no gradients.
- [x] The fused products for an H100 with `wgmma` and TMA, see `lofi/cuda/warpgroup_math.hpp`. For sizes like in models, matmul
      with bias and GELU takes 0.63 of the time of cuBLAS and separate kernels, and the gated product 0.82 to 0.89, from 33 rows on
      if it is large. With 240 requests at once, Qwen3-0.6B writes 17,360 instead of 16,510 tokens per second. A single
      text doesn't get faster.
- [ ] The same for Blackwell (B200), whose tensor cores have other instructions again (`tcgen05`).
- [x] A GPT that trains and writes text on the GPU with `float`, compared with the CPU and PyTorch
- [x] The same with matrix products in BF16, and weights that stay `float`. On an Orin, a training step with
      Shakespeare takes 7.0 instead of 7.6 ms.
- [x] Weights in BF16 for writing text, so that they aren't converted for each token. A character of Shakespeare takes
      0.42 ms, instead of 0.53 ms with `float`. With 768 channels, 12 layers and a context of 256, it takes 8.3 instead
      of 19.9 ms.
- [ ] FP16, whose range is smaller. The `eps` of `Adam` is 0 in it.
- [x] Fused kernels for softmax, layer norm and `Adam`. A training step with Shakespeare takes 7.6 instead of
      11.9 ms on the GPU, and 119 instead of 192 ms on 2 CPU cores.
- [x] An `exp` with vector instructions for softmax on the CPU, which now takes 0.6 to 0.9 of the time. Only for
      `float`, because it was slower than `std::exp` for `double`. `Tensor::exp()` still uses `std::exp`.
- [x] Qwen3-0.6B from Hugging Face, with weights in BF16 and the same results.
- [x] A cache for the keys and values of attention, for Qwen3. A token takes 10.7 ms with a context of 1,024. The matrix
      products with weights need 7.8 ms of that. The small GPTs don't have one, because they add the position to each
      token, so it would only work until the context is full.
- [x] Fused kernels for what Qwen3 does between its matrix products: 12 small kernels for each layer instead of 25. A
      token takes 10.7 instead of 11.2 ms, and a prompt with 128 tokens 20 instead of 24 ms.
- [x] Tokens only read the used part of the cache, in steps of 256 places with a graph for each. A text with 700 tokens
      takes 10.3 ms per token, and short ones 9.9 ms, for any size of the context.
- [x] Our own kernel for one row times a matrix, which can combine products and SiLU. A token of Qwen3 at the end of a text
      with 1,024 tokens takes 9.8 instead of 10.6 ms, and 9.2 ms with 256 tokens.
- [x] Attention for a single token is one operation that reads the keys and values once, products add the residual, and
      `argmax` uses the whole GPU. A token of Qwen3 at the end of a text with 1,024 tokens takes 8.3 instead of 9.8 ms.
      One graph works for all lengths of the text.
- [x] The products of Qwen3 and attention normalize and rotate their inputs themselves, and the graph chooses the most
      likely token. This is 176 kernels for a token instead of 261, and 8.1 instead of 8.3 ms with 1,024 tokens.
- [x] Several texts at once with Qwen3, which come and go at any time, with long prompts in parts. 64 texts with 1,024 tokens
      get 1,284 tokens per second together, and a single one 123.
- [x] One pass through Qwen3 for the new tokens of all texts and the prompts of several others, with an attention kernel for
      prompts, and one kernel for the gated products. A prompt with 128 tokens takes 13.3 instead of 18.4 ms. 120 texts that
      come at once get 1,670 instead of 1,200 tokens per second, and with 8 new texts per second, half of them get their first
      token within 27 instead of 90 ms.
- [x] One product for the queries, keys and values of Qwen3, and one for the gate and the other half of its MLP. On an Orin, a
      prompt with 128 tokens takes 12.4 instead of 13.2 ms, and a token of 8 texts 13.6 instead of 14.1 ms.
- [x] Attention for single tokens with less work for each text: one division for a norm, and no second kernel if one block
      reads all keys of a query. On an Orin, a token of 64 texts takes 48.2 instead of 49.4 ms, and 120 texts that come at
      once get 1,790 instead of 1,730 tokens per second.
- [x] Fewer kernels for one to 16 texts: attention for single tokens is one kernel, several warps share a long row, and
      products of up to 16 rows include the norm before and the addition after them. On an H100, a token of one text with
      1,024 tokens takes 0.87 instead of 1.10 ms, and one of 8 texts 1.34 instead of 1.56 ms. With 64 texts, and on an
      Orin, nothing changes.
- [x] The tokenizer of Qwen3, and a program that continues a text.
- [x] CUDA graphs, which start small kernels faster. A character of Shakespeare takes 0.8 instead of 2.3 ms.
- [ ] Write text in a loop on the GPU: a CUDA graph with a condition, started once, that also chooses the
      tokens. This took 25 µs in the same test. It needs a cache with a fixed size, and tensors that stay
      at the same address. Kernels that start kernels (dynamic parallelism) were slower than a graph.
- [ ] Move the layouts and tiles to their own library, `lofi-tiles`. After CUDA, because they are easier to
      change while they are here.
