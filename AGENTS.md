# lofi-ai

A C++23 machine learning library that I write to learn how frameworks work. It should
read like [micrograd](https://github.com/karpathy/micrograd), behave like PyTorch, and later run on
CUDA. A `Tensor` has up to five dimensions.

`README.md` describes the project. `PYTORCH.md` lists every difference from PyTorch. `MEASUREMENTS.md` has the numbers
behind the rules in this file. Read it before you tune a kernel, or change a rule that chooses one, and add new results
there and not here.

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
  that version, in a folder that `-DQWEN_ORACLE=...` gives to CMake, and is skipped without it. `-DQWEN35_ORACLE=...` is
  the same for Qwen3.5-0.8B-Base. `test/qwen/compare_qwen.cpp` says what is in them. Use `-j 3`, because the CPU is slow.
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
| `examples/qwen.hpp` | Qwen3 and Qwen3.5 to 3.8, language models whose weights come from Hugging Face |
| `examples/qwen_generator.hpp` | Continues several texts at once with Qwen3. It remembers the keys and values, and uses a `CudaGraph` on the GPU. |
| `examples/qwen_tokenizer.hpp`, `examples/unicode.hpp` | Divides a text into the tokens of Qwen3 |
| `examples/unicode_tables.hpp` | Kinds of characters. Created by `examples/make_unicode_tables.py`, so don't change it by hand. |
| `examples/qwen.cpp` | A program that continues a text with Qwen3 |
| `examples/predictor.hpp` | Predicts the next token for both GPTs, with a `CudaGraph` on the GPU |
| `examples/device.hpp` | The device of a program, and the type for its matrix products. CMake compiles the GPTs again for the GPU, with `float` and with BF16. |
| `test/shared/` | Checks that `lofi/shared` can be used in CUDA kernels |
| `test/dependency/` | A small project that uses this library with CMake, like an application does |
| `test/test_cuda.cpp` | Tensors on the GPU. Only built if there are an `nvcc` with C++23 and cuBLAS. |
| `test/test_tensor_gradients.cpp` | The gradient of every operation, compared with a numerical one |
| `test/pytorch/compare_random_programs.py` | Random programs, compared with PyTorch |
| `test/pytorch/compare_training.py` | The training of a small GPT, compared with PyTorch |
| `test/qwen/compare_qwen.cpp` | Each layer of Qwen3 and Qwen3.5, and the text that it writes, compared with Hugging Face |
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
- **GPU tensors are in device memory** from the pool of CUDA (`cudaMallocAsync`). The graph creates many temporary
  tensors, and `cudaMalloc` and unified memory are much slower. Pinned memory is for what the CPU and the GPU exchange,
  like tokens and predictions. Tensors on the CPU and the GPU never share memory, because one could change it while the
  other reads it.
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
- Test the values in `test/test_tensor.cpp` and the gradients with `check_gradient()` in
  `test/test_tensor_gradients.cpp`, also on views. `view_of()` runs a check with shared and with
  separate gradients.
- Add it to `test/pytorch/compare_random_programs.py` and `run_programs.cpp`, which compare random
  programs with PyTorch. Run a few seeds with 10,000 programs. A difference is a bug, or a line in
  `PYTORCH.md` that explains it.

### Fast kernels

What these rules are based on is in `MEASUREMENTS.md`.

Reading and writing memory:

- Read neighbors in GPU memory with one instruction, like `float4`, if their address allows it. Copy 16 bytes as one
  `uint4`. Eight BF16 numbers have to be put together before they are written.
- Start all loads from GPU memory before using the first result, because a thread waits at the first use. Read the next tile
  while the tensor cores work on this one, see `TileCopy` in `lofi/cuda/tile_math.hpp`.
- Don't take loaded numbers apart before they are needed, because that also waits for them.
- **Rows in shared memory must not be a multiple of 128 bytes apart if tensor cores load them**, because they then start in
  the same bank. Give each `TileBuffer` a padding.
- On an H100, start rows at multiples of 32 bytes, because the hardware that loads tiles reads that much at once.
- Don't use arrays with an index that is only known at run time. They end up in slow local memory.
- Give a kernel each pointer as an argument of its own, or in a struct, but not in an array with such an index. The compiler
  then uses `LD` instead of `LDG`.
- Don't write intermediate results that only the next kernel needs, see `attention_parts()`.
- A kernel can read numbers that change, like a position, from GPU memory. A graph then works for all of them.

The main loop:

- If a kernel is slow, look at the generated code with `cuobjdump -sass`, and count the instructions of the main loop. To see
  which part is slow, print the differences of `clock64()` between the calls of `__syncthreads()`.
- Go through tiles with `tiles.along<1>(row)`, and not with an index, which calculates each address again with 64-bit
  multiplications. Calculate the address of a row once, and don't check each element separately.
- Don't put an array and what the main loop calculates addresses from into the same object, see `for_each_tile()`.
- Divide once, and then multiply with the reciprocal. If the divisor is different for each element and the last digit doesn't
  matter, use `divide_fast()`. `FCHK` in the generated code is the check before a slow division.
- Unroll short loops that read shared memory, with a number of steps that the compiler knows.
- Look at what a kernel needs for empty inputs, too.
- `__shfl_sync()` waits for all threads in its mask. If some of them have left the loop already, the kernel never ends, and
  only stopping the program helps. If a part of a warp works on its own, give it a mask of its own, see `sum_of_lanes()`.

Threads and blocks:

- Registers decide how many blocks fit into a core: every GPU so far has 65,536 of them per core. With 256 threads, more
  than 128 for each thread leave only room for one block. `nvcc --resource-usage` prints the number.
- A kernel with only a few hundred threads leaves most of the GPU idle. If there are few results, like in a sum over a
  dimension, let several threads share each one, see `Team` in `lofi/cuda/kernels.cu`.
- A thread that needs more numbers than it can load at once waits several times. If the GPU has room for more threads, let
  them share the sum.
- Look at the number of blocks in a profile: `nsys profile --trace=cuda --cuda-graph-trace=node`. A kernel with one block
  uses one core.
- Blocks that run at the same time should read the same tiles, see `matmul()` in `lofi/cuda/matmul.cu`.
- If several blocks share a result, let the last one that is done add up the parts, and not a second kernel, see
  `is_last_part()`. More blocks aren't always better, because there are more parts to add up.
- Don't write numbers of one GPU into the code, like its cores. Ask CUDA for them, see `max_active_blocks()`. Shapes of tiles
  have to be known when the kernels are compiled, so compile several and choose one when the program runs.

Products:

- A batch of matrices only needs one kernel if its layout allows it. If several matrices are multiplied with the same one,
  make them rows of one matrix. If several products have the same input, join their weights, and use slices of the result.
- With few rows, a product takes about as long as reading its weights. Read them straight into registers, and not into tiles
  in shared memory, and let enough cores read, see `multiply_few_rows()`. Compute small things meanwhile, like the norm of
  a row, but ask for their inputs first, because they would wait behind the weights, see `with_row()`.
- A single row times a matrix only has to be read fast: one warp for each result, with four loads of 16 bytes at once in each
  thread, see `dot_product()`. Several products with the same row are faster in one kernel.
- If each step changes a matrix a little, like in linear attention, do it for a group of steps at once. What the steps of a
  group do to each other are products of small matrices, see `linear_attention_of_parts()`.
- If steps have to wait for each other, move everything that doesn't into a kernel that does it for all steps at once, see
  `prepare_linear_attention()`. Solving equations with a small triangular matrix is a chain of steps, too. With its inverse,
  it is one product.
- `LOFI_MATMUL=tiles` or `LOFI_MATMUL=cublas` chooses between our matmul in BF16 and cuBLAS. Without it, each program measures
  which one is faster on its GPU.

How many kernels:

- Count the kernels. Without a graph, the CPU limits how many can start, so a training step with many small ones is limited
  by it. In a CUDA graph, small kernels cost little. Measure the parts before fusing.
- Measure with a warm GPU, random numbers, the sizes of real models, and many different weights. `MEASUREMENTS.md` says why.

## Plan

CPU first, then CUDA. Update this list when a step is done, and write its results into `MEASUREMENTS.md`.

- [x] `Tensor`: graph, views, math, safe layouts, and tiles that work on the CPU and the GPU. `Matrix` is gone.
- [x] A GPT that writes Shakespeare, and one for the names
- [x] Graphs with several element types, and devices
- [x] Kernels for all operations, compared with the CPU and PyTorch, and CUDA graphs
- [x] `matmul` on the GPU: with cuBLAS, and in BF16 on tensor cores, also fused with what comes after it
- [x] Fused kernels for softmax, layer norm and `Adam`, and a faster `exp` for softmax on the CPU. Only for `float`:
      `Tensor::exp()` still uses `std::exp`.
- [x] Training with products in BF16 and weights in `float`, and weights in BF16 for writing text
- [x] Qwen3-0.6B from Hugging Face, with its tokenizer, a cache, and the same results. The small GPTs don't have a cache,
      because they add the position to each token, so it would only work until the context is full.
- [x] Several texts at once with Qwen3, which come and go at any time, with long prompts in parts
- [x] Fused products for an H100 with `wgmma` and TMA, see `lofi/cuda/warpgroup_math.hpp`
- [x] Qwen3.5-0.8B, with the same results as Hugging Face. Three of four layers have linear attention: a head stores what it
      knows about a text in a matrix.
- [x] Qwen3.8-27B, which has the same layers, on an H100, with the same results as Hugging Face
- [ ] The fused products for Blackwell (B200), whose tensor cores have other instructions again (`tcgen05`).
- [ ] FP16, whose range is smaller. The `eps` of `Adam` is 0 in it.
- [ ] Write text in a loop on the GPU: a CUDA graph with a condition, started once, that also chooses the tokens. It needs a
      cache with a fixed size, and tensors that stay at the same address.
- [ ] Move the layouts and tiles to their own library, `lofi-tiles`. After CUDA, because they are easier to change while
      they are here.
