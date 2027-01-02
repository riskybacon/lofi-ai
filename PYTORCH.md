# Differences from PyTorch

`Layout` and `Tensor` are meant to work like tensors in PyTorch. Slicing, broadcasting, transposing
and `view` give the same elements in the same order. This page lists the exceptions. If something
gives another result than in PyTorch and isn't listed here, treat it as a bug. Many functions of
PyTorch don't exist here yet, so code that doesn't compile isn't a bug.

The layers in `lofi/nn.hpp` also work like the ones with the same names in PyTorch, but have fewer
options, and other start values. `BatchNorm` is `torch.nn.BatchNorm1d` for two dimensions. A `Module`
doesn't notice its layers and parameters by itself. It has to list them in `members()`. Whatever is
missing there isn't trained, and `eval()` doesn't reach it. `parameters()` needs all of them to have the same element type.

## Differences on purpose

A wrong index or size is an error here. It never gives you other elements than the ones you asked for.

| Case | PyTorch | lofi-ai |
| --- | --- | --- |
| A slice ends past the end, like `a[2:6]` with 4 rows | Shortened to `a[2:4]` | Error |
| A slice stops before it starts, like `a[3:2]` | Empty | Error |
| A negative index or dimension, like `a[-1]` or `a.transpose(-2, -1)` | Counts from the end | Error |
| `matmul` with matrices that BLAS can't read, because their rows and their columns have gaps or are repeated | Copied first | Error. Use `copy()` first. |
| `matmul` with matrices in BF16 | The result is in BF16 | The result is in `float`, so it isn't rounded again |
| Extents of the weight in `Linear`, also in files from `save()` | (outputs, inputs) | (inputs, outputs). Transpose it before you use such a file in PyTorch: with a square matrix, PyTorch can't notice. |
| Number of dimensions | Not limited to 5 | Up to 5, and up to 4 for the result of `a[index]` |

The number of dimensions is limited so that a layout never has to allocate memory.

BLAS can read new tensors, transposed ones, and parts of them. It can't read `a.select(2, 0)` of a
tensor with three dimensions, for example, because neither the rows nor the columns of this matrix
are next to each other in memory.

Except for `matmul` in BF16, the result of math always has the element type of the tensor. If `a` contains the integers 7 and -7,
`a / 2` is 3 and -3, and `a * 2.5` is the same as `a * 2`. PyTorch changes to floating point. `exp`,
`log`, `tanh`, `erf`, `relu`, `gelu`, `silu`, `pow` and `backward` don't compile for integers.

`double` is rounded to `std::bfloat16_t` in one step. PyTorch rounds it to `float` first, so the last bit can
be different.

`0 * NaN` in a `matmul` on the CPU can be 0 instead of NaN, because BLAS libraries skip some zeros. PyTorch and
lofi-ai can therefore differ if a matrix contains NaN or infinity. On the GPU, both give NaN.

The device is a part of the type, like in `Tensor<float, Device::CUDA>`. Using tensors on different devices in
one operation doesn't compile. In PyTorch it is an error when the program runs.

A kernel can't throw. If an index in a GPU tensor is out of range, the next copy to the CPU throws, for example
in `item()`. No memory outside of the tensor is used, and the program can go on after the exception.
In PyTorch, every later operation on the GPU fails as well.

The `weight_decay` of our `Adam` is the one of `torch.optim.AdamW`: it makes the parameters smaller. The one of
`torch.optim.Adam` is added to the gradient instead, which usually works less well.

If `index` is a tensor without dimensions, `a[index]` is a copy, like for every other index. In
PyTorch it is a view.

## Gradients

The gradients are the same as in PyTorch. How you get to them is different in a few cases:

| Case | PyTorch | lofi-ai |
| --- | --- | --- |
| Which tensors have a gradient | Those with `requires_grad` | All of them |
| `backward()` on something that was computed inside of `no_grad` | Error | Has no effect on the inputs |
| The gradient before `backward()` | `None` | Zeros |
| The gradient of a result | `None`, unless you call `retain_grad()` | Kept |
| The gradient of a view | `None`, unless you call `retain_grad()` | Error, unless you call `retain_grad()` |
| `retain_grad()` on a view that already has views | Allowed | Error |
| `retain_grad()` on a broadcast tensor, and later a `view` of a view of it | Allowed | Can be an error |
| `backward()` twice for the same graph | Usually an error, unless you use `retain_graph=True` | Allowed |
| The gradient of a result after `backward()` twice | The sum of both | Only the second one |
| A gradient that you saved before `zero_grad()` | Doesn't change | Becomes zero |
| Math in place, like `+=`, outside of `no_grad` | Allowed for results | Error |
| Filling a tensor, like `a = 7`, outside of `no_grad` | Allowed for results | Error for results, allowed for other tensors |
| Changing one element, like `a.at(1, 2) = 7`, if `backward()` needs the old value | Error | Not noticed, so the gradient is wrong |
| Changing `a` in place before `backward()`, after `a.gather(...)` or `a.pow(0)` | Error | Allowed, because the gradient doesn't need `a` |
| Changing `a` in place before `backward()`, after `1 / a` | Allowed | Error |
| `a += b`, if both are different views of the same elements | Error | Uses the values of `b` from before the change |
| `w.grad()` as a value, if `backward()` changes it before it is used, like in `w * 5 + w * w.grad()` | Allowed | Error |

A view uses the gradient of the tensor that it is a view of, which saves memory and time. That
gradient can include more than what belongs to the view, so `grad()` doesn't return it.

## Different syntax

`view`, `transpose` and `squeeze` have the same names and do the same. These look different:

| PyTorch | lofi-ai |
| --- | --- |
| `a[1:3, 0:2]` | `a.slice({{1, 3}, {0, 2}})` |
| `a[1]` | `a.select(0, 1)` |
| `a[1] = 7` | `a.select(0, 1) = 7` |
| `a.copy_(b)` | `a.copy_from(b)`, also from another device. `a` must not have gaps, and the extents and types must be the same. |
| `a @ b` | `matmul(a, b)` |
| `a @ b + c`, or `F.linear(a, b.mT, c)` | `matmul_add(a, b, c)`, which is faster than `matmul(a, b) + c` |
| `a.mT` | `a.mT()` |
| `a[index]`, if `index` is a tensor | `a[index]`, where `index` is a `Tensor<size_t>` |
| `a[range(n), index]` | `a.gather(1, index.view({n, 1}))` |
| `torch.randn(2, 3)` | `Tensor<float>::randn({2, 3}, gen)`, with a `std::mt19937`. The same seed gives the same numbers on the GPU. |
| `torch.randint(0, 9, (2, 3))` | `Tensor<size_t>::randint(0, 9, {2, 3}, gen)` |
| `F.dropout(a, 0.2)` | `dropout(a, 0.2, gen)`. The same seed drops the same elements on the GPU, but others than in PyTorch. |
| `nn.Dropout(0.2)` | `Dropout(0.2, gen)`. It uses `gen` in each call, so `gen` must exist as long as the layer. |
| `F.one_hot(index, 9)` | `one_hot<float>(index, 9)` |
| `torch.tensor([[1., 2.], [3., 4.]])` | `Tensor<float>({2, 2}, {1, 2, 3, 4})` |
| `a[1, 2]` | `a.at(1, 2)`, with a position for every dimension |
| `for row in a` | `for (auto row : a.slices(0))`. `for (auto &x : a)` visits every element. |
| `a.shape` | `a.extents()` |
| `a.numel()` | `a.size()` |
| `a.fill_(7)` | `a = 7` |
| `a.index_copy_(0, index, b)` | `a.index_copy(0, index, b)` |
| `a.view(2, 6)` | `a.view({2, 6})` |
| `a.squeeze(1)` | `a.squeeze({1})` |
| `a.to(torch.float16)` | `a.to<std::float16_t>()` |
| `a.to("cuda")` or `a.cpu()` | `a.to<Device::CUDA>()` or `a.to<Device::CPU>()` |
| `with torch.cuda.graph(graph): f()` and `graph.replay()` | `const CudaGraph graph([&] { f(); })` and `graph.run()` |
| `a.clone()` or `a.contiguous()` | `a.copy()`, which always copies |
| `a.sum(1, keepdim=True)`, also `mean`, `max` and `argmax` | `a.sum(1, KeepDim::True)` |
| `F.conv2d(images, weight)` | `conv2d(images, weight)` |
| `nn.Conv2d(1, 32, 3)` | `Conv2d<float>(1, 32, 3, gen)`, with start values from a normal distribution |
| `F.max_pool2d(images, 2)` | `max_pool2d(images, 2)` |
| `F.relu(a)` | `relu(a)` |
| `F.gelu(a)` | `gelu(a)` |
| `F.silu(a)` | `silu(a)` |
| `F.cross_entropy(logits, labels)` | `cross_entropy(logits, labels)` |
| `F.batch_norm(a, None, None, training=True)` | `a.standardize(0, 1e-5).values` |
| `F.rms_norm(a, a.shape[-1:], weight, eps)` | `rms_norm(a, weight, eps)` |
| `F.layer_norm(a, a.shape[-1:])` | `a.standardize(a.rank() - 1, 1e-5).values` |
| `values, indices = a.max(1)` | `auto [values, indices] = a.max(1);` |
| `a.broadcast_to((4, 3))` | `a.broadcast({4, 3})` |
| `a.grad` | `a.grad()` |
| `with torch.no_grad():` | `no_grad guard;` until the end of the block |
| `optimizer.zero_grad()` | `loss.zero_grad()`, for all tensors that `loss` depends on |
| `torch.optim.SGD(parameters, momentum=0.9)` | `SGD<float> sgd(parameters, {.momentum = 0.9});` |
| `torch.optim.Adam(parameters, betas=(0.9, 0.99))` | `Adam<float> adam(parameters, {.beta2 = 0.99});` |
| `torch.optim.AdamW(parameters, weight_decay=0.1)` | `Adam<float> adam(parameters, {.weight_decay = 0.1});` |
| `optimizer.step()` | `adam.step(learning_rate)` |
| `torch.nn.utils.clip_grad_norm_(parameters, 1.0)` | `clip_grad_norm(parameters, 1.0)`, which returns a number and not a tensor |
| `save_model(model, path)` from `safetensors.torch` | `save(model, path)` |
| `load_model(model, path)` | `load(model, path)`. If a tensor is missing or doesn't fit, nothing is loaded. |
| `torch.save(optimizer.state_dict(), path)` | `save(adam, path)`, and `load(adam, path)` for a new `Adam` with the same parameters |
| `self.register_buffer("mean", mean)` | `not_trained("mean", self.mean)` in the list of `members()` |
| `for name, tensor in model.state_dict().items()` | `model.for_each_tensor([](const auto &member) { ... })`, with `member.name` and `member.value` |

## Strides

Strides count elements, like in PyTorch. In a new layout, dimensions of size 1 have a stride of 0,
and in PyTorch they don't. This has no effect on which elements a layout contains.

The result of math is always stored row by row. PyTorch keeps the order of a transposed input, so it
allows some views of the result that are an error here, such as `(a.transpose(0, 1) * 2).transpose(0, 1).view(12)`.
Others are only possible here, such as `(a.transpose(0, 1) * 2).view(12)`.

## Not supported yet

* `reshape`, which copies if it has to. `view` never copies, and is an error if it would have to. Then
  use `a.copy().view(...)`.
* Slices with a step, like `a[::2]`
* `-1` in a `view`, to work out one of the sizes
* `...` and `None` as an index. To add a dimension of size 1, use `view`.
* Indexing with a condition, like `a[a > 0]`
* Copying elements into a tensor, like `a[1] = b`. This doesn't compile. `a = b` works like in PyTorch:
  `a` becomes another name for `b`.
* `sum` and `mean` over several dimensions at once, but not all of them. `max` over all elements.
* `cross_entropy` with more than two dimensions, or without the mean
* Math other than `+`, `-`, `*`, `/`, `exp`, `log`, `tanh`, `erf`, `relu`, `gelu`, `silu` and `pow` with a number
* `conv2d` with a padding, a stride, a dilation or groups
* `matmul` with a tensor that has only one dimension
* Two tensors with different element types in one operation. Convert one of them with `to()`.
* On the GPU: converting the element type, and math with other types than `float` and `double`
* Gradients of gradients, like with `create_graph=True`
* Optimizers other than `SGD`, `Adam` and `AdamW`, and their options other than `momentum`, `betas`, `eps` and
  `weight_decay`
