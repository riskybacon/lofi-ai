# Differences from PyTorch

`Layout` and `Tensor` are meant to work like tensors in PyTorch. Slicing, broadcasting, transposing
and `view` give the same elements in the same order. This page lists the exceptions. If something
gives another result than in PyTorch and isn't listed here, treat it as a bug. Many functions of
PyTorch don't exist here yet, so code that doesn't compile isn't a bug.

`Tensor` has gradients for views and element-wise math. `matmul`, sums and the layers still need
`Matrix`, which isn't covered here, because it always has two dimensions.

## Differences on purpose

A wrong index or size is an error here. It never gives you other elements than the ones you asked for.

| Case | PyTorch | lofi-ai |
| --- | --- | --- |
| A slice ends past the end, like `a[2:6]` with 4 rows | Shortened to `a[2:4]` | Error |
| A slice stops before it starts, like `a[3:2]` | Empty | Error |
| A negative index or dimension, like `a[-1]` or `a.transpose(-2, -1)` | Counts from the end | Error |
| Number of dimensions | Not limited to 5 | Up to 5 |

The number of dimensions is limited so that a layout never has to allocate memory.

The result of math always has the element type of the tensor. If `a` contains the integers 7 and -7,
`a / 2` is 3 and -3, and `a * 2.5` is the same as `a * 2`. PyTorch changes to floating point. `exp`,
`log`, `tanh`, `pow` and `backward` don't compile for integers.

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
| `a[1, 2]` | `a.at(1, 2)`, with a position for every dimension |
| `for row in a` | `for (auto row : a.slices(0))`. `for (auto &x : a)` visits every element. |
| `a.shape` | `a.extents()` |
| `a.numel()` | `a.size()` |
| `a.fill_(7)` | `a = 7` |
| `a.view(2, 6)` | `a.view({2, 6})` |
| `a.squeeze(1)` | `a.squeeze({1})` |
| `a.broadcast_to((4, 3))` | `a.broadcast({4, 3})` |
| `a.grad` | `a.grad()` |
| `with torch.no_grad():` | `no_grad guard;` until the end of the block |
| `optimizer.zero_grad()` | `loss.zero_grad()`, for all tensors that `loss` depends on |

## Strides

Strides count elements, like in PyTorch. In a new layout, dimensions of size 1 have a stride of 0,
and in PyTorch they don't. This has no effect on which elements a layout contains.

The result of math is always stored row by row. PyTorch keeps the order of a transposed input, so it
allows some views of the result that are an error here, such as `(a.transpose(0, 1) * 2).transpose(0, 1).view(12)`.
Others are only possible here, such as `(a.transpose(0, 1) * 2).view(12)`.

## Not supported yet

* `reshape`, which copies if it has to. `view` never copies, and is an error if it would have to.
* Slices with a step, like `a[::2]`
* `-1` in a `view`, to work out one of the sizes
* `...` and `None` as an index. To add a dimension of size 1, use `view`.
* Indexing with a list or with a condition, like `a[[0, 2]]` or `a[a > 0]`
* Copying elements into a tensor, like `a[1] = b`. This doesn't compile. `a = b` works like in PyTorch:
  `a` becomes another name for `b`.
* Math other than `+`, `-`, `*`, `/`, `exp`, `log`, `tanh` and `pow` with a number
* Two tensors with different element types in one operation
* Gradients of gradients, like with `create_graph=True`
