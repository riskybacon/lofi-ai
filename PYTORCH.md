# Differences from PyTorch

`Layout` and `Tensor` are meant to work like tensors in PyTorch. Slicing, broadcasting, transposing
and `view` give the same elements in the same order. This page lists the exceptions. If you find a
difference that isn't listed here, treat it as a bug.

`Tensor` has gradients for views and element-wise math. `matmul`, sums and the layers still need
`Matrix`, which isn't covered here, because it always has two dimensions.

## Differences on purpose

A mistake is an error here. It never gives you other elements than the ones you asked for.

| Case | PyTorch | lofi-ai |
| --- | --- | --- |
| A slice ends past the end, like `a[2:6]` with 4 rows | Shortened to `a[2:4]` | Error |
| A slice stops before it starts, like `a[3:2]` | Empty | Error |
| A negative index or dimension, like `a[-1]` or `a.transpose(-2, -1)` | Counts from the end | Error |
| Number of dimensions | Not limited to 5 | Up to 5 |

The number of dimensions is limited so that a layout never has to allocate memory.

## Gradients

The gradients are the same as in PyTorch. How you get to them is different in a few cases:

| Case | PyTorch | lofi-ai |
| --- | --- | --- |
| Which tensors have a gradient | Those with `requires_grad` | All of them, except for what is computed inside of `no_grad` |
| The gradient before `backward()` | `None` | Zeros |
| The gradient of a result | `None`, unless you call `retain_grad()` | Kept |
| The gradient of a view | `None`, unless you call `retain_grad()` | Error, unless you call `retain_grad()` |
| `retain_grad()` on a view that already has views | Allowed | Error |
| `backward()` twice for the same graph | Error, unless you use `retain_graph=True` | Allowed |
| Math in place, like `+=`, outside of `no_grad` | Allowed for results | Error |

A view uses the gradient of the tensor that it is a view of, which saves memory and time. That
gradient can include more than what belongs to the view, so `grad()` doesn't return it.

## Different syntax

`view`, `transpose` and `squeeze` have the same names and do the same. These look different:

| PyTorch | lofi-ai |
| --- | --- |
| `a[1:3, 0:2]` | `a.slice({{1, 3}, {0, 2}})` |
| `a[1]` | `a.select(0, 1)` |
| `a[1, 2]` | `a.at(1, 2)`, with a position for every dimension |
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

## Not supported yet

* `reshape`, which copies if it has to. `view` never copies, and is an error if it would have to.
* Slices with a step, like `a[::2]`
* `-1` in a `view`, to work out one of the sizes
* `...` and `None` as an index. To add a dimension of size 1, use `view`.
* Indexing with a list or with a condition, like `a[[0, 2]]` or `a[a > 0]`
* Math other than `+`, `-`, `*`, `/`, `exp`, `log`, `tanh` and `pow`
* Different element types in one operation
