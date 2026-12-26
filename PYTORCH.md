# Differences from PyTorch

`Layout` and `Tensor` are meant to work like tensors in PyTorch. Slicing, broadcasting, transposing
and `view` give the same elements in the same order. This page lists the exceptions. If you find a
difference that isn't listed here, treat it as a bug.

`Tensor` has no gradients yet. `Matrix` has, but it isn't covered here, because it always has two
dimensions.

## Differences on purpose

A mistake is an error here. It never gives you other elements than the ones you asked for.

| Case | PyTorch | lofi-ai |
| --- | --- | --- |
| A slice ends past the end, like `a[2:6]` with 4 rows | Shortened to `a[2:4]` | Error |
| A slice stops before it starts, like `a[3:2]` | Empty | Error |
| A negative index or dimension, like `a[-1]` or `a.transpose(-2, -1)` | Counts from the end | Error |
| Number of dimensions | Not limited to 5 | Up to 5 |

The number of dimensions is limited so that a layout never has to allocate memory.

## Different syntax

`view`, `transpose` and `squeeze` have the same names and do the same. These look different:

| PyTorch | lofi-ai |
| --- | --- |
| `a[1:3, 0:2]` | `a.slice({{1, 3}, {0, 2}})` |
| `a[1]` | `a.slice({{1, 2}}).squeeze({0})` |
| `a[1, 2]` | `a.at(1, 2)`, with a position for every dimension |
| `a.fill_(7)` | `a = 7` |
| `a.view(2, 6)` | `a.view({2, 6})` |
| `a.squeeze(1)` | `a.squeeze({1})` |
| `a.broadcast_to((4, 3))` | `a.broadcast({4, 3})` |

## Strides

Strides count elements, like in PyTorch. In a new layout, dimensions of size 1 have a stride of 0,
and in PyTorch they don't. This has no effect on which elements a layout contains.

## Not supported yet

* `reshape`, which copies if it has to. `view` never copies, and is an error if it would have to.
* Slices with a step, like `a[::2]`
* `-1` in a `view`, to work out one of the sizes
* `...` and `None` as an index. To add a dimension of size 1, use `view`.
* Indexing with a list or with a condition, like `a[[0, 2]]` or `a[a > 0]`
* Math other than `add`, `subtract`, `multiply` and `divide`
* Different element types in one operation
