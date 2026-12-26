# Differences from NumPy

`Layout` and `Tensor` are meant to work like NumPy arrays. Slicing, broadcasting, transposing and
reshaping give the same elements in the same order. This page lists the exceptions. If you find a
difference that isn't listed here, treat it as a bug.

`Matrix` isn't covered. It always has two dimensions.

## Differences on purpose

Two rules explain most of these:

* A mistake is an error. It never gives you other elements than the ones you asked for.
* Elements are never copied without you asking for it.

| Case | NumPy | lofi-ai |
| --- | --- | --- |
| A slice ends past the end, like `a[2:6]` with 4 rows | Shortened to `a[2:4]` | Error |
| A slice stops before it starts, like `a[3:2]` | Empty | Error |
| A negative index, like `a[-1]` | Counts from the end | Error |
| `reshape` can't be done without a copy | Copies | Error |
| Writing to a broadcast view | Not allowed | Changes the shared element |
| Number of dimensions | Up to 64 | Up to 5 |

A broadcast view can be written to because the backward pass needs it. Adding a gradient through the
view sums it over the repeated dimensions. Don't do this from several threads at once, because they
can change the same element.

The number of dimensions is limited so that a layout never has to allocate memory.

## Different names

| NumPy | lofi-ai |
| --- | --- |
| `a[1:3, 0:2]` | `a.slice({{1, 3}, {0, 2}})` |
| `a[1]` | `a.slice({{1, 2}}).squeeze({0})` |
| `a[1, 2]` | `a.at(1, 2)`, with a position for every dimension |
| `a[...] = 7` | `a = 7` |
| `a.reshape(2, 6)` | `a.view({2, 6})` |
| `a.swapaxes(0, 1)` | `a.transpose(0, 1)` |
| `np.broadcast_to(a, (4, 3))` | `a.broadcast({4, 3})` |

Two of these names mean something else in NumPy. `view()` there can change the type of the elements,
and `transpose()` reorders all dimensions instead of swapping two.

## Strides

Strides count elements, not bytes. In a new layout, dimensions of size 1 have a stride of 0.

## Not supported yet

* Slices with a step, like `a[::2]` or `a[::-1]`
* `-1` in a reshape, to work out one of the sizes
* `...` and `np.newaxis`. To add a dimension of size 1, use `view()`.
* Indexing with a list or with a condition, like `a[[0, 2]]` or `a[a > 0]`
* Math other than `add`, `subtract`, `multiply` and `divide`
* Different element types in one operation
