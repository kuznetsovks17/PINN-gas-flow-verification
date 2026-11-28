"""Reverse derivatives of the matrix operations used by the pressure PINN.

Parameters are leaves (Var). Coordinates, quadrature weights and fixed model
features are ordinary float64 arrays. NumPy dispatches matrix products to BLAS.
"""
import numpy as np


def value(x):
    return x.value if isinstance(x, Var) else x


def _unbroadcast(gradient, shape):
    gradient = np.asarray(gradient)
    if gradient.shape == shape:
        return gradient
    extra = gradient.ndim - len(shape)
    axes = tuple(range(extra)) + tuple(
        i + extra for i, n in enumerate(shape) if n == 1 and gradient.shape[i + extra] != 1)
    return gradient.sum(axis=axes, keepdims=True).reshape(shape)


def _result(array, *parents):
    active = tuple((p, rule) for p, rule in parents if isinstance(p, Var))
    return Var(array, active) if active else array


class Var:
    __array_priority__ = 1000
    __slots__ = ("value", "parents", "grad")

    def __init__(self, array, parents=()):
        self.value = np.asarray(array, dtype=np.float64)
        self.parents = parents
        self.grad = None

    @property
    def shape(self):
        return self.value.shape

    @property
    def ndim(self):
        return self.value.ndim

    @property
    def T(self):
        return transpose(self)

    def __add__(self, other):
        return _result(self.value + value(other), (self, lambda g: g), (other, lambda g: g))

    __radd__ = __add__

    def __neg__(self):
        return Var(-self.value, ((self, lambda g: -g),))

    def __sub__(self, other):
        return _result(self.value - value(other), (self, lambda g: g), (other, lambda g: -g))

    def __rsub__(self, other):
        return _result(value(other) - self.value, (other, lambda g: g), (self, lambda g: -g))

    def __mul__(self, other):
        a, b = self.value, value(other)
        return _result(a * b, (self, lambda g: g * b), (other, lambda g: g * a))

    __rmul__ = __mul__

    def __truediv__(self, other):
        a, b = self.value, value(other)
        out = a / b
        return _result(out, (self, lambda g: g / b), (other, lambda g: -g * out / b))

    def __rtruediv__(self, other):
        a, b = value(other), self.value
        out = a / b
        return _result(out, (other, lambda g: g / b), (self, lambda g: -g * out / b))

    def __pow__(self, power):
        if not np.isscalar(power):
            raise TypeError("The PINN only needs constant scalar powers.")
        a = self.value
        return Var(a ** power, ((self, lambda g: (power * g) * (a ** (power - 1))),))

    def __matmul__(self, other):
        return matmul(self, other)

    def __rmatmul__(self, other):
        return matmul(other, self)

    def __getitem__(self, index):
        shape = self.shape
        items = index if isinstance(index, tuple) else (index,)
        basic = all(isinstance(z, (int, np.integer, slice)) or z is None or z is Ellipsis
                    for z in items)

        def scatter(g):
            result = np.zeros(shape)
            if basic:
                result[index] += g
            else:
                np.add.at(result, index, g)
            return result

        return Var(self.value[index], ((self, scatter),))

    def reshape(self, *dims):
        shape = dims[0] if len(dims) == 1 and isinstance(dims[0], (list, tuple)) else dims
        original = self.shape
        return Var(self.value.reshape(shape), ((self, lambda g: g.reshape(original)),))

    def sum(self, axis=None, keepdims=False):
        return sum_(self, axis=axis, keepdims=keepdims)

    def mean(self, axis=None, keepdims=False):
        return mean(self, axis=axis, keepdims=keepdims)

    def backward(self):
        if self.value.size != 1:
            raise ValueError("Select a scalar loss for differentiation.")
        ordered, seen, pending = [], set(), [(self, False)]
        while pending:
            node, done = pending.pop()
            if done:
                ordered.append(node)
            elif node not in seen:
                seen.add(node)
                pending.append((node, True))
                pending.extend((parent, False) for parent, _rule in node.parents)
        self.grad = np.ones_like(self.value)
        for node in reversed(ordered):
            for parent, rule in node.parents:
                increment = _unbroadcast(rule(node.grad), parent.shape)
                if parent.grad is None:
                    parent.grad = np.array(increment, dtype=np.float64, copy=True)
                else:
                    parent.grad += increment
            if node.parents:
                node.grad = None


def matmul(a, b):
    left, right = value(a), value(b)
    if np.ndim(left) != 2 or np.ndim(right) != 2:
        raise ValueError("The PINN uses two-dimensional matrix products.")
    return _result(left @ right, (a, lambda g: g @ right.T), (b, lambda g: left.T @ g))


def transpose(x):
    return _result(value(x).T, (x, lambda g: g.T))


def concatenate(seq, axis=0):
    arrays = [value(x) for x in seq]
    out = np.concatenate(arrays, axis=axis)
    offsets = np.cumsum([0] + [v.shape[axis] for v in arrays])
    axis %= out.ndim
    parents = []
    for x, start, end in zip(seq, offsets[:-1], offsets[1:]):
        if isinstance(x, Var):
            cut = (slice(None),) * axis + (slice(start, end),)
            parents.append((x, lambda g, cut=cut: g[cut]))
    return _result(out, *parents)


concat = concatenate


def split(x, n, axis=0):
    arr = value(x)
    if not isinstance(x, Var):
        return np.split(arr, n, axis=axis)
    lengths = [a.shape[axis] for a in np.split(arr, n, axis=axis)]
    offsets = np.cumsum([0] + lengths)
    return [x[(slice(None),) * (axis % arr.ndim) + (slice(begin, end),)]
            for begin, end in zip(offsets[:-1], offsets[1:])]


def stack(seq, axis=0):
    ndim = np.ndim(value(seq[0]))
    axis %= ndim + 1
    key = (slice(None),) * axis + (None,)
    return concatenate([x[key] if isinstance(x, Var) else np.expand_dims(x, axis) for x in seq], axis)


def sum_(x, axis=None, keepdims=False):
    a = value(x)
    out = np.sum(a, axis=axis, keepdims=keepdims)
    if not isinstance(x, Var):
        return out
    shape = a.shape

    def expand(g):
        if axis is not None and not keepdims:
            g = np.expand_dims(g, axis=axis)
        return np.broadcast_to(g, shape)

    return Var(out, ((x, expand),))


def mean(x, axis=None, keepdims=False):
    a = value(x)
    axes = tuple(range(a.ndim)) if axis is None else (axis,) if np.isscalar(axis) else axis
    return sum_(x, axis, keepdims) / int(np.prod([a.shape[i] for i in axes]))


def maximum(a, b):
    av, bv = value(a), value(b)
    return _result(np.maximum(av, bv), (a, lambda g: g * (av >= bv)), (b, lambda g: g * (bv > av)))


def tanh(x):
    y = np.tanh(value(x))
    return _result(y, (x, lambda g: g * (1 - y * y)))


def exp(x):
    y = np.exp(value(x))
    return _result(y, (x, lambda g: g * y))


def expm1(x):
    a = value(x)
    return _result(np.expm1(a), (x, lambda g: g * np.exp(a)))


def sqrt(x):
    y = np.sqrt(value(x))
    return _result(y, (x, lambda g: 0.5 * g / y))


def sin(x):
    a = value(x)
    return _result(np.sin(a), (x, lambda g: g * np.cos(a)))


def cos(x):
    a = value(x)
    return _result(np.cos(a), (x, lambda g: -g * np.sin(a)))
