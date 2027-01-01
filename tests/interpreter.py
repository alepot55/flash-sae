"""Runs a Triton kernel on the CPU, one program after the other, as ordinary Python.

It covers the part of the language that the kernels of this repository use. It shows that a
kernel computes the right numbers, not how it behaves when programs run at the same time, nor
that it compiles: `test_kernels.py` compiles it too.
"""

import inspect
import itertools
import types

import torch


class Pointer:
    """An address in a tensor. Out of bounds is an error, not another tensor's data."""

    def __init__(self, tensor, offset=0):
        self.tensor, self.offset = tensor, offset

    def __add__(self, other):
        return Pointer(self.tensor, self.offset + other)

    def at(self, mask):
        place = torch.as_tensor(self.offset)
        if mask is not None:
            place, mask = torch.broadcast_tensors(place, torch.as_tensor(mask))
            place = place[mask]
        size = self.tensor.numel()
        if place.numel() and not (0 <= int(place.min()) and int(place.max()) < size):
            raise IndexError(f"{int(place.min())}..{int(place.max())} is outside {size} elements")
        return place, mask


def load(pointer, mask=None, other=None):
    place, mask = pointer.at(mask)
    read = pointer.tensor[place]
    if mask is None:
        return read
    out = torch.full(mask.shape, other, dtype=pointer.tensor.dtype)
    out[mask] = read
    return out


def store(pointer, value, mask=None):
    place, mask = pointer.at(mask)
    value = torch.as_tensor(value)
    if mask is not None:
        value = value.broadcast_to(mask.shape)[mask]
    if place.numel() != place.unique().numel():
        raise ValueError("two values stored at the same address")
    pointer.tensor[place] = value.to(pointer.tensor.dtype)


def atomic_add(pointer, value, sem=None):
    before = pointer.tensor[pointer.offset].clone()
    pointer.tensor[pointer.offset] += value
    return before


def tensor(value):
    return torch.as_tensor(value)


def language(program):
    return types.SimpleNamespace(
        program_id=lambda axis: torch.tensor(program[axis]),
        load=load,
        store=store,
        atomic_add=atomic_add,
        arange=torch.arange,
        zeros=lambda shape, dtype: torch.zeros(shape, dtype=dtype),
        sum=lambda x, axis: x.sum(axis),
        cumsum=lambda x, axis: x.cumsum(axis),
        sqrt=lambda x: tensor(x).sqrt(),
        where=lambda condition, a, b: torch.where(tensor(condition), a, b),
        constexpr=None,
        int32=torch.int32,
        int64=torch.int64,
        float32=torch.float32,
    )


def launch(kernel, grid, *args, **options):
    """Takes the place of `flash_sae.kernels.launch`."""
    options = {name: value for name, value in options.items() if name != "num_warps"}
    bound = inspect.signature(kernel.fn).bind(*args, **options)
    values = {}
    for name, value in bound.arguments.items():
        if isinstance(value, torch.Tensor):
            assert name.endswith("_ptr") and value.is_contiguous(), name
            value = Pointer(value.view(-1))
        values[name] = value
    for program in itertools.product(*map(range, grid)):
        names = {**kernel.fn.__globals__, "tl": language(program)}
        types.FunctionType(kernel.fn.__code__, names)(**values)
