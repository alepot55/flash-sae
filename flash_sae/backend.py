"""The four operations of a training step, in Triton and in PyTorch.

Both do the same arithmetic. PyTorch stores the two gradients, each as large as its weights.
Triton is used on an NVIDIA GPU when it is installed.
"""

import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F

try:
    from flash_sae import kernels
except ImportError:
    kernels = None

_disabled = os.environ.get("FLASH_SAE_TRITON") == "0"


def uses_triton(tensor: torch.Tensor) -> bool:
    return kernels is not None and tensor.is_cuda and not _disabled


@dataclass
class Bags:
    """The entries of a sparse matrix, sorted by row. Row r is `start[r]:start[r + 1]`."""

    start: torch.Tensor
    column: torch.Tensor
    value: torch.Tensor


@dataclass
class Moments:
    """The two running averages of Adam for one weight."""

    m: torch.Tensor
    v: torch.Tensor

    @classmethod
    def like(cls, weight: torch.Tensor) -> "Moments":
        return cls(torch.zeros_like(weight), torch.zeros_like(weight))


@dataclass
class Adam:
    lr: float
    step: int
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8

    @property
    def step_size(self) -> float:
        return self.lr / (1 - self.beta1**self.step)

    @property
    def root_correction2(self) -> float:
        return (1 - self.beta2**self.step) ** 0.5

    def apply(self, weight, moments, grad, rows=None) -> None:
        """One step in PyTorch, on all rows or on some."""
        at = slice(None) if rows is None else rows
        m = moments.m[at].lerp(grad, 1 - self.beta1)
        v = self.beta2 * moments.v[at] + (1 - self.beta2) * grad * grad
        moments.m[at], moments.v[at] = m, v
        weight[at] -= self.step_size * m / (v.sqrt() / self.root_correction2 + self.eps)


@dataclass
class Extra:
    """A gradient already computed for some features."""

    features: torch.Tensor
    dec: torch.Tensor
    enc: torch.Tensor


def above(acts, threshold, capacity, shared):
    """The values of `acts` above a threshold: one for each row, or one `shared` by all.

    Returns values and indices, in no order, with room for `capacity` for each threshold, and
    how many there were. Unused room is 0.
    """
    rows, n = acts.shape
    out = 1 if shared else rows
    count = torch.zeros(out, dtype=torch.int32, device=acts.device)
    values = acts.new_zeros(out, capacity)
    indices = torch.zeros(out, capacity, dtype=torch.int64, device=acts.device)
    block = 1024
    kernels.launch(
        kernels.select_kernel, (rows, (n + block - 1) // block),
        acts, threshold.to(acts.dtype), count, values, indices, n, capacity,
        SHARED=shared, BLOCK=block, num_warps=4,
    )  # fmt: skip
    return (values[0], indices[0], count) if shared else (values, indices, count)


def decode(bags: Bags, W_dec, b_dec=None, x=None):
    """Sum of the decoder rows of each bag, plus `b_dec`, minus `x`, and its squared length."""
    n_bags, d_model = len(bags.start) - 1, W_dec.shape[1]
    if not uses_triton(W_dec):
        out = F.embedding_bag(
            bags.column.long(), W_dec.float(), bags.start[:-1].long(),
            mode="sum", per_sample_weights=bags.value.float(),
        )  # fmt: skip
        out = out if b_dec is None else out + b_dec
        out = out if x is None else out - x
        return out, out.pow(2).sum(-1)
    out = torch.empty(n_bags, d_model, device=W_dec.device)
    loss = torch.empty(n_bags, device=W_dec.device)
    kernels.launch(
        kernels.decode_kernel, (n_bags,),
        bags.start, bags.column, bags.value, W_dec,
        W_dec if b_dec is None else b_dec, W_dec if x is None else x, out, loss, d_model,
        BIAS=b_dec is not None, RESIDUAL=x is not None, **kernels.layout(d_model),
    )  # fmt: skip
    return out, loss


@dataclass
class Gradient:
    """What is known of the gradient before the update."""

    value: torch.Tensor
    b_enc: torch.Tensor
    parallel: torch.Tensor
    square: torch.Tensor


def measure(users: Bags, rows, error, group, x, W_dec, scale: float, norm: bool) -> Gradient:
    """Gradient of the values and of `b_enc`, and squared norm of the gradient of each feature.

    `users` has a bag for each feature: the tokens that use it. `error` is
    [batch, groups, d_model], and a feature of group g gets its gradient from `error[:, g]`.
    """
    n_features, d_model = W_dec.shape
    groups = error.shape[1]
    value = torch.zeros(len(users.value), device=W_dec.device)
    b_enc, parallel, square = torch.zeros(3, n_features, device=W_dec.device)
    if uses_triton(W_dec):
        if len(rows):
            kernels.launch(
                kernels.measure_kernel, (len(rows),),
                rows, users.start, users.column, users.value, error, group, x, W_dec,
                value, b_enc, parallel, square, d_model, scale,
                GROUPS=groups, NORM=norm, **kernels.layout(d_model),
            )  # fmt: skip
        return Gradient(value, b_enc, parallel, square)

    feature = features_of(users)
    row = error_rows(users, feature, group, groups)
    flat = error.reshape(-1, d_model).float()
    for part in torch.arange(len(value), device=value.device).split(2**16):
        product = (flat[row[part]] * W_dec[feature[part]].float()).sum(-1)
        value[part] = torch.where(users.value[part] > 0, product * scale, 0.0)
    b_enc.index_add_(0, feature, value)
    parallel.index_add_(0, feature, value * users.value.float())
    if norm:
        dec, enc = dense_gradient(users, value, error, group, x, scale)
        dec -= parallel[:, None] * W_dec.float()
        square = dec.pow(2).sum(-1) + enc.pow(2).sum(-1) + b_enc.pow(2)
    return Gradient(value, b_enc, parallel, square)


def update(
    users, rows, error, group, x, gradient, scale, clip, extra, weights, moments, low, adam
) -> None:
    """One step of Adam on the features in `rows`, then the decoder rows back to length 1.

    `weights` and `moments` are for W_dec, W_enc and b_enc. `low` has the copies of W_dec and
    W_enc in 16 bits, or None.
    """
    W_dec, W_enc, b_enc = weights
    n_features, d_model = W_dec.shape
    groups = error.shape[1]
    if uses_triton(W_dec):
        slot = group
        if extra is not None:
            slot = torch.full((n_features,), -1, dtype=torch.int32, device=W_dec.device)
            slot[extra.features] = torch.arange(
                len(extra.features), dtype=torch.int32, device=W_dec.device
            )
        dec, enc, bias = moments
        kernels.launch(
            kernels.update_kernel, (len(rows),),
            rows, users.start, users.column, users.value, gradient.value, error, group, x,
            gradient.b_enc, gradient.parallel, clip.reshape(1),
            slot, W_dec if extra is None else extra.dec, W_dec if extra is None else extra.enc,
            W_dec, dec.m, dec.v, W_enc, enc.m, enc.v, b_enc, bias.m, bias.v,
            *(low or (W_dec, W_enc)), d_model, scale,
            adam.beta1, adam.beta2, adam.step_size, adam.root_correction2, adam.eps,
            GROUPS=groups, EXTRA=extra is not None, COPY=low is not None,
            **kernels.layout(d_model),
        )  # fmt: skip
        return

    grad_dec, grad_enc = dense_gradient(users, gradient.value, error, group, x, scale)
    if extra is not None:
        grad_dec[extra.features] += extra.dec
        grad_enc[extra.features] += extra.enc
    grad_dec -= gradient.parallel[:, None] * W_dec
    rows = None if len(rows) == n_features else rows.long()
    at = slice(None) if rows is None else rows
    adam.apply(W_dec, moments[0], grad_dec[at] * clip, rows)
    adam.apply(W_enc, moments[1], grad_enc[at] * clip, rows)
    adam.apply(b_enc, moments[2], gradient.b_enc[at] * clip, rows)
    W_dec[at] /= W_dec[at].norm(dim=-1, keepdim=True) + torch.finfo(torch.float32).eps
    if low is not None:
        low[0].copy_(W_dec)
        low[1].copy_(W_enc)


def features_of(users: Bags) -> torch.Tensor:
    every = torch.arange(len(users.start) - 1, device=users.start.device)
    return every.repeat_interleave(users.start.diff().long())


def error_rows(users, feature, group, groups):
    token = users.column.long()
    return token if groups == 1 else token * groups + group[feature].long()


def dense_gradient(users, grad_value, error, group, x, scale):
    def total(row, matrix, weight):
        return F.embedding_bag(
            row, matrix, users.start[:-1].long(), mode="sum", per_sample_weights=weight
        )

    row = error_rows(users, features_of(users), group, error.shape[1])
    dec = total(row, error.reshape(-1, x.shape[1]).float(), users.value.float() * scale)
    return dec, total(users.column.long(), x.float(), grad_value)
