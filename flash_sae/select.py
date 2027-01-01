"""The largest activations, exactly.

`torch.topk` reads its input several times. Here a sample sets a threshold a little below the
k-th largest value, one pass keeps what is above it, and `torch.topk` runs on what is left:
a few times k numbers in place of all of them. The idea is that of Prof-K (arXiv 2608.12573).
The result is always exact: when the threshold was too high or too low, which the count of the
values kept shows, the full `torch.topk` runs.
"""

import math

import torch

from flash_sae import backend

ROW_SAMPLE, BATCH_SAMPLE = 2**13, 2**17


def rank_and_capacity(n: int, k: int, sample: int) -> tuple[int, int]:
    """Which value of the sample is the threshold, and how many values to leave room for."""
    expected = sample * k / n
    rank = math.ceil(expected + 4 * math.sqrt(expected)) + 1
    return rank, min(n, max(2 * k, math.ceil(n / sample * (rank + 6 * math.sqrt(rank)))))


def top_rows(acts: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The k largest of each row of `acts`, which is never negative. A 0 can have any index."""
    rows, n = acts.shape
    stride = n // ROW_SAMPLE
    if stride < 2 or not backend.uses_triton(acts):
        return torch.topk(acts, k, dim=-1, sorted=False)
    sample = acts[:, stride // 2 :: stride]
    rank, capacity = rank_and_capacity(n, k, sample.shape[1])
    if 2 * capacity > n:
        return torch.topk(acts, k, dim=-1, sorted=False)
    threshold = torch.topk(sample, rank, dim=-1).values[:, -1].contiguous()
    values, indices, count = backend.above(acts, threshold, capacity, shared=False)
    values, place = torch.topk(values, k, dim=-1, sorted=False)
    indices = indices.gather(1, place)
    missed = (count > capacity) | ((count < k) & (threshold > 0))
    if missed.any():
        missed = missed.nonzero()[:, 0]
        again = torch.topk(acts[missed], k, dim=-1, sorted=False)
        values[missed], indices[missed] = again.values, again.indices
    return values, indices


def top_batch(acts: torch.Tensor, total: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The `total` largest of the whole matrix that are above 0, with their flat index."""
    flat = acts.reshape(-1)
    n = flat.numel()
    total = min(total, n)
    stride = n // BATCH_SAMPLE
    if stride >= 2 and backend.uses_triton(acts):
        # A step with no factor in common with the row length visits every feature
        while math.gcd(stride, acts.shape[1]) > 1:
            stride -= 1
        sample = flat[stride // 2 :: stride]
        rank, capacity = rank_and_capacity(n, total, sample.numel())
        if stride > 1 and 2 * capacity < n and rank < sample.numel():
            threshold = torch.topk(sample, rank).values.min().reshape(1)
            values, indices, count = backend.above(acts, threshold, capacity, shared=True)
            count, low = count.item(), threshold.item()
            if count <= capacity and (count >= total or low == 0):
                values, indices = values[:count], indices[:count]
                if count > total:
                    values, place = torch.topk(values, total, sorted=False)
                    indices = indices[place]
                return values, indices
    values, indices = torch.topk(flat, total, sorted=False)
    used = values > 0
    return values[used], indices[used]
