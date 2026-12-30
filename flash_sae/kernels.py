"""The Triton kernels.

`select`   keeps what is above a threshold, in one read of the activations
`decode`   adds up the decoder rows in use, and subtracts the input
`measure`  for each feature, what its gradient needs: the gradient of its values, and its norm
`update`   for each feature, gradient, Adam and unit norm, without storing the gradient

The last two run one program for each feature. The tokens that use it are entries
`start[f]:start[f + 1]` of a list sorted by feature.
"""

import triton
import triton.language as tl


def launch(kernel, grid, *args, **options):
    """Every launch goes through here, so that the tests can run the kernels without a GPU."""
    kernel[grid](*args, **options)


def layout(d_model: int) -> dict:
    """One program holds a whole row: at most 16 numbers for each thread."""
    width = triton.next_power_of_2(d_model)
    return dict(WIDTH=width, num_warps=min(16, max(1, width // 512)))


@triton.jit
def select_kernel(
    acts_ptr,  # [rows, n]
    threshold_ptr,  # [rows], or [1] with SHARED
    count_ptr,  # [rows], or [1] with SHARED. Starts at 0
    value_ptr,  # [rows, capacity], or [capacity] with SHARED
    index_ptr,  # the same. Index in the row, or in the whole matrix with SHARED
    n,
    capacity,
    SHARED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    out = 0 if SHARED else row
    acts = tl.load(acts_ptr + row.to(tl.int64) * n + offsets, mask=offsets < n, other=0.0)
    keep = (acts > tl.load(threshold_ptr + out)) & (offsets < n)
    ones = keep.to(tl.int32)
    found = tl.sum(ones, axis=0)
    if found > 0:
        first = tl.atomic_add(count_ptr + out, found, sem="relaxed")
        place = first + tl.cumsum(ones, axis=0) - 1
        keep = keep & (place < capacity)
        place = out * capacity + place
        tl.store(value_ptr + place, acts, mask=keep)
        index = offsets.to(tl.int64)
        if SHARED:
            index = index + row.to(tl.int64) * n
        tl.store(index_ptr + place, index, mask=keep)


@triton.jit
def decode_kernel(
    start_ptr,  # [bags + 1]
    feature_ptr,  # [entries]
    value_ptr,  # [entries]
    W_dec_ptr,  # [n_features, d_model]
    b_dec_ptr,  # [d_model]
    x_ptr,  # [bags, d_model], read only with RESIDUAL
    out_ptr,  # [bags, d_model]
    loss_ptr,  # [bags], written only with RESIDUAL
    d_model,
    BIAS: tl.constexpr,
    RESIDUAL: tl.constexpr,
    WIDTH: tl.constexpr,
):
    bag = tl.program_id(0)
    columns = tl.arange(0, WIDTH)
    inside = columns < d_model
    total = tl.zeros([WIDTH], dtype=tl.float32)
    if BIAS:
        total = tl.load(b_dec_ptr + columns, mask=inside, other=0.0).to(tl.float32)
    for entry in range(tl.load(start_ptr + bag), tl.load(start_ptr + bag + 1)):
        feature = tl.load(feature_ptr + entry).to(tl.int64)
        value = tl.load(value_ptr + entry).to(tl.float32)
        row = tl.load(W_dec_ptr + feature * d_model + columns, mask=inside, other=0.0)
        total += value * row.to(tl.float32)
    place = bag.to(tl.int64) * d_model + columns
    if RESIDUAL:
        total -= tl.load(x_ptr + place, mask=inside, other=0.0).to(tl.float32)
        tl.store(loss_ptr + bag, tl.sum(total * total, axis=0))
    tl.store(out_ptr + place, total, mask=inside)


@triton.jit
def measure_kernel(
    rows_ptr,  # [rows]: the features to visit
    start_ptr,  # [n_features + 1]
    token_ptr,  # [entries]
    value_ptr,  # [entries]
    error_ptr,  # [batch, groups, d_model]
    group_ptr,  # [n_features], read only when GROUPS > 1
    x_ptr,  # [batch, d_model]
    W_dec_ptr,  # [n_features, d_model]
    grad_value_ptr,  # [entries] (out)
    grad_b_enc_ptr,  # [n_features] (out)
    parallel_ptr,  # [n_features] (out): decoder gradient along the decoder row
    square_ptr,  # [n_features] (out): squared norm of the three gradients
    d_model,
    scale,
    GROUPS: tl.constexpr,
    NORM: tl.constexpr,
    WIDTH: tl.constexpr,
):
    feature = tl.load(rows_ptr + tl.program_id(0)).to(tl.int64)
    columns = tl.arange(0, WIDTH)
    inside = columns < d_model
    direction = tl.load(W_dec_ptr + feature * d_model + columns, mask=inside, other=0.0)
    direction = direction.to(tl.float32)
    errors = error_ptr
    if GROUPS > 1:
        errors += tl.load(group_ptr + feature).to(tl.int64) * d_model
    grad_dec = tl.zeros([WIDTH], dtype=tl.float32)
    grad_enc = tl.zeros([WIDTH], dtype=tl.float32)
    grad_bias = 0.0
    parallel = 0.0
    for entry in range(tl.load(start_ptr + feature), tl.load(start_ptr + feature + 1)):
        token = tl.load(token_ptr + entry).to(tl.int64)
        value = tl.load(value_ptr + entry).to(tl.float32)
        error = tl.load(errors + token * GROUPS * d_model + columns, mask=inside, other=0.0)
        error = error.to(tl.float32) * scale
        # A value of 0 was cut by ReLU: nothing flows back
        grad_value = tl.where(value > 0, tl.sum(error * direction, axis=0), 0.0)
        tl.store(grad_value_ptr + entry, grad_value)
        grad_bias += grad_value
        parallel += value * grad_value
        if NORM:
            x = tl.load(x_ptr + token * d_model + columns, mask=inside, other=0.0)
            grad_dec += value * error
            grad_enc += grad_value * x.to(tl.float32)
    tl.store(grad_b_enc_ptr + feature, grad_bias)
    tl.store(parallel_ptr + feature, parallel)
    if NORM:
        grad_dec -= parallel * direction
        square = tl.sum(grad_dec * grad_dec + grad_enc * grad_enc, axis=0)
        tl.store(square_ptr + feature, square + grad_bias * grad_bias)


@triton.jit
def update_kernel(
    rows_ptr,
    start_ptr,
    token_ptr,
    value_ptr,
    grad_value_ptr,
    error_ptr,
    group_ptr,
    x_ptr,
    grad_b_enc_ptr,
    parallel_ptr,
    clip_ptr,  # [1]
    slot_ptr,  # [n_features]: row of the extra gradient, or -1. Read only with EXTRA
    extra_dec_ptr,  # [slots, d_model]
    extra_enc_ptr,  # [slots, d_model]
    W_dec_ptr,
    m_dec_ptr,
    v_dec_ptr,
    W_enc_ptr,
    m_enc_ptr,
    v_enc_ptr,
    b_enc_ptr,
    m_b_ptr,
    v_b_ptr,
    low_dec_ptr,  # copies of the weights in 16 bits, written only with COPY
    low_enc_ptr,
    d_model,
    scale,
    beta1,
    beta2,
    step_size,
    root_correction2,
    eps,
    GROUPS: tl.constexpr,
    EXTRA: tl.constexpr,
    COPY: tl.constexpr,
    WIDTH: tl.constexpr,
):
    feature = tl.load(rows_ptr + tl.program_id(0)).to(tl.int64)
    columns = tl.arange(0, WIDTH)
    inside = columns < d_model
    place = feature * d_model + columns
    errors = error_ptr
    if GROUPS > 1:
        errors += tl.load(group_ptr + feature).to(tl.int64) * d_model

    grad_dec = tl.zeros([WIDTH], dtype=tl.float32)
    grad_enc = tl.zeros([WIDTH], dtype=tl.float32)
    for entry in range(tl.load(start_ptr + feature), tl.load(start_ptr + feature + 1)):
        token = tl.load(token_ptr + entry).to(tl.int64)
        value = tl.load(value_ptr + entry).to(tl.float32) * scale
        grad_value = tl.load(grad_value_ptr + entry)
        error = tl.load(errors + token * GROUPS * d_model + columns, mask=inside, other=0.0)
        x = tl.load(x_ptr + token * d_model + columns, mask=inside, other=0.0)
        grad_dec += value * error.to(tl.float32)
        grad_enc += grad_value * x.to(tl.float32)
    if EXTRA:
        slot = tl.load(slot_ptr + feature).to(tl.int64)
        if slot >= 0:
            grad_dec += tl.load(extra_dec_ptr + slot * d_model + columns, mask=inside, other=0.0)
            grad_enc += tl.load(extra_enc_ptr + slot * d_model + columns, mask=inside, other=0.0)

    clip = tl.load(clip_ptr)

    # Decoder: only what turns the row counts, then back to length 1
    w = tl.load(W_dec_ptr + place, mask=inside, other=0.0)
    g = (grad_dec - tl.load(parallel_ptr + feature) * w) * clip
    m = tl.load(m_dec_ptr + place, mask=inside, other=0.0)
    v = tl.load(v_dec_ptr + place, mask=inside, other=0.0)
    m = m + (1 - beta1) * (g - m)
    v = beta2 * v + (1 - beta2) * g * g
    w = w - step_size * m / (tl.sqrt(v) / root_correction2 + eps)
    w = w / (tl.sqrt(tl.sum(w * w, axis=0)) + 1.1920929e-07)
    tl.store(m_dec_ptr + place, m, mask=inside)
    tl.store(v_dec_ptr + place, v, mask=inside)
    tl.store(W_dec_ptr + place, w, mask=inside)
    if COPY:
        tl.store(low_dec_ptr + place, w, mask=inside)

    w = tl.load(W_enc_ptr + place, mask=inside, other=0.0)
    g = grad_enc * clip
    m = tl.load(m_enc_ptr + place, mask=inside, other=0.0)
    v = tl.load(v_enc_ptr + place, mask=inside, other=0.0)
    m = m + (1 - beta1) * (g - m)
    v = beta2 * v + (1 - beta2) * g * g
    w = w - step_size * m / (tl.sqrt(v) / root_correction2 + eps)
    tl.store(m_enc_ptr + place, m, mask=inside)
    tl.store(v_enc_ptr + place, v, mask=inside)
    tl.store(W_enc_ptr + place, w, mask=inside)
    if COPY:
        tl.store(low_enc_ptr + place, w, mask=inside)

    g_b = tl.load(grad_b_enc_ptr + feature) * clip
    m_b = tl.load(m_b_ptr + feature)
    v_b = tl.load(v_b_ptr + feature)
    m_b = m_b + (1 - beta1) * (g_b - m_b)
    v_b = beta2 * v_b + (1 - beta2) * g_b * g_b
    tl.store(m_b_ptr + feature, m_b)
    tl.store(v_b_ptr + feature, v_b)
    b = tl.load(b_enc_ptr + feature)
    tl.store(b_enc_ptr + feature, b - step_size * m_b / (tl.sqrt(v_b) / root_correction2 + eps))
