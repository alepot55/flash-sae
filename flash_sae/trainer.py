"""The training step."""

import torch

from flash_sae import backend
from flash_sae.backend import Adam, Bags, Extra, Moments
from flash_sae.sae import SAE
from flash_sae.select import top_batch, top_rows


class Trainer:
    """
    Trains a `SAE` by the recipe of Gao et al. 2024: squared error, an auxiliary loss for the
    features that no token uses (AuxK), Adam, clipped gradient, decoder rows of length 1.
    A step gives the weights that the trainers of dictionary_learning give.

        trainer = Trainer(sae, steps=10_000)
        for x in activations:          # [tokens, d_model]
            stats = trainer.step(x)
        stats["mse"].item()

    steps               length of the training. The rate goes up from 0 over `warmup_steps` and
                        down to 0 from step `decay_start`, if there is one.
    lr                  2e-4 / sqrt(n_features / 16384) unless given.
    dtype               precision of the matrix products and of what the kernels gather. The
                        weights and Adam are always in 32 bits. bfloat16 on a GPU that has it,
                        else float32.
    clip_grad_norm      None does not clip.
    group_weights       weight of the error of each Matryoshka prefix. All the same by default,
                        with sum 1.
    lazy_adam           updates only the features used in the batch, as torch.optim.SparseAdam.
                        Not the same as Adam, which also moves the others by their momentum.
    aux_coef, aux_k     weight of AuxK, and how many unused features try to rebuild the error.
    dead_after          tokens without a use after which a feature is dead.
    threshold_start     step from which `sae.threshold` follows the smallest activation kept.
    """

    def __init__(
        self,
        sae: SAE,
        steps: int | None = None,
        lr: float | None = None,
        warmup_steps: int = 1000,
        decay_start: int | None = None,
        dtype: torch.dtype | None = None,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        clip_grad_norm: float | None = 1.0,
        group_weights: tuple[float, ...] | None = None,
        lazy_adam: bool = False,
        aux_coef: float = 1 / 32,
        aux_k: int | None = None,
        dead_after: int = 10_000_000,
        threshold_start: int = 1000,
        threshold_beta: float = 0.999,
    ):
        if decay_start is not None and (steps is None or not warmup_steps <= decay_start < steps):
            raise ValueError("decay_start needs steps, and warmup_steps <= decay_start < steps")
        self.sae, self.steps = sae, steps
        self.lr = 2e-4 / (sae.n_features / 2**14) ** 0.5 if lr is None else lr
        self.warmup_steps, self.decay_start = warmup_steps, decay_start
        self.betas, self.eps, self.clip_grad_norm = betas, eps, clip_grad_norm
        self.lazy_adam, self.aux_coef = lazy_adam, aux_coef
        self.aux_k = sae.d_model // 2 if aux_k is None else aux_k
        self.dead_after = dead_after
        self.threshold_start, self.threshold_beta = threshold_start, threshold_beta
        self.steps_done, self.tokens_seen = 0, 0

        device = sae.W_dec.device
        if dtype is None:
            native = device.type == "cuda" and torch.cuda.is_bf16_supported(
                including_emulation=False
            )
            dtype = torch.bfloat16 if native else torch.float32
        self.dtype = dtype
        sizes = torch.tensor(sae.groups, device=device)
        self.group_start = sizes.cumsum(0) - sizes
        self.group = torch.arange(len(sizes), dtype=torch.int32, device=device)
        self.group = self.group.repeat_interleave(sizes)
        weights = group_weights or [1 / len(sizes)] * len(sizes)
        if len(weights) != len(sizes):
            raise ValueError(f"{len(sizes)} groups but {len(weights)} weights")
        self.group_weights = torch.tensor(weights, device=device)
        self.since_used = torch.zeros(sae.n_features, dtype=torch.int64, device=device)
        self.moments = [Moments.like(w.data) for w in (sae.W_dec, sae.W_enc, sae.b_enc, sae.b_dec)]
        self.low = None
        self.refresh()

    def refresh(self) -> None:
        """Copies the weights again in 16 bits. Call it after changing them by hand."""
        if self.dtype != torch.float32:
            self.low = (self.sae.W_dec.data.to(self.dtype), self.sae.W_enc.data.to(self.dtype))

    def rate(self, step: int) -> float:
        if step < self.warmup_steps:
            return self.lr * step / self.warmup_steps
        if self.decay_start is not None and step >= self.decay_start:
            return self.lr * (self.steps - step) / (self.steps - self.decay_start)
        return self.lr

    @torch.no_grad()
    def step(self, x: torch.Tensor) -> dict[str, torch.Tensor | float]:
        """One step on [tokens, d_model]. The numbers it returns wait for the GPU when read."""
        sae = self.sae
        x = x.to(sae.W_dec.device, torch.float32).contiguous()
        if self.steps_done == 0:
            sae.b_dec.data.copy_(geometric_median(x))
        W_dec, W_enc = self.low or (sae.W_dec.data, sae.W_enc.data)
        tokens = len(x)
        scale = 2 / tokens

        # 1. Encoder
        centred = (x - sae.b_dec).to(self.dtype)
        acts = torch.addmm(sae.b_enc.to(self.dtype), centred, W_enc.T).relu_()
        by_token, token = self.select(acts)
        if self.steps_done > self.threshold_start:
            self.follow_threshold(by_token)

        # 2. Decoder and error
        error, mse, total = self.errors(by_token, x, W_dec)
        gathered = error.to(self.dtype)

        # 3. The same entries, sorted by feature
        feature, order = by_token.column.sort()
        count = torch.bincount(feature, minlength=sae.n_features)
        start = torch.cat([count.new_zeros(1), count.cumsum(0)]).int()
        users = Bags(start, token[order], by_token.value[order])
        used = torch.zeros(sae.n_features, dtype=torch.bool, device=x.device)
        used[feature[users.value > 0].long()] = True
        # The features with most tokens take longest: they start first
        rows = count.argsort(descending=True).int()
        visited = rows[: int((count > 0).sum())]

        # 4. Features that no token uses
        self.tokens_seen += tokens
        self.since_used += tokens
        self.since_used[used] = 0
        extra, aux, dead = None, 0.0, 0
        if self.tokens_seen >= self.dead_after:
            unused = (self.since_used >= self.dead_after).nonzero()[:, 0]
            dead = len(unused)
            if dead and self.aux_coef > 0:
                aux, extra, extra_grad = self.auxiliary(acts, unused, total, centred, W_dec)
        del acts

        # 5. Gradient of the values and the biases, and its norm
        clips = self.clip_grad_norm is not None
        gradient = backend.measure(
            users, visited, gathered, self.group, centred, W_dec, scale, norm=clips
        )
        if extra is not None:
            gradient.b_enc[unused] += extra_grad.b_enc
            gradient.parallel[unused] += extra_grad.parallel
            gradient.square[unused] += extra_grad.square
        grad_b_dec = error[:, 0].sum(0) * scale - gradient.b_enc @ sae.W_enc
        clip = torch.ones((), device=x.device)
        stats = {}
        if clips:
            norm = (gradient.square.sum() + grad_b_dec.pow(2).sum()).sqrt()
            clip = (self.clip_grad_norm / (norm + 1e-6)).clamp(max=1.0)
            stats["grad_norm"] = norm

        # 6. Gradient, Adam and unit norm, one feature at a time
        lr = self.rate(self.steps_done)
        adam = Adam(lr, self.steps_done + 1, *self.betas, self.eps)
        if self.lazy_adam:
            # `visited` also has features that were selected with a value of 0
            if extra is not None:
                used[unused] = True
            rows = rows[used[rows.long()]]
        weights = (sae.W_dec.data, sae.W_enc.data, sae.b_enc.data)
        backend.update(
            users, rows, gathered, self.group, centred, gradient, scale, clip, extra,
            weights, self.moments[:3], self.low, adam,
        )  # fmt: skip
        adam.apply(sae.b_dec.data, self.moments[3], grad_b_dec * clip)

        self.steps_done += 1
        return stats | {
            "mse": mse,
            "aux": aux,
            "dead": dead,
            "l0": (by_token.value > 0).sum() / tokens,
            "lr": lr,
        }

    def select(self, acts: torch.Tensor) -> tuple[Bags, torch.Tensor]:
        """The activations kept, a bag for each token and group, and the token of each one."""
        tokens, n = acts.shape
        groups = len(self.sae.groups)
        if self.sae.variant == "topk":
            k = self.sae.k
            values, indices = top_rows(acts, k)
            token = torch.arange(tokens, dtype=torch.int32, device=acts.device)
            token = token.repeat_interleave(k)
            if groups == 1:
                start = torch.arange(0, tokens * k + 1, k, dtype=torch.int32, device=acts.device)
                return Bags(start, indices.reshape(-1).int(), values.reshape(-1)), token
            values, place = values.reshape(-1), token * n + indices.reshape(-1)
        else:
            values, place = top_batch(acts, self.sae.k * tokens)
        place, order = place.sort()
        first = torch.arange(tokens, device=acts.device)[:, None] * n + self.group_start
        first = torch.cat([first.reshape(-1), first.new_tensor([tokens * n])])
        start = torch.searchsorted(place, first).int()
        return Bags(start, (place % n).int(), values[order]), (place // n).int()

    def errors(self, by_token: Bags, x: torch.Tensor, W_dec: torch.Tensor):
        """What each feature gets its gradient from, the loss, and the error of the whole SAE."""
        groups = len(self.sae.groups)
        if groups == 1:
            error, square = backend.decode(by_token, W_dec, self.sae.b_dec.data, x)
            weight = self.group_weights[0]
            weighted = error if weight == 1 else error * weight
            return weighted[:, None], square.mean() * weight, error
        parts, _ = backend.decode(by_token, W_dec)
        error = parts.view(len(x), groups, -1).cumsum_(1)
        error += (self.sae.b_dec - x)[:, None]
        mse = (error.pow(2).sum(-1).mean(0) * self.group_weights).sum()
        total = error[:, -1].clone()
        # A feature takes part in its own prefix and in all the longer ones
        error *= self.group_weights[:, None]
        for i in reversed(range(groups - 1)):
            error[:, i] += error[:, i + 1]
        return error, mse, total

    def auxiliary(self, acts, unused, error, centred, W_dec):
        """AuxK: the unused features try to rebuild what the others missed."""
        acts = acts[:, unused]
        k = min(self.aux_k, len(unused))
        values, indices = torch.topk(acts, k, dim=-1, sorted=False)
        acts = torch.zeros_like(acts).scatter_(-1, indices, values)
        W_dec = W_dec[unused]
        spread = (error - error.mean(0)).pow(2).sum()
        miss = (acts @ W_dec).float() + error
        aux = (miss.pow(2).sum() / spread).nan_to_num(0.0)
        push = (miss * (2 * self.aux_coef / spread)).nan_to_num(0.0).to(self.dtype)
        grad_acts = (push @ W_dec.T) * (acts > 0)
        dec, enc = (acts.T @ push).float(), (grad_acts.T @ centred).float()
        W_dec = W_dec.float()
        b_enc = grad_acts.float().sum(0)
        parallel = (dec * W_dec).sum(-1)
        turn = dec - parallel[:, None] * W_dec
        square = turn.pow(2).sum(-1) + enc.pow(2).sum(-1) + b_enc.pow(2)
        return aux, Extra(unused, dec, enc), backend.Gradient(None, b_enc, parallel, square)

    def follow_threshold(self, by_token: Bags) -> None:
        values = by_token.value.float()
        values = values.masked_fill(values <= 0, torch.inf)
        if self.sae.variant == "topk":
            smallest = values.view(-1, self.sae.k).amin(1).mean()
        else:
            smallest = values.amin() if len(values) else values.new_zeros(())
        old = self.sae.threshold
        moved = torch.lerp(smallest, old, self.threshold_beta)
        old.copy_(torch.where(old < 0, smallest, moved))

    def state_dict(self) -> dict:
        """What a later `load_state_dict` needs to go on, besides the weights of the SAE."""
        return {
            "steps_done": self.steps_done,
            "tokens_seen": self.tokens_seen,
            "since_used": self.since_used,
            "moments": [(moments.m, moments.v) for moments in self.moments],
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict) -> None:
        self.steps_done, self.tokens_seen = state["steps_done"], state["tokens_seen"]
        self.since_used.copy_(state["since_used"])
        for moments, (m, v) in zip(self.moments, state["moments"], strict=True):
            moments.m.copy_(m)
            moments.v.copy_(v)
        self.refresh()


def geometric_median(x: torch.Tensor, rounds: int = 100, tolerance: float = 1e-5) -> torch.Tensor:
    """The point with the smallest sum of distances from the rows of x."""
    guess = x.mean(0)
    before = torch.zeros_like(guess)
    for _ in range(rounds):
        before = guess
        weights = 1 / (x - guess).norm(dim=1).clamp(min=1e-12)
        guess = (weights[:, None] * x).sum(0) / weights.sum()
        if (guess - before).norm() < tolerance:
            break
    return guess
