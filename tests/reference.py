"""The training step written the obvious way: dense matrices, autograd, torch.optim.Adam."""

import torch

from flash_sae.trainer import geometric_median


class Reference:
    def __init__(self, sae, trainer):
        self.sae, self.t = sae, trainer
        self.weights = [w.detach().clone().requires_grad_() for w in sae.parameters()]
        self.adam = torch.optim.Adam(self.weights, lr=0, betas=trainer.betas, eps=trainer.eps)
        self.since_used = torch.zeros(sae.n_features, device=sae.W_dec.device)
        self.steps = 0

    def step(self, x):
        t, sae = self.t, self.sae
        W_dec, W_enc, b_enc, b_dec = self.weights
        if self.steps == 0:
            b_dec.data = geometric_median(x)
        acts = torch.relu((x - b_dec) @ W_enc.T + b_enc)
        if sae.variant == "topk":
            top = acts.topk(sae.k, dim=-1)
            kept = torch.zeros_like(acts).scatter(-1, top.indices, top.values)
        else:
            top = acts.view(-1).topk(sae.k * len(x))
            kept = torch.zeros_like(acts).view(-1).scatter(0, top.indices, top.values)
            kept = kept.view_as(acts)
        x_hat, mse = b_dec, 0
        parts = zip(kept.split(sae.groups, 1), W_dec.split(sae.groups), t.group_weights)
        for part, rows, weight in parts:
            x_hat = x_hat + part @ rows
            mse = mse + weight * (x - x_hat).pow(2).sum(-1).mean()
        self.since_used += len(x)
        self.since_used[(kept > 0).any(0)] = 0
        dead = self.since_used >= t.dead_after
        aux = 0
        if t.aux_coef and dead.any():
            residual = (x - x_hat).detach()
            top = torch.where(dead, acts, -torch.inf).topk(min(t.aux_k, int(dead.sum())), dim=-1)
            attempt = torch.zeros_like(acts).scatter(-1, top.indices, top.values) @ W_dec
            aux = (residual - attempt).pow(2).sum() / (residual - residual.mean(0)).pow(2).sum()
        (mse + t.aux_coef * aux).backward()
        W_dec.grad -= (W_dec.grad * W_dec).sum(-1, keepdim=True) * W_dec.detach()
        norm = None
        if t.clip_grad_norm is not None:
            norm = torch.nn.utils.clip_grad_norm_(self.weights, t.clip_grad_norm)
        self.adam.param_groups[0]["lr"] = t.rate(self.steps)
        self.adam.step()
        self.adam.zero_grad()
        with torch.no_grad():
            W_dec /= W_dec.norm(dim=-1, keepdim=True)
        self.steps += 1
        aux = torch.as_tensor(aux).item()
        return dict(mse=mse.item(), aux=aux, dead=int(dead.sum()), grad_norm=norm)
