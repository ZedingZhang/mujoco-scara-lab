"""Lightweight action decoders on the same frozen vision-language goal bottleneck."""

import math

import numpy as np
import torch
from torch import nn

from chunk_data import OUT, K

NFE = 8


def mlp(d):
    return nn.Sequential(
        nn.Linear(d, 192),
        nn.SiLU(),
        nn.Linear(192, 192),
        nn.SiLU(),
        nn.Linear(192, 192),
        nn.SiLU(),
        nn.Linear(192, K * 3),
    )


def weighted(error):
    return error.mean() + error[:, -1].mean()


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp(7)

    def forward(self, x, noise=None):
        return self.net(x).reshape(-1, K, 3)

    def loss(self, x, y):
        return weighted((self(x) - y).square())


class ACT(nn.Module):
    """Small conditional VAE with a Transformer posterior and parallel query decoder."""

    def __init__(self):
        super().__init__()
        d = 64
        self.cond = nn.Linear(7, d)
        self.action = nn.Linear(3, d)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.1)
        self.query = nn.Parameter(torch.randn(1, K, d) * 0.1)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, 4, 128, 0.0, "gelu", batch_first=True),
            2,
            enable_nested_tensor=False,
        )
        self.stats = nn.Linear(d, 16)
        self.latent = nn.Linear(8, d)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d, 4, 128, 0.0, "gelu", batch_first=True), 2
        )
        self.out = nn.Linear(d, 3)

    def forward(self, x, noise=None):
        # Mean of the standard normal prior at deployment. Never condition on expert actions.
        z = x.new_zeros((len(x), 8)) if noise is None else noise
        mem = torch.stack((self.cond(x), self.latent(z)), dim=1)
        return self.out(self.decoder(self.query.expand(len(x), -1, -1), mem))

    def loss(self, x, y):
        seq = torch.cat(
            (self.cls.expand(len(x), -1, -1), self.cond(x)[:, None], self.action(y) + self.query),
            dim=1,
        )
        mu, lv = self.stats(self.encoder(seq)[:, 0]).chunk(2, -1)
        z = mu + torch.randn_like(mu) * (lv * 0.5).exp()
        kl = 0.5 * (mu.square() + lv.exp() - lv - 1).sum(1).mean()
        return weighted((self(x, z) - y).abs()) + 0.002 * kl


class Flow(nn.Module):
    """Conditional flow matching, independent Gaussian coupling, Euler integration."""

    def __init__(self):
        super().__init__()
        self.net = mlp(K * 3 + 7 + 9)
        self.register_buffer("freq", math.pi * torch.arange(1, 5, dtype=torch.float32))

    def velocity(self, x, a, t):
        w = t * self.freq
        return self.net(torch.cat([x, a.flatten(1), t, w.cos(), w.sin()], 1)).reshape(-1, K, 3)

    def loss(self, x, y):
        z = torch.randn_like(y)
        t = torch.rand((len(x), 1), device=x.device)
        a = z + (y - z) * t[:, :, None]
        return weighted((self.velocity(x, a, t) - (y - z)).square())

    def forward(self, x, noise=None, steps=NFE):
        a = torch.randn((len(x), K, 3), device=x.device) if noise is None else noise
        dt = 1 / steps
        for j in range(steps):
            a = a + dt * self.velocity(x, a, x.new_full((len(x), 1), j * dt))
        return a


def model(name, device="cuda", weights=False):
    net = {"mlp": MLP, "act": ACT, "flow": Flow}[name]().to(device)
    if weights:
        with np.load(OUT / (name + ".npz")) as f:
            net.load_state_dict({k: torch.from_numpy(v) for k, v in f.items()})
        net.eval()
    return net
