"""PCNet for four-look VV/VH flood mapping. Inference only."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


class Prediction(NamedTuple):
    initial: torch.Tensor
    probability: torch.Tensor
    flood: torch.Tensor


def conv_block(cin, cout):
    return (nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.GroupNorm(8, cout), nn.ReLU())


def block(cin, cout):
    return nn.Sequential(*conv_block(cin, cout), *conv_block(cout, cout))


class AttentionGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        half = channels // 2

        def project():
            return nn.Sequential(nn.Conv2d(channels, half, 1, bias=False),
                                 nn.GroupNorm(8, half))

        self.g, self.s = project(), project()
        self.psi = nn.Sequential(nn.ReLU(), nn.Conv2d(half, 1, 1, bias=False),
                                 nn.Sigmoid())

    def forward(self, upsampled, skip):
        return skip * self.psi(self.g(upsampled) + self.s(skip))


def consistency(raw):
    """12 descriptors from unscaled signed CSEF groups, shape N x 2 x 8 x H x W."""
    pos = raw.relu().mean(2)
    neg = (-raw).relu().mean(2)
    signed, total = pos - neg, pos + neg
    vv, vh = signed.split(1, dim=1)
    return torch.cat((pos, neg, total - signed.abs(), signed / (total + 0.03),
                      pos.amin(1, keepdim=True), neg.amin(1, keepdim=True),
                      (vv - vh).abs(), vv * vh), dim=1)


class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.post = nn.Sequential(*conv_block(2, 32))
        self.delta = nn.Sequential(*conv_block(2, 32))
        self.kl = nn.Sequential(*conv_block(2, 32))
        self.csef = nn.Sequential(nn.Conv2d(16, 8, 1), nn.ReLU(), nn.Conv2d(8, 32, 1))
        self.path = nn.Sequential(
            nn.Conv2d(12, 16, 1, bias=False), nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1, bias=False), nn.GroupNorm(4, 16),
            nn.SiLU(), nn.Conv2d(16, 32, 1, bias=False))
        self.refine = nn.Sequential(*conv_block(32, 32))

    def forward(self, post, delta, kl, bands, evidence):
        obs = self.post(post) + self.delta(delta)
        return self.refine(obs + self.kl(kl) + self.csef(bands) + self.path(evidence))


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.inc = Fusion()
        self.down = nn.ModuleList(block(c, 2 * c) for c in (32, 64, 128))
        widths = (128, 64, 32)
        self.reduce = nn.ModuleList(nn.Conv2d(2 * c, c, 1) for c in widths)
        self.gates = nn.ModuleList(AttentionGate(c) for c in widths)
        self.up = nn.ModuleList(block(2 * c, c) for c in widths)
        self.head = nn.Conv2d(32, 1, 1)

    def forward(self, post, delta, kl, bands, evidence):
        x = self.inc(post, delta, kl, bands, evidence)
        skips = []
        for stage in self.down:
            skips.append(x)
            x = stage(F.max_pool2d(x, 2))
        for reduce, att, stage, skip in zip(self.reduce, self.gates, self.up, reversed(skips)):
            x = reduce(F.interpolate(x, size=skip.shape[-2:], mode="bilinear",
                                     align_corners=False))
            x = stage(torch.cat((att(x, skip), x), dim=1))
        return self.head(x), x


def box_sum(x, k):
    return F.avg_pool2d(x, kernel_size=k, stride=1, padding=k // 2, divisor_override=1)


def contrast(p, k):
    # Neither the center nor the padded pixels count as neighbors.
    count = (box_sum(torch.ones_like(p), k) - 1).clamp_min(1)
    return (box_sum(p, k) - p) / count - p


def balance(scores, z):
    """Apply the two one-sided routes and halve the net shift per window."""
    p = z.sigmoid()
    eligible = (p >= 0.25) & (p <= 0.75)
    active = torch.cat((eligible & (z <= 0), eligible & (z > 0)), dim=1)
    amounts = (2.0 * scores.tanh()).clamp_min(0) * active
    sums = amounts.sum((-2, -1), keepdim=True)
    other = sums.flip(1)
    ratio = torch.where(sums > other, other / sums.clamp_min(1e-20), 1.0)
    amounts = amounts * (0.5 + 0.5 * ratio)
    return amounts[:, :1] - amounts[:, 1:]


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        # Retain all 67 inputs for checkpoint parity, including 12 zero channels.
        self.layers = nn.Sequential(
            nn.Conv2d(67, 16, 1), nn.SiLU(), nn.Conv2d(16, 8, 3, padding=1),
            nn.SiLU(), nn.Conv2d(8, 2, 1))
        self.offset = nn.Conv2d(15, 2, 1)

    @staticmethod
    def prior(z, log_kl, pos, neg):
        strength = ((-torch.expm1(-log_kl.clamp_min(0))) * (pos - neg).abs()
                    / (pos + neg + 0.03)).mean(1, keepdim=True)
        return torch.where(z > 0, 1.0 - strength, strength)

    def forward(self, z, decoder, post, delta, kl, evidence, gsw, kl_mean, kl_sd):
        valid = (gsw >= 0) & (gsw <= 100) & gsw.isfinite()
        water = torch.where(valid, gsw.float() * 0.01, 0.0)
        local = box_sum(water, 7) / box_sum(valid.float(), 7).clamp_min(1)
        p = z.sigmoid()
        nearby = torch.cat((contrast(p, 3), contrast(p, 7)), dim=1)
        zeros = torch.zeros_like(evidence)
        x = torch.cat((decoder, p, nearby, post, delta, kl, evidence, water, local, zeros), 1)
        residual = balance(self.layers(x), z)
        pos, neg = evidence[:, :2], evidence[:, 2:4]
        prior = self.prior(z, kl * kl_sd + kl_mean, pos, neg)
        gate = torch.cat((z.abs(), residual.abs(), nearby, delta, kl, pos, neg,
                          water, local, prior), dim=1)
        scores = self.offset(gate)
        score = torch.where(z <= 0, scores[:, :1], scores[:, 1:])
        shift = (2.0 * torch.tanh(score / 2.0)).double()

        # The evaluation code recomputes the mixing weight in double precision.
        log_kl = kl.double() * kl_sd.double() + kl_mean.double()
        b = self.prior(z, log_kl, pos.double(), neg.double())
        weight = b * shift.exp() / (1.0 + b * shift.expm1())
        base = z.double().sigmoid()
        probability = base + weight * ((z + residual).double().sigmoid() - base)
        veto = (gsw > 60) & (gsw <= 100)
        return Prediction(base, probability, (probability > 0.5) & ~veto)


class PCNet(nn.Module):
    """Inputs are standardized NCHW tensors in VV,VH order plus GSW percent."""
    def __init__(self):
        super().__init__()
        self.core = Backbone()
        self.correction = Correction()
        for name in ("kl_mean", "kl_sd", "scale"):
            self.register_buffer(name, torch.ones(1, 2, 1, 1))

    def forward(self, post, delta, kl, csef, gsw):
        if post.ndim != 4 or post.shape[1] != 2 or min(post.shape[-2:]) < 8:
            raise ValueError("Expected N x 2 x H x W input with H,W >= 8")
        n, _, h, w = post.shape
        if delta.shape != post.shape or kl.shape != post.shape:
            raise ValueError("Intensity, delta and KL tensors must have the same shape")
        if csef.shape != (n, 16, h, w) or gsw.shape != (n, 1, h, w):
            raise ValueError("CSEF needs 16 channels and GSW needs one on the same grid")
        evidence = consistency((csef.unflatten(1, (2, 8))) * self.scale.unsqueeze(2))
        z, decoder = self.core(post, delta, kl, csef, evidence)
        return self.correction(z, decoder, post, delta, kl, evidence, gsw,
                               self.kl_mean, self.kl_sd)


def load_model(dataset, seed=42, device="cpu"):
    """Load one fitted model. The paper averages metrics over independently fitted models."""
    if dataset not in ("urban", "siwo") or seed not in (42, 43):
        raise ValueError("Use urban or siwo and seed 42 or 43")
    directory = Path(__file__).resolve().parents[1] / "weights"
    name = f"{dataset}_{seed}.pt"
    entries = (directory / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    expected = [digest for digest, path in (line.split() for line in entries)
                if path == "weights/" + name]
    if len(expected) != 1:
        raise ValueError(f"Expected exactly one SHA-256 entry for {name}")
    data = (directory / name).read_bytes()
    if sha256(data).hexdigest() != expected[0]:
        raise ValueError(f"SHA-256 mismatch for {name}")
    state = torch.load(BytesIO(data), weights_only=True, map_location="cpu")
    model = PCNet()
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)
