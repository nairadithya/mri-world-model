"""Retry 4 arms on one shared backbone (brief amendment 1).

encoder E: 2x64^3 -> d x 16^3 tokens z_t
temporal T: s_0 = T0(z_0); s_k = T(z_k, s_{k-1}; FiLM(gap_{k-1->k}, action_{k-1->k}))   (action added, amendment 7)
predictor P: zhat_{k+1} = P(s_k; FiLM(gap_k, action_k))
arms: J (EMA-target JEPA), Jreg (VICReg-style, no EMA), R (voxel decoder on zhat), Rmae (masked current-scan
reconstruction; no temporal training), S (block-level supervised head on zhat).
"""
from __future__ import annotations

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("J", "Jreg", "R", "Rmae", "S")
N_FAM = 12


def gn(c):
    return nn.GroupNorm(8 if c % 8 == 0 else 1, c)


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.f = nn.Sequential(nn.Conv3d(c, c, 3, padding=1), gn(c), nn.GELU(), nn.Conv3d(c, c, 3, padding=1), gn(c))

    def forward(self, x):
        return F.gelu(x + self.f(x))


class FiLM(nn.Module):
    def __init__(self, n_in, c):
        super().__init__()
        self.m = nn.Sequential(nn.Linear(n_in, 64), nn.GELU(), nn.Linear(64, 2 * c))
        nn.init.zeros_(self.m[-1].weight); nn.init.zeros_(self.m[-1].bias)

    def forward(self, cond):
        g, b = self.m(cond).chunk(2, -1)
        return (1 + g)[..., None, None, None], b[..., None, None, None]


class SepRes(nn.Module):
    def __init__(self, c, n_cond=0):
        super().__init__()
        self.a = nn.Conv3d(c, c, 1); self.na = gn(c)
        self.dw = nn.Conv3d(c, c, 3, padding=1, groups=c); self.nd = gn(c)
        self.b = nn.Conv3d(c, c, 1); self.nb = gn(c)
        self.film = FiLM(n_cond, c) if n_cond else None

    def forward(self, x, cond=None):
        h = self.na(self.a(x))
        if self.film is not None:
            g, b = self.film(cond); h = h * g + b
        h = F.gelu(h)
        h = F.gelu(self.nd(self.dw(h)))
        return F.gelu(x + self.nb(self.b(h)))


class Encoder(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(2, 32, 3, padding=1), gn(32), nn.GELU(),
            nn.Conv3d(32, 64, 3, stride=2, padding=1), gn(64), nn.GELU(), Res(64),
            nn.Conv3d(64, 128, 3, stride=2, padding=1), gn(128), nn.GELU(), Res(128),
            nn.Conv3d(128, d, 1), gn(d), nn.GELU(), SepRes(d), SepRes(d))

    def forward(self, x):
        return self.net(x)


class Temporal(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.init = SepRes(d)
        self.mix = nn.Conv3d(2 * d, d, 1)
        self.b1, self.b2 = SepRes(d, 2), SepRes(d, 2)

    def forward(self, z, gap, act):
        """z: [B,V,d,...], gap, act: [B,V-1] -> states [B,V,d,...]. The state after visit k has seen the gap and the
        action of every interval up to k, so the growth rate is identifiable from it (amendment 7)."""
        s = [self.init(z[:, 0])]
        cond = torch.stack([gap, act], -1)
        for k in range(1, z.shape[1]):
            c = cond[:, k - 1]
            h = self.mix(torch.cat([z[:, k], s[-1]], 1))
            s.append(self.b2(self.b1(h, c), c))
        return torch.stack(s, 1)


class Predictor(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.b1, self.b2 = SepRes(d, 2), SepRes(d, 2)
        self.out = nn.Conv3d(d, d, 1)

    def forward(self, s, cond):
        return self.out(self.b2(self.b1(s, cond), cond))


class Decoder(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Conv3d(d, 64, 1), gn(64), nn.GELU(),
                                 nn.ConvTranspose3d(64, 32, 2, stride=2), gn(32), nn.GELU(),
                                 nn.ConvTranspose3d(32, 16, 2, stride=2), gn(16), nn.GELU(),
                                 nn.Conv3d(16, 2, 3, padding=1))

    def forward(self, z):
        return self.net(z)


def cln(t):
    """Layer norm over the channel axis (dim 1), no affine."""
    return F.layer_norm(t.movedim(1, -1), (t.shape[1],)).movedim(-1, 1)


def _sample_tokens(z, mask, n, gen=None):
    """n tokens [n,d] of z [N,d,...], drawn uniformly from the tokens where mask [N,n_tok] is True (with replacement,
    no host sync); all tokens when mask is None."""
    tok = z.movedim(1, -1).reshape(-1, z.shape[1]).float()
    if mask is None:
        idx = torch.randint(0, tok.shape[0], (n,), device=tok.device, generator=gen)
    else:
        w = mask.reshape(-1).float()
        idx = torch.multinomial(w + 1e-12 * (w.sum() == 0), n, replacement=True, generator=gen)
    return tok[idx]


def vicreg_terms(z, mask=None, n=4096, gen=None):
    t = _sample_tokens(z, mask, n, gen); t = t - t.mean(0)
    std = torch.sqrt(t.var(0) + 1e-4)
    var = F.relu(1 - std).mean()
    cov = (t.T @ t) / (t.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    return var, (off ** 2).sum() / t.shape[1]


def eff_rank(z, mask=None, n=4096):
    """Entropy rank of n sampled tokens; brain tokens only when mask [N,n_tok] is given (amendment 1 spec)."""
    tok = z.movedim(1, -1).reshape(-1, z.shape[1]).float()
    keep = torch.ones(tok.shape[0], dtype=torch.bool, device=tok.device) if mask is None else mask.reshape(-1)
    tok = tok[keep]
    tok = tok[torch.randperm(tok.shape[0], device=tok.device)[:n]]
    ev = torch.linalg.eigvalsh(torch.cov(tok.T)).clamp_min(0)
    p = ev / ev.sum().clamp_min(1e-12)
    return float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()))


class WM(nn.Module):
    def __init__(self, arm, d):
        super().__init__()
        assert arm in ARMS
        self.arm, self.d = arm, d
        self.enc, self.temporal, self.pred = Encoder(d), Temporal(d), Predictor(d)
        self.dec = Decoder(d) if arm in ("R", "Rmae") else None
        self.head = nn.Conv3d(d, 1 + N_FAM, 1) if arm == "S" else None
        self.tgt = None
        if arm == "J":
            self.tgt = copy.deepcopy(self.enc)
            for p in self.tgt.parameters():
                p.requires_grad_(False)

    def trainable_params(self):
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith("tgt."))

    def encode(self, x):
        B, V = x.shape[:2]
        z = self.enc(x.flatten(0, 1))
        return z.view(B, V, *z.shape[1:])

    def rollout(self, x, gap, act):
        """Returns z [B,V,...], s [B,V,...], zhat [B,V-1,...] (zhat[:,k] predicts visit k+1)."""
        z = self.encode(x)
        s = self.temporal(z, gap, act)
        B, V = z.shape[:2]
        cond = torch.stack([gap, act], -1)                       # [B,V-1,2]
        zh = self.pred(s[:, :-1].flatten(0, 1), cond.flatten(0, 1))
        return z, s, zh.view(B, V - 1, *zh.shape[1:])

    @torch.no_grad()
    def ema_update(self, m):
        tp, op = list(self.tgt.parameters()), [p.detach() for p in self.enc.parameters()]
        torch._foreach_mul_(tp, m)
        torch._foreach_add_(tp, op, alpha=1 - m)
        for bt, bo in zip(self.tgt.buffers(), self.enc.buffers()):
            bt.copy_(bo)

    def loss(self, batch, gen=None):
        x, gap, act = batch["x"], batch["gap"], batch["act"]
        B, V = x.shape[:2]
        logs = {}
        if self.arm == "Rmae":
            xs = x.flatten(0, 1)
            m = (torch.rand(xs.shape[0], 1, 16, 16, 16, device=x.device, generator=gen) < 0.5).float()
            mv = F.interpolate(m, scale_factor=4, mode="nearest")
            rec = self.dec(self.enc(xs * (1 - mv)))
            w = mv * (xs.abs().sum(1, keepdim=True) > 0).float()
            loss = (((rec - xs) ** 2) * w).sum() / (w.sum() * 2).clamp_min(1)
            return loss, logs
        z, s, zh = self.rollout(x, gap, act)
        zh_f = zh.flatten(0, 1)
        if self.arm == "J":
            with torch.no_grad():
                tgt = cln(self.tgt(x[:, 1:].flatten(0, 1)))
                cur = cln(self.tgt(x[:, :-1].flatten(0, 1)))
            loss = F.mse_loss(zh_f.float(), tgt.float())
            logs["vs_copy"] = loss.detach() / F.mse_loss(cur.float(), tgt.float()).clamp_min(1e-12)
        elif self.arm == "Jreg":
            zn = cln(z)
            tgt = zn[:, 1:].flatten(0, 1)
            inv = F.mse_loss(zh_f.float(), tgt.float())
            # variance/covariance on the same normalized tokens the invariance uses, brain tokens only: regularizing
            # raw z let z = C + u pass the variance term while cln(z) ~ C/|C| made the invariance trivial (amendment 7)
            var, cov = vicreg_terms(zn.flatten(0, 1), mask=batch["brain"].flatten(0, 1) > 0.5, gen=gen)
            loss = 25 * inv + 25 * var + cov
            cur = cln(z[:, :-1].flatten(0, 1)).detach()
            logs.update(inv=inv.detach(), var=var.detach(), cov=cov.detach(),
                        vs_copy=inv.detach() / F.mse_loss(cur.float(), tgt.detach().float()).clamp_min(1e-12))
        elif self.arm == "R":
            rec = self.dec(zh_f)
            nxt = x[:, 1:].flatten(0, 1).float()
            loss = F.mse_loss(rec.float(), nxt)
            logs["vs_copy"] = loss.detach() / F.mse_loss(x[:, :-1].flatten(0, 1).float(), nxt).clamp_min(1e-12)
        else:  # S
            logit = self.head(zh_f).flatten(2).float()                  # [B*(V-1),13,4096]
            les = batch["lesion"][:, 1:].flatten(0, 1).float()           # [B*(V-1),4096]
            spot = batch["spot"][:, 1:].flatten(0, 1).float()            # [B*(V-1),12,4096]
            tgt = torch.cat([les[:, None], spot], 1)
            w = (batch["brain"][:, 1:].flatten(0, 1).float() > 0.5).float()[:, None]
            loss = (F.binary_cross_entropy_with_logits(logit, tgt, reduction="none") * w).sum() / (w.sum() * 13).clamp_min(1)
        return loss, logs


def ema_momentum(step, total, m0=0.996):
    return 1 - (1 - m0) * (math.cos(math.pi * step / max(total, 1)) + 1) / 2
