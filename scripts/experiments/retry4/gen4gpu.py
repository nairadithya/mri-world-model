"""Retry 4 GPU generator (brief amendment 3). Same constants and distributions as gen4.py (the CPU reference).

Small per-sequence draws (anatomy axes, spots, lesion path, foci, nuisance parameters) are made in numpy from three
streams per sequence (content, foci, nuisance), so a sequence depends only on (split, index, rho, nuisance), never on
its batch. Voxel noise comes from torch's Philox generator, reseeded per sequence and field. Volumetric work
(fields, rendering, masks, shift, blur, bias, noise, z-score, block labels) runs batched on the GPU.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch.nn import functional as F

from gen4 import (ACTION_FACTOR, BASE_SEED, BS, CEN, FAMILIES, FOCUS_R, GAP, K_SPOTS, LESION_AMP, LESION_R, NB,
                  NUIS, RATE, S, SPLITS, SPOT_SIGMA, V)

NF = len(FAMILIES)
GEN_VERSION = 3

# ---------------------------------------------------------------- per-sequence normal noise (Philox, one generator per sequence)
_GEN = {}


def hnormal(seeds, stream, shape, dev="cuda"):
    """Standard normals [B,*shape]; row i depends only on (seeds[i], stream). seeds: sequence of Python/numpy ints."""
    dev = torch.device(dev)
    g = _GEN.setdefault(dev, torch.Generator(device=dev))
    out = torch.empty(len(seeds), *shape, device=dev)
    for i, sd in enumerate(seeds):
        g.manual_seed((int(sd) * 1000003 + stream) % (2 ** 63 - 1))
        out[i].normal_(generator=g)
    return out


# ---------------------------------------------------------------- filters and morphology
def _gk(sigma, dev):
    r = int(4 * sigma + 0.5)
    x = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
    k = torch.exp(-x ** 2 / (2 * sigma ** 2))
    return k / k.sum(), r


def sep_filter(x, sigma, mode="replicate"):
    """Gaussian filter (truncate 4) of x [N,D,H,W], same sigma for all."""
    k, r = _gk(sigma, x.device)
    y = x[:, None]
    for ax in range(3):
        p = [0] * 6; p[2 * (2 - ax)] = r; p[2 * (2 - ax) + 1] = r
        shape = [1, 1, 1, 1, 1]; shape[2 + ax] = len(k)
        y = F.conv3d(F.pad(y, p, mode=mode), k.view(shape))
    return y[:, 0]


def sep_filter_per_sample(x, sigmas):
    """x [B,C,D,H,W], sigmas [B] (<= 0.05 means identity). Grouped separable conv with replicate padding."""
    B, C = x.shape[:2]
    rmax = max(1, int(4 * float(sigmas.max()) + 0.5))
    t = torch.arange(-rmax, rmax + 1, device=x.device, dtype=torch.float32)
    s = sigmas.clamp_min(1e-3)[:, None]
    k = torch.exp(-t[None] ** 2 / (2 * s ** 2))
    k = torch.where((sigmas <= 0.05)[:, None], (t[None] == 0).float(), k)
    k = (k / k.sum(1, keepdim=True)).repeat_interleave(C, 0)          # [B*C, K]
    y = x.reshape(1, B * C, *x.shape[2:])
    for ax in range(3):
        p = [0] * 6; p[2 * (2 - ax)] = rmax; p[2 * (2 - ax) + 1] = rmax
        shape = [B * C, 1, 1, 1, 1]; shape[2 + ax] = k.shape[1]
        y = F.conv3d(F.pad(y, p, mode="replicate"), k.view(shape), groups=B * C)
    return y.view_as(x)


_CROSS = None


def _cross(dev):
    global _CROSS
    if _CROSS is None or _CROSS.device != dev:
        k = torch.zeros(1, 1, 3, 3, 3, device=dev)
        k[0, 0, 1, 1, :] = 1; k[0, 0, 1, :, 1] = 1; k[0, 0, :, 1, 1] = 1
        _CROSS = k
    return _CROSS


def dilate(m, it, border=0.0):
    x = m.float()[:, None]
    for _ in range(it):
        x = (F.conv3d(F.pad(x, (1,) * 6, value=border), _cross(m.device)) > 0).float()
    return x[:, 0] > 0


def erode(m, it):
    """scipy binary_erosion with the cross structure and border 0."""
    return ~dilate(~m, it, border=1.0)


_GRID = {}


def grid(dev):
    if dev not in _GRID:
        r = torch.arange(S, device=dev, dtype=torch.float32)
        _GRID[dev] = torch.stack(torch.meshgrid(r, r, r, indexing="ij"))
    return _GRID[dev]


def smooth(seeds, stream, sigma, dev="cuda"):
    if sigma >= 3:
        n = NB + 4
        f = sep_filter(hnormal(seeds, stream, (n, n, n), dev), sigma / BS, mode="circular")
        f = F.interpolate(f[:, None], size=(n * BS,) * 3, mode="trilinear", align_corners=True)[:, 0]
        f = f[:, 2 * BS: 2 * BS + S, 2 * BS: 2 * BS + S, 2 * BS: 2 * BS + S]
    else:
        f = sep_filter(hnormal(seeds, stream, (S, S, S), dev), sigma)
    return f / f.flatten(1).std(1).clamp_min(1e-6)[:, None, None, None]


def masked_std(x, m):
    m = m.float(); n = m.flatten(1).sum(1)
    mu = (x * m).flatten(1).sum(1) / n
    var = (((x - mu[:, None, None, None]) ** 2) * m).flatten(1).sum(1) / (n - 1)
    return mu, var.sqrt()


# ---------------------------------------------------------------- per-sequence numpy draws
def _seg_dist(p, a, b):
    ab = b - a; L2 = float(ab @ ab)
    t = np.clip(((p - a) @ ab) / L2, 0, 1) if L2 > 1e-9 else np.zeros(len(p))
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


_TAU = np.repeat([t for t, _ in FAMILIES], K_SPOTS).astype(np.float32)        # [36]
_AMP = np.repeat([a for _, a in FAMILIES], K_SPOTS).astype(np.float32)        # [36]
_FAM = np.repeat(np.arange(NF), K_SPOTS)                                      # [36]
_D2C = (((np.indices((S, S, S)) - CEN) ** 2).sum(0)).reshape(-1)


def _coords(flat):
    """Flat voxel index (scalar or array) -> float32 coordinates (..., 3), axis order (0,1,2)."""
    return np.stack(np.unravel_index(flat, (S, S, S)), -1).astype(np.float32)


class Seq:
    """Numpy-side state of one sequence."""

    def __init__(self, split, index, rho, nuis):
        ss = np.random.SeedSequence([BASE_SEED, SPLITS[split], int(index), GEN_VERSION])
        c, f, n = ss.spawn(3)
        self.rng = np.random.default_rng(c)
        self.frng = np.random.default_rng([*f.generate_state(2), int(round(rho * 100))])
        self.nrng = np.random.default_rng([*n.generate_state(2), 0 if nuis == "low" else 1])
        self.rho, self.nz = rho, NUIS[nuis]
        self.ax = self.rng.uniform((26, 22, 20), (29, 25, 23))
        self.va = self.rng.uniform((5, 3, 7), (7, 5, 9))
        self.seed_anat = int(self.rng.integers(1, 2 ** 62))

    def draw(self, inner, tissue):
        """inner, tissue: flat index arrays (ascending) of the masks."""
        rng, frng = self.rng, self.frng

        def points(n):
            return _coords(inner[rng.integers(len(inner), size=n)]) + rng.uniform(-0.5, 0.5, (n, 3)).astype(np.float32)
        near = inner[_D2C[inner] <= 12 ** 2]
        self.c0 = _coords(near[rng.integers(len(near))])
        u = rng.standard_normal(3).astype(np.float32); u /= np.linalg.norm(u)
        if u @ (CEN - self.c0) < 0:
            u = -u
        self.u = u
        self.rate = float(rng.uniform(*RATE))
        self.gaps = rng.uniform(*GAP, size=V - 1).astype(np.float32)
        self.acts = (rng.random(V - 1) < 0.5).astype(np.float32)
        fronts = [self.c0]
        for k in range(V - 1):
            fronts.append(fronts[-1] + u * self.rate * self.gaps[k] * (ACTION_FACTOR if self.acts[k] else 1.0))
        self.fronts = np.stack(fronts).astype(np.float32)                         # [V,3]
        # spots: 36 = 12 families x 3, family index = slot // 3. Each visit redraws every slot; a slot keeps its spot
        # with probability tau (one uniform per slot per visit).
        n = NF * K_SPOTS
        c, a = points(n), rng.uniform(0.75, 1.25, n).astype(np.float32)
        sc, sa = [c], [a]
        for k in range(1, V):
            keep = rng.random(n) < _TAU
            cn, an = points(n), rng.uniform(0.75, 1.25, n).astype(np.float32)
            c, a = np.where(keep[:, None], c, cn), np.where(keep, a, an)
            sc.append(c); sa.append(a)
        self.spot_c, self.spot_a = np.stack(sc), np.stack(sa)                     # [V,36,3], [V,36] (relative amplitude)
        # foci: count Poisson((1-rho)/rho) per interval; centre by rejection within 3-12 voxels of the previous lesion
        lam = (1 - self.rho) / self.rho
        self.foci = []                                    # (centre, interval k at which it appears)
        for k in range(1, V):
            for _ in range(frng.poisson(lam)):
                for _try in range(8):
                    cand = _coords(tissue[frng.integers(len(tissue), size=256)])
                    d = _seg_dist(cand, self.c0, self.fronts[k - 1]) - LESION_R
                    for fc, _k in self.foci:
                        d = np.minimum(d, np.linalg.norm(cand - fc, axis=1) - FOCUS_R)
                    ok = np.nonzero((d >= 3) & (d <= 12))[0]
                    if len(ok):
                        self.foci.append((cand[ok[0]], k)); break
        # nuisance per visit
        nr, nz = self.nrng, self.nz
        self.sh = nr.uniform(-nz["shift"], nz["shift"], (V, 3)).astype(np.float32)
        self.blur = nr.uniform(*nz["blur"], size=V).astype(np.float32)
        self.bias = nr.normal(0, nz["bias"], (V, 3)).astype(np.float32)
        self.lg = nr.normal(0, nz["gamma"], V).astype(np.float32)
        self.noise = nr.uniform(*nz["noise"], size=V).astype(np.float32)
        self.seed_bias = nr.integers(1, 2 ** 62, size=V)
        self.seed_noise = nr.integers(1, 2 ** 62, size=V)


# ---------------------------------------------------------------- batched rendering
def _t(a, dev):
    return torch.as_tensor(np.asarray(a, dtype=np.float32), device=dev)


@torch.no_grad()
def make_batch(split, indices, rho, nuis, device="cuda", diag=False):
    dev = torch.device(device)
    G = grid(dev)
    seqs = [Seq(split, i, rho, nuis) for i in indices]
    B = len(seqs)
    seeds = [s.seed_anat for s in seqs]
    ax = _t([s.ax for s in seqs], dev); va = _t([s.va for s in seqs], dev)
    e = lambda t: t[:, None, None, None]
    d = sum(((G[i] - CEN) / e(ax[:, i])) ** 2 for i in range(3))
    brain = (d + 0.08 * smooth(seeds, 1, 6, dev)) < 1
    vent = (sum(((G[i] - CEN) / e(va[:, i])) ** 2 for i in range(3)) + 0.15 * smooth(seeds, 2, 3, dev)) < 1
    wm = smooth(seeds, 3, 4, dev) > 0
    t2 = torch.where(wm, 0.45, 0.6); fl = torch.where(wm, 0.45, 0.55)
    t2 = torch.where(vent, 1.0, t2); fl = torch.where(vent, 0.15, fl)
    base = torch.stack([t2 + 0.04 * smooth(seeds, 4, 1, dev), fl + 0.04 * smooth(seeds, 5, 1, dev)], 1) * brain[:, None]
    tissue = brain & ~vent
    sd = torch.stack([masked_std(base[:, c], tissue)[1] for c in range(2)], 1)          # [B,2]
    inner = erode(brain, 3) & ~dilate(vent, 2)
    inner_np, tissue_np = inner.flatten(1).cpu().numpy(), tissue.flatten(1).cpu().numpy()
    for i, s in enumerate(seqs):
        s.draw(np.flatnonzero(inner_np[i]), np.flatnonzero(tissue_np[i]))

    P = lambda attr, dt=np.float32: torch.as_tensor(np.stack([getattr(q, attr) for q in seqs]).astype(dt), device=dev)
    c0, fronts = P("c0"), P("fronts")                                       # [B,3], [B,V,3]
    spot_c, spot_a = P("spot_c"), P("spot_a")                               # [B,V,36,3], [B,V,36]
    sh_all, blur_all, bias_all, lg_all, noise_all = P("sh"), P("blur"), P("bias"), P("lg"), P("noise")
    sb_all, sn_all = np.stack([q.seed_bias for q in seqs]), np.stack([q.seed_noise for q in seqs])   # [B,V] numpy
    fmax = max([len(q.foci) for q in seqs] + [1])
    fc_np = np.zeros((B, fmax, 3), np.float32); fk_np = np.full((B, fmax), 99, np.int64)
    for i, q in enumerate(seqs):
        for j, (c, k) in enumerate(q.foci):
            fc_np[i, j] = c; fk_np[i, j] = k
    fc, fk = torch.as_tensor(fc_np, device=dev), torch.as_tensor(fk_np, device=dev)
    amp_fam = torch.as_tensor(_AMP, device=dev)

    x = torch.empty(B, V, 2, S, S, S, device=dev)
    lsh_all = torch.empty(B, V, S, S, S, dtype=torch.bool, device=dev)
    out = {k: torch.empty(B, V, NB ** 3, device=dev) for k in ("brain", "lesion")}
    rho_real = torch.zeros(B, V - 1, 2, device=dev)
    r1 = torch.arange(S, device=dev, dtype=torch.float32)
    fdax = [(r1[None, None] - fc[:, :, a, None]) ** 2 for a in range(3)]                                  # [B,F,S]
    fball = (fdax[0][:, :, :, None, None] + fdax[1][:, :, None, :, None] + fdax[2][:, :, None, None, :]) <= FOCUS_R ** 2
    p = G[None] - c0[:, :, None, None, None]
    prev = None
    for k in range(V):
        ab = fronts[:, k] - c0
        L2 = (ab ** 2).sum(1)
        t = ((ab[:, :, None, None, None] * p).sum(1) / e(L2.clamp_min(1e-9))).clamp(0, 1) * e((L2 > 1e-9).float())
        cap = ((p - t[:, None] * ab[:, :, None, None, None]) ** 2).sum(1) <= LESION_R ** 2
        foci = (fball & (fk <= k)[:, :, None, None, None]).any(1)
        les = (cap | foci) & tissue
        if k > 0:
            new_f = (fball & (fk == k)[:, :, None, None, None]).any(1)
            rho_real[:, k - 1, 0] = (cap & tissue & ~prev).flatten(1).sum(1).float()
            rho_real[:, k - 1, 1] = (new_f & tissue & ~prev & ~cap).flatten(1).sum(1).float()
        prev = les
        # spots: separable Gaussians as a batched matrix product of 1-D profiles
        sc, sa = spot_c[:, k], spot_a[:, k] * amp_fam
        ex, ey, ez = (torch.exp(-(r1[None, None] - sc[:, :, a, None]) ** 2 / (2 * SPOT_SIGMA ** 2)) for a in range(3))
        acc = torch.bmm((sa[:, :, None] * ex).transpose(1, 2), (ey[:, :, :, None] * ez[:, :, None, :]).flatten(2))
        img = base + sd[:, :, None, None, None] * acc.view(B, 1, S, S, S) \
            + (LESION_AMP * sd)[:, :, None, None, None] * sep_filter(les.float(), 0.7)[:, None]
        # nuisance: shift (input sampled at x - shift), blur, bias, gamma, noise, skull-strip, z-score
        sh = sh_all[:, k]
        src = G[None] - sh[:, :, None, None, None]
        g = torch.stack([src[:, 2], src[:, 1], src[:, 0]], -1) * (2 / (S - 1)) - 1
        img = F.grid_sample(img, g, mode="bilinear", padding_mode="zeros", align_corners=True)
        lab = F.grid_sample((brain.float() + 2 * les.float())[:, None], g, mode="nearest", padding_mode="zeros",
                            align_corners=True)[:, 0].round().long()
        br, lsh = (lab & 1) > 0, (lab & 2) > 0
        img = sep_filter_per_sample(img, blur_all[:, k])
        field = torch.exp(sum(e(bias_all[:, k, i]) * (G[i] - CEN) / 32.0 for i in range(3))
                          + 0.5 * NUIS[nuis]["bias"] * smooth(sb_all[:, k], 7, 10, dev))
        img = (img * field[:, None]).clamp_min(0) ** torch.exp(lg_all[:, k])[:, None, None, None, None]
        img = (img + noise_all[:, k, None, None, None, None] * hnormal(sn_all[:, k], 8, (2, S, S, S), dev)) * br[:, None]
        for c in range(2):
            mu, sdv = masked_std(img[:, c], br)
            img[:, c] = torch.where(br, (img[:, c] - e(mu)) / e(sdv.clamp_min(1e-6)), 0.0)
        x[:, k] = img
        lsh_all[:, k] = lsh
        out["brain"][:, k] = F.avg_pool3d(br.float()[:, None], BS).flatten(1)
        out["lesion"][:, k] = F.avg_pool3d(lsh.float()[:, None], BS).flatten(1)
    out["dist"] = block_min_dist(lsh_all.flatten(0, 1)).view(B, V, -1)
    nuis_out = torch.cat([bias_all, lg_all[..., None], noise_all[..., None], blur_all[..., None], sh_all], -1)
    # spot labels: block of (centre + shift) for every slot, max relative amplitude per (family, block)
    shn = np.stack([q.sh for q in seqs])                                                  # [B,V,3]
    cn = np.stack([q.spot_c for q in seqs]) + shn[:, :, None]                             # [B,V,36,3]
    b3 = np.clip(np.floor(cn / BS).astype(np.int64), 0, NB - 1)
    jj = (b3[..., 0] * NB + b3[..., 1]) * NB + b3[..., 2]                                 # [B,V,36]
    flat = ((np.arange(B)[:, None, None] * V + np.arange(V)[None, :, None]) * NF + _FAM[None, None]) * NB ** 3 + jj
    spot_np = np.zeros(B * V * NF * NB ** 3, bool); spot_np[flat.reshape(-1)] = True
    amp_np = np.zeros(B * V * NF * NB ** 3, np.float32)
    np.maximum.at(amp_np, flat.reshape(-1), np.stack([q.spot_a for q in seqs]).reshape(-1))
    shp = (B, V, NF, NB ** 3)
    res = dict(x=x, gap=P("gaps"), act=P("acts"), rate=P("rate"), nuis=nuis_out,
               spot=torch.as_tensor(spot_np.reshape(shp), device=dev), spot_amp=torch.as_tensor(amp_np.reshape(shp), device=dev), **out)
    if diag:
        res["rho_real"] = rho_real
        res["direction"] = P("u")
    return res


_SQ = {}


def block_min_dist(les, chunk=4):
    """Exact Euclidean distance (voxels) from every voxel to the nearest True voxel, by separable min-plus passes,
    then the minimum within each 4^3 block; clipped at 99 (no lesion -> 99). les: [N,S,S,S] bool -> [N,NB^3]."""
    dev = les.device
    if dev not in _SQ:
        r = torch.arange(S, device=dev, dtype=torch.float32)
        _SQ[dev] = (r[:, None] - r[None, :]) ** 2                                     # [y, x]
    C = _SQ[dev]
    f = torch.where(les, 0.0, 1e6)
    for ax in (1, 2, 3):
        f = f.movedim(ax, -1)
        f = torch.cat([(f[i: i + chunk, ..., :, None] + C).amin(-2) for i in range(0, f.shape[0], chunk)])
        f = f.movedim(-1, ax)
    d = f.clamp_max(99.0 ** 2).sqrt()
    return (-F.max_pool3d(-d[:, None], BS)).flatten(1)


class GPULoader:
    """Iterates batches over a fixed index list (in order) or over `indices` given explicitly."""

    def __init__(self, split, n, rho, nuis, batch, indices=None, device="cuda"):
        self.split, self.rho, self.nuis, self.batch, self.device = split, rho, nuis, batch, device
        self.indices = list(range(n)) if indices is None else [int(i) for i in indices]

    def __len__(self):
        return math.ceil(len(self.indices) / self.batch)

    def __iter__(self):
        for i in range(0, len(self.indices), self.batch):
            yield make_batch(self.split, self.indices[i: i + self.batch], self.rho, self.nuis, self.device)
