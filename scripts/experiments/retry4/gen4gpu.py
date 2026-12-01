"""Retry 4 GPU generator (brief amendment 3). Same constants and distributions as gen4.py (the CPU reference).

Small per-sequence draws (anatomy axes, spots, lesion path, foci, nuisance parameters) are made in numpy from three
streams per sequence (content, foci, nuisance), so a sequence depends only on (split, index, rho, nuisance), never on
its batch. Voxel noise comes from torch's Philox generator, reseeded per sequence and field. Volumetric work
(fields, rendering, masks, shift, blur, bias, noise, z-score, block labels) runs batched on the GPU.
"""
from __future__ import annotations

import math
import threading

import numpy as np
import torch
from torch.nn import functional as F

from gen4 import (ACTION_FACTOR, BASE_SEED, BS, CEN, FAMILIES, FOCUS_R, GAP, K_SPOTS, LESION_AMP, LESION_R, NB,
                  NUIS, RATE, S, SPLITS, SPOT_SIGMA, V)

NF = len(FAMILIES)
GEN_VERSION = 3

# ---------------------------------------------------------------- per-sequence normal noise (Philox, one generator per sequence)
_TLS = threading.local()          # one generator per thread and device: the prefetch thread and the probe loaders
                                  # both generate (amendment 7; a shared generator raced between them)


def hnormal(seeds, stream, shape, dev="cuda"):
    """Standard normals [B,*shape]; row i depends only on (seeds[i], stream). seeds: sequence of Python/numpy ints."""
    dev = torch.device(dev)
    gens = getattr(_TLS, "gens", None)
    if gens is None:
        gens = _TLS.gens = {}
    g = gens.setdefault(dev, torch.Generator(device=dev))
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


def sep_filter_per_sample(x, sigmas, rmax):
    """x [B,C,D,H,W], sigmas [B] (<= 0.05 means identity), rmax: kernel radius (host int, from the numpy draws)."""
    B, C = x.shape[:2]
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


# ---------------------------------------------------------------- per-sequence numpy draws (mask-free)
_TAU = np.repeat([t for t, _ in FAMILIES], K_SPOTS).astype(np.float32)        # [36]
_AMP = np.repeat([a for _, a in FAMILIES], K_SPOTS).astype(np.float32)        # [36]
_FAM = np.repeat(np.arange(NF), K_SPOTS)                                      # [36]
NSLOT = NF * K_SPOTS
NCAND = 2048                                                                  # focus candidates (CPU reference: 8 x 256)


class Seq:
    """All random numbers of one sequence, drawn in numpy without reference to its masks. Mask-dependent choices
    (which voxel a uniform selects) are made on the GPU, so generation needs no device-to-host transfer."""

    def __init__(self, split, index, rho, nuis):
        ss = np.random.SeedSequence([BASE_SEED, SPLITS[split], int(index), GEN_VERSION])
        c, f, n = ss.spawn(3)
        rng = np.random.default_rng(c)
        frng = np.random.default_rng([*f.generate_state(2), int(round(rho * 100))])
        nr = np.random.default_rng([*n.generate_state(2), 0 if nuis == "low" else 1])
        nz = NUIS[nuis]
        self.ax = rng.uniform((26, 22, 20), (29, 25, 23)).astype(np.float32)
        self.va = rng.uniform((5, 3, 7), (7, 5, 9)).astype(np.float32)
        self.seed_anat = int(rng.integers(1, 2 ** 62))
        self.u_c0 = np.float32(rng.random())
        self.dir = rng.standard_normal(3).astype(np.float32)
        self.rate = np.float32(rng.uniform(*RATE))
        self.gaps = rng.uniform(*GAP, size=V - 1).astype(np.float32)
        self.acts = (rng.random(V - 1) < 0.5).astype(np.float32)
        self.u_pt = rng.random((V, NSLOT)).astype(np.float32)                 # voxel choice within the inner mask
        self.jit = rng.uniform(-0.5, 0.5, (V, NSLOT, 3)).astype(np.float32)
        self.amp = rng.uniform(0.75, 1.25, (V, NSLOT)).astype(np.float32)
        self.keep = rng.random((V, NSLOT)) < _TAU                             # row 0 unused
        lam = (1 - rho) / rho
        counts = frng.poisson(lam, size=V - 1)
        self.kslot = np.repeat(np.arange(1, V), counts).astype(np.int64)      # interval of each focus slot
        self.u_cand = frng.random((len(self.kslot), NCAND)).astype(np.float32)
        self.sh = nr.uniform(-nz["shift"], nz["shift"], (V, 3)).astype(np.float32)
        self.blur = nr.uniform(*nz["blur"], size=V).astype(np.float32)
        self.bias = nr.normal(0, nz["bias"], (V, 3)).astype(np.float32)
        self.lg = nr.normal(0, nz["gamma"], V).astype(np.float32)
        self.noise = nr.uniform(*nz["noise"], size=V).astype(np.float32)
        self.seed_bias = nr.integers(1, 2 ** 62, size=V)
        self.seed_noise = nr.integers(1, 2 ** 62, size=V)


# ---------------------------------------------------------------- batched rendering
def _t(a, dev):
    """Host array -> device via pinned memory, non-blocking (a pageable copy would wait for queued GPU work)."""
    t = torch.from_numpy(np.ascontiguousarray(a))
    return t.pin_memory().to(dev, non_blocking=True)


def _pick(cs, u):
    """Uniform voxel choice inside a mask. cs: inclusive cumsum of the flat mask [B,N]; u: [B,K] in [0,1).
    Returns flat indices [B,K]: the (floor(u*count)+1)-th True voxel."""
    cnt = cs[:, -1:]
    tgt = torch.minimum((u * cnt).long(), cnt - 1) + 1
    return torch.searchsorted(cs, tgt)


def _coords(idx):
    return torch.stack([idx // (S * S), (idx // S) % S, idx % S], -1).float()


def _seg_dist(p, a, b):
    """p [B,K,3], segment a->b with a,b [B,3] -> distances [B,K]."""
    ab = (b - a)[:, None]; ap = p - a[:, None]
    L2 = (ab ** 2).sum(-1)
    t = ((ap * ab).sum(-1) / L2.clamp_min(1e-9)).clamp(0, 1) * (L2 > 1e-9)
    return (ap - t[..., None] * ab).norm(dim=-1)


@torch.no_grad()
def make_batch(split, indices, rho, nuis, device="cuda", diag=False):
    dev = torch.device(device)
    G = grid(dev)
    seqs = [Seq(split, i, rho, nuis) for i in indices]
    B = len(seqs)
    P = lambda attr: _t(np.stack([getattr(q, attr) for q in seqs]), dev)
    seeds = [q.seed_anat for q in seqs]
    ax, va = P("ax"), P("va")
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
    # spots, lesion starts and foci live in tissue away from the brain edge and the ventricles (amendment 2)
    inner = erode(brain, 3) & ~dilate(vent, 2)
    cs_inner = inner.flatten(1).cumsum(1)
    cs_near = (inner & (((G - CEN) ** 2).sum(0) <= 12 ** 2)).flatten(1).cumsum(1)
    cs_tis = tissue.flatten(1).cumsum(1)
    # lesion path
    c0 = _coords(_pick(cs_near, P("u_c0")[:, None]))[:, 0]                              # [B,3] voxel centre
    u = P("dir"); u = u / u.norm(dim=1, keepdim=True)
    u = torch.where(((u * (CEN - c0)).sum(1, keepdim=True)) < 0, -u, u)
    gaps, acts, rate = P("gaps"), P("acts"), P("rate")
    stepv = rate[:, None] * gaps * torch.where(acts > 0, ACTION_FACTOR, 1.0)                # [B,V-1]
    fronts = c0[:, None] + torch.cat([torch.zeros(B, 1, device=dev), stepv.cumsum(1)], 1)[..., None] * u[:, None]  # [B,V,3]
    # spots: slot s keeps its spot at visit k with probability tau, otherwise a new inner voxel + jitter
    u_pt, jit, amp, keep = P("u_pt"), P("jit"), P("amp"), P("keep")
    fresh = _coords(_pick(cs_inner, u_pt.flatten(1))).view(B, V, NSLOT, 3) + jit
    sc, sa = [fresh[:, 0]], [amp[:, 0]]
    for k in range(1, V):
        kk = keep[:, k]
        sc.append(torch.where(kk[..., None], sc[-1], fresh[:, k])); sa.append(torch.where(kk, sa[-1], amp[:, k]))
    spot_c, spot_a = torch.stack(sc, 1), torch.stack(sa, 1)                                  # [B,V,36,3], [B,V,36]
    # foci: slot j (interval kslot) takes the first of NCAND tissue candidates within 3-12 voxels of the previous lesion
    fmax = max([len(q.kslot) for q in seqs] + [1])
    ks_np = np.full((B, fmax), 99, np.int64); uc_np = np.zeros((B, fmax, NCAND), np.float32)
    for i, q in enumerate(seqs):
        ks_np[i, :len(q.kslot)] = q.kslot; uc_np[i, :len(q.kslot)] = q.u_cand
    kslot, ucand = _t(ks_np, dev), _t(uc_np, dev)
    fc = torch.zeros(B, fmax, 3, device=dev); fvalid = torch.zeros(B, fmax, dtype=torch.bool, device=dev)
    ar = torch.arange(B, device=dev)
    for j in range(fmax):
        exists = kslot[:, j] < 99
        cand = _coords(_pick(cs_tis, ucand[:, j]))                                            # [B,NC,3]
        prev_front = fronts[ar, (kslot[:, j] - 1).clamp(0, V - 1)]
        dd = _seg_dist(cand, c0, prev_front) - LESION_R
        for i2 in range(j):                    # only foci of earlier intervals are part of the previous lesion
            df = (cand - fc[:, i2, None]).norm(dim=-1) - FOCUS_R
            earlier = fvalid[:, i2] & (kslot[:, i2] < kslot[:, j])
            dd = torch.where(earlier[:, None], torch.minimum(dd, df), dd)
        ok = (dd >= 3) & (dd <= 12)
        first = ok.int().argmax(1)
        fc[:, j] = cand[ar, first]
        fvalid[:, j] = ok.any(1) & exists
    fk = torch.where(fvalid, kslot, torch.full_like(kslot, 99))
    amp_fam = _t(_AMP, dev)
    sh_all, blur_all, bias_all, lg_all, noise_all = P("sh"), P("blur"), P("bias"), P("lg"), P("noise")
    sb_all, sn_all = np.stack([q.seed_bias for q in seqs]), np.stack([q.seed_noise for q in seqs])   # [B,V] host ints
    rmax_blur = [max(1, int(4 * float(np.max([q.blur[k] for q in seqs])) + 0.5)) for k in range(V)]

    x = torch.empty(B, V, 2, S, S, S, device=dev)
    lsh_all = torch.empty(B, V, S, S, S, dtype=torch.bool, device=dev)
    out = {k: torch.empty(B, V, NB ** 3, device=dev) for k in ("brain", "lesion")}
    rho_real = torch.zeros(B, V - 1, 2, device=dev)
    r1 = torch.arange(S, device=dev, dtype=torch.float32)
    fdax = [(r1[None, None] - fc[:, :, a, None]) ** 2 for a in range(3)]                                  # [B,F,S]
    fball = (fdax[0][:, :, :, None, None] + fdax[1][:, :, None, :, None] + fdax[2][:, :, None, None, :]) <= FOCUS_R ** 2
    p = G[None] - c0[:, :, None, None, None]
    prev = None
    les_pat, grids, out_br_vox = [], [], []                    # patient-space lesions and per-visit sampling grids (for lesion_next)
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
        les_pat.append(les)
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
        grids.append(g)
        img = F.grid_sample(img, g, mode="bilinear", padding_mode="zeros", align_corners=True)
        lab = F.grid_sample((brain.float() + 2 * les.float())[:, None], g, mode="nearest", padding_mode="zeros",
                            align_corners=True)[:, 0].round().long()
        br, lsh = (lab & 1) > 0, (lab & 2) > 0
        out_br_vox.append(br)
        img = sep_filter_per_sample(img, blur_all[:, k], rmax_blur[k])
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
    # lesion_next[:, k]: the lesion of visit k+1 placed with visit k's shift, so growth is measured in the frame of the
    # scan the representation sees and a pure shift between visits is not a "new" block (amendment 7). Last visit: 0.
    out["lesion_next"] = torch.zeros(B, V, NB ** 3, device=dev)
    for k in range(V - 1):
        ln = F.grid_sample(les_pat[k + 1].float()[:, None], grids[k], mode="nearest", padding_mode="zeros",
                           align_corners=True)[:, 0] > 0.5
        out["lesion_next"][:, k] = F.avg_pool3d((ln & out_br_vox[k]).float()[:, None], BS).flatten(1)
    nuis_out = torch.cat([bias_all, lg_all[..., None], noise_all[..., None], blur_all[..., None], sh_all], -1)
    # spot labels: block of (centre + shift) for every slot, max relative amplitude per (family, block)
    cn = spot_c + sh_all[:, :, None]                                                          # [B,V,36,3]
    b3 = torch.floor(cn / BS).long().clamp(0, NB - 1)
    jj = (b3[..., 0] * NB + b3[..., 1]) * NB + b3[..., 2]
    fam = _t(_FAM, dev)
    flat = (((ar[:, None, None] * V + torch.arange(V, device=dev)[None, :, None]) * NF + fam[None, None]) * NB ** 3 + jj).reshape(-1)
    spot = torch.zeros(B * V * NF * NB ** 3, dtype=torch.bool, device=dev).index_fill_(0, flat, True)
    spot_amp = torch.zeros(B * V * NF * NB ** 3, device=dev).scatter_reduce_(0, flat, spot_a.reshape(-1), "amax")
    shp = (B, V, NF, NB ** 3)
    res = dict(x=x, gap=gaps, act=acts, rate=rate, nuis=nuis_out, spot=spot.view(shp), spot_amp=spot_amp.view(shp), **out)
    if diag:
        res["rho_real"] = rho_real
        res["direction"] = u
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
