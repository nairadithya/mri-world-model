"""Retry 4 procedural generator: synthetic longitudinal brain-like MRI with feature families of known persistence.

Brief: docs/retry-4-jepa-retention/BRIEF.md (constants fixed in amendment 1). Pure numpy/scipy, so it runs in
DataLoader workers. A sequence is fully determined by (split, index, rho, nuisance level); content, foci and
nuisance come from separate random streams, so rho and nuisance settings share anatomy, spots and rates.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

S = 64                      # voxels per axis (2 mm)
BS = 4                      # block edge in voxels (8 mm)
NB = S // BS                # 16 blocks per axis
V = 4                       # visits per sequence
TAUS = (1.0, 0.9, 0.5, 0.0)
AMPS = (0.5, 1.0, 2.0)
FAMILIES = [(t, a) for t in TAUS for a in AMPS]   # 12 families, index = 3 * tau_index + amp_index
K_SPOTS = 3
SPOT_SIGMA = 1.2
LESION_R = 4.0
FOCUS_R = 3.0
LESION_AMP = 2.5
RATE = (1.5, 4.5)
GAP = (0.5, 1.5)
ACTION_FACTOR = 0.5
NUIS = {"low": dict(bias=0.05, gamma=0.03, noise=(0.01, 0.03), blur=(0.0, 0.3), shift=0.5),
        "high": dict(bias=0.2, gamma=0.15, noise=(0.02, 0.10), blur=(0.0, 1.0), shift=1.0)}
NUIS_KEYS = ("bias_x", "bias_y", "bias_z", "log_gamma", "noise", "blur", "shift_x", "shift_y", "shift_z")
SPLITS = {"train": 0, "val": 1, "probe": 2, "test": 3}
BASE_SEED = 20261124

GRID = np.indices((S, S, S), dtype=np.float32)
CEN = (S - 1) / 2.0


def smooth(rng, sigma):
    """Unit-variance smooth random field. Fields with sigma >= 3 are drawn at quarter resolution and upsampled."""
    if sigma >= 3:
        f = ndimage.gaussian_filter(rng.standard_normal((NB + 4,) * 3).astype(np.float32), sigma / BS, mode="wrap")
        f = ndimage.zoom(f, BS, order=1)[2 * BS: 2 * BS + S, 2 * BS: 2 * BS + S, 2 * BS: 2 * BS + S]
    else:
        f = ndimage.gaussian_filter(rng.standard_normal((S, S, S)).astype(np.float32), sigma)
    return f / max(float(f.std()), 1e-6)


def blocks_mean(a):
    return a.reshape(NB, BS, NB, BS, NB, BS).mean((1, 3, 5))


def blocks_min(a):
    return a.reshape(NB, BS, NB, BS, NB, BS).min((1, 3, 5))


def anatomy(rng):
    ax = rng.uniform((26, 22, 20), (29, 25, 23))
    d = sum(((GRID[i] - CEN) / ax[i]) ** 2 for i in range(3))
    brain = (d + 0.08 * smooth(rng, 6)) < 1
    va = rng.uniform((5, 3, 7), (7, 5, 9))
    vent = (sum(((GRID[i] - CEN) / va[i]) ** 2 for i in range(3)) + 0.15 * smooth(rng, 3)) < 1
    wm = smooth(rng, 4) > 0
    t2 = np.where(wm, 0.45, 0.6).astype(np.float32)
    fl = np.where(wm, 0.45, 0.55).astype(np.float32)
    t2[vent] = 1.0
    fl[vent] = 0.15
    base = np.stack([t2 + 0.04 * smooth(rng, 1), fl + 0.04 * smooth(rng, 1)]) * brain
    tissue = brain & ~vent
    sd = np.array([base[c][tissue].std() for c in range(2)], np.float32)   # SD of tissue intensity (CSF excluded)
    return base.astype(np.float32), brain, sd, vent


def add_gaussian(img, centre, amp, sd):
    """Add amp*sd[c]*exp(-d^2/2s^2) in a local window (both channels)."""
    r = int(np.ceil(3.5 * SPOT_SIGMA))
    lo = np.maximum(np.floor(centre).astype(int) - r, 0)
    hi = np.minimum(np.floor(centre).astype(int) + r + 1, S)
    sl = tuple(slice(lo[i], hi[i]) for i in range(3))
    g = np.exp(-sum((GRID[i][sl] - centre[i]) ** 2 for i in range(3)) / (2 * SPOT_SIGMA ** 2))
    for c in range(2):
        img[c][sl] += amp * sd[c] * g


def capsule(a, b, radius):
    ab = b - a
    p = GRID - a[:, None, None, None]
    L2 = float(ab @ ab)
    t = np.clip(np.tensordot(ab, p, axes=(0, 0)) / L2, 0, 1) if L2 > 1e-9 else np.zeros((S, S, S), np.float32)
    closest = p - t[None] * ab[:, None, None, None]
    return (closest ** 2).sum(0) <= radius ** 2


def ball(c, radius):
    return sum((GRID[i] - c[i]) ** 2 for i in range(3)) <= radius ** 2


def make_sequence(split: str, index: int, rho: float, nuis: str) -> dict:
    ss = np.random.SeedSequence([BASE_SEED, SPLITS[split], int(index)])
    content_ss, foci_ss, nuis_ss = ss.spawn(3)
    rng = np.random.default_rng(content_ss)
    # foci and nuisance streams also depend on their own setting
    frng = np.random.default_rng([*foci_ss.generate_state(2), int(round(rho * 100))])
    nrng = np.random.default_rng([*nuis_ss.generate_state(2), 0 if nuis == "low" else 1])
    nz = NUIS[nuis]

    base, brain, sd, vent = anatomy(rng)
    tissue = brain & ~vent
    # spots and lesions are placed in tissue only (not CSF), away from the brain edge and the ventricles
    inner = np.argwhere(ndimage.binary_erosion(brain, iterations=3) & ~ndimage.binary_dilation(vent, iterations=2)).astype(np.float32)

    def draw_point():
        return inner[rng.integers(len(inner))] + rng.uniform(-0.5, 0.5, 3).astype(np.float32)

    # lesion path
    near = inner[((inner - CEN) ** 2).sum(1) <= 12 ** 2]
    c0 = near[rng.integers(len(near))].copy()
    u = rng.standard_normal(3).astype(np.float32); u /= np.linalg.norm(u)
    if u @ (CEN - c0) < 0:
        u = -u
    rate = float(rng.uniform(*RATE))
    gaps = rng.uniform(*GAP, size=V - 1).astype(np.float32)
    acts = (rng.random(V - 1) < 0.5).astype(np.float32)
    fronts = [c0]
    for k in range(V - 1):
        fronts.append(fronts[-1] + u * rate * gaps[k] * (ACTION_FACTOR if acts[k] else 1.0))

    # spot families: state per visit
    spots = [[(draw_point(), float(rng.uniform(0.75, 1.25))) for _ in range(K_SPOTS)] for _ in FAMILIES]
    spot_hist = []
    for k in range(V):
        if k > 0:
            for f, (tau, _) in enumerate(FAMILIES):
                spots[f] = [s if rng.random() < tau else (draw_point(), float(rng.uniform(0.75, 1.25))) for s in spots[f]]
        spot_hist.append([list(s) for s in spots])

    # lesion masks (patient space)
    lam = (1 - rho) / rho
    foci = np.zeros((S, S, S), bool)
    lesions, rho_real = [], []
    prev = None
    for k in range(V):
        cap = capsule(c0, fronts[k], LESION_R)
        if k > 0:
            dist = ndimage.distance_transform_edt(~prev)
            band = np.argwhere((dist >= 3) & (dist <= 12) & tissue & ~prev)
            new_f = np.zeros_like(foci)
            for _ in range(frng.poisson(lam) if len(band) else 0):
                new_f |= ball(band[frng.integers(len(band))].astype(np.float32), FOCUS_R)
            foci |= new_f
            pred_new = int((cap & tissue & ~prev).sum())
            focal_new = int((new_f & tissue & ~prev & ~cap).sum())
            rho_real.append((pred_new, focal_new))
        les = (cap | foci) & tissue
        lesions.append(les)
        prev = les

    x = np.zeros((V, 2, S, S, S), np.float16)
    nuis_out = np.zeros((V, len(NUIS_KEYS)), np.float32)
    out_brain = np.zeros((V, NB ** 3), np.float16)
    out_les = np.zeros((V, NB ** 3), np.float16)
    out_dist = np.zeros((V, NB ** 3), np.float16)
    out_spot = np.zeros((V, len(FAMILIES), NB ** 3), bool)
    out_amp = np.zeros((V, len(FAMILIES), NB ** 3), np.float16)
    out_next = np.zeros((V, NB ** 3), np.float16)
    shs = []
    for k in range(V):
        img = base.copy()
        for f, (_, amp) in enumerate(FAMILIES):
            for c, a in spot_hist[k][f]:
                add_gaussian(img, c, amp * a, sd)
        les_soft = ndimage.gaussian_filter(lesions[k].astype(np.float32), 0.7)
        img += LESION_AMP * sd[:, None, None, None] * les_soft[None]
        # nuisance
        sh = nrng.uniform(-nz["shift"], nz["shift"], 3).astype(np.float32)
        img = np.stack([ndimage.shift(img[c], sh, order=1, cval=0.0) for c in range(2)])
        lab = np.rint(ndimage.shift(brain.astype(np.float32) + 2 * lesions[k], sh, order=0, cval=0.0)).astype(np.int8)
        br, les = (lab & 1) > 0, (lab & 2) > 0
        if k > 0:          # amendment 7: visit k's lesion in visit k-1's frame (lesion_next of visit k-1)
            ln = np.rint(ndimage.shift(lesions[k].astype(np.float32), shs[k - 1], order=0, cval=0.0)) > 0.5
            out_next[k - 1] = blocks_mean(ln.astype(np.float32)).reshape(-1)
        shs.append(sh)
        blur = float(nrng.uniform(*nz["blur"]))
        if blur > 0.05:
            img = np.stack([ndimage.gaussian_filter(img[c], blur) for c in range(2)])
        b = nrng.normal(0, nz["bias"], 3).astype(np.float32)
        field = np.exp(sum(b[i] * (GRID[i] - CEN) / 32.0 for i in range(3)) + 0.5 * nz["bias"] * smooth(nrng, 10))
        img = img * field[None]
        lg = float(nrng.normal(0, nz["gamma"]))
        img = np.clip(img, 0, None) ** np.exp(lg)
        noise = float(nrng.uniform(*nz["noise"]))
        img = (img + noise * nrng.standard_normal(img.shape).astype(np.float32)) * br[None]
        for c in range(2):
            v = img[c][br]
            img[c] = np.where(br, (img[c] - v.mean()) / max(float(v.std()), 1e-6), 0.0)
        x[k] = img.astype(np.float16)
        nuis_out[k] = [*b, lg, noise, blur, *sh]
        out_brain[k] = blocks_mean(br.astype(np.float32)).reshape(-1)
        out_les[k] = blocks_mean(les.astype(np.float32)).reshape(-1)
        d = ndimage.distance_transform_edt(~les) if les.any() else np.full((S, S, S), 99.0, np.float32)
        out_dist[k] = np.minimum(blocks_min(d), 99).reshape(-1)
        for f in range(len(FAMILIES)):
            for c, a in spot_hist[k][f]:
                bi = np.clip(np.floor((c + sh) / BS).astype(int), 0, NB - 1)
                j = (bi[0] * NB + bi[1]) * NB + bi[2]
                out_spot[k, f, j] = True
                out_amp[k, f, j] = max(float(out_amp[k, f, j]), a)
    return dict(x=x, gap=gaps, act=acts, rate=np.float32(rate), direction=u, nuis=nuis_out,
                brain=out_brain, lesion=out_les, lesion_next=out_next, dist=out_dist, spot=out_spot, spot_amp=out_amp,
                rho_real=np.array(rho_real, np.float32))
