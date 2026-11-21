"""Retry 2 per-visit image features from the current scan only (runs on the GPU host).

F1: handcrafted lesion descriptors from the reviewed mask and brain-normalized images.
F2: frozen OpenMind ResEnc-L MAE encoder (single-channel, unadapted, strict load), run per
    sequence; stage-4 features (stride 16, 320 channels) mean-pooled inside a dilated lesion
    region and over the brain. Computed with per-sequence brain z-scoring (primary) and
    without it (sensitivity).
Writes a private .npz keyed by patient/visit. Protocol: docs/retry-2-image-beyond-volume/BRIEF.md.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy import ndimage
from torch import nn
from torch.nn import functional as F

SEQS = ("t1n", "t1c", "t2w", "t2f")
CKPT_SHA256 = "7a847af785635335c00e711d16ff4d225d86ecd5992b14c059df2b520e3ee933"
STAGE = 4
COMPS = {"core": (1, 3), "flair": (2,), "cavity": (4,), "enh": (3,)}


def build_encoder(path: Path) -> nn.Module:
    from dynamic_network_architectures.architectures.unet import ResidualEncoderUNet
    if hashlib.sha256(path.read_bytes()).hexdigest() != CKPT_SHA256:
        raise ValueError("OpenMind checkpoint hash mismatch")
    net = ResidualEncoderUNet(
        input_channels=1, n_stages=6, features_per_stage=(32, 64, 128, 256, 320, 320), conv_op=nn.Conv3d,
        kernel_sizes=[3] * 6, strides=[1, 2, 2, 2, 2, 2], n_blocks_per_stage=[1, 3, 4, 6, 6, 6], num_classes=2,
        n_conv_per_stage_decoder=[1] * 5, conv_bias=True, norm_op=nn.InstanceNorm3d,
        norm_op_kwargs={"eps": 1e-5, "affine": True}, nonlin=nn.LeakyReLU,
        nonlin_kwargs={"negative_slope": 1e-2, "inplace": True})
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    weights = {k[len("encoder."):]: v for k, v in ckpt["network_weights"].items() if k.startswith("encoder.")}
    net.encoder.load_state_dict(weights, strict=True)
    return net.encoder.eval()


def zscore(img, brain):
    v = img[brain]
    return np.where(brain, (img - v.mean()) / max(v.std(), 1e-6), 0.0).astype(np.float32)


def handcrafted(imgs: dict, mask: np.ndarray, brain: np.ndarray, voxel_mm: np.ndarray) -> tuple[np.ndarray, list]:
    feats, names = [], []
    z = {s: zscore(imgs[s], brain) for s in SEQS}
    for cname, labs in COMPS.items():
        region = np.isin(mask, labs)
        empty = not region.any()
        feats.append(float(empty)); names.append(f"{cname}_empty")
        for s in SEQS:
            vals = z[s][region] if not empty else np.zeros(1)
            for stat, fn in (("mean", np.mean), ("sd", np.std), ("p10", lambda x: np.percentile(x, 10)),
                             ("p90", lambda x: np.percentile(x, 90))):
                feats.append(float(fn(vals))); names.append(f"{cname}_{s}_{stat}")
    for sname, labs in (("lesion", (1, 2, 3)), ("enh", (3,))):
        region = np.isin(mask, labs)
        vol = region.sum()
        if vol:
            surface = (region & ~ndimage.binary_erosion(region)).sum()
            _, ncomp = ndimage.label(region)
            idx = np.argwhere(region)
            bbox = np.prod(idx.max(0) - idx.min(0) + 1)
            vals = [surface / vol, float(ncomp), vol / bbox, (np.pi ** (1 / 3)) * (6 * vol) ** (2 / 3) / max(surface, 1)]
        else:
            vals = [0.0, 0.0, 0.0, 0.0]
        feats += vals; names += [f"{sname}_surface_to_volume", f"{sname}_components", f"{sname}_extent", f"{sname}_sphericity"]
    lesion = np.isin(mask, (1, 2, 3)); cavity = mask == 4
    centre = np.array(mask.shape) / 2
    lc = (np.argwhere(lesion).mean(0) - centre) * voxel_mm if lesion.any() else np.zeros(3)
    cc = (np.argwhere(cavity).mean(0) - centre) * voxel_mm if cavity.any() else None
    feats += list(lc) + [float(np.sign(lc[0])), float(np.linalg.norm(lc - cc)) if cc is not None and lesion.any() else 0.0]
    names += ["lesion_centroid_x", "lesion_centroid_y", "lesion_centroid_z", "lesion_hemisphere", "lesion_cavity_distance"]
    return np.array(feats, np.float32), names


@torch.no_grad()
def encoder_features(enc, imgs, mask, brain, device, normalize: bool) -> np.ndarray:
    roi = ndimage.binary_dilation(mask > 0, iterations=5)
    shape = np.array(mask.shape); padded = (np.ceil(shape / 32) * 32).astype(int)
    pad = [(0, int(p - s)) for s, p in zip(shape, padded)]
    out = []
    for s in SEQS:
        x = zscore(imgs[s], brain) if normalize else imgs[s].astype(np.float32) / max(np.percentile(imgs[s][brain], 99), 1e-6)
        x = torch.from_numpy(np.pad(x, pad))[None, None].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = enc(x)[STAGE].float()[0]  # C, d, h, w
        grid = f.shape[1:]
        def pooled(region):
            r = torch.from_numpy(np.pad(region, pad).astype(np.float32))[None, None].to(device)
            r = F.adaptive_max_pool3d(r, grid)[0, 0] > 0
            return f[:, r].mean(1) if r.any() else torch.zeros(f.shape[0], device=device)
        out += [pooled(roi).cpu().numpy(), pooled(brain).cpu().numpy()]
    return np.concatenate(out).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    device = "cuda"
    enc = build_encoder(a.ckpt).to(device)
    keys, f1, f2z, f2r, names = [], [], [], [], None
    visits = sorted(p for p in a.images.glob("*/*") if p.is_dir())
    for vdir in visits[: a.limit or None]:
        pid, tp = vdir.parent.name, vdir.name
        stem = f"{pid}_{tp}"
        mpath = vdir / f"{stem}_tumorMask.nii.gz"
        paths = {s: vdir / f"{stem}_brain_{s}.nii.gz" for s in SEQS}
        if not mpath.is_file() or not all(p.is_file() for p in paths.values()):
            continue
        m = nib.load(str(mpath)); mask = np.asarray(m.dataobj).astype(np.int16)
        imgs = {s: np.asarray(nib.load(str(p)).dataobj, dtype=np.float32) for s, p in paths.items()}
        if any(i.shape != mask.shape for i in imgs.values()):
            raise ValueError("image/mask shape mismatch")
        brain = np.any([imgs[s] > 0 for s in SEQS], axis=0)
        h, names = handcrafted(imgs, mask, brain, np.abs(np.diag(m.affine)[:3]))
        keys.append(f"{pid}/{tp}"); f1.append(h)
        f2z.append(encoder_features(enc, imgs, mask, brain, device, True))
        f2r.append(encoder_features(enc, imgs, mask, brain, device, False))
    np.savez(a.out, keys=np.array(keys), f1=np.stack(f1), f1_names=np.array(names), f2_z=np.stack(f2z), f2_raw=np.stack(f2r))
    print("visits", len(keys), "f1", np.stack(f1).shape, "f2", np.stack(f2z).shape,
          "finite", bool(np.isfinite(np.stack(f1)).all() and np.isfinite(np.stack(f2z)).all() and np.isfinite(np.stack(f2r)).all()))


if __name__ == "__main__":
    main()
