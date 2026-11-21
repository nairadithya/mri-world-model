"""Retry 3 preparation (GPU host): pair lists and per-visit caches.

Per visit (four sequences, brain z-scored, 160x192x160 mm box centred on the brain, 1 mm):
  s3      frozen OpenMind stage-3 output (256 x 20 x 24 x 20, fp16): training input for stage 4
  s4      frozen original stage-4 output (320 x 10 x 12 x 10, fp16): baseline C features
  img4    4 mm average-pooled image (4 x 40 x 48 x 40, fp16): pixel-arm target
  blocks  MU only: 8 mm block fractions (20 x 24 x 20) of whole abnormality (labels 1-3) and
          enhancing (label 3), fp16
Pairs: MU from Retry 2's pairs.json (actions, interval); LUMIERE consecutive weeks with a
positive nominal gap (interval = 7 x weeks, actions unknown). Brief: docs/retry-3-jepa-world-model/BRIEF.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CKPT_SHA256 = "7a847af785635335c00e711d16ff4d225d86ecd5992b14c059df2b520e3ee933"
BOX = np.array([160, 192, 160])
MU_SEQS = ("t1n", "t1c", "t2w", "t2f")
LU_SEQS = ("t1", "ct1", "t2", "flair")


def build_encoder(path: Path) -> nn.Module:
    from dynamic_network_architectures.architectures.unet import ResidualEncoderUNet
    if hashlib.sha256(path.read_bytes()).hexdigest() != CKPT_SHA256:
        raise ValueError("OpenMind checkpoint hash mismatch")
    net = ResidualEncoderUNet(
        input_channels=4, n_stages=6, features_per_stage=(32, 64, 128, 256, 320, 320), conv_op=nn.Conv3d,
        kernel_sizes=[3] * 6, strides=[1, 2, 2, 2, 2, 2], n_blocks_per_stage=[1, 3, 4, 6, 6, 6], num_classes=2,
        n_conv_per_stage_decoder=[1] * 5, conv_bias=True, norm_op=nn.InstanceNorm3d,
        norm_op_kwargs={"eps": 1e-5, "affine": True}, nonlin=nn.LeakyReLU,
        nonlin_kwargs={"negative_slope": 1e-2, "inplace": True})
    w = torch.load(path, map_location="cpu", weights_only=False)["network_weights"]
    adapted = {}
    for key, target in net.encoder.state_dict().items():
        src = w["encoder." + key]
        if src.shape != target.shape:  # official adaptation: averaged stem over 4 channels
            if not (key.startswith("stem.") and src.ndim == 5 and src.shape[1] == 1 and target.shape[1] == 4):
                raise ValueError("unexpected tensor mismatch: " + key)
            src = src.repeat(1, 4, 1, 1, 1) / 4
        adapted[key] = src
    net.encoder.load_state_dict(adapted, strict=True)
    return net.encoder.eval()


def crop_box(brain: np.ndarray):
    idx = np.argwhere(brain)
    centre = ((idx.min(0) + idx.max(0)) / 2).round().astype(int)
    lo = centre - BOX // 2
    return lo


def take(vol: np.ndarray, lo: np.ndarray) -> np.ndarray:
    out = np.zeros(tuple(BOX), dtype=vol.dtype)
    src_lo = np.maximum(lo, 0); src_hi = np.minimum(lo + BOX, vol.shape)
    dst_lo = src_lo - lo; dst_hi = dst_lo + (src_hi - src_lo)
    out[dst_lo[0]:dst_hi[0], dst_lo[1]:dst_hi[1], dst_lo[2]:dst_hi[2]] = \
        vol[src_lo[0]:src_hi[0], src_lo[1]:src_hi[1], src_lo[2]:src_hi[2]]
    return out


@torch.no_grad()
def process(enc, paths: list[Path], mask_path: Path | None, out: Path, device="cuda", lo=None, save_x=True):
    imgs = [np.asarray(nib.load(str(p)).dataobj, dtype=np.float32) for p in paths]
    if len({i.shape for i in imgs}) != 1:
        raise ValueError("sequence shapes differ")
    brain = np.any([i > 0 for i in imgs], axis=0)
    lo = crop_box(brain) if lo is None else np.asarray(lo)  # amendment 12: per-patient common box on real data
    x = []
    for i in imgs:
        v = i[brain]
        z = np.where(brain, (i - v.mean()) / max(v.std(), 1e-6), 0.0).astype(np.float32)
        x.append(take(z, lo))
    x = torch.from_numpy(np.stack(x))[None].to(device)
    h = enc.stem(x)
    for k in range(4):
        h = enc.stages[k](h)
    s3 = h
    s4 = enc.stages[4](s3)
    rec = {"s3": s3[0].half().cpu().numpy(), "s4": s4[0].half().cpu().numpy(),
           "img4": F.avg_pool3d(x, 4)[0].half().cpu().numpy(), "crop_lo": lo}
    if mask_path is not None:
        m = take(np.asarray(nib.load(str(mask_path)).dataobj).astype(np.int16), lo)
        whole = torch.from_numpy(np.isin(m, (1, 2, 3)).astype(np.float32))[None, None]
        enh = torch.from_numpy((m == 3).astype(np.float32))[None, None]
        rec["blocks_whole"] = F.avg_pool3d(whole, 8)[0, 0].half().numpy()
        rec["blocks_enh"] = F.avg_pool3d(enh, 8)[0, 0].half().numpy()
    np.savez(out, **rec)
    if save_x:
        np.save(str(out).replace(".npz", ".x.npy"), x[0].half().cpu().numpy())  # full-res input (amendment 8)


def lumiere_visits(root: Path):
    visits = {}
    for p in sorted(root.glob("Patient-*/week-*")):
        ss = p / "DeepBraTumIA-segmentation" / "atlas" / "skull_strip"
        paths = [ss / f"{s}_skull_strip.nii.gz" for s in LU_SEQS]
        if not all(q.is_file() for q in paths):
            continue
        m = re.match(r"week-(\d+)(?:-(\d+))?$", p.name)
        visits[(p.parent.name, p.name)] = {"week": int(m[1]), "order": int(m[2] or 0), "paths": paths}
    return visits


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mu-images", type=Path, required=True)
    ap.add_argument("--mu-pairs", type=Path, required=True)
    ap.add_argument("--lumiere", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="smoke: limit pairs per cohort")
    ap.add_argument("--patient-box", action="store_true", help="amendment 12: one crop box per patient (union of brain boxes)")
    ap.add_argument("--no-x", action="store_true")
    a = ap.parse_args()
    cache = a.out / "cache"; cache.mkdir(parents=True, exist_ok=True)
    enc = build_encoder(a.ckpt).cuda()
    mu_pairs = json.loads(a.mu_pairs.read_text())
    lu = lumiere_visits(a.lumiere)
    by_p = {}
    for (pid, w), v in lu.items():
        by_p.setdefault(pid, []).append((v["week"], v["order"], w))
    lu_pairs, same_week = [], 0
    for pid, vs in by_p.items():
        vs.sort()
        for (w0, _, a0), (w1, _, a1) in zip(vs, vs[1:]):
            if w1 == w0:
                same_week += 1
                continue
            lu_pairs.append({"cohort": "lumiere", "patient": pid, "visits": [a0, a1], "horizon": 7 * (w1 - w0)})
    pairs = [{"cohort": "mu", "patient": r["patient"], "visits": r["visits"], "horizon": r["horizon"],
              "day_current": r["day_current"], "actions": {k: r[k] for k in
              ("rt_frac", "rt_recent", "tmz_frac", "bev_frac", "other_systemic_frac", "ttf_frac",
               "local_procedure", "new_treatment", "log_days_since_rt_end")}} for r in mu_pairs]
    if a.limit:
        pairs, lu_pairs = pairs[: a.limit], lu_pairs[: a.limit]
    todo = {}
    for r in pairs:
        for v in r["visits"]:
            d = a.mu_images / r["patient"] / v; stem = f"{r['patient']}_{v}"
            todo[f"mu__{r['patient']}__{v}"] = ([d / f"{stem}_brain_{s}.nii.gz" for s in MU_SEQS], d / f"{stem}_tumorMask.nii.gz")
    for r in lu_pairs:
        for v in r["visits"]:
            todo[f"lumiere__{r['patient']}__{v}"] = (lu[(r["patient"], v)]["paths"], None)
    boxes = {}
    if a.patient_box:  # union of each patient's brain bounding boxes -> shared crop origin
        ext = {}
        for key, (paths, _) in todo.items():
            pid = key.split("__")[1]
            b = np.any([np.asarray(nib.load(str(q)).dataobj) > 0 for q in paths], axis=0)
            idx = np.argwhere(b); lo_, hi_ = idx.min(0), idx.max(0)
            e = ext.get(pid); ext[pid] = (lo_, hi_) if e is None else (np.minimum(e[0], lo_), np.maximum(e[1], hi_))
        boxes = {pid: (((e[0] + e[1]) / 2).round().astype(int) - BOX // 2) for pid, e in ext.items()}
    for i, (key, (paths, mask)) in enumerate(sorted(todo.items())):
        out = cache / f"{key}.npz"
        need_x = not a.no_x and not Path(str(out).replace(".npz", ".x.npy")).exists()
        if not out.exists() or need_x:
            process(enc, paths, mask, out, lo=boxes.get(key.split("__")[1]), save_x=not a.no_x)
        if i % 50 == 0:
            print(f"{i}/{len(todo)}", flush=True)
    (a.out / "pairs.json").write_text(json.dumps(pairs + lu_pairs, indent=1))
    print(json.dumps({"mu_pairs": len(pairs), "lumiere_pairs": len(lu_pairs), "lumiere_same_week_excluded": same_week,
                      "lumiere_visits_with_all_sequences": len(lu), "cached_visits": len(todo)}))


if __name__ == "__main__":
    main()
