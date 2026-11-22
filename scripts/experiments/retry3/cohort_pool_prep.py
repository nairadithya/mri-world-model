"""Stage-2 pooled-cohort preparation (amendment 18, GPU host): UCSF-ALPTDG and SAILOR visits in MU's array layout.

Every image is reoriented to LPS array axes (MU's layout) with nibabel orientation transforms, brain z-scored, cropped
with one box per patient (centre of the union of brain extents) and encoded by the frozen OpenMind encoder exactly as
for MU and LUMIERE. Blocks are 8 mm fractions of the whole-abnormality label:
  UCSF   expert labels 1|2|3 (non-enhancing core, FLAIR hyperintensity, enhancing); 4 = resection cavity is excluded,
         matching MU's 1|2|3. Label meanings are confirmed by --label-check before encoding.
  SAILOR expert CL masks: ContrastEnhancedMask-CL | EdemaMask-CL (MNI2009c derivatives). ONCOHabitats masks are pooled
         too (blocks_onco) for a second-segmenter placement check.
Pairs: consecutive visits of one patient. UCSF: interval from the clinical table (sheet 2), actions unknown.
SAILOR: interval from intervals-days.txt, actions unknown (treatment.txt is coarse; not used in amendment 18).
Sessions with an empty or non-finite sequence (K3-1 guard), or with a sequence covering under 80% of the union
brain (partial-coverage guard), are skipped. Patient-free summary to stdout.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from torch.nn import functional as F

from prep_retry3 import BOX, build_encoder, take

LPS = nib.orientations.axcodes2ornt(("L", "P", "S"))


def load_lps(path: Path, dtype=np.float32):
    img = nib.load(str(path))
    xf = nib.orientations.ornt_transform(nib.orientations.io_orientation(img.affine), LPS)
    a = nib.orientations.apply_orientation(np.asarray(img.dataobj, dtype=dtype), xf)
    return np.ascontiguousarray(a), img.header.get_zooms()[:3]


def pool8(m):
    return F.avg_pool3d(torch.from_numpy(m.astype(np.float32))[None, None], 8)[0, 0].numpy()


@torch.no_grad()
def encode(enc, imgs, lo):
    brain = np.any([i > 0 for i in imgs], axis=0)
    x = []
    for i in imgs:
        v = i[brain]
        x.append(take(np.where(brain, (i - v.mean()) / max(v.std(), 1e-6), 0.0).astype(np.float32), lo))
    x = torch.from_numpy(np.stack(x))[None].cuda()
    h = enc.stem(x)
    for k in range(4):
        h = enc.stages[k](h)
    return {"s3": h[0].half().cpu().numpy(), "s4": enc.stages[4](h)[0].half().cpu().numpy(),
            "img4": F.avg_pool3d(x, 4)[0].half().cpu().numpy(), "crop_lo": lo}


# ---------------------------------------------------------------- cohorts
def read_xlsx(path: Path):
    """Minimal .xlsx reader (stdlib only): {sheet_xml_name: [row dicts keyed by header]}."""
    import re
    import zipfile
    from xml.etree import ElementTree as ET
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    z = zipfile.ZipFile(path)
    ss = ["".join(t.text or "" for t in si.iter(f"{ns}t")) for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(f"{ns}si")]
    out = {}
    for sh in sorted(n for n in z.namelist() if re.match(r"xl/worksheets/sheet\d+\.xml", n)):
        rows = []
        for r in ET.fromstring(z.read(sh)).iter(f"{ns}row"):
            row = {}
            for c in r.findall(f"{ns}c"):
                v = c.find(f"{ns}v")
                if v is not None:
                    row[re.match(r"[A-Z]+", c.get("r"))[0]] = ss[int(v.text)] if c.get("t") == "s" else v.text
            rows.append(row)
        out[sh] = [{rows[0].get(k, k): v for k, v in r.items()} for r in rows[1:]] if rows else []
    return out


def ucsf_table(root: Path):
    """Days from scan 1 to scan 2 per patient (clinical table, sheet 2)."""
    xl = next(root.glob("*.xlsx"), None)
    col = "Days from 1st scan to 2nd scan"
    out = {}
    for rows in (read_xlsx(xl).values() if xl else []):
        for r in rows:
            if col in r and "SubjectID" in r:
                try:
                    out[str(r["SubjectID"]).strip()] = float(r[col])
                except ValueError:
                    pass
    return out, col if out else None


def ucsf_visits(root: Path):
    seqs = ("t1", "t1ce", "t2", "flair")
    vis = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        for tp in ("time1", "time2"):
            paths = [d / f"{d.name}_{tp}_{s}.nii.gz" for s in seqs]
            seg = d / f"{d.name}_{tp}_seg.nii.gz"
            if all(p.is_file() for p in paths) and seg.is_file():
                vis.setdefault(d.name, []).append((tp, paths, {"seg": seg}))
    return vis


def ucsf_labels(files):
    m, _ = load_lps(files["seg"], np.float32)
    m = np.rint(m).astype(np.int16)
    return {"whole": np.isin(m, (1, 2, 3)), "enh": m == 3}


def sailor_visits(root: Path):
    seqs = ("T1", "T1c", "T2", "Flair")
    vis = {}
    for sd in sorted(root.glob("sub-*")):
        for ses in sorted(sd.glob("ses-*"), key=lambda p: int(p.name.split("-")[1])):
            paths = [ses / f"{s}.nii.gz" for s in seqs]
            ce, ed = ses / "ContrastEnhancedMask-CL.nii.gz", ses / "EdemaMask-CL.nii.gz"
            if all(p.is_file() for p in paths) and ce.is_file() and ed.is_file():
                vis.setdefault(sd.name, []).append((ses.name, paths, {"ce": ce, "ed": ed, "onco_ce": ses / "ContrastEnhancedMask-ONCO.nii.gz",
                                                                      "onco_ed": ses / "EdemaMask-ONCO.nii.gz", "onco_nc": ses / "NecrosisMask-ONCO.nii.gz"}))
    return vis


def sailor_labels(files):
    ce = load_lps(files["ce"])[0] > 0.5
    ed = load_lps(files["ed"])[0] > 0.5
    out = {"whole": ce | ed, "enh": ce}
    if all(files[k].is_file() for k in ("onco_ce", "onco_ed", "onco_nc")):
        out["onco"] = np.any([load_lps(files[k])[0] > 0.5 for k in ("onco_ce", "onco_ed", "onco_nc")], axis=0)
    return out


def sailor_intervals(root: Path, pid, sessions):
    """Days between consecutive sessions; intervals-days.txt location and format are checked at run time."""
    f = root / pid / "intervals-days.txt"
    return [float(x) for x in f.read_text().replace(",", " ").split()] if f.is_file() else None


# ---------------------------------------------------------------- checks
def label_check(vis, n=25):
    """Median brain-z-scored intensity per UCSF label value: confirms which label is enhancing / cavity."""
    acc = {}
    for pid in list(vis)[:n]:
        tp, paths, files = vis[pid][0]
        imgs = [load_lps(p)[0] for p in paths]
        brain = np.any([i > 0 for i in imgs], axis=0)
        z = [(i - i[brain].mean()) / i[brain].std() for i in imgs]
        m = np.rint(load_lps(files["seg"])[0]).astype(int)
        for lab in np.unique(m[m > 0]):
            sel = m == lab
            acc.setdefault(int(lab), []).append([float(np.median(zi[sel])) for zi in z] + [float(sel.sum())])
    return {lab: dict(zip(("t1", "t1ce", "t2", "flair", "voxels"), np.median(np.array(v), 0).round(2).tolist()), n=len(v))
            for lab, v in sorted(acc.items())}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cohort", choices=("ucsf", "sailor"), required=True)
    ap.add_argument("--root", type=Path, required=True, help="UCSF patient dirs, or SAILOR mni2009c-n-s dir")
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--out", type=Path, required=True, help="pooled work dir (cache/ and pairs_<cohort>.json)")
    ap.add_argument("--mu-cache", type=Path, help="MU cache dir, for the orientation check")
    ap.add_argument("--label-check", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--merge", action="store_true", help="combine shard states into pairs and the summary")
    a = ap.parse_args()
    if a.merge:
        return merge(a)
    vis = ucsf_visits(a.root) if a.cohort == "ucsf" else sailor_visits(a.root)
    if a.limit:
        vis = dict(list(vis.items())[: a.limit])
    if a.label_check:
        print(json.dumps({"patients": len(vis), "visits": sum(map(len, vis.values())), "labels": label_check(vis)}, indent=1))
        return
    vis = {k: v for i, (k, v) in enumerate(vis.items()) if i % a.nshards == a.shard}
    labels_fn = ucsf_labels if a.cohort == "ucsf" else sailor_labels
    cache = a.out / "cache"; cache.mkdir(parents=True, exist_ok=True)
    enc = build_encoder(a.ckpt).cuda()
    skipped, skipped_cov, kept, inside, dices, zooms, occ = 0, 0, {}, [], [], set(), []
    for pid, vv in vis.items():
        good = []
        for v, paths, files in vv:  # pass 1: K3-1 guard, per-patient box
            imgs = [load_lps(p) for p in paths]
            zooms.add(tuple(float(z) for z in np.round(imgs[0][1], 2)))
            arr = [i[0] for i in imgs]
            if len({x.shape for x in arr}) != 1 or any((not np.isfinite(x).all()) or x.max() <= 0 for x in arr):
                skipped += 1; continue
            union = np.any([x > 0 for x in arr], axis=0)
            if min((x > 0).sum() / union.sum() for x in arr) < 0.8:  # partial-coverage guard (amendment 18)
                skipped_cov += 1; continue
            idx = np.argwhere(union)
            good.append((v, paths, files, idx.min(0), idx.max(0)))
        if len(good) < 2:
            continue
        lo = (((np.min([g[3] for g in good], 0) + np.max([g[4] for g in good], 0)) / 2).round().astype(int) - BOX // 2)
        for v, paths, files, _, _ in good:  # pass 2: encode, labels
            arr = [load_lps(p)[0] for p in paths]
            rec = encode(enc, arr, lo)
            brain = take(np.any([x > 0 for x in arr], axis=0), lo)
            lab = {k: take(m, lo) for k, m in labels_fn(files).items()}
            rec["blocks_whole"] = pool8(lab["whole"]).astype(np.float16)
            rec["blocks_enh"] = pool8(lab["enh"]).astype(np.float16)
            if "onco" in lab:
                rec["blocks_onco"] = pool8(lab["onco"]).astype(np.float16)
                bh, bo = rec["blocks_whole"] >= 0.1, rec["blocks_onco"] >= 0.1
                if bh.sum() + bo.sum():
                    dices.append(float(2 * (bh & bo).sum() / (bh.sum() + bo.sum())))
            if lab["whole"].sum():
                inside.append(float((lab["whole"] & brain).sum() / lab["whole"].sum()))
            if len(occ) < 60:
                occ.append(pool8(brain))
            np.savez(cache / f"{a.cohort}__{pid}__{v}.npz", **rec)
        kept[pid] = [g[0] for g in good]
        print(f"{len(kept)}/{len(vis)} patients", flush=True)
    st = {"kept": kept, "skipped": skipped, "skipped_cov": skipped_cov, "inside": inside, "dices": dices, "zooms": sorted(map(list, zooms))}
    (a.out / f"state_{a.cohort}.{a.shard}.json").write_text(json.dumps(st))
    np.save(a.out / f"occ_{a.cohort}.{a.shard}.npy", np.array(occ))
    if a.nshards == 1:
        merge(a)


def merge(a):
    kept, skipped, skipped_cov, inside, dices, zooms, occ = {}, 0, 0, [], [], set(), []
    for f in sorted(a.out.glob(f"state_{a.cohort}.*.json")):
        st = json.loads(f.read_text())
        kept.update(st["kept"]); skipped += st["skipped"]; skipped_cov += st["skipped_cov"]
        inside += st["inside"]; dices += st["dices"]; zooms |= {tuple(z) for z in st["zooms"]}
        o = np.load(str(f).replace("state_", "occ_").replace(".json", ".npy"))
        occ += list(o)
    pairs, horizon_src, missing_h = [], None, 0
    table, col = ucsf_table(a.root) if a.cohort == "ucsf" else ({}, None)
    for pid, vs in kept.items():
        gaps = None
        if a.cohort == "sailor":
            iv = sailor_intervals(a.root, pid, vs)
            allv = sorted((d.name for d in (a.root / pid).glob("ses-*")), key=lambda n: int(n.split("-")[1]))
            if iv is not None and len(iv) == len(allv) - 1:  # gaps follow the FULL session order (src/data/sailor.py)
                cum = np.r_[0, np.cumsum(iv)]; day = dict(zip(allv, cum))
                gaps = [day[b] - day[a_] for a_, b in zip(vs, vs[1:])]
        elif pid in table:
            gaps = [table[pid]]
        for k, (v0, v1) in enumerate(zip(vs, vs[1:])):
            h = gaps[k] if gaps is not None else None
            if h is None or not h > 0:
                missing_h += 1; continue
            pairs.append({"cohort": a.cohort, "patient": pid, "visits": [v0, v1], "horizon": float(h),
                          "actions": None, "actions_known": False, "day_current": None})
    (a.out / f"pairs_{a.cohort}.json").write_text(json.dumps(pairs, indent=1))
    summ = {"cohort": a.cohort, "patients_kept": len(kept), "visits_encoded": sum(map(len, kept.values())),
            "sessions_skipped_k3_guard": skipped, "sessions_skipped_coverage_guard": skipped_cov, "pairs": len(pairs), "pairs_without_interval": missing_h,
            "interval_column": col, "voxel_sizes": sorted(map(list, zooms)),
            "placement_whole_inside_brain_median": float(np.median(inside)) if inside else None,
            "placement_whole_inside_brain_p05": float(np.quantile(inside, 0.05)) if inside else None,
            "block_dice_expert_vs_onco_median": float(np.median(dices)) if dices else None,
            "horizon_days_median": float(np.median([p["horizon"] for p in pairs])) if pairs else None}
    if a.mu_cache is not None and occ:  # orientation: mean brain occupancy vs MU's, and with each axis flipped
        mu = [pool8((np.abs(np.load(f)["img4"].astype(np.float32)).sum(0) > 0).repeat(4, 0).repeat(4, 1).repeat(4, 2))
              for f in sorted(a.mu_cache.glob("mu__*.npz"))[:60]]
        A, B = np.mean(mu, 0).ravel(), np.mean(occ, 0)
        summ["orientation_corr_vs_mu"] = {name: float(np.corrcoef(A, (np.flip(B, ax) if ax is not None else B).ravel())[0, 1])
                                          for name, ax in (("as_is", None), ("flip0", 0), ("flip1", 1), ("flip2", 2))}
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
