"""Block-level segmentation label noise for the Retry 3 block endpoint on LUMIERE: DBT vs HD-GLIO-AUTO.

Stage 1 (extract): per visit, DBT atlas whole-abnormality mask, HDG FLAIR_origspace mask warped into the DBT atlas
  grid (182x218x182, via DBT flair.tfm; reuses the prior audit's extract.py), DBT atlas brain mask. Saved compressed
  to --scratch (private, per patient). Read in memory from the zip.
Stage 2 (analyze): one 160x192x160 box per patient (centre of union of that patient's brain bounding boxes, clipped
  to the grid), 8 mm average pooling, abnormal = pooled fraction >= 0.1, candidates and labels as in score_retry3.py.
Segmenter disagreement is a proxy for label noise, not test-retest.
"""
import re, sys, json, zipfile, argparse, collections, gzip, importlib.util
from pathlib import Path
import numpy as np, nibabel as nib
from multiprocessing import Pool
from scipy import ndimage
from sklearn.metrics import roc_auc_score

REPO = Path("/home/adithya/projects/world-model")
spec = importlib.util.spec_from_file_location("ext", REPO / "docs/retry-audit-2026-11-21/noise-ceiling/endpoints/extract.py")
ext = importlib.util.module_from_spec(spec); spec.loader.exec_module(ext)
BOX = (160, 192, 160)

def one_visit(job):
    p, v, scratch = job
    out = Path(scratch) / f"{p}__{v}.npz"
    if out.exists(): return (p, v, "cached")
    b = f"Imaging/{p}/{v}/"
    try:
        H, ah = ext.rd(b + "HD-GLIO-AUTO-segmentation/native/segmentation_FLAIR_origspace.nii.gz")
        S, asx = ext.rd(b + "DeepBraTumIA-segmentation/atlas/segmentation/seg_mask.nii.gz")
        Bm, _ = ext.rd(b + "DeepBraTumIA-segmentation/atlas/skull_strip/brain_mask.nii.gz")
        A, t, c = ext.tfm(b + "DeepBraTumIA-segmentation/native/transformation/flair.tfm")
    except KeyError as e:
        return (p, v, "missing " + str(e))
    Hw = ext.warp(H, ah, A, t, c, asx, S.shape)
    np.savez_compressed(out, dbt=np.packbits(S > 0), hdg=np.packbits(Hw > 0), brain=np.packbits(Bm > 0), shape=np.array(S.shape))
    return (p, v, "ok")

def load(path):
    z = np.load(path); sh = tuple(z["shape"]); n = int(np.prod(sh))
    f = lambda k: np.unpackbits(z[k])[:n].reshape(sh).astype(bool)
    return f("dbt"), f("hdg"), f("brain")

def wkey(v):
    m = re.match(r"week-(\d+)(?:-(\d+))?", v); return int(m[1]), int(m[2] or 0)

def bbox(m):
    idx = np.argwhere(m); return idx.min(0), idx.max(0)

def pool8(m, start):
    s = np.array(start); sub = m[s[0]:s[0]+BOX[0], s[1]:s[1]+BOX[1], s[2]:s[2]+BOX[2]].astype(np.float32)
    return sub.reshape(20, 8, 24, 8, 20, 8).mean((1, 3, 5))

def kappa(a, b):
    a = np.asarray(a, bool); b = np.asarray(b, bool); n = len(a)
    if n == 0: return np.nan
    po = (a == b).mean(); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return np.nan if pe == 1 else (po - pe) / (1 - pe)

def dice(a, b):
    s = a.sum() + b.sum(); return np.nan if s == 0 else 2 * (a & b).sum() / s

def cands(cur, brain, mode_abn):
    abn = cur >= 0.1
    if not abn.any(): return None
    dist = ndimage.distance_transform_edt(~abn) * 8.0
    c = (cur < 0.1) & (brain > 0.5) & (dist <= 24) & (dist > 0)
    return c if c.any() else None

def nm(x): return float(np.nanmean(x)) if len(x) and not np.all(np.isnan(x)) else None

def pat_uniform(rows, key):
    d = collections.defaultdict(list)
    for r in rows:
        if r.get(key) is not None and not np.isnan(r[key]): d[r["patient"]].append(r[key])
    pm = [np.mean(v) for v in d.values()]
    return dict(patient_uniform_mean=nm(pm), median_of_patient_means=float(np.median(pm)) if pm else None, n_patients=len(pm), n_units=sum(len(v) for v in d.values()))

def analyze(scratch, tag):
    files = sorted(Path(scratch).glob("*.npz")); by = collections.defaultdict(list)
    for f in files:
        p, v = f.stem.split("__"); by[p].append(v)
    visits, pairs, scored = [], [], []
    per_pat_auc = {"dbt_cands_hdg_score": collections.defaultdict(lambda: ([], [])), "hdg_cands_dbt_score": collections.defaultdict(lambda: ([], []))}
    all_visits_total = 0
    for p in sorted(by):
        vs = sorted(by[p], key=wkey); D = {}; boxes = []
        for v in vs:
            d, h, b = load(Path(scratch) / f"{p}__{v}.npz"); D[v] = (d, h, b); boxes.append(bbox(b))
        lo = np.min([b[0] for b in boxes], 0); hi = np.max([b[1] for b in boxes], 0)
        centre = (lo + hi + 1) / 2; shp = np.array(D[vs[0]][0].shape)
        start = np.clip(np.rint(centre - np.array(BOX) / 2).astype(int), 0, shp - np.array(BOX))
        blk = {}
        for v in vs:
            d, h, b = D[v]
            blk[v] = (pool8(d, start), pool8(h, start), pool8(b, start))
            fd, fh, fb = blk[v]; br = fb > 0.5
            ad, ah = (fd >= 0.1) & br, (fh >= 0.1) & br
            visits.append(dict(patient=p, visit=v, n_brain=int(br.sum()), n_dbt=int(ad.sum()), n_hdg=int(ah.sum()),
                               kappa=kappa(ad[br], ah[br]) if (ad.any() or ah.any()) else np.nan, dice=dice(ad, ah),
                               lesion_outside_box_dbt=int((d.sum() - d[start[0]:start[0]+160, start[1]:start[1]+192, start[2]:start[2]+160].sum()))))
        for v0, v1 in zip(vs[:-1], vs[1:]):
            if wkey(v0)[0] == wkey(v1)[0]: continue
            (d0, h0, b0), (d1, h1, _) = blk[v0], blk[v1]; br = b0 > 0.5
            row = dict(patient=p, v0=v0, v1=v1)
            for name, cur, nxt_a, nxt_b in (("dbt_cands", d0, d1, h1), ("hdg_cands", h0, h1, d1)):
                c = cands(cur, br.astype(np.float32), None)
                if c is None: row[name] = None; continue
                la, lb = nxt_a[c] >= 0.1, nxt_b[c] >= 0.1
                row[name] = dict(n_cand=int(c.sum()), pos_primary=int(la.sum()), pos_other=int(lb.sum()), pos_both=int((la & lb).sum()),
                                 kappa=kappa(la, lb), recall=(float((la & lb).sum() / la.sum()) if la.sum() else np.nan))
                key = "dbt_cands_hdg_score" if name == "dbt_cands" else "hdg_cands_dbt_score"
                per_pat_auc[key][p][0].append(la.astype(int)); per_pat_auc[key][p][1].append(nxt_b[c])
            pairs.append(row)
    res = dict(tag=tag, n_visits=len(visits), n_patients=len(by), n_pairs_total=len(pairs))
    res["visit_agreement"] = dict(
        n_visits_either_abnormal=int(sum(1 for r in visits if r["n_dbt"] or r["n_hdg"])),
        n_visits_dbt_abnormal=int(sum(1 for r in visits if r["n_dbt"])), n_visits_hdg_abnormal=int(sum(1 for r in visits if r["n_hdg"])),
        kappa=pat_uniform(visits, "kappa"), dice=pat_uniform(visits, "dice"),
        median_visit_dice=float(np.nanmedian([r["dice"] for r in visits])) if visits else None,
        median_blocks_dbt_abnormal=float(np.median([r["n_dbt"] for r in visits])), median_blocks_hdg_abnormal=float(np.median([r["n_hdg"] for r in visits])),
        visits_with_dbt_lesion_outside_box=int(sum(1 for r in visits if r["lesion_outside_box_dbt"] > 0)))
    for name, lab in (("dbt_cands", "candidates from DBT current; DBT label vs HDG label"), ("hdg_cands", "candidates from HDG current; HDG label vs DBT label")):
        rows = [dict(patient=r["patient"], **r[name]) for r in pairs if r[name]]
        for r in rows: r["recall_f"] = r["recall"]
        sub = [r for r in rows if r["pos_primary"] > 0]
        tot = dict(n_pairs_with_candidates=len(rows), n_patients=len({r["patient"] for r in rows}), n_candidates=sum(r["n_cand"] for r in rows),
                   positives_primary=sum(r["pos_primary"] for r in rows), positives_other=sum(r["pos_other"] for r in rows),
                   n_pairs_with_primary_positive=len(sub), n_patients_with_primary_positive=len({r["patient"] for r in sub}))
        pooled_recall = sum(r["pos_both"] for r in rows) / max(1, tot["positives_primary"])
        res["pair_" + name] = dict(description=lab, **tot, kappa_patient_uniform=pat_uniform([r for r in rows if r["pos_primary"] or r["pos_other"]], "kappa"),
                                   recall_patient_uniform=pat_uniform(sub, "recall"), recall_pooled=float(pooled_recall))
    rng = np.random.default_rng(0)
    for key, d in per_pat_auc.items():
        aucs = {}; pooled_y, pooled_s = [], []
        for p, (ys, ss) in d.items():
            y = np.concatenate(ys); s = np.concatenate(ss)
            pooled_y.append(y); pooled_s.append(s)
            if 0 < y.sum() < len(y): aucs[p] = roc_auc_score(y, s)
        v = np.array(list(aucs.values()))
        boot = [rng.choice(v, len(v)).mean() for _ in range(2000)] if len(v) > 1 else []
        yy = np.concatenate(pooled_y) if pooled_y else np.array([]); ss_ = np.concatenate(pooled_s) if pooled_s else np.array([])
        res["auroc_" + key] = dict(n_patients_scorable=len(v), n_patients_with_candidates=len(d), n_candidates=int(len(yy)), n_positives=int(yy.sum()),
                                   patient_uniform_auroc=float(v.mean()) if len(v) else None, median_patient_auroc=float(np.median(v)) if len(v) else None,
                                   boot_ci95=[float(np.quantile(boot, .025)), float(np.quantile(boot, .975))] if boot else None,
                                   pooled_auroc=float(roc_auc_score(yy, ss_)) if 0 < yy.sum() < len(yy) else None,
                                   patient_auroc_p10_p90=[float(np.quantile(v, .1)), float(np.quantile(v, .9))] if len(v) > 4 else None)
    return res, visits, pairs

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--scratch", required=True); ap.add_argument("--max-patients", type=int, default=0)
    ap.add_argument("--procs", type=int, default=4); ap.add_argument("--out", default=None); ap.add_argument("--analyze-only", action="store_true")
    a = ap.parse_args(); scratch = Path(a.scratch); scratch.mkdir(parents=True, exist_ok=True)
    if not a.analyze_only:
        names = zipfile.ZipFile(ext.ZIP).namelist(); vis = collections.defaultdict(list)
        for n in names:
            m = re.match(r"Imaging/(Patient-\d+)/(week-\d+(?:-\d+)?)/$", n)
            if m: vis[m[1]].append(m[2])
        pats = sorted(vis)[: a.max_patients or None]
        jobs = [(p, v, str(scratch)) for p in pats for v in sorted(vis[p])]
        with Pool(a.procs) as pool: r = pool.map(one_visit, jobs, chunksize=2)
        print(collections.Counter(x[2][:7] for x in r))
    res, visits, pairs = analyze(scratch, "full" if not a.max_patients else f"smoke{a.max_patients}")
    json.dump(dict(visits=visits, pairs=pairs), open(scratch / "tables.json", "w"), default=lambda o: None if isinstance(o, float) and np.isnan(o) else (float(o) if isinstance(o, np.floating) else int(o)))
    txt = json.dumps(res, indent=1, default=float); print(txt)
    if a.out: Path(a.out).write_text(txt)

if __name__ == "__main__": main()
