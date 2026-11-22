"""Review diagnostic (exploratory, aggregates only): is control v2's cue visible in frozen tokens, and is the
transport rule linearly learnable from them? Synthetic tuning folds 0-3 only (fold 4 untouched here).
Run from repo/scripts/experiments/retry3 on the GPU host (CPU only)."""
import json, sys
from pathlib import Path
import numpy as np
import torch
from scipy import ndimage
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F
import score_retry3 as S

W = Path(sys.argv[1]); GRID = (20, 24, 20)
pairs = [p for p in json.loads((W / "pairs_syn.json").read_text()) if S.fold_of(p["patient"]) != 4]
cent = np.stack(np.meshgrid(*[np.arange(n) * 8 + 3.5 for n in GRID], indexing="ij"), -1).astype(np.float32)
pool = lambda a, f: f(torch.from_numpy(a)[None], 2)[0].numpy()

recs = []
for p in pairs:
    b = S.blocks_for(W, p)
    if b is None:
        continue
    c = np.load(W / "cache" / f"syn__{p['patient']}__{p['visits'][0]}.npz"); n = np.load(W / "cache" / f"syn__{p['patient']}__{p['visits'][1]}.npz")
    whole = c["blocks_whole"].astype(np.float32); abn = whole >= 0.1
    ic, inx = c["img4"].astype(np.float32), n["img4"].astype(np.float32)
    brain = pool((np.abs(ic).sum(0) > 0).astype(np.float32)[None], F.avg_pool3d)[0] > 0.5
    dist = ndimage.distance_transform_edt(~abn) * 8.0
    centroid = (cent * whole[..., None]).sum((0, 1, 2)) / whole.sum()
    cur = S.layer_norm_rows(S.per_block(c["s3"])); nxt = S.layer_norm_rows(S.per_block(n["s3"]))
    pix = np.concatenate([pool(ic[2:4], F.avg_pool3d), pool(ic[2:4], F.max_pool3d)]).reshape(4, -1).T
    act = int(p["synthetic_action"]); cue = np.zeros(GRID, bool)
    if act == 0:  # exact: the next scan is the same scan without the cue
        d = pool(ic[2:4] - inx[2:4], F.avg_pool3d).sum(0); cue = d >= 0.5 * d.max()
        cue_idx = np.unravel_index(int(d.argmax()), GRID)
    else:  # derived: cue = target - 16 mm along (target - lesion centroid)
        pl = np.load(W / "cache" / f"syn__{p['patient']}__{p['visits'][1]}-planted.npz")["planted_blocks"].astype(np.float32)
        tc = (cent * pl[..., None]).sum((0, 1, 2)) / pl.sum(); u = tc - centroid; u /= np.linalg.norm(u)
        cue_idx = tuple(np.clip(np.floor((tc - 16 * u) / 8).astype(int), 0, np.array(GRID) - 1)); cue[cue_idx] = True
    u_b = cent - centroid; u_b /= np.linalg.norm(u_b, axis=-1, keepdims=True) + 1e-6
    src = np.clip(np.floor((cent - 16 * u_b) / 8).astype(int), 0, np.array(GRID) - 1)  # block 16 mm inward of each block
    shift = np.linalg.norm(cur - nxt, axis=1).reshape(GRID)
    recs.append(dict(b, pair=p, patient=p["patient"], fold=S.fold_of(p["patient"]), act=act, cur=cur, nxt_tok=nxt, pix=pix,
                     band=(brain & (dist <= 16)).reshape(-1), cue=cue.reshape(-1), cue_idx=cue_idx, src=src.reshape(-1, 3),
                     geo=np.stack([dist, ndimage.uniform_filter(whole, size=3), whole], -1).reshape(-1, 3),
                     shift=shift, brain=brain, dist=dist))
out = {"pairs": len(recs), "action_on": sum(r["act"] for r in recs), "patients": len({r["patient"] for r in recs})}

# 1. token footprint: action-off pairs differ only by the cue; action-on pairs only by the appearing lesion
off = [r for r in recs if r["act"] == 0]; on = [r for r in recs if r["act"] == 1]
out["token_shift_action_off"] = {"at_cue_block": float(np.mean([r["shift"][r["cue_idx"]] for r in off])),
                                 "other_brain_blocks_median": float(np.mean([np.median(r["shift"][r["brain"] & ~r["cue"].reshape(GRID)]) for r in off])),
                                 "cue_block_distance_to_lesion_mm": float(np.mean([r["dist"][r["cue_idx"]] for r in off])),
                                 "cue_block_in_abnormal_block_frac": float(np.mean([r["dist"][r["cue_idx"]] == 0 for r in off]))}
out["token_shift_action_on"] = {"at_target_blocks": float(np.mean([r["shift"].reshape(-1)[r["cand"]][r["label"] == 1].mean() for r in on if r["label"].any()])),
                                "at_derived_cue_block": float(np.mean([r["shift"][r["cue_idx"]] for r in on]))}


def per_patient(rows):  # rows: (patient, y, s) per pair -> mean over patients of mean per-pair AUROC
    per = {}
    for pid, y, s in rows:
        if 0 < y.sum() < len(y):
            per.setdefault(pid, []).append(roc_auc_score(y, s))
    return float(np.mean([np.mean(v) for v in per.values()])), len(per)


def fit(X, y, C=0.1):
    mu, sd = X.mean(0), X.std(0) + 1e-8
    m = LogisticRegression(C=C, max_iter=3000).fit((X - mu) / sd, y)
    return lambda Z: m.decision_function((Z - mu) / sd)


# 2. cue probe: among in-brain blocks within 16 mm of the lesion, which block holds the cue?
probe, cue_score = {k: {"off": [], "on": []} for k in ("geometry", "pixels", "tokens_pca16", "tokens_256")}, {}
for f in range(4):
    tr = [r for r in recs if r["fold"] != f]; te = [r for r in recs if r["fold"] == f]
    Ttr = np.vstack([r["cur"][r["band"]] for r in tr]); mu, sd = Ttr.mean(0), Ttr.std(0) + 1e-6
    pca = PCA(16, random_state=0).fit((Ttr - mu) / sd)
    feats = {"geometry": lambda r, m: r["geo"][m], "pixels": lambda r, m: np.hstack([r["geo"][m], r["pix"][m]]),
             "tokens_pca16": lambda r, m: np.hstack([r["geo"][m], pca.transform((r["cur"][m] - mu) / sd)]),
             "tokens_256": lambda r, m: np.hstack([r["geo"][m], r["cur"][m]])}
    ytr = np.concatenate([r["cue"][r["band"]] for r in tr]).astype(int)
    for k, fn in feats.items():
        model = fit(np.vstack([fn(r, r["band"]) for r in tr]), ytr)
        for r in te:
            s = model(fn(r, r["band"])); probe[k]["on" if r["act"] else "off"].append((r["patient"], r["cue"][r["band"]].astype(int), s))
        if k in ("pixels", "tokens_256"):  # score every block (out-of-fold for test pairs, in-sample for training pairs of this fold)
            allm = np.ones(len(r["cue"]), bool)
            for r in recs:
                cue_score[(k, f, S.pkey(r["pair"]))] = model(fn(r, allm)).reshape(GRID)
    print("probe fold", f, flush=True)
out["cue_probe_per_pair_auroc"] = {k: {g: dict(zip(("auroc", "patients"), per_patient(v[g]))) for g in ("off", "on")} for k, v in probe.items()}

# 3. rule-aware readout on the scored endpoint: cue score read 16 mm inward of each candidate, gated by the action
arms = {k: {} for k in ("G+A", "CA", "RULE_tokens", "RULE_pixels", "Oracle")}
for f in range(4):
    tr = [r for r in recs if r["fold"] != f]; te = [r for r in recs if r["fold"] == f]
    Ttr = np.vstack([r["cur"][r["cand"]] for r in tr]); mu, sd = Ttr.mean(0), Ttr.std(0) + 1e-6; pca = PCA(16, random_state=0).fit((Ttr - mu) / sd)
    Ntr = np.vstack([r["nxt_tok"][r["cand"]] for r in tr]); mun, sdn = Ntr.mean(0), Ntr.std(0) + 1e-6; pcan = PCA(16, random_state=0).fit((Ntr - mun) / sdn)

    def rule(r, k):
        sc = ndimage.maximum_filter(cue_score[(k, f, S.pkey(r["pair"]))], size=3)
        s = sc[tuple(r["src"][r["cand"]].T)]
        return np.stack([s, s * r["act"]], 1)
    X = {"G+A": lambda r: np.hstack([r["G"], np.full((len(r["label"]), 1), r["act"])]),
         "CA": lambda r: np.hstack([r["G"], np.full((len(r["label"]), 1), r["act"]), pca.transform((r["cur"][r["cand"]] - mu) / sd)]),
         "RULE_tokens": lambda r: np.hstack([r["G"], np.full((len(r["label"]), 1), r["act"]), rule(r, "tokens_256")]),
         "RULE_pixels": lambda r: np.hstack([r["G"], np.full((len(r["label"]), 1), r["act"]), rule(r, "pixels")]),
         "Oracle": lambda r: np.hstack([r["G"], pcan.transform((r["nxt_tok"][r["cand"]] - mun) / sdn)])}
    ytr = np.concatenate([r["label"] for r in tr]); gtr = np.concatenate([[r["patient"]] * len(r["label"]) for r in tr])
    for k, fn in X.items():
        model, _ = S.fit_logistic(np.vstack([fn(r) for r in tr]), ytr, gtr)
        for r in te:
            arms[k][S.pkey(r["pair"])] = (r["patient"], r["label"], model(fn(r)))
    print("readout fold", f, flush=True)
res, pa = {}, {}
for k, s in arms.items():
    res[k], pa[k] = S.summarize(s)
    onp = [(v[0], v[1], v[2]) for v in s.values() if v[1].any()]
    res[k]["within_pair_auroc_action_on"] = per_patient(onp)[0]
out["endpoint_readouts_cv_folds0-3"] = res
out["contrasts"] = {f"{a}_vs_{b}": S.contrast(pa[a], pa[b]) for a, b in (("RULE_tokens", "CA"), ("RULE_pixels", "CA"), ("CA", "G+A"), ("Oracle", "CA"))}
print(json.dumps(out, indent=1))
