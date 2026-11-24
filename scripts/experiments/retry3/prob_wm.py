"""Retry 3 amendment 13 (exploratory): probabilistic world model on real MU pairs (GPU host).

Predicts a per-block probability of new abnormality with cross-entropy, on the same candidates, labels,
folds and metric as `score_retry3.py real`. Arms: PC (current state), PW (+ history and treatment),
PWs (PW with another patient's history and treatment), plus linear C and CH readouts for contrast.
Brief: docs/retry-3-jepa-world-model/BRIEF.md, amendment 13. Writes only patient-free aggregates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from torch import nn
from torch.nn import functional as F

import score_retry3 as S

GRID = (20, 24, 20)
STEPS, CHECK, BATCH, SEEDS = int(os.environ.get("WM_STEPS", 1500)), 50, 8, (0, 1, 2)  # WM_STEPS: smoke runs only
# amendment 15 learner options; the defaults reproduce amendments 13-14
CFG = {"sel": "bce", "aug": False, "in_ch": 256, "tok": "cur_tok", "ptok": "prev_tok", "known_flag": False, "val_cohort": None, "delta": False}


def nglob(arm):
    return 3 if arm == "PC" else 3 + 11 + int(CFG["known_flag"])


def inner_val(pid):
    return int(hashlib.sha256(f"r13inner:{pid}".encode()).hexdigest(), 16) % 5 == 0


class LazyRec(dict):
    """Record whose s3 / s3_next / img4 arrays are read from the visit caches on access (amendment 18: memory)."""
    LAZY = {"s3": (0, "s3"), "s3_next": (1, "s3"), "img4": (0, "img4")}

    def __init__(self, r, work):
        super().__init__({k: v for k, v in r.items() if k not in self.LAZY})
        self._work = work

    def __missing__(self, key):
        if key not in self.LAZY:
            raise KeyError(key)
        i, field = self.LAZY[key]; p = self["pair"]
        return np.load(self._work / "cache" / f"{p['cohort']}__{p['patient']}__{p['visits'][i]}.npz")[field]

    def __contains__(self, key):
        return key in self.LAZY or dict.__contains__(self, key)

    def get(self, key, default=None):
        return self[key] if key in self else default


def build_records(work: Path, pairs, cohort="mu", light=False, lazy=False):
    """One record per pair of `cohort` with a usable candidate set, plus its previous visit if any."""
    cohorts = (cohort,) if isinstance(cohort, str) else tuple(cohort)
    mu = [p for p in pairs if p["cohort"] in cohorts]
    prev_of = {(p["patient"], p["visits"][1]): p for p in mu}
    recs = S.assemble(work, mu, None, "whole", "new")
    for r in recs:
        p = r["pair"]; c = np.load(work / "cache" / f"{p['cohort']}__{p['patient']}__{p['visits'][0]}.npz")
        if p["cohort"] == "syn":
            r["fold"] = r["cv_fold"]
        elif p["cohort"] != "mu":  # pooled training-only cohorts (LUMIERE)
            r["fold"] = -1
        r["actions_known"] = float(p.get("actions_known", True))
        brain = F.avg_pool3d(torch.from_numpy((np.abs(c["img4"].astype(np.float32)).sum(0) > 0).astype(np.float32))[None, None], 2)[0, 0].numpy()
        whole = c["blocks_whole"].astype(np.float32); abn = whole >= 0.1
        dist = ndimage.distance_transform_edt(~abn) * 8.0
        neigh = ndimage.uniform_filter(whole, size=3)
        r["maps"] = np.stack([np.minimum(dist, 48) / 24.0, neigh, whole, brain]).astype(np.float32)
        r["cur_tok"] = S.layer_norm_rows(S.per_block(c["s3"])).T.reshape(256, *GRID).astype(np.float16)
        if light:  # amendment 14b training records: only the network inputs are kept
            for k in ("s3", "s3_next", "img4"):
                r.pop(k, None)
        day = p.get("day_current", 0) or 0
        lesion_ml = float(whole.sum() * 0.512)
        r["g_glob"] = np.array([math.log1p(lesion_ml), math.log1p(p["horizon"]), np.sign(day) * math.log1p(abs(day))], np.float32)
        q = prev_of.get((p["patient"], p["visits"][0]))
        if q is not None:
            pc = np.load(work / "cache" / f"{q['cohort']}__{q['patient']}__{q['visits'][0]}.npz")
            pw = pc["blocks_whole"].astype(np.float32)
            r["prev_tok"] = S.layer_norm_rows(S.per_block(pc["s3"])).T.reshape(256, *GRID).astype(np.float16)
            pabn = pw >= 0.1
            pdist = ndimage.distance_transform_edt(~pabn) * 8.0 if pabn.any() else np.full(GRID, 48.0)
            r["prev_maps"] = np.stack([pw, np.minimum(pdist, 48) / 24.0, np.ones(GRID)]).astype(np.float32)
            r["prev_gap"] = math.log1p(q["horizon"])
            # amendment 25: explicit change maps (now minus previous), with change per year at each block
            dw = whole - pw; yrs = max(q["horizon"] / 365.25, 7 / 365.25)
            r["dmaps"] = np.stack([dw, np.clip(dw / yrs, -4, 4) / 4, (np.minimum(dist, 48) - np.minimum(pdist, 48)) / 24.0,
                                   neigh - ndimage.uniform_filter(pw, size=3)]).astype(np.float32)
        else:
            r["prev_tok"] = None
            r["prev_maps"] = np.zeros((3, *GRID), np.float32); r["prev_maps"][1] = 2.0
            r["prev_gap"] = 0.0
            r["dmaps"] = np.zeros((4, *GRID), np.float32)
        r["acts"] = np.array([float((p.get("actions") or {}).get(k, 0.0)) for k in S.ACTION_KEYS], np.float32)
        r["has_prev"] = q is not None
    if lazy:
        recs = [LazyRec(r, work) for r in recs]
    return recs


def derangement(recs, seed=13):
    """Fixed donor per pair from a different patient (for PWs)."""
    rng = np.random.default_rng(seed); n = len(recs)
    while True:
        perm = rng.permutation(n)
        if all(recs[i]["pair"]["patient"] != recs[perm[i]]["pair"]["patient"] for i in range(n)):
            return perm


class Net(nn.Module):
    def __init__(self, n_glob, history, n_out=1):
        super().__init__()
        self.history = history
        k = CFG["in_ch"]
        self.cur = nn.Conv3d(k, 64, 1); self.maps = nn.Conv3d(4, 64, 1)
        if history:
            self.prev = nn.Conv3d(k, 64, 1); self.pmaps = nn.Conv3d(7 if CFG["delta"] else 3, 64, 1)
        self.blocks = nn.ModuleList([nn.Conv3d(64, 64, 3, padding=1) for _ in range(3)])
        self.norms = nn.ModuleList([nn.GroupNorm(8, 64) for _ in range(3)])
        self.film = nn.ModuleList([nn.Linear(n_glob, 128) for _ in range(3)])
        for f in self.film:
            nn.init.zeros_(f.weight); nn.init.zeros_(f.bias)
        self.drop = nn.Dropout3d(0.1); self.out = nn.Conv3d(64, n_out, 1); self.n_out = n_out
        if n_out > 1:  # amendment 16: J2 predicts a change from a zero-initialized head
            nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, cur, maps, glob, prev=None, pmaps=None):
        h = self.cur(cur) + self.maps(maps)
        if self.history:
            h = h + self.prev(prev) + self.pmaps(pmaps)
        for conv, gn, film in zip(self.blocks, self.norms, self.film):
            g, b = film(glob).chunk(2, -1)
            z = gn(conv(h)) * (1 + g[..., None, None, None]) + b[..., None, None, None]
            h = h + self.drop(F.gelu(z))
        o = self.out(h)
        return o[:, 0] if self.n_out == 1 else o


def tensors(recs, idx, arm, donors, dev):
    """Batch tensors; for PWs the history/treatment inputs come from the donor pair."""
    src = [recs[donors[i]] if arm in ("PWs", "PWDs") else recs[i] for i in idx]
    cur = torch.from_numpy(np.stack([recs[i][CFG["tok"]] for i in idx]).astype(np.float32)).to(dev)
    maps = torch.from_numpy(np.stack([recs[i]["maps"] for i in idx])).to(dev)
    g = np.stack([recs[i]["g_glob"] for i in idx])
    if arm != "PC":
        g = np.hstack([g, np.stack([np.r_[s["acts"], s["prev_gap"], float(s["has_prev"]), *([s["actions_known"]] if CFG["known_flag"] else [])] for s in src])])
    glob = torch.from_numpy(g.astype(np.float32)).to(dev)
    prev = pmaps = None
    if arm != "PC":
        z = np.zeros((CFG["in_ch"], *GRID), np.float32)
        prev = torch.from_numpy(np.stack([z if s.get(CFG["ptok"]) is None else s[CFG["ptok"]].astype(np.float32) for s in src])).to(dev)
        pmaps = torch.from_numpy(np.stack([np.concatenate([s["prev_maps"], s["dmaps"]]) if CFG["delta"] else s["prev_maps"] for s in src])).to(dev)
    cand = torch.from_numpy(np.stack([r["cand"].reshape(GRID) for r in (recs[i] for i in idx)])).to(dev)
    lab = torch.zeros(len(idx), *GRID, device=dev)
    for k, i in enumerate(idx):
        flat = torch.zeros(int(np.prod(GRID)), device=dev); flat[torch.from_numpy(np.flatnonzero(recs[i]["cand"])).to(dev)] = torch.from_numpy(recs[i]["label"].astype(np.float32)).to(dev)
        lab[k] = flat.reshape(GRID)
    return (cur, maps, glob, prev, pmaps), cand, lab


def pair_bce(logit, cand, lab):
    l = F.binary_cross_entropy_with_logits(logit, lab, reduction="none") * cand
    return (l.sum((1, 2, 3)) / cand.sum((1, 2, 3)).clamp(min=1)).mean()


def augment(x, cand, lab, rng):
    """Amendment 15: the same random axis flips and +-1 block shifts for every spatial input and the labels."""
    cur, maps, glob, prev, pmaps = x
    vols = [cur, maps] + ([prev, pmaps] if prev is not None else [])
    for ax in range(3):
        if rng.random() < 0.5:
            vols = [v.flip(2 + ax) for v in vols]; cand = cand.flip(1 + ax); lab = lab.flip(1 + ax)
        sh = int(rng.integers(-1, 2))
        if sh:
            vols = [v.roll(sh, 2 + ax) for v in vols]; cand = cand.roll(sh, 1 + ax); lab = lab.roll(sh, 1 + ax)
    if prev is not None:
        cur, maps, prev, pmaps = vols
    else:
        cur, maps = vols
    return (cur, maps, glob, prev, pmaps), cand, lab


def val_score(net, recs, va, arm, donors, dev):
    """Selection score (lower is better): pair-averaged cross-entropy, or minus patient-uniform AUROC (amendment 15)."""
    net.eval()
    if CFG["sel"] == "bce":
        vl = []
        with torch.no_grad():
            for j in range(0, len(va), 16):
                x, cand, lab = tensors(recs, va[j:j + 16], arm, donors, dev); vl.append(pair_bce(net(*x), cand, lab).item() * len(va[j:j + 16]))
        return sum(vl) / len(va)
    pr = predict(net, recs, va, arm, donors, dev)
    y = np.concatenate([recs[i]["label"] for i in va]); sc = np.concatenate([pr[i] for i in va])
    pid = np.concatenate([[recs[i]["pair"]["patient"]] * len(recs[i]["label"]) for i in va])
    pa = S.patient_auroc(y, sc, pid)
    return -float(np.mean(list(pa.values()))) if pa else 0.0


def train_one(recs, tr, va, arm, donors, seed, dev, steps):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = Net(nglob(arm), arm != "PC").to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    best, best_state, log = float("inf"), None, []
    for step in range(1, steps + 1):
        net.train()
        x, cand, lab = tensors(recs, rng.choice(tr, min(BATCH, len(tr)), replace=False), arm, donors, dev)
        if CFG["aug"]:
            x, cand, lab = augment(x, cand, lab, rng)
        loss = pair_bce(net(*x), cand, lab); opt.zero_grad(); loss.backward(); opt.step()
        if step % CHECK == 0 or step == steps:
            v = val_score(net, recs, va, arm, donors, dev)
            log.append((step, float(loss.item()), v))
            if v < best:
                best, best_state = v, {k: t.detach().clone() for k, t in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net, best, log


def predict(net, recs, te, arm, donors, dev):
    net.eval(); out = {}
    with torch.no_grad():
        for j in range(0, len(te), 16):
            idx = te[j:j + 16]; x, _, _ = tensors(recs, idx, arm, donors, dev)
            lg = net(*x).cpu().numpy()
            for k, i in enumerate(idx):
                out[i] = lg[k].reshape(-1)[recs[i]["cand"]]
    return out


def run_neural(recs, arm, donors, dev, steps, folds=range(5), seeds=SEEDS):
    scores, logs = {}, {}
    for f in folds:
        trall = [i for i, r in enumerate(recs) if r["fold"] != f]
        te = [i for i, r in enumerate(recs) if r["fold"] == f]
        tr, va = split(recs, trall)
        acc = {}
        for s in seeds:
            net, best, log = train_one(recs, tr, va, arm, donors, 1000 * f + s, dev, steps)
            logs[f"fold{f}_seed{s}"] = {("best_val_bce" if CFG["sel"] == "bce" else "best_val_neg_auroc"): best, "best_step": min(log, key=lambda t: t[2])[0], "last": log[-1]}
            print(arm, f, s, logs[f"fold{f}_seed{s}"], flush=True)
            for i, lg in predict(net, recs, te, arm, donors, dev).items():
                acc.setdefault(i, []).append(lg)
        for i, ls in acc.items():
            r = recs[i]; scores[S.pkey(r["pair"])] = (r["pair"]["patient"], r["label"], np.mean(ls, 0))
    return scores, logs


def run_ch(recs, tokens_history=False, delta=False):
    """Linear C plus simple previous-visit features (CH); with tokens_history, also PCA-16 of the previous
    visit's tokens and of current-minus-previous tokens (CHT, amendment 14e; zeros when absent)."""
    scores = {}

    def pcs(Ttr, Tte, f):
        Tt = np.vstack(Ttr); mu, sd = Tt.mean(0), Tt.std(0) + 1e-6
        sub = np.random.default_rng(f).choice(len(Tt), min(50000, len(Tt)), replace=False)
        pca = S.PCA(S.PCA_K, random_state=0).fit(((Tt - mu) / sd)[sub])
        return pca.transform((Tt - mu) / sd), pca.transform((np.vstack(Tte) - mu) / sd)
    for f in range(5):
        tr = [r for r in recs if r["fold"] != f]; te = [r for r in recs if r["fold"] == f]

        def feats(rs):
            X = [np.hstack([r["G"], r["prev_maps"].reshape(3, -1).T[r["cand"]]] + ([r["dmaps"].reshape(4, -1).T[r["cand"]]] if delta else [])) for r in rs]
            cur = [S.layer_norm_rows(S.per_block(r["s3"]))[r["cand"]] for r in rs]
            prev = [np.zeros((int(r["cand"].sum()), 256), np.float32) if r["prev_tok"] is None
                    else r["prev_tok"].reshape(256, -1).T[r["cand"]].astype(np.float32) for r in rs]
            diff = [(c - q) if r["has_prev"] else np.zeros_like(c) for c, q, r in zip(cur, prev, rs)]
            return X, [cur, prev, diff] if tokens_history else [cur]
        Xtr, Ttr = feats(tr); Xte, Tte = feats(te)
        Xtr, Xte = [np.vstack(Xtr)], [np.vstack(Xte)]
        for a, b in zip(Ttr, Tte):
            ptr, pte = pcs(a, b, f); Xtr.append(ptr); Xte.append(pte)
        Xtr, Xte = np.hstack(Xtr), np.hstack(Xte)
        ytr = np.concatenate([r["label"] for r in tr]); gtr = np.concatenate([[r["pair"]["patient"]] * len(r["label"]) for r in tr])
        model, _ = S.fit_logistic(Xtr, ytr, gtr); s = model(Xte); i = 0
        for r in te:
            n = len(r["label"]); scores[S.pkey(r["pair"])] = (r["pair"]["patient"], r["label"], s[i:i + n]); i += n
    return scores


def control(a, recs, dev):
    """Amendment 14a: PC / PW / PWs and linear G, C, CA, Oracle on synthetic held-out fold a.heldout."""
    h = a.heldout; donors = derangement(recs)
    print(json.dumps({"records": len(recs), "heldout_pairs": sum(r["fold"] == h for r in recs)}), flush=True)
    sc, logs = {}, {}
    for arm in ("G", "C", "CA", "Oracle"):
        sc[arm] = S.run_arm(recs, [h], arm, None)
    for arm in ("PC", "PW", "PWs"):
        sc[arm], logs[arm] = run_neural(recs, arm, donors, dev, STEPS, folds=[h])
    res, pa = {}, {}
    for arm, s in sc.items():
        res[arm], pa[arm] = S.summarize(s); print(arm, res[arm], flush=True)
    con = {f"{x}_vs_{y}": S.contrast(pa[x], pa[y]) for x, y in
           (("PW", "CA"), ("PW", "G"), ("PW", "PWs"), ("Oracle", "G"), ("PC", "G"), ("PW", "PC"), ("CA", "G"), ("C", "G"))}
    rule = {"PW_beats_CA_by_0.10": bool(con["PW_vs_CA"]["mean_diff"] >= 0.10 and con["PW_vs_CA"]["ci95"][0] > 0),
            "PW_half_oracle": bool(con["PW_vs_G"]["mean_diff"] >= 0.5 * con["Oracle_vs_G"]["mean_diff"]),
            "PW_beats_shuffled_actions": bool(con["PW_vs_PWs"]["ci95"][0] > 0)}
    rule["pass"] = all(rule.values())
    out = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "amendment": "14a", "heldout_fold": h,
           "results": res, "contrasts": con, "rule": rule, "training": logs}
    a.out.write_text(json.dumps(out, indent=1)); print(json.dumps({"rule": rule, "contrasts": con}, indent=1))


def curve(a, recs, dev):
    """Amendment 14b: PW trained on 1, 5 or 10 placements per fold-0-3 visit; scored on the original fold-4 pairs."""
    h = a.heldout
    base = [r for r in recs]  # original control v2 records (linear arms train on folds != h, as in 14a)
    sc = {arm: S.run_arm(base, [h], arm, None) for arm in ("G", "CA", "Oracle")}
    test = [r for r in base if r["fold"] == h]
    for r in test:
        r.pop("s3_next", None); r.pop("img4", None)
    bp = [p for p in json.loads((a.train_work / "pairs_syn.json").read_text()) if S.fold_of(p["patient"]) != h]
    big = build_records(a.train_work, bp, "syn", light=True)
    for r in big:
        r["fold"] = -1
    logs, res, pa = {}, {}, {}
    for m in (1, 5, 10):
        rs = [r for r in big if r["pair"]["placement"] < m] + test
        donors = np.arange(len(rs))
        name = f"PW_{m}"
        sc[name], logs[name] = run_neural(rs, "PW", donors, dev, STEPS, folds=[h])
        logs[name]["train_pairs"] = sum(r["fold"] != h for r in rs)
    for arm, s in sc.items():
        res[arm], pa[arm] = S.summarize(s); print(arm, res[arm], flush=True)
    con, rule = {}, {}
    og = S.contrast(pa["Oracle"], pa["G"])
    for m in (1, 5, 10):
        n = f"PW_{m}"
        c1, c2 = S.contrast(pa[n], pa["CA"]), S.contrast(pa[n], pa["G"])
        con[f"{n}_vs_CA"], con[f"{n}_vs_G"] = c1, c2
        rule[n] = {"beats_CA_by_0.10": bool(c1["mean_diff"] >= 0.10 and c1["ci95"][0] > 0),
                   "half_oracle": bool(c2["mean_diff"] >= 0.5 * og["mean_diff"])}
    out = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "amendment": "14b", "descriptive": True,
           "results": res, "contrasts": con, "oracle_vs_G": og, "rule_by_size": rule, "training": logs}
    a.out.write_text(json.dumps(out, indent=1)); print(json.dumps({"rule_by_size": rule, "contrasts": con}, indent=1))


VARIANTS = {"V0": ("bce", False, 256), "V1": ("auc", False, 256), "V2": ("auc", False, 16),
            "V3": ("auc", True, 256), "V4": ("auc", True, 16)}


def set_variant(name, recs, fit_recs):
    """Amendment 15: selection metric, augmentation and input width (PCA of tokens fitted on fit_recs only)."""
    sel, aug, k = VARIANTS[name]
    CFG.update(sel=sel, aug=aug)
    if k == 256:
        CFG.update(in_ch=256, tok="cur_tok", ptok="prev_tok"); return
    rows = []
    rng = np.random.default_rng(15)
    for r in fit_recs:
        t = r["cur_tok"].reshape(256, -1).T.astype(np.float32); m = r["maps"][3].reshape(-1) > 0.5
        rows.append(t[m][rng.choice(int(m.sum()), min(400, int(m.sum())), replace=False)])
    X = np.vstack(rows); mu, sd = X.mean(0), X.std(0) + 1e-6
    pca = S.PCA(k, random_state=0).fit((X - mu) / sd)

    def proj(t):
        z = pca.transform((t.reshape(256, -1).T.astype(np.float32) - mu) / sd)
        return z.T.reshape(k, *GRID).astype(np.float16)
    for r in recs:
        r["cur_tok_p"] = proj(r["cur_tok"])
        r["prev_tok_p"] = None if r["prev_tok"] is None else proj(r["prev_tok"])
        if "s3_next" in r:  # amendment 16 target: next scan's layer-normalized tokens in the same 16-d space
            r["nxt_tok_p"] = proj(S.layer_norm_rows(S.per_block(r["s3_next"])).T.reshape(256, *GRID))
    CFG.update(in_ch=k, tok="cur_tok_p", ptok="prev_tok_p")


def grouped_derangement(recs, seed=15):
    """Donors from another patient with the same has-previous status (amendment 15 fix to PWs)."""
    donors = np.arange(len(recs))
    for flag in (True, False):
        idx = [i for i, r in enumerate(recs) if r["has_prev"] == flag]
        if len(idx) > 1:
            sub = derangement([recs[i] for i in idx], seed)
            donors[idx] = np.array(idx)[sub]
    return donors


def learner(a, recs, dev):
    """Amendment 15: choose a learner by 4-fold CV on synthetic tuning folds 0-3; confirm once on fold 4."""
    h = a.heldout
    tune = [r for r in recs if r["fold"] != h]
    lin = {arm: S.summarize(S.run_arm(tune, range(4), arm, None)) for arm in ("G", "CA", "Oracle")}
    res = {arm: v[0] for arm, v in lin.items()}; pa = {arm: v[1] for arm, v in lin.items()}
    logs = {}
    for name in VARIANTS:
        set_variant(name, tune, tune)
        sc, logs[name] = run_neural(tune, "PW", np.arange(len(tune)), dev, STEPS, folds=range(4))
        res[name], pa[name] = S.summarize(sc); print(name, res[name], flush=True)
    tcon = {f"{n}_vs_CA": S.contrast(pa[n], pa["CA"]) for n in VARIANTS}
    chosen = max(VARIANTS, key=lambda n: res[n]["patient_uniform_auroc"])
    print("chosen", chosen, flush=True)
    # one confirmation on fold h, as amendment 14a
    set_variant(chosen, recs, tune)
    donors = derangement(recs)
    sc = {arm: S.run_arm(recs, [h], arm, None) for arm in ("G", "CA", "Oracle")}
    for arm in ("PW", "PWs"):
        sc[arm], logs[f"confirm_{arm}"] = run_neural(recs, arm, donors, dev, STEPS, folds=[h])
    cres, cpa = {}, {}
    for arm, s_ in sc.items():
        cres[arm], cpa[arm] = S.summarize(s_); print("confirm", arm, cres[arm], flush=True)
    con = {f"{x}_vs_{y}": S.contrast(cpa[x], cpa[y]) for x, y in (("PW", "CA"), ("PW", "G"), ("PW", "PWs"), ("Oracle", "G"))}
    rule = {"PW_beats_CA_by_0.10": bool(con["PW_vs_CA"]["mean_diff"] >= 0.10 and con["PW_vs_CA"]["ci95"][0] > 0),
            "PW_half_oracle": bool(con["PW_vs_G"]["mean_diff"] >= 0.5 * con["Oracle_vs_G"]["mean_diff"]),
            "PW_beats_shuffled_actions": bool(con["PW_vs_PWs"]["ci95"][0] > 0)}
    rule["pass"] = all(rule.values())
    out = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "amendment": 15, "variants": {k: list(v) for k, v in VARIANTS.items()},
           "tuning_cv_folds0_3": {"results": res, "contrasts": tcon}, "chosen": chosen,
           "confirmation_fold": h, "confirmation": {"results": cres, "contrasts": con, "rule": rule}, "training": logs}
    a.out.write_text(json.dumps(out, indent=1)); print(json.dumps({"chosen": chosen, "tuning": tcon, "rule": rule, "confirm": con}, indent=1))


def learner_real(a, recs, dev):
    """Amendment 15 real stage (only after a passing confirmation): chosen learner on real MU, rule as amendment 13."""
    donors = grouped_derangement(recs)
    sc = {"C": S.run_arm(recs, range(5), "C", None), "CH": run_ch(recs)}
    logs = {}
    for arm in ("PC", "PW", "PWs"):
        scores = {}
        for f in range(5):  # PCA input (if any) refit on each fold's training pairs only
            set_variant(a.variant, recs, [r for r in recs if r["fold"] != f])
            part, logs[f"{arm}_fold{f}"] = run_neural(recs, arm, donors, dev, STEPS, folds=[f])
            scores.update(part)
        sc[arm] = scores
    res, pa = {}, {}
    for arm, s_ in sc.items():
        res[arm], pa[arm] = S.summarize(s_); print(arm, res[arm], flush=True)
    con = {f"{x}_vs_{y}": se_mde(S.contrast(pa[x], pa[y])) for x, y in
           (("PW", "C"), ("PW", "PWs"), ("PC", "C"), ("PW", "PC"), ("PW", "CH"), ("CH", "C"))}
    prev_keys = {S.pkey(r["pair"]) for r in recs if r["has_prev"]}
    pp = {arm: S.summarize(subset(s_, prev_keys))[1] for arm, s_ in sc.items()}
    con_prev = {f"{x}_vs_{y}": se_mde(S.contrast(pp[x], pp[y])) for x, y in (("PW", "C"), ("PW", "PWs"), ("PW", "CH"))}
    c1, c2 = con["PW_vs_C"], con["PW_vs_PWs"]
    verdict = ("positive" if c1["mean_diff"] >= 0.02 else "detected_below_useful_gain") if (c1["ci95"][0] > 0 and c2["ci95"][0] > 0) else "null"
    out = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "amendment": "15-real", "variant": a.variant,
           "results": res, "contrasts": con, "with_previous_visit": con_prev, "verdict": verdict, "training": logs}
    a.out.write_text(json.dumps(out, indent=1)); print(json.dumps({"verdict": verdict, "contrasts": con, "with_previous_visit": con_prev}, indent=1))


# ---------------- amendment 16: J2 with the amendment 15 fixes (matched latent world model) ----------------

def j2_batch(recs, idx, donors, dev, rng=None):
    x, cand, _ = tensors(recs, idx, "PWs" if donors is not None else "PW", donors if donors is not None else np.arange(len(recs)), dev)
    nxt = torch.from_numpy(np.stack([recs[i]["nxt_tok_p"] for i in idx]).astype(np.float32)).to(dev)
    brain = x[1][:, 3] > 0.5
    if rng is not None and CFG["aug"]:
        cur, maps, glob, prev, pmaps = x
        vols = [cur, maps, prev, pmaps, nxt]; m4 = [cand, brain]
        for ax in range(3):
            if rng.random() < 0.5:
                vols = [v.flip(2 + ax) for v in vols]; m4 = [m.flip(1 + ax) for m in m4]
            sh = int(rng.integers(-1, 2))
            if sh:
                vols = [v.roll(sh, 2 + ax) for v in vols]; m4 = [m.roll(sh, 1 + ax) for m in m4]
        cur, maps, prev, pmaps, nxt = vols; cand, brain = m4
        x = (cur, maps, glob, prev, pmaps)
    return x, cand, brain, nxt


def j2_loss(dhat, cur, nxt, brain):
    """Amendment 12 change-weighted delta loss, in the 16-d token space, over in-brain blocks."""
    d = nxt - cur
    err = ((dhat - d) ** 2).sum(1) / d.shape[1]
    w = ((d ** 2).sum(1) * brain).detach(); w = w / (w.sum((1, 2, 3), keepdim=True) + 1e-8)
    plain = (err * brain).sum((1, 2, 3)) / brain.sum((1, 2, 3)).clamp(min=1)
    return (0.5 * plain + 0.5 * (w * err).sum((1, 2, 3))).mean()


def j2_predict(net, recs, idx, dev, donors=None):
    """Per pair: predicted next tokens at candidates (n, 16) and predicted change magnitude (n,)."""
    net.eval(); out = {}
    with torch.no_grad():
        for j in range(0, len(idx), 16):
            b = idx[j:j + 16]; x, _, _, _ = j2_batch(recs, b, donors, dev)
            dh = net(*x).cpu().numpy(); cur = x[0].cpu().numpy()
            for k, i in enumerate(b):
                c = recs[i]["cand"]
                pn = (cur[k] + dh[k]).reshape(dh.shape[1], -1).T[c]
                out[i] = (pn, np.linalg.norm(dh[k].reshape(dh.shape[1], -1).T[c], axis=1))
    return out


def j2_train(recs, tr, va, seed, dev, steps=None):
    steps = steps or STEPS
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = Net(nglob("PW"), True, n_out=CFG["in_ch"]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    best, best_state, log = float("inf"), None, []
    for step in range(1, steps + 1):
        net.train()
        x, cand, brain, nxt = j2_batch(recs, rng.choice(tr, min(BATCH, len(tr)), replace=False), None, dev, rng)
        loss = j2_loss(net(*x), x[0], nxt, brain.float()); opt.zero_grad(); loss.backward(); opt.step()
        if step % CHECK == 0 or step == steps:  # task-metric selection: AUROC of predicted change magnitude
            pr = j2_predict(net, recs, va, dev)
            y = np.concatenate([recs[i]["label"] for i in va]); sc = np.concatenate([pr[i][1] for i in va])
            pid = np.concatenate([[recs[i]["pair"]["patient"]] * len(recs[i]["label"]) for i in va])
            pa = S.patient_auroc(y, sc, pid); v = -float(np.mean(list(pa.values()))) if pa else 0.0
            log.append((step, float(loss.item()), v))
            if v < best:
                best, best_state = v, {k: t.detach().clone() for k, t in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net, {"best_neg_auroc": best, "best_step": min(log, key=lambda t: t[2])[0], "last": log[-1]}


def split(recs, pool):
    ok = lambda i: CFG["val_cohort"] is None or recs[i]["pair"]["cohort"] == CFG["val_cohort"]
    va = [i for i in pool if inner_val(recs[i]["pair"]["patient"]) and ok(i)]
    if not va:  # tiny pools (smoke tests): hold out the last fifth of patients instead
        pids = sorted({recs[i]["pair"]["patient"] for i in pool}); keep = set(pids[-max(1, len(pids) // 5):])
        va = [i for i in pool if recs[i]["pair"]["patient"] in keep]
    return [i for i in pool if i not in set(va)], va


def j2_fold(recs, f, folds, dev, donors, seeds=SEEDS):
    """J2 scores for held-out fold f: readout (G + predicted tokens) trained on cross-fitted predictions for
    the training folds (for each training fold g, a one-seed model with folds f and g held out), plus the raw
    change-magnitude score, plus J2A (test pairs predicted with another pair's action)."""
    trall = [i for i, r in enumerate(recs) if r["fold"] in folds and r["fold"] != f]
    te = [i for i, r in enumerate(recs) if r["fold"] == f]
    logs, test, testA = {}, {}, {}
    tr, va = split(recs, trall)
    for s_ in seeds:
        net, lg = j2_train(recs, tr, va, 1000 * f + s_, dev); logs[f"test_seed{s_}"] = lg; print("J2", f, s_, lg, flush=True)
        for i, v in j2_predict(net, recs, te, dev).items():
            test.setdefault(i, []).append(v)
        if donors is not None:
            for i, v in j2_predict(net, recs, te, dev, donors).items():
                testA.setdefault(i, []).append(v)
    cross = {}
    for g in folds:
        if g == f:
            continue
        pool = [i for i in trall if recs[i]["fold"] != g]; tg = [i for i in trall if recs[i]["fold"] == g]
        tr_g, va_g = split(recs, pool)
        net, lg = j2_train(recs, tr_g, va_g, 7000 + 100 * f + g, dev); logs[f"cross_g{g}"] = lg; print("J2x", f, g, lg, flush=True)
        cross.update(j2_predict(net, recs, tg, dev))
    avg = lambda d: {i: (np.mean([v[0] for v in vs], 0), np.mean([v[1] for v in vs], 0)) for i, vs in d.items()}
    test, testA = avg(test), avg(testA)
    Xtr = np.vstack([np.hstack([recs[i]["G"], cross[i][0]]) for i in trall])
    ytr = np.concatenate([recs[i]["label"] for i in trall]); gtr = np.concatenate([[recs[i]["pair"]["patient"]] * len(recs[i]["label"]) for i in trall])
    model, _ = S.fit_logistic(Xtr, ytr, gtr)
    out = {"J2": {}, "J2mag": {}, "J2A": {}}
    for i in te:
        r = recs[i]; k = S.pkey(r["pair"]); pid = r["pair"]["patient"]
        out["J2"][k] = (pid, r["label"], model(np.hstack([r["G"], test[i][0]])))
        out["J2mag"][k] = (pid, r["label"], test[i][1])
        if donors is not None:
            out["J2A"][k] = (pid, r["label"], model(np.hstack([r["G"], testA[i][0]])))
    return out, logs


def j2_control(a, recs, dev):
    """Amendment 16: J2 with amendment 15 fixes (V2-type and V4-type), tuning CV on synthetic folds 0-3, one fold-4 confirmation."""
    h = a.heldout
    tune_idx = [i for i, r in enumerate(recs) if r["fold"] != h]
    tune = [recs[i] for i in tune_idx]
    lin = {arm: S.summarize(S.run_arm(tune, range(4), arm, None)) for arm in ("G", "CA", "Oracle")}
    res = {arm: v[0] for arm, v in lin.items()}; pa = {arm: v[1] for arm, v in lin.items()}
    logs = {}
    for name in ("V2", "V4"):
        set_variant(name, recs, tune)
        sc = {"J2": {}, "J2mag": {}}
        for f in range(4):
            o, logs[f"{name}_fold{f}"] = j2_fold(tune, f, range(4), dev, None)
            for k in sc:
                sc[k].update(o[k])
        for k in sc:
            res[f"{name}_{k}"], pa[f"{name}_{k}"] = S.summarize(sc[k]); print(name, k, res[f"{name}_{k}"], flush=True)
    tcon = {f"{n}_J2_vs_CA": S.contrast(pa[f"{n}_J2"], pa["CA"]) for n in ("V2", "V4")}
    chosen = max(("V2", "V4"), key=lambda n: res[f"{n}_J2"]["patient_uniform_auroc"])
    set_variant(chosen, recs, tune)
    donors = derangement(recs)
    sc = {arm: S.run_arm(recs, [h], arm, None) for arm in ("G", "CA", "Oracle")}
    o, logs["confirm"] = j2_fold(recs, h, range(5), dev, donors)
    sc.update(o)
    cres, cpa = {}, {}
    for arm, s_ in sc.items():
        cres[arm], cpa[arm] = S.summarize(s_); print("confirm", arm, cres[arm], flush=True)
    con = {f"{x}_vs_{y}": S.contrast(cpa[x], cpa[y]) for x, y in
           (("J2", "CA"), ("J2", "G"), ("J2", "J2A"), ("Oracle", "G"), ("J2mag", "G"))}
    rule = {"J2_beats_CA_by_0.10": bool(con["J2_vs_CA"]["mean_diff"] >= 0.10 and con["J2_vs_CA"]["ci95"][0] > 0),
            "J2_half_oracle": bool(con["J2_vs_G"]["mean_diff"] >= 0.5 * con["Oracle_vs_G"]["mean_diff"]),
            "J2_beats_shuffled_actions": bool(con["J2_vs_J2A"]["ci95"][0] > 0)}
    rule["pass"] = all(rule.values())
    out = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "amendment": 16, "tuning_cv_folds0_3": {"results": res, "contrasts": tcon},
           "chosen": chosen, "confirmation": {"results": cres, "contrasts": con, "rule": rule}, "training": logs}
    a.out.write_text(json.dumps(out, indent=1)); print(json.dumps({"chosen": chosen, "tuning": tcon, "rule": rule, "confirm": con}, indent=1))


def pool_run(a, recs, dev, amendment=17):
    """Pooled cohorts, MU scoring; V4 learners, PCA refit per fold. Amendment 17: MU + LUMIERE.
    Amendment 18: MU + LUMIERE + UCSF + SAILOR, plus PW/J2/C on the amendment-17 pool in the same job (paired)."""
    CFG.update(known_flag=True, val_cohort="mu")
    mu = [r for r in recs if r["pair"]["cohort"] == "mu"]
    by_cohort = {c: sum(r["pair"]["cohort"] == c for r in recs) for c in sorted({r["pair"]["cohort"] for r in recs})}
    print(json.dumps({"mu_pairs": len(mu), "pooled_training_pairs": len(recs) - len(mu), "by_cohort": by_cohort}), flush=True)
    sc = {"C_MU": S.run_arm(mu, range(5), "C", None), "C_pool": S.run_arm(recs, range(5), "C", None)}
    sets = [("pool", recs), ("MU", mu)]
    if amendment == 18:
        p17 = [r for r in recs if r["pair"]["cohort"] in ("mu", "lumiere")]
        sc["C_pool17"] = S.run_arm(p17, range(5), "C", None)
        sets.append(("pool17", p17))
    logs = {}
    for tag, rs in sets:
        donors = grouped_derangement(rs)
        arms = ("PW", "PWs") if tag == "pool" else ("PW",)
        for arm in arms:
            out = {}
            for f in range(5):
                set_variant("V4", rs, [r for r in rs if r["fold"] != f])
                part, logs[f"{arm}_{tag}_fold{f}"] = run_neural(rs, arm, donors, dev, STEPS, folds=[f]); out.update(part)
            sc[f"{arm}_{tag}"] = out
        j2 = {"J2": {}, "J2mag": {}, "J2A": {}}
        folds = sorted({r["fold"] for r in rs})
        for f in range(5):
            set_variant("V4", rs, [r for r in rs if r["fold"] != f])
            o, logs[f"J2_{tag}_fold{f}"] = j2_fold(rs, f, folds, dev, donors if tag == "pool" else None)
            for k in j2:
                j2[k].update(o[k])
        sc[f"J2_{tag}"], sc[f"J2mag_{tag}"] = j2["J2"], j2["J2mag"]
        if tag == "pool":
            sc["J2A_pool"] = j2["J2A"]
    res, pa = {}, {}
    for arm, s_ in sc.items():
        res[arm], pa[arm] = S.summarize(s_); print(arm, res[arm], flush=True)
    pairs_ = (("PW_pool", "C_pool"), ("J2_pool", "C_pool"), ("J2mag_pool", "C_pool"), ("PW_pool", "PWs_pool"), ("J2_pool", "J2A_pool"),
              ("PW_pool", "PW_MU"), ("J2_pool", "J2_MU"), ("J2mag_pool", "J2mag_MU"), ("C_pool", "C_MU"),
              ("J2mag_pool", "PW_pool"), ("J2_pool", "PW_pool"), ("J2mag_MU", "PW_MU"), ("PW_MU", "C_MU"), ("J2_MU", "C_MU"))
    if amendment == 18:
        pairs_ += (("PW_pool", "PW_pool17"), ("J2_pool", "J2_pool17"), ("C_pool", "C_pool17"), ("PW_pool17", "C_pool17"), ("J2_pool17", "C_pool17"))
    con = {f"{x}_vs_{y}": se_mde(S.contrast(pa[x], pa[y])) for x, y in pairs_}
    prev_keys = {S.pkey(r["pair"]) for r in mu if r["has_prev"]}
    pp = {arm: S.summarize(subset(s_, prev_keys))[1] for arm, s_ in sc.items()}
    con_prev = {f"{x}_vs_{y}": se_mde(S.contrast(pp[x], pp[y])) for x, y in pairs_[:5]}

    def verdict(x, ctrl):
        c1, c2 = con[f"{x}_vs_C_pool"], con[f"{x}_vs_{ctrl}"]
        if c1["ci95"][0] > 0 and c2["ci95"][0] > 0:
            return "positive" if c1["mean_diff"] >= 0.02 else "detected_below_useful_gain"
        return "null"
    dec = {"PW_pool": verdict("PW_pool", "PWs_pool"), "J2_pool": verdict("J2_pool", "J2A_pool")}
    out = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "amendment": amendment, "exploratory": True, "results": res,
           "contrasts": con, "with_previous_visit": con_prev, "decision": dec, "training": logs,
           "mu_pairs": len(mu), "pooled_training_pairs": len(recs) - len(mu), "pairs_by_cohort": by_cohort}
    a.out.write_text(json.dumps(out, indent=1)); print(json.dumps({"decision": dec, "contrasts": con}, indent=1))


def margin_subset(work, recs, scores):
    """Amendment 15 margin label: candidates currently < 2% abnormal; positive if >= 25% next, negative if < 5%."""
    out = {}
    for r in recs:
        k = S.pkey(r["pair"])
        if k not in scores:
            continue
        p = r["pair"]
        cur = np.load(work / "cache" / f"{p['cohort']}__{p['patient']}__{p['visits'][0]}.npz")["blocks_whole"].astype(np.float32).reshape(-1)[r["cand"]]
        nxt = np.load(work / "cache" / f"{p['cohort']}__{p['patient']}__{p['visits'][1]}.npz")["blocks_whole"].astype(np.float32).reshape(-1)[r["cand"]]
        keep = (cur < 0.02) & ((nxt >= 0.25) | (nxt < 0.05))
        pid, _, sc = scores[k]
        if keep.any():
            out[k] = (pid, (nxt[keep] >= 0.25).astype(int), sc[keep])
    return out


def pool18b(a, recs, dev):
    """Amendment 18b: attribution arms on the four-cohort pool. PC_pool (same network, no history or actions) and
    CH_pool (linear history readout), with PW_pool and C_pool rerun in the same job so every contrast is paired."""
    CFG.update(known_flag=True, val_cohort="mu")
    mu = [r for r in recs if r["pair"]["cohort"] == "mu"]
    sc = {"C_pool": S.run_arm(recs, range(5), "C", None), "CH_pool": run_ch(recs)}
    logs, donors = {}, grouped_derangement(recs)
    for arm in ("PC", "PW"):
        out = {}
        for f in range(5):
            set_variant("V4", recs, [r for r in recs if r["fold"] != f])
            part, logs[f"{arm}_pool_fold{f}"] = run_neural(recs, arm, donors, dev, STEPS, folds=[f]); out.update(part)
        sc[f"{arm}_pool"] = out
    import pickle
    with open(a.out.with_suffix(".per_pair.pkl"), "wb") as fh:  # private: per-patient scores stay on the host, never committed
        pickle.dump(sc, fh)
    pairs_ = (("PW_pool", "PC_pool"), ("PC_pool", "C_pool"), ("CH_pool", "C_pool"), ("PW_pool", "CH_pool"), ("PW_pool", "C_pool"))
    res, pa, con, con_prev, con_margin, res_margin = {}, {}, {}, {}, {}, {}
    for arm, s_ in sc.items():
        res[arm], pa[arm] = S.summarize(s_)
    con = {f"{x}_vs_{y}": se_mde(S.contrast(pa[x], pa[y])) for x, y in pairs_}
    prev_keys = {S.pkey(r["pair"]) for r in mu if r["has_prev"]}
    pp = {arm: S.summarize(subset(s_, prev_keys))[1] for arm, s_ in sc.items()}
    con_prev = {f"{x}_vs_{y}": se_mde(S.contrast(pp[x], pp[y])) for x, y in pairs_}
    pm = {}
    for arm, s_ in sc.items():
        res_margin[arm], pm[arm] = S.summarize(margin_subset(a.work, mu, s_))
    con_margin = {f"{x}_vs_{y}": se_mde(S.contrast(pm[x], pm[y])) for x, y in pairs_}
    c = con["PW_pool_vs_PC_pool"]
    dec = "history_or_actions_add" if c["ci95"][0] > 0 else "not_attributable_to_history_or_actions"
    out = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "amendment": "18b", "exploratory": True, "results": res,
           "contrasts": con, "with_previous_visit": con_prev, "margin_label_results": res_margin, "margin_label_contrasts": con_margin,
           "attribution": dec, "training": logs, "mu_pairs": len(mu), "pooled_training_pairs": len(recs) - len(mu)}
    a.out.write_text(json.dumps(out, indent=1)); print(json.dumps({"attribution": dec, "contrasts": con}, indent=1))


def pool25(a, recs, dev):
    """Amendment 25: explicit change maps. PC, PW, PWD (PW + change maps), PWDs (donor history and change maps),
    linear C, CH and CHD, all trained in one job on the four-cohort pool and scored on MU."""
    CFG.update(known_flag=True, val_cohort="mu")
    mu = [r for r in recs if r["pair"]["cohort"] == "mu"]
    sc = {"C_pool": S.run_arm(recs, range(5), "C", None), "CH_pool": run_ch(recs), "CHD_pool": run_ch(recs, delta=True)}
    logs, donors = {}, grouped_derangement(recs)
    for arm in ("PC", "PW", "PWD", "PWDs"):
        CFG["delta"] = arm in ("PWD", "PWDs"); out = {}
        for f in a.folds:
            set_variant("V4", recs, [r for r in recs if r["fold"] != f])
            part, logs[f"{arm}_pool_fold{f}"] = run_neural(recs, arm, donors, dev, STEPS, folds=[f]); out.update(part)
        sc[f"{arm}_pool"] = out
    CFG["delta"] = False
    import pickle
    with open(a.out.with_suffix(".per_pair.pkl"), "wb") as fh:  # private: stays on the host
        pickle.dump(sc, fh)
    pairs_ = (("PWD_pool", "PW_pool"), ("PWD_pool", "PWDs_pool"), ("PWD_pool", "PC_pool"), ("PW_pool", "PC_pool"),
              ("PWD_pool", "C_pool"), ("CHD_pool", "C_pool"), ("CHD_pool", "CH_pool"), ("CH_pool", "C_pool"))
    res, pa = {}, {}
    for arm, s_ in sc.items():
        res[arm], pa[arm] = S.summarize(s_)
    con = {f"{x}_vs_{y}": se_mde(S.contrast(pa[x], pa[y])) for x, y in pairs_}
    prev_keys = {S.pkey(r["pair"]) for r in mu if r["has_prev"]}
    pp = {arm: S.summarize(subset(s_, prev_keys))[1] for arm, s_ in sc.items()}
    con_prev = {f"{x}_vs_{y}": se_mde(S.contrast(pp[x], pp[y])) for x, y in pairs_}
    c1, c2 = con["PWD_pool_vs_PW_pool"], con["PWD_pool_vs_PWDs_pool"]
    dec = ("positive" if c1["mean_diff"] >= 0.02 else "detected_below_useful_gain") if (c1["ci95"][0] > 0 and c2["ci95"][0] > 0) else "null"
    out = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "amendment": 25, "exploratory": True, "post_freeze": True,
           "results": res, "contrasts": con, "with_previous_visit": con_prev, "decision": dec, "training": logs,
           "mu_pairs": len(mu), "mu_pairs_with_previous": len(prev_keys), "pooled_training_pairs": len(recs) - len(mu)}
    a.out.write_text(json.dumps(out, indent=1)); print(json.dumps({"decision": dec, "contrasts": con, "with_previous_visit": con_prev}, indent=1))


def _mask_versions(r):
    """Amendment 27 mask cue: previous abnormal fraction 0.5 at the cue blocks; previous distance and change maps recomputed."""
    pw = r["prev_maps"][0].copy().reshape(-1); pw[r["cue_flat"]] = 0.5; pw = pw.reshape(GRID)
    pabn = pw >= 0.1
    pdist = np.minimum(ndimage.distance_transform_edt(~pabn) * 8.0 if pabn.any() else np.full(GRID, 48.0), 48)
    whole, dcur, neigh = r["maps"][2], r["maps"][0] * 24.0, r["maps"][1]
    yrs = max(math.expm1(r["prev_gap"]) / 365.25, 7 / 365.25); dw = whole - pw
    pm = np.stack([pw, pdist / 24.0, np.ones(GRID)]).astype(np.float32)
    dm = np.stack([dw, np.clip(dw / yrs, -4, 4) / 4, (dcur - pdist) / 24.0, neigh - ndimage.uniform_filter(pw, size=3)]).astype(np.float32)
    return pm, dm


def hist27(a, recs, dev):
    """Amendment 27: planted-history positive control on real pooled pairs with a previous visit. Three clean candidate
    blocks per pair (fixed hash) are the only positives; the cue is planted only in the previous visit."""
    CFG.update(known_flag=True, val_cohort="mu")
    keep = []
    for r in recs:
        if not r["has_prev"]:
            continue
        cand_flat = np.flatnonzero(r["cand"]); clean = np.flatnonzero(r["maps"][2].reshape(-1)[cand_flat] < 0.02)
        if len(clean) < 4:
            continue
        rng = np.random.default_rng(int(hashlib.sha256(("a27:" + S.pkey(r["pair"])).encode()).hexdigest(), 16) % 2 ** 32)
        pos = rng.choice(clean, 3, replace=False)
        lab = np.zeros(len(cand_flat), np.int64); lab[pos] = 1
        r["label"] = lab; r["cue_flat"] = cand_flat[pos]
        r["orig_maps"] = (r["prev_maps"], r["dmaps"]); r["mask_maps"] = _mask_versions(r)
        keep.append(r)
    recs = keep
    mu = [r for r in recs if r["pair"]["cohort"] == "mu"]
    print(json.dumps({"records": len(recs), "mu": len(mu)}), flush=True)
    u = np.random.default_rng(27).normal(size=16); u /= np.linalg.norm(u)
    donors = grouped_derangement(recs); sc, logs, sds = {}, {}, {}
    for arm, cue in (("PC", None), ("PW", "tok"), ("PWs", "tok"), ("PW", "mask"), ("PWD", "mask"), ("PWDs", "mask")):
        CFG["delta"] = arm in ("PWD", "PWDs"); out = {}
        for f in a.folds:
            set_variant("V4", recs, [r for r in recs if r["fold"] != f])
            for r in recs:
                r["prev_maps"], r["dmaps"] = r["mask_maps"] if cue == "mask" else r["orig_maps"]
            if cue == "tok":
                proj = np.concatenate([(u @ r["prev_tok_p"].reshape(16, -1).astype(np.float32))[r["maps"][3].reshape(-1) > 0.5]
                                       for r in recs if r["fold"] != f])
                sd = float(proj.std()); sds[f] = sd
                for r in recs:
                    t = r["prev_tok_p"].reshape(16, -1).astype(np.float32); t[:, r["cue_flat"]] += (2 * sd * u)[:, None]
                    r["prev_tok_p"] = t.reshape(16, *GRID).astype(np.float16)
            name = arm if cue is None else f"{arm}_{cue}"
            part, logs[f"{name}_fold{f}"] = run_neural(recs, arm, donors, dev, STEPS, folds=[f]); out.update(part)
        sc[arm if cue is None else f"{arm}_{cue}"] = out
    CFG["delta"] = False
    res, pa = {}, {}
    for arm, s_ in sc.items():
        res[arm], pa[arm] = S.summarize(s_)
    pairs_ = (("PW_tok", "PC"), ("PW_tok", "PWs_tok"), ("PWD_mask", "PC"), ("PWD_mask", "PWDs_mask"), ("PW_mask", "PC"), ("PWD_mask", "PW_mask"))
    con = {f"{x}_vs_{y}": se_mde(S.contrast(pa[x], pa[y])) for x, y in pairs_}

    def passes(arm, ctrl):
        c1, c2 = con[f"{arm}_vs_PC"], con[f"{arm}_vs_{ctrl}"]
        return bool(res[arm]["patient_uniform_auroc"] >= 0.75 and c1["mean_diff"] >= 0.10 and c1["ci95"][0] > 0 and c2["ci95"][0] > 0)
    dec = {"token_path_PW_tok": passes("PW_tok", "PWs_tok"), "mask_path_PWD_mask": passes("PWD_mask", "PWDs_mask")}
    out = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "amendment": 27, "positive_control": True, "post_freeze": True,
           "results": res, "contrasts": con, "pass": dec, "token_cue_sd_by_fold": sds, "training": logs,
           "records": len(recs), "mu_pairs_scored": len(mu)}
    a.out.write_text(json.dumps(out, indent=1)); print(json.dumps({"pass": dec, "contrasts": con, "results": res}, indent=1))


def se_mde(c):
    se = (c["ci95"][1] - c["ci95"][0]) / 3.92
    return dict(c, mde=2.8 * se)


def linear(a, recs):
    """Amendment 14d-e: real-data Oracle and linear history-token arm, contrasts vs C."""
    sc = {"G": S.run_arm(recs, range(5), "G", None), "C": S.run_arm(recs, range(5), "C", None),
          "Oracle": S.run_arm(recs, range(5), "Oracle", None), "CH": run_ch(recs), "CHT": run_ch(recs, True)}
    res, pa = {}, {}
    for arm, s in sc.items():
        res[arm], pa[arm] = S.summarize(s); print(arm, res[arm], flush=True)
    con = {f"{x}_vs_{y}": se_mde(S.contrast(pa[x], pa[y])) for x, y in
           (("C", "G"), ("Oracle", "G"), ("Oracle", "C"), ("CH", "C"), ("CHT", "C"), ("CHT", "CH"))}
    prev_keys = {S.pkey(r["pair"]) for r in recs if r["has_prev"]}
    pp = {arm: S.summarize(subset(s, prev_keys))[1] for arm, s in sc.items()}
    con_prev = {f"{x}_vs_{y}": se_mde(S.contrast(pp[x], pp[y])) for x, y in (("CH", "C"), ("CHT", "C"), ("CHT", "CH"), ("Oracle", "C"))}
    out = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "amendment": "14d-e", "exploratory": True,
           "results": res, "contrasts": con, "with_previous_visit": con_prev}
    a.out.write_text(json.dumps(out, indent=1)); print(json.dumps({"contrasts": con, "with_previous_visit": con_prev}, indent=1))


def subset(scores, keys):
    return {k: v for k, v in scores.items() if k in keys}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--mode", choices=("wm", "control", "linear", "curve", "learner", "learner-real", "j2", "pool", "pool18", "pool18b", "pool25", "hist27"), default="wm",
                    help="wm: amendment 13; control: amendment 14a on a synthetic held-out fold; linear: amendment 14d-e")
    ap.add_argument("--pairs", default="pairs.json")
    ap.add_argument("--heldout", type=int, default=4)
    ap.add_argument("--train-work", type=Path, help="curve mode: expanded synthetic set (amendment 14b)")
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(5)), help="pool25 smoke: fewer folds")
    ap.add_argument("--variant", help="learner-real mode: the variant chosen in learner mode")
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit("output exists; refusing to overwrite")
    dev = "cuda"
    pairs = json.loads((a.work / a.pairs).read_text())
    cohorts = {"pool": ("mu", "lumiere"), "pool18": ("mu", "lumiere", "ucsf", "sailor"), "pool18b": ("mu", "lumiere", "ucsf", "sailor"), "pool25": ("mu", "lumiere", "ucsf", "sailor"), "hist27": ("mu", "lumiere", "sailor")}
    recs = build_records(a.work, pairs, "syn" if a.mode in ("control", "curve", "learner", "j2") else cohorts.get(a.mode, "mu"),
                         lazy=a.mode in ("pool18", "pool18b", "pool25", "hist27"))
    if a.mode == "control":
        return control(a, recs, dev)
    if a.mode == "curve":
        return curve(a, recs, dev)
    if a.mode == "learner":
        return learner(a, recs, dev)
    if a.mode == "j2":
        return j2_control(a, recs, dev)
    if a.mode == "pool18b":
        return pool18b(a, recs, dev)
    if a.mode == "pool25":
        return pool25(a, recs, dev)
    if a.mode == "hist27":
        return hist27(a, recs, dev)
    if a.mode in ("pool", "pool18"):
        return pool_run(a, recs, dev, 18 if a.mode == "pool18" else 17)
    if a.mode == "learner-real":
        return learner_real(a, recs, dev)
    if a.mode == "linear":
        return linear(a, recs)
    donors = derangement(recs)
    print(json.dumps({"records": len(recs), "with_prev": int(sum(r["has_prev"] for r in recs)),
                      "positives": int(sum(r["label"].sum() for r in recs))}), flush=True)
    if a.smoke:  # two real batches end to end, save/reload, predict, score
        tr = list(range(16)); va = list(range(16, 24)); te = list(range(24, 40))
        for arm in ("PC", "PW", "PWs"):
            net, best, log = train_one(recs, tr, va, arm, donors, 0, dev, 2)
            path = a.out.with_suffix(f".{arm}.pt"); torch.save(net.state_dict(), path)
            net2 = Net(3 if arm == "PC" else 14, arm != "PC").to(dev); net2.load_state_dict(torch.load(path)); path.unlink()
            p1, p2 = predict(net, recs, te, arm, donors, dev), predict(net2, recs, te, arm, donors, dev)
            assert all(np.allclose(p1[i], p2[i], atol=1e-5) for i in p1)
            sc = {S.pkey(recs[i]["pair"]): (recs[i]["pair"]["patient"], recs[i]["label"], p1[i]) for i in te}
            print(arm, "smoke ok", log, S.summarize(sc)[0], flush=True)
        return
    res, pa, logs = {}, {}, {}
    sc = {"C": S.run_arm(recs, range(5), "C", None), "CH": run_ch(recs)}
    for arm in ("PC", "PW", "PWs"):
        sc[arm], logs[arm] = run_neural(recs, arm, donors, dev, STEPS)
    for arm, s in sc.items():
        res[arm], pa[arm] = S.summarize(s); print(arm, res[arm], flush=True)
    con = {f"{x}_vs_{y}": S.contrast(pa[x], pa[y]) for x, y in
           (("PW", "C"), ("PW", "PWs"), ("PC", "C"), ("PW", "PC"), ("CH", "C"), ("PWs", "C"))}
    prev_keys = {S.pkey(r["pair"]) for r in recs if r["has_prev"]}
    pa_prev = {arm: S.summarize(subset(s, prev_keys))[1] for arm, s in sc.items()}
    con_prev = {f"{x}_vs_{y}": S.contrast(pa_prev[x], pa_prev[y]) for x, y in (("PW", "C"), ("PW", "PWs"), ("CH", "C"))}
    far = {}
    for arm, s in sc.items():  # beyond-8 mm candidates (distance is G column 0, aligned with label order)
        g = {S.pkey(r["pair"]): r["G"][:, 0] >= 8 for r in recs}
        far[arm] = S.summarize({k: (v[0], v[1][g[k]], v[2][g[k]]) for k, v in s.items() if g[k].any()})[1]
    con_far = {f"{x}_vs_{y}": S.contrast(far[x], far[y]) for x, y in (("PW", "C"), ("PW", "PWs"))}
    pw_c, pw_s = con["PW_vs_C"], con["PW_vs_PWs"]
    if pw_c["ci95"][0] > 0 and pw_s["ci95"][0] > 0:
        verdict = "positive" if pw_c["mean_diff"] >= 0.02 else "detected_below_useful_gain"
    else:
        verdict = "null"
    out = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "amendment": 13, "exploratory": True,
           "results": res, "contrasts": con, "with_previous_visit": con_prev, "beyond_8mm": con_far,
           "decision": {"rule": "PW-C >= 0.02 with CI > 0 and PW-PWs CI > 0", "verdict": verdict, "mde_auroc": 0.0088},
           "training": logs, "records": len(recs), "with_prev": int(sum(r["has_prev"] for r in recs))}
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({"verdict": verdict, "contrasts": con}, indent=1))


if __name__ == "__main__":
    main()
