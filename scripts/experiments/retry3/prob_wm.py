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
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from torch import nn
from torch.nn import functional as F

import score_retry3 as S

GRID = (20, 24, 20)
STEPS, CHECK, BATCH, SEEDS = 1500, 50, 8, (0, 1, 2)


def inner_val(pid):
    return int(hashlib.sha256(f"r13inner:{pid}".encode()).hexdigest(), 16) % 5 == 0


def build_records(work: Path, pairs, cohort="mu", light=False):
    """One record per pair of `cohort` with a usable candidate set, plus its previous visit if any."""
    mu = [p for p in pairs if p["cohort"] == cohort]
    prev_of = {(p["patient"], p["visits"][1]): p for p in mu}
    recs = S.assemble(work, mu, None, "whole", "new")
    for r in recs:
        p = r["pair"]; c = np.load(work / "cache" / f"{cohort}__{p['patient']}__{p['visits'][0]}.npz")
        if cohort != "mu":
            r["fold"] = r["cv_fold"]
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
            pc = np.load(work / "cache" / f"{cohort}__{q['patient']}__{q['visits'][0]}.npz")
            pw = pc["blocks_whole"].astype(np.float32)
            r["prev_tok"] = S.layer_norm_rows(S.per_block(pc["s3"])).T.reshape(256, *GRID).astype(np.float16)
            pabn = pw >= 0.1
            pdist = ndimage.distance_transform_edt(~pabn) * 8.0 if pabn.any() else np.full(GRID, 48.0)
            r["prev_maps"] = np.stack([pw, np.minimum(pdist, 48) / 24.0, np.ones(GRID)]).astype(np.float32)
            r["prev_gap"] = math.log1p(q["horizon"])
        else:
            r["prev_tok"] = None
            r["prev_maps"] = np.zeros((3, *GRID), np.float32); r["prev_maps"][1] = 2.0
            r["prev_gap"] = 0.0
        r["acts"] = np.array([float((p.get("actions") or {}).get(k, 0.0)) for k in S.ACTION_KEYS], np.float32)
        r["has_prev"] = q is not None
    return recs


def derangement(recs, seed=13):
    """Fixed donor per pair from a different patient (for PWs)."""
    rng = np.random.default_rng(seed); n = len(recs)
    while True:
        perm = rng.permutation(n)
        if all(recs[i]["pair"]["patient"] != recs[perm[i]]["pair"]["patient"] for i in range(n)):
            return perm


class Net(nn.Module):
    def __init__(self, n_glob, history):
        super().__init__()
        self.history = history
        self.cur = nn.Conv3d(256, 64, 1); self.maps = nn.Conv3d(4, 64, 1)
        if history:
            self.prev = nn.Conv3d(256, 64, 1); self.pmaps = nn.Conv3d(3, 64, 1)
        self.blocks = nn.ModuleList([nn.Conv3d(64, 64, 3, padding=1) for _ in range(3)])
        self.norms = nn.ModuleList([nn.GroupNorm(8, 64) for _ in range(3)])
        self.film = nn.ModuleList([nn.Linear(n_glob, 128) for _ in range(3)])
        for f in self.film:
            nn.init.zeros_(f.weight); nn.init.zeros_(f.bias)
        self.drop = nn.Dropout3d(0.1); self.out = nn.Conv3d(64, 1, 1)

    def forward(self, cur, maps, glob, prev=None, pmaps=None):
        h = self.cur(cur) + self.maps(maps)
        if self.history:
            h = h + self.prev(prev) + self.pmaps(pmaps)
        for conv, gn, film in zip(self.blocks, self.norms, self.film):
            g, b = film(glob).chunk(2, -1)
            z = gn(conv(h)) * (1 + g[..., None, None, None]) + b[..., None, None, None]
            h = h + self.drop(F.gelu(z))
        return self.out(h)[:, 0]


def tensors(recs, idx, arm, donors, dev):
    """Batch tensors; for PWs the history/treatment inputs come from the donor pair."""
    src = [recs[donors[i]] if arm == "PWs" else recs[i] for i in idx]
    cur = torch.from_numpy(np.stack([recs[i]["cur_tok"] for i in idx]).astype(np.float32)).to(dev)
    maps = torch.from_numpy(np.stack([recs[i]["maps"] for i in idx])).to(dev)
    g = np.stack([recs[i]["g_glob"] for i in idx])
    if arm != "PC":
        g = np.hstack([g, np.stack([np.r_[s["acts"], s["prev_gap"], float(s["has_prev"])] for s in src])])
    glob = torch.from_numpy(g.astype(np.float32)).to(dev)
    prev = pmaps = None
    if arm != "PC":
        z = np.zeros((256, *GRID), np.float32)
        prev = torch.from_numpy(np.stack([z if s["prev_tok"] is None else s["prev_tok"].astype(np.float32) for s in src])).to(dev)
        pmaps = torch.from_numpy(np.stack([s["prev_maps"] for s in src])).to(dev)
    cand = torch.from_numpy(np.stack([r["cand"].reshape(GRID) for r in (recs[i] for i in idx)])).to(dev)
    lab = torch.zeros(len(idx), *GRID, device=dev)
    for k, i in enumerate(idx):
        flat = torch.zeros(int(np.prod(GRID)), device=dev); flat[torch.from_numpy(np.flatnonzero(recs[i]["cand"])).to(dev)] = torch.from_numpy(recs[i]["label"].astype(np.float32)).to(dev)
        lab[k] = flat.reshape(GRID)
    return (cur, maps, glob, prev, pmaps), cand, lab


def pair_bce(logit, cand, lab):
    l = F.binary_cross_entropy_with_logits(logit, lab, reduction="none") * cand
    return (l.sum((1, 2, 3)) / cand.sum((1, 2, 3)).clamp(min=1)).mean()


def train_one(recs, tr, va, arm, donors, seed, dev, steps):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    n_glob = 3 if arm == "PC" else 3 + 11
    net = Net(n_glob, arm != "PC").to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    best, best_state, log = float("inf"), None, []
    for step in range(1, steps + 1):
        net.train()
        x, cand, lab = tensors(recs, rng.choice(tr, min(BATCH, len(tr)), replace=False), arm, donors, dev)
        loss = pair_bce(net(*x), cand, lab); opt.zero_grad(); loss.backward(); opt.step()
        if step % CHECK == 0 or step == steps:
            net.eval(); vl = []
            with torch.no_grad():
                for j in range(0, len(va), 16):
                    x, cand, lab = tensors(recs, va[j:j + 16], arm, donors, dev); vl.append(pair_bce(net(*x), cand, lab).item() * len(va[j:j + 16]))
            v = sum(vl) / len(va)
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
        va = [i for i in trall if inner_val(recs[i]["pair"]["patient"])]
        tr = [i for i in trall if not inner_val(recs[i]["pair"]["patient"])]
        acc = {}
        for s in seeds:
            net, best, log = train_one(recs, tr, va, arm, donors, 1000 * f + s, dev, steps)
            logs[f"fold{f}_seed{s}"] = {"best_val_bce": best, "best_step": min(log, key=lambda t: t[2])[0], "last": log[-1]}
            print(arm, f, s, logs[f"fold{f}_seed{s}"], flush=True)
            for i, lg in predict(net, recs, te, arm, donors, dev).items():
                acc.setdefault(i, []).append(lg)
        for i, ls in acc.items():
            r = recs[i]; scores[S.pkey(r["pair"])] = (r["pair"]["patient"], r["label"], np.mean(ls, 0))
    return scores, logs


def run_ch(recs, tokens_history=False):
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
            X = [np.hstack([r["G"], r["prev_maps"].reshape(3, -1).T[r["cand"]]]) for r in rs]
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
    ap.add_argument("--mode", choices=("wm", "control", "linear", "curve"), default="wm",
                    help="wm: amendment 13; control: amendment 14a on a synthetic held-out fold; linear: amendment 14d-e")
    ap.add_argument("--pairs", default="pairs.json")
    ap.add_argument("--heldout", type=int, default=4)
    ap.add_argument("--train-work", type=Path, help="curve mode: expanded synthetic set (amendment 14b)")
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit("output exists; refusing to overwrite")
    dev = "cuda"
    pairs = json.loads((a.work / a.pairs).read_text())
    recs = build_records(a.work, pairs, "syn" if a.mode in ("control", "curve") else "mu")
    if a.mode == "control":
        return control(a, recs, dev)
    if a.mode == "curve":
        return curve(a, recs, dev)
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
