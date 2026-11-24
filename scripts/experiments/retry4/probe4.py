"""Retry 4 frozen-state probes (brief amendment 1). Everything at t = 2.

Block probes (logistic, patient-uniform AUROC over brain blocks):
  ret_z[f]  z_2 -> spot family f present at t=2      (retention; primary)
  ret_s[f]  s_2 -> same                              (retention in the history state; secondary)
  fut[f]    zhat_3 -> family f present at t=3        (future-spot; copy comparator = t=2 presence)
Candidate endpoint (new lesion at t=3 in clean blocks within 24 mm), patient-uniform AUROC:
  new_zh (zhat_3), new_s (s_2), new_z (z_2, current only), geometry (-distance)
Ridge (R^2 on test): amp_z[f] (spot amplitude on positive blocks), rate from pooled s_2 / z_2 / shuffled-history s_2,
  nuisance parameters from octant-pooled z_2.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from gen4 import FAMILIES, NUIS_KEYS

NF = len(FAMILIES)
CAND_DIST = 12.0
NEAR_DIST = 8.0
N_RANDOM = 256
WDS = (1e-4, 1e-3, 1e-2)
ALPHAS = (1e-2, 1.0, 1e2)


def to_dev(b, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in b.items()}


@torch.no_grad()
def reprs(model, b):
    """Returns dict of token maps [B,d,4096] and pooled vectors for t=2."""
    x = b["x"].float()
    out = {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if model.arm == "Rmae":
            z = model.encode(x[:, :3])
            out["z"] = z[:, 2].float().flatten(2)
        else:
            z, s, zh = model.rollout(x, b["gap"], b["act"])
            out["z"], out["s"], out["zh"] = z[:, 2].float().flatten(2), s[:, 2].float().flatten(2), zh[:, 2].float().flatten(2)
            z_sh = torch.cat([z[:, :2].roll(1, 0), z[:, 2:]], 1)
            g_sh = torch.cat([b["gap"][:, :1].roll(1, 0), b["gap"][:, 1:]], 1)
            out["s_sh"] = model.temporal(z_sh, g_sh)[:, 2].float().flatten(2)
    brain = (b["brain"][:, 2].float() > 0.5)
    near = brain & (b["dist"][:, 2].float() <= NEAR_DIST)
    def pool2(t):
        wb = brain.float()[:, None]; wn = near.float()[:, None]
        return torch.cat([(t * wb).sum(2) / wb.sum(2).clamp_min(1), (t * wn).sum(2) / wn.sum(2).clamp_min(1)], 1)
    for k in ("z", "s", "s_sh"):
        if k in out:
            out["pool_" + k] = pool2(out[k])
    zb = out["z"].view(*out["z"].shape[:2], 16, 16, 16)
    wb = brain.float().view(-1, 1, 16, 16, 16)
    oct_ = []
    for i in (slice(0, 8), slice(8, 16)):
        for j in (slice(0, 8), slice(8, 16)):
            for k in (slice(0, 8), slice(8, 16)):
                w = wb[:, :, i, j, k]
                oct_.append((zb[:, :, i, j, k] * w).sum((2, 3, 4)) / w.sum((2, 3, 4)).clamp_min(1))
    out["oct_z"] = torch.cat(oct_, 1)
    return out


def labels(b):
    brain = b["brain"][:, 2].float() > 0.5
    cand = brain & (b["lesion"][:, 2].float() < 0.02) & (b["dist"][:, 2].float() <= CAND_DIST)
    return dict(brain=brain, cand=cand, new=b["lesion"][:, 3].float() >= 0.25, spot2=b["spot"][:, 2], spot3=b["spot"][:, 3],
                amp2=b["spot_amp"][:, 2].float(), dist=b["dist"][:, 2].float())


def collect_train(model, loader, dev, gen):
    """Probe-train set: per-sequence selected blocks (all positives, candidates, N_RANDOM random brain blocks)."""
    keys = ("z", "s", "zh") if model.arm != "Rmae" else ("z",)
    feats = {k: [] for k in keys}; lab = {k: [] for k in ("brain", "cand", "new", "spot2", "spot3", "amp2")}
    pooled = {k: [] for k in ("pool_z", "pool_s", "oct_z")}; rate, nuis, grp = [], [], []
    seq0 = 0
    for b in loader:
        b = to_dev(b, dev); r = reprs(model, b); L = labels(b)
        B = b["x"].shape[0]
        for i in range(B):
            sel = L["brain"][i] & (L["spot2"][i].any(0) | L["spot3"][i].any(0) | L["cand"][i])
            rnd = torch.nonzero(L["brain"][i]).flatten()
            rnd = rnd[torch.randperm(len(rnd), device=dev, generator=gen)[:N_RANDOM]]
            sel[rnd] = True
            idx = torch.nonzero(sel).flatten()
            for k in keys:
                feats[k].append(r[k][i][:, idx].T.half().cpu())
            for k in lab:
                v = L[k][i]
                lab[k].append((v[:, idx].T if v.dim() == 2 else v[idx]).cpu())
            grp.append(torch.full((len(idx),), seq0 + i, dtype=torch.int32))
        for k in pooled:
            if k in r:
                pooled[k].append(r[k].cpu())
        rate.append(b["rate"].float().cpu()); nuis.append(b["nuis"][:, 2].float().cpu())
        seq0 += B
    cat = lambda xs: torch.cat(xs, 0) if xs else None
    return dict(feats={k: cat(v) for k, v in feats.items()}, lab={k: cat(v) for k, v in lab.items()}, grp=cat(grp),
                pooled={k: cat(v) for k, v in pooled.items() if v}, rate=cat(rate), nuis=cat(nuis), n_seq=seq0)


def pooled_auc(score, y):
    o = score.argsort(); y = y[o].float(); n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = torch.arange(1, len(y) + 1, device=y.device, dtype=torch.float64)
    return float(((ranks * y.double()).sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fit_logistic(X, y, grp, dev, steps=300):
    X = X.to(dev).float(); y = y.to(dev).float(); grp = grp.to(dev)
    mu, sd = X.mean(0), X.std(0).clamp_min(1e-6)
    Xs = (X - mu) / sd
    hold = (grp % 5) == 0

    def train(mask, wd):
        Xm, ym = Xs[mask], y[mask]
        pw = ((1 - ym).sum() / ym.sum().clamp_min(1)).clamp(max=1e4)
        w = torch.zeros(X.shape[1], device=dev, requires_grad=True); bb = torch.zeros(1, device=dev, requires_grad=True)
        opt = torch.optim.Adam([w, bb], lr=1e-2)
        for _ in range(steps):
            opt.zero_grad()
            l = F.binary_cross_entropy_with_logits(Xm @ w + bb, ym, pos_weight=pw) + wd * (w ** 2).sum()
            l.backward(); opt.step()
        return w.detach(), bb.detach()
    best = max(WDS, key=lambda wd: np.nan_to_num(pooled_auc(Xs[hold] @ train(~hold, wd)[0], y[hold]), nan=-1))
    w, bb = train(torch.ones_like(hold), best)
    return dict(mu=mu, sd=sd, w=w, b=bb, wd=best)


def apply_logistic(p, X):
    """X: [B,d,n] -> scores [B,n]"""
    return torch.einsum("bdn,d->bn", (X - p["mu"][None, :, None]) / p["sd"][None, :, None], p["w"]) + p["b"]


def fit_ridge(X, y, grp, dev):
    X = X.to(dev).double(); y = y.to(dev).double(); grp = grp.to(dev)
    mu, sd = X.mean(0), X.std(0).clamp_min(1e-6); ym = y.mean(0)
    Xs = (X - mu) / sd; hold = (grp % 5) == 0

    def solve(mask, a):
        A = Xs[mask]
        return torch.linalg.solve(A.T @ A + a * torch.eye(A.shape[1], device=dev, dtype=A.dtype), A.T @ (y[mask] - ym))
    def r2(pred, t):
        return float(1 - ((pred - t) ** 2).sum() / ((t - t.mean()) ** 2).sum().clamp_min(1e-12))
    best = max(ALPHAS, key=lambda a: r2(Xs[hold] @ solve(~hold, a) + ym, y[hold]))
    return dict(mu=mu, sd=sd, w=solve(torch.ones_like(hold), best), ym=ym, alpha=best)


def apply_ridge(p, X):
    return ((X.double() - p["mu"]) / p["sd"]) @ p["w"] + p["ym"]


def r2(pred, t):
    return float(1 - ((pred - t) ** 2).sum() / ((t - t.mean()) ** 2).sum().clamp_min(1e-12))


def seq_auc(score, pos, valid):
    """Per-sequence Mann-Whitney AUROC, ties ignored (continuous scores). [B,n] -> [B] (nan if undefined)."""
    sc = torch.where(valid, score.float(), torch.full_like(score.float(), -float("inf")))
    ranks = sc.argsort(1).argsort(1).double() + 1 - (~valid).sum(1, keepdim=True).double()
    P = pos & valid; n_p = P.sum(1).double(); n_n = valid.sum(1).double() - n_p
    U = (ranks * P.double()).sum(1) - n_p * (n_p + 1) / 2
    auc = U / (n_p * n_n)
    return torch.where((n_p > 0) & (n_n > 0), auc, torch.full_like(auc, float("nan")))


def seq_auc_ties(score, pos, valid):
    """Tie-corrected per-sequence AUROC by pairwise comparison (for small candidate sets / discrete scores)."""
    out = []
    for i in range(score.shape[0]):
        s = score[i][valid[i]].double(); y = pos[i][valid[i]]
        if y.sum() == 0 or (~y).sum() == 0:
            out.append(float("nan")); continue
        d = s[y][:, None] - s[~y][None, :]
        out.append(float(((d > 0).double() + 0.5 * (d == 0).double()).mean()))
    return torch.tensor(out, dtype=torch.float64)


def fit_all(tr, dev):
    P = {}
    lab, grp, F_ = tr["lab"], tr["grp"], tr["feats"]
    brain = lab["brain"]; cand = lab["cand"]
    for f in range(NF):
        P[f"ret_z{f}"] = fit_logistic(F_["z"][brain], lab["spot2"][brain][:, f], grp[brain], dev)
        pos = brain & lab["spot2"][:, f]
        if pos.sum() >= 10:
            P[f"amp_z{f}"] = fit_ridge(F_["z"][pos].float(), lab["amp2"][pos][:, f], grp[pos], dev)
        if "s" in F_:
            P[f"ret_s{f}"] = fit_logistic(F_["s"][brain], lab["spot2"][brain][:, f], grp[brain], dev)
            P[f"fut{f}"] = fit_logistic(F_["zh"][brain], lab["spot3"][brain][:, f], grp[brain], dev)
    for k, src in (("new_z", "z"), ("new_s", "s"), ("new_zh", "zh")):
        if src in F_:
            P[k] = fit_logistic(F_[src][cand], lab["new"][cand], grp[cand], dev)
    sg = torch.arange(tr["n_seq"], dtype=torch.int32)
    pooled = tr["pooled"]
    P["rate_z"] = fit_ridge(pooled["pool_z"], tr["rate"], sg, dev)
    if "pool_s" in pooled:
        P["rate_s"] = fit_ridge(pooled["pool_s"], tr["rate"], sg, dev)
    for j, nk in enumerate(NUIS_KEYS):
        P[f"nuis_{nk}"] = fit_ridge(pooled["oct_z"], tr["nuis"][:, j], sg, dev)
    return P


@torch.no_grad()
def score_test(model, loader, P, dev):
    per = {}; ridge_pred = {}; ridge_true = {}
    amp_pred = {f: [] for f in range(NF)}; amp_true = {f: [] for f in range(NF)}

    def add(k, v):
        per.setdefault(k, []).append(v.cpu())
    for b in loader:
        b = to_dev(b, dev); r = reprs(model, b); L = labels(b)
        for f in range(NF):
            add(f"ret_z{f}", seq_auc(apply_logistic(P[f"ret_z{f}"], r["z"]), L["spot2"][:, f], L["brain"]))
            if f"amp_z{f}" in P:
                pos = L["brain"] & L["spot2"][:, f]
                if pos.any():
                    amp_pred[f].append(apply_ridge(P[f"amp_z{f}"], r["z"].transpose(1, 2)[pos]).cpu())
                    amp_true[f].append(L["amp2"][:, f][pos].double().cpu())
            if f"ret_s{f}" in P:
                add(f"ret_s{f}", seq_auc(apply_logistic(P[f"ret_s{f}"], r["s"]), L["spot2"][:, f], L["brain"]))
                add(f"fut{f}", seq_auc(apply_logistic(P[f"fut{f}"], r["zh"]), L["spot3"][:, f], L["brain"]))
            # copy comparator for future spots: binary score = present at t=2 (tie-correct closed form)
            s2, s3, br = L["spot2"][:, f], L["spot3"][:, f], L["brain"]
            n_p = (s3 & br).sum(1).double(); n_n = (~s3 & br).sum(1).double()
            tpr = (s2 & s3 & br).sum(1) / n_p.clamp_min(1); fpr = (s2 & ~s3 & br).sum(1) / n_n.clamp_min(1)
            add(f"fut_copy{f}", torch.where((n_p > 0) & (n_n > 0), 0.5 * (tpr - fpr) + 0.5, torch.full_like(tpr, float("nan"))))
        for k, src in (("new_z", "z"), ("new_s", "s"), ("new_zh", "zh")):
            if k in P:
                add(k, seq_auc_ties(apply_logistic(P[k], r[src]), L["new"], L["cand"]))
        add("new_geometry", seq_auc_ties(-L["dist"], L["new"], L["cand"]))
        for k, src in (("rate_z", "pool_z"), ("rate_s", "pool_s"), ("rate_s_shuffled", "pool_s_sh")):
            pk = "rate_s" if k == "rate_s_shuffled" else k
            if pk in P and src in r:
                ridge_pred.setdefault(k, []).append(apply_ridge(P[pk], r[src]).cpu()); ridge_true.setdefault(k, []).append(b["rate"].double().cpu())
        for j, nk in enumerate(NUIS_KEYS):
            ridge_pred.setdefault(f"nuis_{nk}", []).append(apply_ridge(P[f"nuis_{nk}"], r["oct_z"]).cpu())
            ridge_true.setdefault(f"nuis_{nk}", []).append(b["nuis"][:, 2, j].double().cpu())
    per = {k: torch.cat(v).numpy() for k, v in per.items()}
    summary = {k: float(np.nanmean(v)) for k, v in per.items()}
    for k in ridge_pred:
        summary[k + "_r2"] = r2(torch.cat(ridge_pred[k]), torch.cat(ridge_true[k]))
    for f in range(NF):
        if amp_pred[f]:
            summary[f"amp_z{f}_r2"] = r2(torch.cat(amp_pred[f]), torch.cat(amp_true[f]))
    summary["nuis_mean_r2"] = float(np.mean([summary[f"nuis_{nk}_r2"] for nk in NUIS_KEYS]))
    for k, v in P.items():
        if "wd" in v:
            summary[f"sel_{k}"] = v["wd"]
    return summary, per


def run_probes(model, probe_loader, test_loader, dev, seed=0):
    model.eval()
    gen = torch.Generator(device=dev); gen.manual_seed(seed)
    tr = collect_train(model, probe_loader, dev, gen)
    P = fit_all(tr, dev)
    summary, per = score_test(model, test_loader, P, dev)
    model.train()
    return summary, per
