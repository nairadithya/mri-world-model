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
ALPHAS = (1e-2, 1.0, 1e2, 1e3, 1e4, 1e5, 1e6)   # widened in amendment 7: p >= 2,048 > n needs alpha up to ~1e4+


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
            a_sh = torch.cat([b["act"][:, :1].roll(1, 0), b["act"][:, 1:]], 1)
            out["s_sh"] = model.temporal(z_sh, g_sh, a_sh)[:, 2].float().flatten(2)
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
    # new lesion: visit 3's lesion in visit 2's frame (amendment 7), so a shift between visits is not growth
    return dict(brain=brain, cand=cand, new=b["lesion_next"][:, 2].float() >= 0.25, spot2=b["spot"][:, 2], spot3=b["spot"][:, 3],
                amp2=b["spot_amp"][:, 2].float(), dist=b["dist"][:, 2].float())


def collect_train(model, loader, dev, gen):
    """Probe-train set, kept on the GPU: per sequence all positive and candidate blocks plus N_RANDOM random brain
    blocks (batched selection, one host sync per batch)."""
    keys = ("z", "s", "zh") if model.arm != "Rmae" else ("z",)
    feats = {k: [] for k in keys}; lab = {k: [] for k in ("brain", "cand", "new", "spot2", "spot3", "amp2")}
    pooled = {k: [] for k in ("pool_z", "pool_s", "oct_z")}; rate, nuis, grp = [], [], []
    seq0 = 0
    for b in loader:
        b = to_dev(b, dev); r = reprs(model, b); L = labels(b)
        B, nb = L["brain"].shape
        sel = L["brain"] & (L["spot2"].any(1) | L["spot3"].any(1) | L["cand"])
        rs = torch.rand(B, nb, device=dev, generator=gen).masked_fill(~L["brain"], -1.0)
        rnd = torch.zeros_like(sel).scatter_(1, rs.topk(N_RANDOM, dim=1).indices, True) & L["brain"]
        idx = torch.nonzero((sel | rnd).flatten()).flatten()
        for k in keys:
            feats[k].append(r[k].transpose(1, 2).reshape(B * nb, -1)[idx].bfloat16())   # bf16 activations: lossless, no fp16 overflow
        for k in lab:
            v = L[k]
            lab[k].append((v.transpose(1, 2).reshape(B * nb, -1) if v.dim() == 3 else v.reshape(-1))[idx])
        grp.append((seq0 + torch.arange(B, device=dev, dtype=torch.int32)).repeat_interleave(nb)[idx])
        for k in pooled:
            if k in r:
                pooled[k].append(r[k])
        rate.append(b["rate"].float()); nuis.append(b["nuis"][:, 2].float())
        seq0 += B
    cat = lambda xs: torch.cat(xs, 0) if xs else None
    return dict(feats={k: cat(v) for k, v in feats.items()}, lab={k: cat(v) for k, v in lab.items()}, grp=cat(grp),
                pooled={k: cat(v) for k, v in pooled.items() if v}, rate=cat(rate), nuis=cat(nuis), n_seq=seq0)


def pooled_auc(score, y):
    """Pooled AUROC per column. score, y: [n,T] -> [T] (nan where undefined; ties ignored, continuous scores)."""
    y = y.float(); n1 = y.sum(0); n0 = y.shape[0] - n1
    ranks = score.argsort(0).argsort(0).double() + 1
    auc = ((ranks * y.double()).sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)
    return torch.where((n1 > 0) & (n0 > 0), auc, torch.full_like(auc, float("nan")))


def fit_logistic(X, Y, grp, steps=300):
    """Independent L2-penalised logistic probes for every column of Y [n,T] on shared features X [n,d], fitted jointly
    (the summed loss separates per (L2 value, target), and Adam is per-element, so this equals separate fits).
    Balanced positive weight per target; L2 chosen per target from WDS by pooled AUROC on a 20% sequence holdout."""
    X = X.float(); Y = Y.float(); T = Y.shape[1]; dev = X.device
    mu, sd = X.mean(0), X.std(0).clamp_min(1e-6)
    Xs = (X - mu) / sd
    hold = (grp % 5) == 0

    def train(mask, wd):                      # wd: [W,T]
        Xm, Ym = Xs[mask], Y[mask]
        pw = ((1 - Ym).sum(0) / Ym.sum(0).clamp_min(1)).clamp(max=1e4)
        W = torch.zeros(wd.shape[0], X.shape[1], T, device=dev, requires_grad=True)
        b = torch.zeros(wd.shape[0], 1, T, device=dev, requires_grad=True)
        opt = torch.optim.Adam([W, b], lr=1e-2)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            logit = torch.einsum("nd,wdt->wnt", Xm, W) + b
            l = F.binary_cross_entropy_with_logits(logit, Ym.expand_as(logit), pos_weight=pw, reduction="none").mean(1).sum() \
                + (wd * (W ** 2).sum(1)).sum()
            l.backward(); opt.step()
        return W.detach(), b.detach()
    wds = torch.tensor(WDS, device=dev)
    W, _ = train(~hold, wds[:, None].expand(len(WDS), T))
    aucs = torch.stack([pooled_auc(Xs[hold] @ W[i], Y[hold]) for i in range(len(WDS))])   # [W,T]
    best = wds[torch.nan_to_num(aucs, nan=-1.0).argmax(0)]                                 # [T]
    W, b = train(torch.ones_like(hold), best[None])
    return dict(mu=mu, sd=sd, w=W[0], b=b[0, 0], wd=best)


def apply_logistic(p, X):
    """X: [B,d,n] -> scores [B,T,n]"""
    return torch.einsum("bdn,dt->btn", (X - p["mu"][None, :, None]) / p["sd"][None, :, None], p["w"]) + p["b"][None, :, None]


def fit_ridge(X, y, grp, dev=None):
    X = X.double(); y = y.to(X.device).double(); grp = grp.to(X.device); dev = X.device
    mu, sd = X.mean(0), X.std(0).clamp_min(1e-6); ym = y.mean(0)
    Xs = (X - mu) / sd; hold = (grp % 5) == 0

    def solve(mask, a):
        A = Xs[mask]; t = y[mask] - ym
        if A.shape[1] > A.shape[0]:            # dual form when p > n (same solution)
            return A.T @ torch.linalg.solve(A @ A.T + a * torch.eye(A.shape[0], device=dev, dtype=A.dtype), t)
        return torch.linalg.solve(A.T @ A + a * torch.eye(A.shape[1], device=dev, dtype=A.dtype), A.T @ t)
    best = max(ALPHAS, key=lambda a: r2(Xs[hold] @ solve(~hold, a) + ym, y[hold]))
    return dict(mu=mu, sd=sd, w=solve(torch.ones_like(hold), best), ym=ym, alpha=best)


def apply_ridge(p, X):
    return ((X.double() - p["mu"]) / p["sd"]) @ p["w"] + p["ym"]


def r2(pred, t):
    return float(1 - ((pred - t) ** 2).sum() / ((t - t.mean()) ** 2).sum().clamp_min(1e-12))


def seq_auc(score, pos, valid):
    """Per-row tie-corrected AUROC (midranks via searchsorted). [R,n] -> [R] (nan if undefined)."""
    sc = torch.where(valid, score.float(), torch.full_like(score.float(), float("inf"))).contiguous()
    srt = sc.sort(1).values
    mid = (torch.searchsorted(srt, sc, right=False) + torch.searchsorted(srt, sc, right=True) + 1).double() / 2
    P = pos & valid; n_p = P.sum(1).double(); n_n = valid.sum(1).double() - n_p
    U = (mid * P.double()).sum(1) - n_p * (n_p + 1) / 2
    auc = U / (n_p * n_n)
    return torch.where((n_p > 0) & (n_n > 0), auc, torch.full_like(auc, float("nan")))


def fam_auc(scores, pos, valid):
    """scores, pos: [B,T,n]; valid: [B,n] -> [B,T]"""
    B, T, n = scores.shape
    return seq_auc(scores.reshape(B * T, n), pos.reshape(B * T, n), valid[:, None].expand(B, T, n).reshape(B * T, n)).view(B, T)


def fit_all(tr, dev):
    P = {}
    lab, grp, F_ = tr["lab"], tr["grp"], tr["feats"]
    brain = lab["brain"]; cand = lab["cand"]
    P["ret_z"] = fit_logistic(F_["z"][brain], lab["spot2"][brain], grp[brain])
    if "s" in F_:
        P["ret_s"] = fit_logistic(F_["s"][brain], lab["spot2"][brain], grp[brain])
        P["fut"] = fit_logistic(F_["zh"][brain], lab["spot3"][brain], grp[brain])
    for f in range(NF):
        pos = brain & lab["spot2"][:, f]
        if pos.sum() >= 10:
            P[f"amp_z{f}"] = fit_ridge(F_["z"][pos].float(), lab["amp2"][pos][:, f], grp[pos])
    for k, src in (("new_z", "z"), ("new_s", "s"), ("new_zh", "zh")):
        if src in F_:
            P[k] = fit_logistic(F_[src][cand], lab["new"][cand][:, None], grp[cand])
    sg = torch.arange(tr["n_seq"], dtype=torch.int32, device=dev)
    pooled = tr["pooled"]
    P["rate_z"] = fit_ridge(pooled["pool_z"], tr["rate"], sg)
    if "pool_s" in pooled:
        P["rate_s"] = fit_ridge(pooled["pool_s"], tr["rate"], sg)
    for j, nk in enumerate(NUIS_KEYS):
        P[f"nuis_{nk}"] = fit_ridge(pooled["oct_z"], tr["nuis"][:, j], sg)
    return P


@torch.no_grad()
def score_test(model, loader, P, dev):
    per = {}; ridge_pred = {}; ridge_true = {}
    amp_pred = {f: [] for f in range(NF)}; amp_true = {f: [] for f in range(NF)}

    def add(k, v):
        per.setdefault(k, []).append(v)
    for b in loader:
        b = to_dev(b, dev); r = reprs(model, b); L = labels(b)
        add("ret_z", fam_auc(apply_logistic(P["ret_z"], r["z"]), L["spot2"], L["brain"]))
        if "ret_s" in P:
            add("ret_s", fam_auc(apply_logistic(P["ret_s"], r["s"]), L["spot2"], L["brain"]))
            add("fut", fam_auc(apply_logistic(P["fut"], r["zh"]), L["spot3"], L["brain"]))
        # copy comparator for future spots: binary score = present at t=2 (tie-correct closed form)
        s2, s3, br = L["spot2"], L["spot3"], L["brain"][:, None]
        n_p = (s3 & br).sum(2).double(); n_n = (~s3 & br).sum(2).double()
        tpr = (s2 & s3 & br).sum(2) / n_p.clamp_min(1); fpr = (s2 & ~s3 & br).sum(2) / n_n.clamp_min(1)
        add("fut_copy", torch.where((n_p > 0) & (n_n > 0), 0.5 * (tpr - fpr) + 0.5, torch.full_like(tpr, float("nan"))))
        for f in range(NF):
            if f"amp_z{f}" in P:
                pos = L["brain"] & L["spot2"][:, f]
                amp_pred[f].append(apply_ridge(P[f"amp_z{f}"], r["z"].transpose(1, 2)[pos]))
                amp_true[f].append(L["amp2"][:, f][pos].double())
        for k, src in (("new_z", "z"), ("new_s", "s"), ("new_zh", "zh")):
            if k in P:
                add(k, seq_auc(apply_logistic(P[k], r[src])[:, 0], L["new"], L["cand"]))
        add("new_geometry", seq_auc(-L["dist"], L["new"], L["cand"]))
        for k, src in (("rate_z", "pool_z"), ("rate_s", "pool_s"), ("rate_s_shuffled", "pool_s_sh")):
            pk = "rate_s" if k == "rate_s_shuffled" else k
            if pk in P and src in r:
                ridge_pred.setdefault(k, []).append(apply_ridge(P[pk], r[src])); ridge_true.setdefault(k, []).append(b["rate"].double())
        for j, nk in enumerate(NUIS_KEYS):
            ridge_pred.setdefault(f"nuis_{nk}", []).append(apply_ridge(P[f"nuis_{nk}"], r["oct_z"]))
            ridge_true.setdefault(f"nuis_{nk}", []).append(b["nuis"][:, 2, j].double())
    per = {k: torch.cat(v).cpu().numpy() for k, v in per.items()}
    for k in ("ret_z", "ret_s", "fut", "fut_copy"):          # split family matrices into the per-family keys
        if k in per:
            m = per.pop(k)
            for f in range(NF):
                per[f"{k}{f}"] = m[:, f]
    summary = {k: float(np.nanmean(v)) for k, v in per.items()}
    for k in ridge_pred:
        summary[k + "_r2"] = r2(torch.cat(ridge_pred[k]), torch.cat(ridge_true[k]))
    for f in range(NF):
        if amp_pred[f]:
            summary[f"amp_z{f}_r2"] = r2(torch.cat(amp_pred[f]), torch.cat(amp_true[f]))
    summary["nuis_mean_r2"] = float(np.mean([summary[f"nuis_{nk}_r2"] for nk in NUIS_KEYS]))
    for k, v in P.items():
        if "wd" in v:
            wd = v["wd"].cpu().numpy()
            if len(wd) == NF:
                for f in range(NF):
                    summary[f"sel_{k}{f}"] = float(wd[f])
            else:
                summary[f"sel_{k}"] = float(wd[0])
    return summary, per


def run_probes(model, probe_loader, test_loader, dev, seed=0):
    model.eval()
    gen = torch.Generator(device=dev); gen.manual_seed(seed)
    tr = collect_train(model, probe_loader, dev, gen)
    P = fit_all(tr, dev)
    summary, per = score_test(model, test_loader, P, dev)
    model.train()
    return summary, per
