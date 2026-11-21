"""Retry 3 world-model training (GPU host): JEPA arm J and matched pixel arm X (amendments 5-6).

Both arms: the current scan's cached frozen OpenMind stage-3 tokens (256 ch, 20x24x20, 8 mm) ->
U-shaped FiLM-conditioned predictor (actions, log interval, cohort, actions-known) -> predicted
next-scan stage-3 tokens (current tokens plus a zero-initialized learned change).
  J: smooth-L1 to the layer-normalized frozen next-scan tokens + variance term; effective rank is
     checked every 500 steps and collapse (< 10) stops the run.
  X: a conv decoder (no skips) maps predicted tokens to the next scan's 4-sequence 4 mm image;
     L1 inside the brain.
Same steps, batch, optimizer and schedule for both. Training uses LUMIERE pairs and scored-cohort
pairs outside the held-out fold; 10% of training patients (hash) select the checkpoint by the arm's
own loss. Writes predicted tokens for every scored-cohort pair (and for held-out pairs under a
cross-patient donor's actions). Brief: docs/retry-3-jepa-world-model/BRIEF.md.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ACTIONS = ("rt_frac", "rt_recent", "tmz_frac", "bev_frac", "other_systemic_frac", "ttf_frac",
           "local_procedure", "new_treatment", "log_days_since_rt_end")
COND_DIM = len(ACTIONS) + 4  # actions, log interval, cohort is MU, actions known, bias
D, HEADS, LAYERS = 192, 8, 4
TOK = 256                 # frozen stage-3 channels (amendment 6)
GRID = (20, 24, 20)       # 8 mm tokens, aligned with endpoint blocks
LOW = (10, 12, 10)        # transformer grid after 2x downsampling
VAR_WEIGHT = 1.0
CONTRASTIVE = False
DELTA = False


def fold_of(pid, k=5):
    return int(hashlib.sha256(f"retry1:{pid}".encode()).hexdigest(), 16) % k


def is_val(pid):
    return int(hashlib.sha256(f"retry3-val:{pid}".encode()).hexdigest(), 16) % 10 == 0


def cond_vector(pair, actions_override=None):
    acts = actions_override if actions_override is not None else pair.get("actions")
    known = acts is not None
    a = [float(acts[k]) for k in ACTIONS] if known else [0.0] * len(ACTIONS)
    return a + [math.log1p(pair["horizon"]) / 6.0, float(pair["cohort"] == "mu"), float(known), 1.0]


class FiLMBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.TransformerEncoderLayer(D, HEADS, 4 * D, dropout=0.1, batch_first=True, norm_first=True)
        self.film = nn.Linear(COND_DIM, 2 * D)
        nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)

    def forward(self, x, c):
        g, b = self.film(c).unsqueeze(1).chunk(2, dim=-1)
        return self.layer(x * (1 + g) + b)


class FiLMConv(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv3d(ch, ch, 3, padding=1); self.norm = nn.InstanceNorm3d(ch, affine=True)
        self.film = nn.Linear(COND_DIM, 2 * ch)
        nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)

    def forward(self, x, c):
        g, b = self.film(c)[:, :, None, None, None].chunk(2, dim=1)
        return x + F.leaky_relu(self.norm(self.conv(x)) * (1 + g) + b, 0.01)


class WorldModel(nn.Module):
    """Predicts next-scan frozen stage-3 tokens as current tokens plus a learned change."""

    def __init__(self, arm: str):
        super().__init__()
        self.arm = arm
        self.inp = nn.Conv3d(TOK, D, 1)
        self.local_in = nn.ModuleList(FiLMConv(D) for _ in range(2))
        self.down = nn.Conv3d(D, D, 2, stride=2)
        self.pos = nn.Parameter(torch.zeros(1, int(np.prod(LOW)), D))
        self.blocks = nn.ModuleList(FiLMBlock() for _ in range(LAYERS))
        self.up = nn.ConvTranspose3d(D, D, 2, stride=2)
        self.fuse = nn.Conv3d(2 * D, D, 1)
        self.local_out = nn.ModuleList(FiLMConv(D) for _ in range(2))
        self.out = nn.Conv3d(D, TOK, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)  # starts at persistence
        if arm == "X":
            self.decoder = nn.Sequential(
                nn.ConvTranspose3d(TOK, 64, 2, 2), nn.InstanceNorm3d(64, affine=True), nn.LeakyReLU(0.01),
                nn.Conv3d(64, 32, 3, padding=1), nn.InstanceNorm3d(32, affine=True), nn.LeakyReLU(0.01),
                nn.Conv3d(32, 4, 3, padding=1))  # 20x24x20 -> 40x48x40 (4 mm), no skips

    def predict(self, s3, c):
        if DELTA:  # amendment 12: work in layer-normalized token space; P = LN(current) + predicted change
            B = s3.shape[0]
            cn = F.layer_norm(s3.flatten(2).transpose(1, 2), (TOK,))
            s3 = cn.transpose(1, 2).reshape(B, TOK, *GRID)
        h = self.inp(s3)
        for blk in self.local_in:
            h = blk(h, c)
        low = self.down(h)
        t = low.flatten(2).transpose(1, 2) + self.pos
        for blk in self.blocks:
            t = blk(t, c)
        low = t.transpose(1, 2).reshape(t.shape[0], D, *LOW)
        h = self.fuse(torch.cat([h, self.up(low)], 1))
        for blk in self.local_out:
            h = blk(h, c)
        out = s3 + self.out(h)
        return out.flatten(2).transpose(1, 2)  # B, N, 256

    def decode(self, pred):
        return self.decoder(pred.transpose(1, 2).reshape(pred.shape[0], TOK, *GRID))


def effective_rank(z):
    z = F.layer_norm(z.reshape(-1, z.shape[-1]).float(), (z.shape[-1],))  # amendment 7
    s = torch.linalg.svdvals(z - z.mean(0))
    p = s / s.sum()
    return float(torch.exp(-(p * torch.log(p + 1e-12)).sum()))


def load_cache(cache: Path, pairs):
    keys = sorted({f"{p['cohort']}__{p['patient']}__{v}" for p in pairs for v in p["visits"]})
    s3, img4 = {}, {}
    for k in keys:
        d = np.load(cache / f"{k}.npz")
        s3[k] = torch.from_numpy(d["s3"]); img4[k] = torch.from_numpy(d["img4"])
    return s3, img4


class Encoder(nn.Module):
    """OpenMind stem + stages 0-3 (amendment 8: fine-tuned end to end, checkpointed)."""

    def __init__(self, ckpt: Path):
        super().__init__()
        import sys
        sys.path.insert(0, str(Path(__file__).parent))
        from prep_retry3 import build_encoder
        enc = build_encoder(ckpt)
        self.stem, self.stages = enc.stem, nn.ModuleList(enc.stages[k] for k in range(4))

    def forward(self, x):
        from torch.utils.checkpoint import checkpoint
        h = checkpoint(self.stem, x, use_reentrant=False) if self.training else self.stem(x)
        for st in self.stages:
            h = checkpoint(st, h, use_reentrant=False) if self.training else st(h)
        return h


def load_x(cache: Path, k: str):
    return torch.from_numpy(np.load(cache / f"{k}.x.npy").astype(np.float32))


def key(p, i):
    return f"{p['cohort']}__{p['patient']}__{p['visits'][i]}"


def batch(pairs, s3, img4, device, enc=None, cache=None):
    if enc is not None:  # amendment 8: current tokens from the fine-tuned encoder
        cur = enc(torch.stack([load_x(cache, key(p, 0)) for p in pairs]).to(device))
    else:
        cur = torch.stack([s3[key(p, 0)] for p in pairs]).to(device).float()
    nxt = torch.stack([s3[key(p, 1)] for p in pairs]).to(device).float()
    im = torch.stack([img4[key(p, 1)] for p in pairs]).to(device).float()
    imc = torch.stack([img4[key(p, 0)] for p in pairs]).to(device).float()
    c = torch.tensor([cond_vector(p) for p in pairs], device=device)
    return cur, nxt, im, c, imc


def copy_contrastive(d_next, d_copy):
    """Amendment 11: InfoNCE over {true next (diagonal), other pairs' next, own current copy}.

    d_next: (B, B) distances from prediction i to next scan j; d_copy: (B,) to own current scan.
    Temperature = detached mean |copy - positive| gap, so the positive-vs-copy contrast stays informative.
    """
    pos = torch.diagonal(d_next)
    tau = (d_copy - pos).abs().mean().detach().clamp_min(1e-6)
    logits = -torch.cat([d_next, d_copy[:, None]], 1) / tau
    return F.cross_entropy(logits, torch.arange(len(pos), device=logits.device))


def delta_loss(pred, cur, nxt):
    """Amendment 12: change-weighted regression on the normalized change (convex, no copy optimum)."""
    cn = F.layer_norm(cur.flatten(2).transpose(1, 2).float(), (TOK,))
    nn_ = F.layer_norm(nxt.flatten(2).transpose(1, 2).float(), (TOK,))
    d_true, d_hat = nn_ - cn, pred.float() - cn
    err = ((d_hat - d_true) ** 2).sum(-1) / TOK                      # B, N
    w = (d_true ** 2).sum(-1); w = (w / (w.sum(1, keepdim=True) + 1e-8)).detach()
    return 0.5 * err.mean() + 0.5 * (w * err).sum(1).mean()


def loss_fn(model, target, cur, nxt, im, c, arm, imc=None):
    pred = model.predict(cur, c)
    if arm == "J" and DELTA:
        return delta_loss(pred, cur, nxt), pred
    if arm == "J":  # frozen target: layer-normalized next-scan stage-3 tokens (amendments 5-6)
        tgt = F.layer_norm(nxt.flatten(2).transpose(1, 2), (TOK,))
        p = F.layer_norm(pred, (TOK,))
        if CONTRASTIVE:
            P, Tn = p.float(), tgt.float()
            Tc = F.layer_norm(cur.flatten(2).transpose(1, 2), (TOK,)).float()
            sq = (P ** 2).sum((1, 2))[:, None] + (Tn ** 2).sum((1, 2))[None] - 2 * torch.einsum("itc,jtc->ij", P, Tn)
            diag = ((P - Tn) ** 2).sum((1, 2))  # exact diagonal (avoids cancellation)
            d_next = sq - torch.diag(torch.diagonal(sq)) + torch.diag(diag)
            d_copy = ((P - Tc) ** 2).sum((1, 2))
            return copy_contrastive(d_next, d_copy) + 0.1 * F.smooth_l1_loss(p, tgt), pred
        std = torch.sqrt(p.reshape(-1, TOK).var(0) + 1e-4)  # amendment 7: on normalized predictions
        return F.smooth_l1_loss(p, tgt) + VAR_WEIGHT * F.relu(1 - std).mean(), pred
    out = model.decode(pred)
    brain = (im.abs().sum(1, keepdim=True) > 0).float()
    l1 = (torch.abs(out - im) * brain).sum() / (brain.sum() * 4 + 1)
    if CONTRASTIVE:
        o, b = out.float(), brain.float()
        d_next = (torch.abs(o[:, None] - im[None].float()) * b[:, None]).sum((2, 3, 4, 5))
        d_copy = (torch.abs(o - imc.float()) * b).sum((1, 2, 3, 4))
        return copy_contrastive(d_next, d_copy) + 0.1 * l1, pred
    return l1, pred


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--arm", choices=("J", "X"), required=True)
    ap.add_argument("--fold", type=int, required=True, help="held-out MU fold (0-4); -1 = no MU held out")
    ap.add_argument("--pairs", default="pairs.json")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--var-weight", type=float, default=1.0)
    ap.add_argument("--finetune", action="store_true", help="amendment 8: fine-tune encoder stem + stages 0-3")
    ap.add_argument("--ckpt", type=Path, help="OpenMind checkpoint (required with --finetune)")
    ap.add_argument("--micro", type=int, default=2, help="micro-batch for gradient accumulation")
    ap.add_argument("--contrastive", action="store_true", help="amendment 11: copy-contrastive objective")
    ap.add_argument("--delta", action="store_true", help="amendment 12: change-weighted delta objective (J2)")
    ap.add_argument("--exclude-folds", default="", help="extra scored-cohort folds to hold out (cross-fitting)")
    ap.add_argument("--tag", default="", help="run directory name override")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    global VAR_WEIGHT, CONTRASTIVE, DELTA
    VAR_WEIGHT = a.var_weight
    CONTRASTIVE = a.contrastive
    DELTA = a.delta
    device = "cuda"
    pairs = json.loads((a.work / a.pairs).read_text())
    s3, img4 = load_cache(a.work / "cache", pairs)
    excl = {a.fold} | {int(x) for x in a.exclude_folds.split(",") if x}
    held = [p for p in pairs if p["cohort"] in ("mu", "syn") and fold_of(p["patient"]) in excl]  # scored cohorts
    scored_held = [p for p in held if fold_of(p["patient"]) == a.fold]
    train_all = [p for p in pairs if p not in held]
    val = [p for p in train_all if is_val(p["patient"])]
    train = [p for p in train_all if not is_val(p["patient"])]
    model = WorldModel(a.arm).to(device)
    target = None
    enc = Encoder(a.ckpt).to(device) if a.finetune else None
    cache = a.work / "cache"
    groups = [{"params": model.parameters(), "lr": 3e-4}]
    if enc is not None:
        groups.append({"params": enc.parameters(), "lr": 2e-5})
    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * s / a.steps)))
    out = a.work / "runs" / (a.tag or f"{a.arm}_fold{a.fold}"); out.mkdir(parents=True, exist_ok=True)
    log, best, rng, t0 = [], float("inf"), np.random.default_rng(a.seed), time.time()
    for step in range(a.steps):
        model.train()
        if enc is not None:
            enc.train()
        b = [train[i] for i in rng.choice(len(train), a.batch, replace=False)]
        opt.zero_grad(set_to_none=True)
        micro = a.micro if enc is not None else a.batch
        for j in range(0, a.batch, micro):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                cu, nx, im_, cc, ic = batch(b[j:j + micro], s3, img4, device, enc, cache)
                loss, pred = loss_fn(model, target, cu, nx, im_, cc, a.arm, ic)
            (loss * len(b[j:j + micro]) / a.batch).backward()
        params = list(model.parameters()) + (list(enc.parameters()) if enc is not None else [])
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
        if step % 500 == 499 or step == a.steps - 1:
            model.eval(); vl = []; vp = pred.detach()
            if enc is not None:
                enc.eval()
            vb = a.micro if enc is not None else a.batch
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for i in range(0, len(val), vb):
                    cu, nx, im_, cc, ic = batch(val[i:i + vb], s3, img4, device, enc, cache)
                    l, vp = loss_fn(model, target, cu, nx, im_, cc, a.arm, ic)
                    vl.append(float(l) * len(val[i:i + vb]))
                er = effective_rank(vp)
            v = sum(vl) / max(1, len(val))
            log.append({"step": step + 1, "train_loss": float(loss), "val_loss": v, "eff_rank": er, "sec": time.time() - t0})
            print(json.dumps(log[-1]), flush=True)
            if a.arm == "J" and er < 10:
                (out / "COLLAPSED").write_text(json.dumps(log[-1])); raise SystemExit("representation collapse")
            if v < best:
                best = v; torch.save({"model": model.state_dict(), "encoder": enc.state_dict() if enc is not None else None,
                                      "step": step + 1}, out / "best.pt")
    ck = torch.load(out / "best.pt", map_location=device)
    model.load_state_dict(ck["model"]); model.eval()
    if enc is not None:
        enc.load_state_dict(ck["encoder"]); enc.eval()

    def current(p):
        if enc is not None:
            return enc(load_x(cache, key(p, 0))[None].to(device))
        return s3[key(p, 0)][None].to(device).float()
    mu = [p for p in pairs if p["cohort"] in ("mu", "syn")]  # every scored-cohort pair
    donors = {}
    if scored_held:
        order = sorted(range(len(scored_held)), key=lambda i: (scored_held[i]["patient"], i))
        shift = max(sum(1 for p in scored_held if p["patient"] == q) for q in {p["patient"] for p in scored_held})
        for j, i in enumerate(order):
            donors[i] = scored_held[order[(j + shift) % len(order)]]
    preds, pred_donor, cur_ft = {}, {}, {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for p in mu:
            cur = current(p)
            pk = f"{p['patient']}|{p['visits'][0]}|{p['visits'][1]}"
            pp = model.predict(cur, torch.tensor([cond_vector(p)], device=device))[0].float()
            preds[pk] = (pp if DELTA else F.layer_norm(pp, (TOK,))).cpu().numpy().astype(np.float16)
            if enc is not None:  # C_ft: fine-tuned current tokens, no dynamics (amendment 8)
                cur_ft[pk] = F.layer_norm(cur[0].flatten(1).T.float(), (TOK,)).cpu().numpy().astype(np.float16)
        for i, p in enumerate(scored_held):
            if donors.get(i, p)["patient"] == p["patient"]:
                continue
            cur = current(p)
            c = torch.tensor([cond_vector(p, donors[i]["actions"])], device=device)
            pp = model.predict(cur, c)[0].float()
            pred_donor[f"{p['patient']}|{p['visits'][0]}|{p['visits'][1]}"] = (pp if DELTA else F.layer_norm(pp, (TOK,))).cpu().numpy().astype(np.float16)
    np.savez_compressed(out / "predicted_tokens.npz", keys=np.array(list(preds)), tokens=np.stack(list(preds.values())),
                        donor_keys=np.array(list(pred_donor)), donor_tokens=np.stack(list(pred_donor.values())) if pred_donor else np.zeros((0,)))
    if cur_ft:
        np.savez_compressed(out / "current_ft_tokens.npz", keys=np.array(list(cur_ft)), tokens=np.stack(list(cur_ft.values())))
    (out / "log.json").write_text(json.dumps({"arm": a.arm, "fold": a.fold, "train_pairs": len(train), "val_pairs": len(val),
                                              "held_pairs": len(held), "scored_held_pairs": len(scored_held), "best_val": best, "log": log}, indent=1))
    print("done", a.arm, a.fold, "best_val", best)


if __name__ == "__main__":
    main()
