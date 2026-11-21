"""Retry 3 world-model training (GPU host): JEPA arm J and matched pixel arm X.

Both arms: trainable copy of OpenMind stage 4 applied to the cached frozen stage-3 output of the
current scan -> 1,200 tokens (10x12x10, 320 ch) -> FiLM-conditioned transformer predictor
(actions, log interval, cohort, actions-known) -> predicted next-scan stage-4 tokens.
  J: smooth-L1 to layer-normalized EMA-target stage-4 tokens of the next scan + variance term.
     Effective rank of predicted tokens is checked every 500 steps; collapse (< 10) stops the run.
  X: a conv decoder (no skips) maps predicted tokens to the next scan's 4-sequence 4 mm image;
     L1 inside the brain.
Same steps, batch, optimizer and schedule for both. Training uses LUMIERE pairs and MU pairs
outside the held-out fold; 10% of training patients (hash) are an inner validation set for
checkpoint selection by the arm's own loss. Writes predicted tokens for every MU pair (and for
held-out pairs with a cross-patient donor's actions). Brief: docs/retry-3-jepa-world-model/BRIEF.md.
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
D, HEADS, LAYERS = 256, 8, 4
GRID = (10, 12, 10)
VAR_WEIGHT = 1.0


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


class WorldModel(nn.Module):
    def __init__(self, stage4: nn.Module, arm: str):
        super().__init__()
        self.stage4, self.arm = stage4, arm
        n = int(np.prod(GRID))
        self.inp = nn.Linear(320, D); self.pos = nn.Parameter(torch.zeros(1, n, D))
        self.blocks = nn.ModuleList(FiLMBlock() for _ in range(LAYERS))
        self.out = nn.Linear(D, 320)
        if arm == "X":
            self.decoder = nn.Sequential(
                nn.ConvTranspose3d(320, 128, 2, 2), nn.InstanceNorm3d(128, affine=True), nn.LeakyReLU(0.01),
                nn.ConvTranspose3d(128, 64, 2, 2), nn.InstanceNorm3d(64, affine=True), nn.LeakyReLU(0.01),
                nn.ConvTranspose3d(64, 32, 2, 2), nn.InstanceNorm3d(32, affine=True), nn.LeakyReLU(0.01),
                nn.Conv3d(32, 4, 3, padding=1))  # 10x12x10 -> 80x96x80 (2 mm), pooled to 4 mm below

    def tokens(self, s3):
        return self.stage4(s3)  # B, 320, 10, 12, 10

    def predict(self, s3, c):
        t = self.tokens(s3).flatten(2).transpose(1, 2)  # B, N, 320
        h = self.inp(t) + self.pos
        for blk in self.blocks:
            h = blk(h, c)
        return self.out(h)  # B, N, 320

    def decode(self, pred):
        g = pred.transpose(1, 2).reshape(pred.shape[0], 320, *GRID)
        return F.avg_pool3d(self.decoder(g), 2)  # B, 4, 40, 48, 40


def effective_rank(z):
    z = z.reshape(-1, z.shape[-1]).float()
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


def key(p, i):
    return f"{p['cohort']}__{p['patient']}__{p['visits'][i]}"


def batch(pairs, s3, img4, device):
    cur = torch.stack([s3[key(p, 0)] for p in pairs]).to(device).float()
    nxt = torch.stack([s3[key(p, 1)] for p in pairs]).to(device).float()
    im = torch.stack([img4[key(p, 1)] for p in pairs]).to(device).float()
    c = torch.tensor([cond_vector(p) for p in pairs], device=device)
    return cur, nxt, im, c


def loss_fn(model, target, cur, nxt, im, c, arm):
    pred = model.predict(cur, c)
    if arm == "J":
        with torch.no_grad():
            tgt = F.layer_norm(target(nxt).flatten(2).transpose(1, 2), (320,))
        p = F.layer_norm(pred, (320,))
        std = torch.sqrt(pred.reshape(-1, 320).var(0) + 1e-4)
        return F.smooth_l1_loss(p, tgt) + VAR_WEIGHT * F.relu(1 - std).mean(), pred
    out = model.decode(pred)
    brain = (im.abs().sum(1, keepdim=True) > 0).float()
    return (torch.abs(out - im) * brain).sum() / (brain.sum() * 4 + 1), pred


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--arm", choices=("J", "X"), required=True)
    ap.add_argument("--fold", type=int, required=True, help="held-out MU fold (0-4); -1 = no MU held out")
    ap.add_argument("--pairs", default="pairs.json")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--ema", type=float, default=1.0, help="target momentum; 1.0 = frozen pretrained target (amendment 5)")
    ap.add_argument("--var-weight", type=float, default=1.0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    global VAR_WEIGHT
    VAR_WEIGHT = a.var_weight
    device = "cuda"
    pairs = json.loads((a.work / a.pairs).read_text())
    s3, img4 = load_cache(a.work / "cache", pairs)
    held = [p for p in pairs if p["cohort"] in ("mu", "syn") and fold_of(p["patient"]) == a.fold]  # scored cohorts
    train_all = [p for p in pairs if p not in held]
    val = [p for p in train_all if is_val(p["patient"])]
    train = [p for p in train_all if not is_val(p["patient"])]
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from prep_retry3 import build_encoder
    enc = build_encoder(a.ckpt)
    model = WorldModel(copy.deepcopy(enc.stages[4]), a.arm).to(device)
    target = copy.deepcopy(enc.stages[4]).to(device).eval() if a.arm == "J" else None
    if target is not None:
        for q in target.parameters():
            q.requires_grad_(False)
    del enc
    params = [{"params": model.stage4.parameters(), "lr": 1e-4},
              {"params": [q for n, q in model.named_parameters() if not n.startswith("stage4.")], "lr": 3e-4}]
    opt = torch.optim.AdamW(params, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * s / a.steps)))
    out = a.work / "runs" / f"{a.arm}_fold{a.fold}"; out.mkdir(parents=True, exist_ok=True)
    log, best, rng, t0 = [], float("inf"), np.random.default_rng(a.seed), time.time()
    for step in range(a.steps):
        model.train()
        b = [train[i] for i in rng.choice(len(train), a.batch, replace=False)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, pred = loss_fn(model, target, *batch(b, s3, img4, device), a.arm)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if target is not None and a.ema < 1.0:
            with torch.no_grad():
                for pt, po in zip(target.parameters(), model.stage4.parameters()):
                    pt.mul_(a.ema).add_(po.detach(), alpha=1 - a.ema)
        if step % 500 == 499 or step == a.steps - 1:
            model.eval(); vl = []; vp = pred.detach()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for i in range(0, len(val), a.batch):
                    l, vp = loss_fn(model, target, *batch(val[i:i + a.batch], s3, img4, device), a.arm)
                    vl.append(float(l) * len(val[i:i + a.batch]))
                er = effective_rank(vp)
            v = sum(vl) / max(1, len(val))
            log.append({"step": step + 1, "train_loss": float(loss), "val_loss": v, "eff_rank": er, "sec": time.time() - t0})
            print(json.dumps(log[-1]), flush=True)
            if a.arm == "J" and er < 10:
                (out / "COLLAPSED").write_text(json.dumps(log[-1])); raise SystemExit("representation collapse")
            if v < best:
                best = v; torch.save({"model": model.state_dict(), "step": step + 1}, out / "best.pt")
    model.load_state_dict(torch.load(out / "best.pt", map_location=device)["model"]); model.eval()
    mu = [p for p in pairs if p["cohort"] in ("mu", "syn")]  # every scored-cohort pair
    donors = {}
    if held:
        order = sorted(range(len(held)), key=lambda i: (held[i]["patient"], i))
        shift = max(sum(1 for p in held if p["patient"] == q) for q in {p["patient"] for p in held})
        for j, i in enumerate(order):
            donors[i] = held[order[(j + shift) % len(order)]]
    preds, pred_donor = {}, {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for p in mu:
            cur = s3[key(p, 0)][None].to(device).float()
            pk = f"{p['patient']}|{p['visits'][0]}|{p['visits'][1]}"
            preds[pk] = model.predict(cur, torch.tensor([cond_vector(p)], device=device))[0].float().cpu().numpy().astype(np.float16)
        for i, p in enumerate(held):
            if donors.get(i, p)["patient"] == p["patient"]:
                continue
            cur = s3[key(p, 0)][None].to(device).float()
            c = torch.tensor([cond_vector(p, donors[i]["actions"])], device=device)
            pred_donor[f"{p['patient']}|{p['visits'][0]}|{p['visits'][1]}"] = model.predict(cur, c)[0].float().cpu().numpy().astype(np.float16)
    np.savez_compressed(out / "predicted_tokens.npz", keys=np.array(list(preds)), tokens=np.stack(list(preds.values())),
                        donor_keys=np.array(list(pred_donor)), donor_tokens=np.stack(list(pred_donor.values())) if pred_donor else np.zeros((0,)))
    (out / "log.json").write_text(json.dumps({"arm": a.arm, "fold": a.fold, "train_pairs": len(train), "val_pairs": len(val),
                                              "held_pairs": len(held), "best_val": best, "log": log}, indent=1))
    print("done", a.arm, a.fold, "best_val", best)


if __name__ == "__main__":
    main()
