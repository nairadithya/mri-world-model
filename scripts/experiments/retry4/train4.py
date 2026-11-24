"""Retry 4 training + probing for one grid cell (GPU host). Brief: docs/retry-4-jepa-retention/BRIEF.md, amendment 1.

Example:
  python train4.py --arm J --N 2048 --rho 0.75 --nuis low --seed 0 --lr 1e-3 --out runs/
  python train4.py --arm J --smoke --out runs/smoke   # 2 steps, save/reload identity check, small probes
"""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler

import gen4
import probe4
from model4 import WM, ema_momentum, eff_rank


class SeqDS(Dataset):
    def __init__(self, split, n, rho, nuis):
        self.split, self.n, self.rho, self.nuis = split, n, rho, nuis

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        d = gen4.make_sequence(self.split, i, self.rho, self.nuis)
        d.pop("direction"); d.pop("rho_real")
        return d


def steps_for(N):
    return int(round(2000 * math.sqrt(N / 128)))


def loader(split, n, a, workers, shuffle_gen=None, num_samples=None):
    ds = SeqDS(split, n, a.rho, a.nuis)
    kw = dict(batch_size=a.batch, num_workers=workers, pin_memory=True, persistent_workers=False)
    if workers:
        kw["prefetch_factor"] = 4
    if num_samples is not None:
        return DataLoader(ds, sampler=RandomSampler(ds, replacement=True, num_samples=num_samples, generator=shuffle_gen), drop_last=True, **kw)
    return DataLoader(ds, shuffle=False, **kw)


@torch.no_grad()
def val_loss(model, dl, dev):
    model.eval(); tot, n = 0.0, 0
    g = torch.Generator(device=dev); g.manual_seed(7)
    for b in dl:
        b = probe4.to_dev(b, dev); b["x"] = b["x"].float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l, _ = model.loss(b, gen=g)
        tot += float(l) * b["x"].shape[0]; n += b["x"].shape[0]
    model.train()
    return tot / max(n, 1)


@torch.no_grad()
def diag(model, b, dev):
    x = b["x"].float()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z = model.encode(x[:, 2:3])[:, 0].float()
    return {"eff_rank_z": eff_rank(z)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True, choices=("J", "Jreg", "R", "Rmae", "S"))
    ap.add_argument("--N", type=int, default=2048)
    ap.add_argument("--rho", type=float, default=0.75)
    ap.add_argument("--nuis", default="low", choices=("low", "high"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steps", type=int, default=0, help="0 = declared schedule")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--probe-n", type=int, default=1024)
    ap.add_argument("--test-n", type=int, default=2048)
    ap.add_argument("--val-n", type=int, default=256)
    ap.add_argument("--ckpts", type=int, default=8)
    ap.add_argument("--ckpt-probe-n", type=int, default=256)
    ap.add_argument("--ckpt-test-n", type=int, default=512)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.smoke:
        a.steps, a.ckpts, a.probe_n, a.test_n, a.val_n, a.ckpt_probe_n, a.ckpt_test_n = 2, 1, 16, 16, 8, 16, 16
    steps = a.steps or steps_for(a.N)
    tag = f"{a.arm}_N{a.N}_rho{a.rho}_{a.nuis}_s{a.seed}_d{a.d}_lr{a.lr:g}" + ("_smoke" if a.smoke else "")
    a.out.mkdir(parents=True, exist_ok=True)
    jpath = a.out / f"{tag}.json"
    if jpath.exists():
        raise SystemExit(f"{jpath} exists; refusing to overwrite")
    dev = torch.device("cuda")
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    model = WM(a.arm, a.d).to(dev)
    ref = {arm: WM(arm, a.d).trainable_params() for arm in ("J", "Jreg", "R", "Rmae", "S")}
    params = model.trainable_params()
    assert max(ref.values()) / min(ref.values()) <= 1.05, ref
    opt = torch.optim.AdamW([p for n, p in model.named_parameters() if not n.startswith("tgt.")], lr=a.lr, weight_decay=0.05)
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(steps - warm, 1))))
    sg = torch.Generator(); sg.manual_seed(1000 + a.seed)
    tl = loader("train", a.N, a, a.workers, shuffle_gen=sg, num_samples=steps * a.batch)
    gg = torch.Generator(device=dev); gg.manual_seed(a.seed)
    ck_at = sorted({int(round(steps * (i + 1) / a.ckpts)) for i in range(a.ckpts)})
    log = dict(config=vars(a) | {"out": str(a.out), "steps": steps, "tag": tag}, params=params, params_by_arm=ref,
               started_utc=datetime.now(timezone.utc).isoformat(), checkpoints=[], train=[])
    t0 = time.time(); recent = []; step = 0
    for b in tl:
        b = probe4.to_dev(b, dev); b["x"] = b["x"].float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, logs = model.loss(b, gen=gg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step(); sched.step(); step += 1
        if model.tgt is not None:
            model.ema_update(ema_momentum(step, steps))
        if not math.isfinite(float(loss)):
            log["error"] = f"non-finite loss at step {step}"; break
        recent.append({"loss": float(loss), "gnorm": gnorm, **logs})
        if step % 100 == 0 or step == steps:
            m = {k: float(np.mean([r[k] for r in recent if k in r])) for k in recent[-1]}
            log["train"].append({"step": step, "sec": round(time.time() - t0, 1), **m}); recent = []
            print(json.dumps(log["train"][-1]), flush=True)
        if step in ck_at:
            final = step == steps
            pn, tn = (a.probe_n, a.test_n) if final else (a.ckpt_probe_n, a.ckpt_test_n)
            pw = min(a.workers, 16)
            summ, per = probe4.run_probes(model, loader("probe", pn, a, pw), loader("test", tn, a, pw), dev, seed=a.seed)
            entry = {"step": step, "sec": round(time.time() - t0, 1), **diag(model, b, dev), **summ}
            log["checkpoints"].append(entry)
            print(json.dumps({k: entry[k] for k in ("step", "sec", "eff_rank_z") if k in entry} |
                             {"ret_z_mean": float(np.nanmean([entry[f"ret_z{f}"] for f in range(12)])),
                              "new_zh": entry.get("new_zh"), "new_geometry": entry.get("new_geometry"),
                              "rate_s_r2": entry.get("rate_s_r2"), "nuis_mean_r2": entry.get("nuis_mean_r2")}), flush=True)
            if final:
                np.savez_compressed(a.out / f"{tag}_perseq.npz", **per)
    log["val_loss"] = val_loss(model, loader("val", a.val_n, a, min(a.workers, 16)), dev)
    ck = a.out / f"{tag}.pt"
    torch.save(model.state_dict(), ck)
    if a.smoke:
        m2 = WM(a.arm, a.d).to(dev); m2.load_state_dict(torch.load(ck, map_location=dev)); m2.eval(); model.eval()
        b = next(iter(loader("test", 2, a, 0)))
        b = probe4.to_dev(b, dev)
        r1, r2 = probe4.reprs(model, b), probe4.reprs(m2, b)
        log["reload_max_abs_diff"] = float(max((r1[k] - r2[k]).abs().max() for k in r1))
        log["reload_identical"] = log["reload_max_abs_diff"] <= 1e-3
        print("reload identical:", log["reload_identical"], log["reload_max_abs_diff"], flush=True)
    log["finished_utc"] = datetime.now(timezone.utc).isoformat(); log["sec"] = round(time.time() - t0, 1)
    jpath.write_text(json.dumps(log, indent=1))
    print("wrote", jpath, flush=True)


if __name__ == "__main__":
    main()
