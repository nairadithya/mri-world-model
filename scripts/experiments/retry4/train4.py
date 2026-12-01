"""Retry 4 training + probing for one grid cell (GPU host). Brief: docs/retry-4-jepa-retention/BRIEF.md, amendments 1-7.

Data come from the GPU generator (gen4gpu, amendment 3), prefetched on a side CUDA stream. Shared modules are compiled
in place (state_dict keys unchanged). Scalars are read back every 100 steps, never per step.

Example:
  python train4.py --arm J --N 2048 --rho 0.75 --nuis low --seed 0 --lr 1e-3 --out runs/
  python train4.py --arm J --smoke --out runs/smoke   # 2 steps, save/reload check, small probes
"""
from __future__ import annotations

import argparse
import json
import math
import queue
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import RandomSampler

import gen4gpu
import probe4
from model4 import WM, ema_momentum, eff_rank

PROBE_BATCH = 16


def steps_for(N):
    return int(round(2000 * math.sqrt(N / 128)))


class Prefetch:
    """Generates training batches on a side CUDA stream in a background thread (queue depth 3)."""

    def __init__(self, a, order, dev):
        self.q = queue.Queue(maxsize=3); self.stream = torch.cuda.Stream(dev)
        self.a, self.order, self.dev = a, order, dev
        self.err = None
        self.t = threading.Thread(target=self._run, daemon=True); self.t.start()

    def _run(self):
        try:
            with torch.cuda.stream(self.stream):
                for i in range(0, len(self.order), self.a.batch):
                    b = gen4gpu.make_batch("train", self.order[i: i + self.a.batch], self.a.rho, self.a.nuis, self.dev)
                    ev = torch.cuda.Event(); ev.record(self.stream)
                    self.q.put((b, ev))
        except Exception as e:                                    # surfaced in the main thread
            self.err = e
        self.q.put(None)

    def __iter__(self):
        while True:
            item = self.q.get()
            if item is None:
                if self.err is not None:
                    raise self.err
                return
            b, ev = item
            cur = torch.cuda.current_stream(self.dev)
            cur.wait_event(ev)
            for v in b.values():
                v.record_stream(cur)
            yield b


def build(arm, d, dev, compile_=True):
    model = WM(arm, d).to(dev)
    if compile_:
        for name in ("enc", "temporal", "pred", "dec", "tgt"):
            mod = getattr(model, name)
            if mod is not None:
                mod.compile()
    return model


@torch.no_grad()
def val_loss(model, a, dev):
    model.eval(); tot, n = 0.0, 0
    g = torch.Generator(device=dev); g.manual_seed(7)
    for b in gen4gpu.GPULoader("val", a.val_n, a.rho, a.nuis, a.batch, device=dev):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l, _ = model.loss(b, gen=g)
        tot += float(l) * b["x"].shape[0]; n += b["x"].shape[0]
    model.train()
    return tot / max(n, 1)


@torch.no_grad()
def diag(model, b):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z = model.encode(b["x"][:, 2:3])[:, 0].float()
    return {"eff_rank_z": eff_rank(z, mask=b["brain"][:, 2] > 0.5)}          # brain tokens (amendment 1 spec)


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
    ap.add_argument("--probe-n", type=int, default=1024)
    ap.add_argument("--test-n", type=int, default=2048)
    ap.add_argument("--val-n", type=int, default=256)
    ap.add_argument("--ckpts", type=int, default=8)
    ap.add_argument("--ckpt-probe-n", type=int, default=256)
    ap.add_argument("--ckpt-test-n", type=int, default=512)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.smoke:
        a.steps, a.ckpts, a.probe_n, a.test_n, a.val_n, a.ckpt_probe_n, a.ckpt_test_n = 2, 1, 32, 32, 16, 32, 32
    steps = a.steps or steps_for(a.N)
    tag = f"{a.arm}_N{a.N}_rho{a.rho}_{a.nuis}_s{a.seed}_d{a.d}_lr{a.lr:g}" + ("_smoke" if a.smoke else "")
    a.out.mkdir(parents=True, exist_ok=True)
    jpath = a.out / f"{tag}.json"
    if jpath.exists():
        raise SystemExit(f"{jpath} exists; refusing to overwrite")
    dev = torch.device("cuda")
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    torch._dynamo.config.cache_size_limit = 64
    torch._dynamo.config.automatic_dynamic_shapes = False
    model = build(a.arm, a.d, dev, compile_=not a.no_compile)
    ref = {arm: WM(arm, a.d).trainable_params() for arm in ("J", "Jreg", "R", "Rmae", "S")}
    params = model.trainable_params()
    assert max(ref.values()) / min(ref.values()) <= 1.05, ref
    opt = torch.optim.AdamW([p for n, p in model.named_parameters() if not n.startswith("tgt.")], lr=a.lr,
                            weight_decay=0.05, fused=True)
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(steps - warm, 1))))
    sg = torch.Generator(); sg.manual_seed(1000 + a.seed)
    order = list(RandomSampler(range(a.N), replacement=True, num_samples=steps * a.batch, generator=sg))
    gg = torch.Generator(device=dev); gg.manual_seed(a.seed)
    ck_at = sorted({int(round(steps * (i + 1) / a.ckpts)) for i in range(a.ckpts)})
    log = dict(config=vars(a) | {"out": str(a.out), "steps": steps, "tag": tag, "generator": "gen4gpu", "compiled": not a.no_compile},
               params=params, params_by_arm=ref, started_utc=datetime.now(timezone.utc).isoformat(), checkpoints=[], train=[])
    t0 = time.time(); acc = {}; nacc = 0; step = 0
    for b in Prefetch(a, order, dev):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, logs = model.loss(b, gen=gg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); step += 1
        if model.tgt is not None:
            model.ema_update(ema_momentum(step, steps))
        for k, v in {"loss": loss.detach(), "gnorm": gnorm, **logs}.items():
            acc[k] = acc.get(k, 0) + v.float()
        nacc += 1
        if step % 100 == 0 or step == steps:
            m = {k: float(v) / nacc for k, v in acc.items()}; acc = {}; nacc = 0
            log["train"].append({"step": step, "sec": round(time.time() - t0, 1), **m})
            print(json.dumps(log["train"][-1]), flush=True)
            if not math.isfinite(m["loss"]):
                log["error"] = f"non-finite loss by step {step}"; break
        if step in ck_at:
            final = step == steps
            pn, tn = (a.probe_n, a.test_n) if final else (a.ckpt_probe_n, a.ckpt_test_n)
            summ, per = probe4.run_probes(model, gen4gpu.GPULoader("probe", pn, a.rho, a.nuis, PROBE_BATCH, device=dev),
                                          gen4gpu.GPULoader("test", tn, a.rho, a.nuis, PROBE_BATCH, device=dev), dev, seed=a.seed)
            entry = {"step": step, "sec": round(time.time() - t0, 1), **diag(model, b), **summ}
            log["checkpoints"].append(entry)
            print(json.dumps({k: entry[k] for k in ("step", "sec", "eff_rank_z") if k in entry} |
                             {"ret_z_mean": float(np.nanmean([entry[f"ret_z{f}"] for f in range(12)])),
                              "new_zh": entry.get("new_zh"), "new_geometry": entry.get("new_geometry"),
                              "rate_s_r2": entry.get("rate_s_r2"), "nuis_mean_r2": entry.get("nuis_mean_r2")}), flush=True)
            if final:
                np.savez_compressed(a.out / f"{tag}_perseq.npz", **per)
    log["val_loss"] = val_loss(model, a, dev)
    ck = a.out / f"{tag}.pt"
    torch.save(model.state_dict(), ck)
    if a.smoke:
        sd = model.state_dict()
        m2 = WM(a.arm, a.d).to(dev); m2.load_state_dict(torch.load(ck, map_location=dev))
        log["reload_state_identical"] = bool(all(torch.equal(v, m2.state_dict()[k]) for k, v in sd.items()))
        m2.eval(); model.eval()
        b = gen4gpu.make_batch("test", [0, 1], a.rho, a.nuis, dev)
        r1, r2 = probe4.reprs(model, b), probe4.reprs(m2, b)
        log["reload_repr_max_abs_diff_compiled_vs_eager"] = float(max((r1[k] - r2[k]).abs().max() for k in r1))
        print("reload state identical:", log["reload_state_identical"], " compiled-vs-eager repr max diff:",
              log["reload_repr_max_abs_diff_compiled_vs_eager"], flush=True)
    log["finished_utc"] = datetime.now(timezone.utc).isoformat(); log["sec"] = round(time.time() - t0, 1)
    jpath.write_text(json.dumps(log, indent=1))
    print("wrote", jpath, flush=True)


if __name__ == "__main__":
    main()
