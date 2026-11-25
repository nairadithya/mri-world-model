"""Retry 4 grid driver (brief amendment 6). Runs on the GPU host, one train4.py run at a time.

1. Waits for the tuning queue (tune_gpu/done.txt).
2. Picks each arm's learning rate by lowest validation loss on the tuning cell; widens the grid by a half-decade
   when the pick is on an edge (at most two widenings per side), running the extra tuning runs itself.
3. Reuses the tuning run at the chosen rate as the matching core-grid cell.
4. Runs: core grid (seed-major), then variants, then the capacity sweep.

A finished run (result JSON present) is skipped, so the driver can be stopped and relaunched. `touch grid/STOP`
makes it finish the current run and exit. Failed runs are logged in grid/failures.txt and the queue continues.

  python run_grid4.py            # normal
  python run_grid4.py --dry-run  # print picks and the ordered job list, run nothing
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path.home() / "experiments/world-model-icwm/retry4"
TUNE, GRID = ROOT / "tune_gpu", ROOT / "grid"
NS = [128, 512, 2048, 8192, 32768]
VAR_NS = [512, 2048, 8192]
RHOS, NUISES, SEEDS = [0.25, 0.75], ["low", "high"], [0, 1, 2]
LADDER = [3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]          # declared grid is LADDER[2:5]; two widenings per side
TUNE_CELL = dict(N=2048, rho=0.75, nuis="low", seed=0, d=256)


def tag(arm, N, rho, nuis, seed, d, lr):
    return f"{arm}_N{N}_rho{rho}_{nuis}_s{seed}_d{d}_lr{lr:g}"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(msg):
    print(f"[{now()}] {msg}", flush=True)


def stop_requested():
    return (GRID / "STOP").exists()


def run(arm, N, rho, nuis, seed, d, lr, out, dry=False):
    """Returns True if the result exists afterwards."""
    t = tag(arm, N, rho, nuis, seed, d, lr)
    if (out / f"{t}.json").exists():
        return True
    if dry:
        print("  would run", t)
        return False
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-W", "ignore", str(HERE / "train4.py"), "--arm", arm, "--N", str(N), "--rho", str(rho),
           "--nuis", nuis, "--seed", str(seed), "--d", str(d), "--lr", f"{lr:g}", "--out", str(out)]
    log(f"start {t}")
    t0 = time.time()
    with open(out / f"{t}.log", "w") as fh:
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT)
    ok = (out / f"{t}.json").exists()
    log(f"{'done' if ok else 'FAILED'} {t} rc={rc} {time.time() - t0:.0f}s")
    if not ok:
        with open(GRID / "failures.txt", "a") as fh:
            fh.write(f"{now()}\t{t}\trc={rc}\n")
    return ok


def val_loss(arm, lr):
    p = TUNE / (tag(arm, **{k: TUNE_CELL[k] for k in ("N", "rho", "nuis", "seed", "d")}, lr=lr) + ".json")
    if not p.exists():
        return None
    v = json.loads(p.read_text()).get("val_loss")
    return v if v is not None and math.isfinite(v) else math.inf


def pick_lr(arm, dry=False):
    """Lowest validation loss; widen by one ladder step on an edge pick, at most two widenings per side."""
    tried = {lr: val_loss(arm, lr) for lr in LADDER}
    tried = {lr: v for lr, v in tried.items() if v is not None}
    if not tried:
        if dry:
            print(f"  {arm}: no tuning results yet")
            return LADDER[3], {}, False
        raise SystemExit(f"{arm}: no tuning results")
    while True:
        lrs = sorted(tried)
        best = min(lrs, key=lambda lr: tried[lr])
        i = LADDER.index(best)
        edge_lo, edge_hi = best == lrs[0], best == lrs[-1]
        nxt = None
        if edge_lo and i > 0:
            nxt = LADDER[i - 1]
        elif edge_hi and i < len(LADDER) - 1:
            nxt = LADDER[i + 1]
        if nxt is None or nxt in tried:
            return best, {f"{k:g}": v for k, v in sorted(tried.items())}, edge_lo or edge_hi
        if dry:
            print(f"  {arm}: pick {best:g} on edge; would run widening lr {nxt:g}")
            return best, {f"{k:g}": v for k, v in sorted(tried.items())}, True
        if stop_requested():
            raise SystemExit("STOP during LR widening")
        log(f"{arm}: pick {best:g} is on the edge of {[f'{x:g}' for x in lrs]}; widening to {nxt:g}")
        run(arm, lr=nxt, out=TUNE, **TUNE_CELL)
        v = val_loss(arm, nxt)
        tried[nxt] = math.inf if v is None else v


def jobs(lr):
    core = [("core", arm, N, rho, nuis, seed, 256) for seed in SEEDS for rho in RHOS for nuis in NUISES
            for N in NS for arm in ("J", "R", "S")]
    var = [("variant", arm, N, rho, nuis, seed, 256) for seed in SEEDS for rho in RHOS for nuis in NUISES
           for N in VAR_NS for arm in ("Jreg", "Rmae")]
    cap = [("capacity", arm, N, 0.75, "low", seed, d) for seed in SEEDS for d in (64, 1024) for N in NS for arm in ("J", "R")]
    return [(g, arm, N, rho, nuis, seed, d, lr[arm]) for g, arm, N, rho, nuis, seed, d in core + var + cap]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    GRID.mkdir(parents=True, exist_ok=True)
    if not a.dry_run:
        while not (TUNE / "done.txt").exists():
            if stop_requested():
                raise SystemExit("STOP while waiting for tuning")
            time.sleep(60)
        log("tuning queue finished")
    picks = {}
    for arm in ("J", "R", "S", "Jreg", "Rmae"):
        best, tried, flagged = pick_lr(arm, dry=a.dry_run)
        picks[arm] = dict(lr=best, val_loss_by_lr=tried, still_on_edge=flagged and not a.dry_run)
        print(f"{arm}: lr {best:g}  val_loss {tried}")
    lr = {arm: p["lr"] for arm, p in picks.items()}
    if not a.dry_run:
        (GRID / "lr_picks.json").write_text(json.dumps(dict(picked_utc=now(), picks=picks), indent=1))
        for arm in ("J", "R", "S"):                     # the tuning run at the chosen rate is the core cell
            t = tag(arm, lr=lr[arm], **TUNE_CELL)
            for ext in (".json", "_perseq.npz", ".pt", ".log"):
                src = TUNE / (t + ext) if ext != ".log" else TUNE / f"{arm}_{lr[arm]:g}.log"
                dst = GRID / (t + ext)
                if src.exists() and not dst.exists():
                    shutil.copy2(src, dst)
    todo = jobs(lr)
    counts = {g: sum(1 for j in todo if j[0] == g) for g in ("core", "variant", "capacity")}
    print("jobs:", counts, "total", len(todo), flush=True)
    for i, (g, arm, N, rho, nuis, seed, d, l) in enumerate(todo):
        if stop_requested():
            log(f"STOP file found; exiting before job {i + 1}/{len(todo)}")
            return
        if a.dry_run:
            if i < 8 or i in (179, 180, 251, 252) or i == len(todo) - 1:
                print(f"  {i + 1:3d} {g:8s} {tag(arm, N, rho, nuis, seed, d, l)}")
            continue
        run(arm, N, rho, nuis, seed, d, l, GRID)
    if not a.dry_run:
        (GRID / "done.txt").write_text(now() + "\n")
        log("grid finished")


if __name__ == "__main__":
    main()
