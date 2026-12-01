"""Amendment 3 validation: GPU generator (gen4gpu) against the CPU reference (gen4), same distributions.

64 validation sequences per generator and setting (rho x nuisance). Pass rule per statistic:
|mean_gpu - mean_cpu| <= max(0.10 * |mean_cpu|, 2 * sqrt(se_cpu^2 + se_gpu^2)). Writes an aggregate JSON.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

import gen4
import gen4gpu
from probe4 import CAND_DIST, seq_auc

N = 64


def seq_stats(d):
    """d: one sequence as numpy arrays (x [V,2,S,S,S], lesion/brain/dist [V,4096], spot [V,12,4096], rho_real [3,2])."""
    o = {}
    les = d["lesion"].astype(np.float32); brain = d["brain"].astype(np.float32)
    o["lesion_blocks_per_visit"] = float((les >= 0.25).sum(1).mean())
    x3 = d["x"][3].astype(np.float32).reshape(2, 16, 4, 16, 4, 16, 4).mean((2, 4, 6)).reshape(2, -1)
    lb = les[3] >= 0.5; bg = (brain[3] >= 0.9) & (les[3] < 0.02)
    for c, name in ((0, "T2"), (1, "FLAIR")):
        o[f"contrast_{name}"] = float(x3[c][lb].mean() - x3[c][bg].mean()) if lb.any() else np.nan
    rr = d["rho_real"].sum(0)
    o["predictable_share"] = float(rr[0] / rr.sum()) if rr.sum() > 0 else np.nan
    cand = (brain[2] > 0.5) & (les[2] < 0.02) & (d["dist"][2].astype(np.float32) <= CAND_DIST)
    pos = d["lesion_next"][2].astype(np.float32) >= 0.25          # amendment 7: growth in visit 2's frame
    o["candidates"] = float(cand.sum()); o["positives"] = float((cand & pos).sum())
    o["geometry_auroc"] = float(seq_auc(torch.tensor(-d["dist"][2].astype(np.float32))[None], torch.tensor(pos)[None],
                                             torch.tensor(cand)[None])[0])
    for f in range(12):
        o[f"spot_blocks_fam{f}"] = float(d["spot"][2][f].sum())
    xb = d["x"][2].astype(np.float32)[:, (d["x"][2][0] != 0)]
    for q in (1, 50, 99):
        o[f"intensity_p{q}"] = float(np.percentile(xb, q))
    return o


def cpu_one(args):
    i, rho, nuis = args
    return seq_stats(gen4.make_sequence("val", i, rho, nuis))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--start", type=int, default=0, help="first validation index (diagnostic runs use fresh indices)")
    ap.add_argument("--n", type=int, default=N)
    a = ap.parse_args()
    res = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "amendment": 3, "n_per_setting": a.n, "start": a.start, "settings": {}}
    all_pass = True
    with Pool(24) as pool:
        for rho in (0.25, 0.75):
            for nuis in ("low", "high"):
                cpu = pool.map(cpu_one, [(i, rho, nuis) for i in range(a.start, a.start + a.n)])
                gpu = []
                for s in range(a.start, a.start + a.n, 8):
                    b = gen4gpu.make_batch("val", list(range(s, min(s + 8, a.start + a.n))), rho, nuis, diag=True)
                    b = {k: v.cpu().numpy() for k, v in b.items()}
                    gpu += [seq_stats({k: v[i] for k, v in b.items()}) for i in range(len(b["x"]))]
                rows = {}
                for k in cpu[0]:
                    c = np.array([r[k] for r in cpu], float); g = np.array([r[k] for r in gpu], float)
                    c, g = c[np.isfinite(c)], g[np.isfinite(g)]
                    mc, mg = c.mean(), g.mean()
                    se = np.sqrt(c.var(ddof=1) / len(c) + g.var(ddof=1) / len(g))
                    tol = max(0.10 * abs(mc), 2 * se)
                    ok = bool(abs(mg - mc) <= tol)
                    all_pass &= ok
                    rows[k] = dict(cpu=round(mc, 4), gpu=round(mg, 4), diff=round(mg - mc, 4), tol=round(tol, 4), passed=ok)
                res["settings"][f"rho{rho}_{nuis}"] = rows
                print(f"rho {rho} {nuis}: {sum(r['passed'] for r in rows.values())}/{len(rows)} pass", flush=True)
                for k, r in rows.items():
                    if not r["passed"]:
                        print("   FAIL", k, r, flush=True)
    res["all_pass"] = all_pass
    a.out.write_text(json.dumps(res, indent=1))
    print("all pass:", all_pass)


if __name__ == "__main__":
    main()
