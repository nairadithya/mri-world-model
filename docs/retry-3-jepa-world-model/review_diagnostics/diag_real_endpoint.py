"""Review diagnostic (exploratory, aggregates only): what the real MU 'new abnormality' endpoint measures.
Run from repo/scripts/experiments/retry3 on the GPU host (CPU only). Development pairs only."""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
import score_retry3 as S

W = Path(sys.argv[1])
pairs = [p for p in json.loads((W / "pairs.json").read_text()) if p["cohort"] == "mu"]
recs = S.assemble(W, pairs, None, "whole", "new")
for r in recs:
    p = r["pair"]
    n = np.load(W / "cache" / f"mu__{p['patient']}__{p['visits'][1]}.npz")["blocks_whole"].astype(np.float32)
    r["nxt"] = n.reshape(-1)[r["cand"]]
out = {"pairs": len(recs)}

dist = np.concatenate([r["G"][:, 0] for r in recs]); cur = np.concatenate([r["G"][:, 2] for r in recs])
nxt = np.concatenate([r["nxt"] for r in recs]); y = np.concatenate([r["label"] for r in recs])
tab = lambda m: {"n": int(m.sum()), "pos_rate": float(y[m].mean()) if m.any() else None, "share_of_pos": float(y[m].sum() / y.sum())}
out["by_distance"] = {"8mm": tab(dist <= 8), "8-16mm": tab((dist > 8) & (dist <= 16)), "16-24mm": tab(dist > 16)}
out["by_current_fraction"] = {"0": tab(cur == 0), "(0,.02]": tab((cur > 0) & (cur <= .02)), "(.02,.05]": tab((cur > .02) & (cur <= .05)),
                              "(.05,.10)": tab(cur > .05)}
pos = y == 1
out["positives_next_fraction"] = {"[.10,.20)": float((nxt[pos] < .2).mean()), "[.20,.50)": float(((nxt[pos] >= .2) & (nxt[pos] < .5)).mean()),
                                  ">=.50": float((nxt[pos] >= .5).mean()), "median": float(np.median(nxt[pos]))}
out["positives_with_current_fraction_gt0"] = float((cur[pos] > 0).mean())


def pair_uniform(scores):
    per = {}
    for k, (pid, yy, ss) in scores.items():
        if 0 < yy.sum() < len(yy):
            per.setdefault(pid, []).append(roc_auc_score(yy, ss))
    return {q: float(np.mean(v)) for q, v in per.items()}


def both(scores):
    summ, pa = S.summarize(scores); pu = pair_uniform(scores)
    return {"patient_uniform": summ["patient_uniform_auroc"], "pair_uniform": float(np.mean(list(pu.values()))),
            "patients": summ["patients"], "pairs_scored": sum(1 for v in scores.values() if 0 < v[1].sum() < len(v[1])),
            "blocks": summ["blocks"], "positives": summ["positives"]}, pa, pu


def cols(rs, idx):
    return [dict(r, G=r["G"][:, idx]) for r in rs]


res, PA, PU = {}, {}, {}
for name, rs, arm in (("G", recs, "G"), ("G_block_only", cols(recs, [0, 1, 2]), "G"), ("G_pair_only", cols(recs, [3, 4, 5]), "G"),
                      ("G_distance_only", cols(recs, [0]), "G"), ("C", recs, "C")):
    res[name], PA[name], PU[name] = both(S.run_arm(rs, range(5), arm, None)); print(name, res[name], flush=True)
out["auroc"] = res
out["C_minus_G_patient_uniform"] = S.contrast(PA["C"], PA["G"])
out["C_minus_G_pair_uniform"] = S.contrast(PU["C"], PU["G"])

# robust labels: clearly untouched now (< 2%), clearly abnormal (>= 25%) or clearly not (< 5%) next; ambiguous dropped
rob = []
for r in recs:
    keep = (r["G"][:, 2] < .02) & ((r["nxt"] >= .25) | (r["nxt"] < .05))
    if not keep.any():
        continue
    idx = np.flatnonzero(r["cand"]); cand = np.zeros_like(r["cand"]); cand[idx[keep]] = True
    rob.append(dict(r, cand=cand, label=(r["nxt"][keep] >= .25).astype(int), G=r["G"][keep], nxt=r["nxt"][keep]))
rr = {}
for name, arm in (("G", "G"), ("C", "C"), ("Oracle", "Oracle")):
    rr[name], PA["r" + name], PU["r" + name] = both(S.run_arm(rob, range(5), arm, None)); print("robust", name, rr[name], flush=True)
out["robust_labels"] = {"auroc": rr, "C_minus_G_patient_uniform": S.contrast(PA["rC"], PA["rG"]),
                        "C_minus_G_pair_uniform": S.contrast(PU["rC"], PU["rG"]),
                        "Oracle_minus_C_patient_uniform": S.contrast(PA["rOracle"], PA["rC"])}
print(json.dumps(out, indent=1))
