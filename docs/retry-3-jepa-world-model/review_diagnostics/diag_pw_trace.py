"""Review diagnostic (exploratory): trace the amendment-13 network on control v2 tuning folds.
Train on synthetic folds 0-2 (minus the inner validation patients), watch fold 3. Fold 4 is not loaded.
Question: does held-out AUROC keep rising after validation cross-entropy bottoms out (stopping rule at fault),
or does it never rise (learner at fault)? Unchanged recipe from prob_wm.py."""
import json, sys
from pathlib import Path
import numpy as np
import torch
import prob_wm as P
import score_retry3 as S

W = Path(sys.argv[1]); dev = "cuda"
pairs = [p for p in json.loads((W / "pairs_syn.json").read_text()) if S.fold_of(p["patient"]) != 4]
recs = P.build_records(W, pairs, "syn"); donors = P.derangement(recs)
te = [i for i, r in enumerate(recs) if r["fold"] == 3]; trall = [i for i, r in enumerate(recs) if r["fold"] != 3]
va = [i for i in trall if P.inner_val(recs[i]["pair"]["patient"])]; tr = [i for i in trall if not P.inner_val(recs[i]["pair"]["patient"])]
print(json.dumps({"train": len(tr), "val": len(va), "fold3": len(te),
                  "train_positive_blocks": int(sum(recs[i]["label"].sum() for i in tr)),
                  "train_candidate_blocks": int(sum(len(recs[i]["label"]) for i in tr))}), flush=True)


def auroc(net, idx, arm):
    out = P.predict(net, recs, idx, arm, donors, dev)
    sc = {S.pkey(recs[i]["pair"]): (recs[i]["pair"]["patient"], recs[i]["label"], out[i]) for i in idx}
    return S.summarize(sc)[0]["patient_uniform_auroc"]


def bce(net, idx, arm):
    tot = 0.0
    with torch.no_grad():
        for j in range(0, len(idx), 16):
            x, cand, lab = P.tensors(recs, idx[j:j + 16], arm, donors, dev); tot += P.pair_bce(net(*x), cand, lab).item() * len(idx[j:j + 16])
    return tot / len(idx)


CHECK = (25, 50, 100, 150, 200, 300, 500, 750, 1000, 1500)
for arm in ("PW", "PC"):
    for seed in (0, 1):
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        net = P.Net(3 if arm == "PC" else 14, arm != "PC").to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
        for step in range(1, 1501):
            net.train(); x, cand, lab = P.tensors(recs, rng.choice(tr, P.BATCH, replace=False), arm, donors, dev)
            loss = P.pair_bce(net(*x), cand, lab); opt.zero_grad(); loss.backward(); opt.step()
            if step in CHECK:
                net.eval()
                print(json.dumps({"arm": arm, "seed": seed, "step": step, "train_bce": round(loss.item(), 5), "val_bce": round(bce(net, va, arm), 5),
                                  "fold3_bce": round(bce(net, te, arm), 5), "val_auroc": round(auroc(net, va, arm) or -1, 3),
                                  "fold3_auroc": round(auroc(net, te, arm), 3), "train_auroc": round(auroc(net, tr[:60], arm), 3)}), flush=True)
