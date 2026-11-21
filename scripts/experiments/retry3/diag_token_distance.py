import json, hashlib, sys, numpy as np
FOLD = int(sys.argv[1]) if len(sys.argv) > 1 else 1
RUNS = sys.argv[2] if len(sys.argv) > 2 else "runs"
def fold(p): return int(hashlib.sha256(f"retry1:{p}".encode()).hexdigest(), 16) % 5
def ln(t): return (t - t.mean(1, keepdims=True)) / (t.std(1, keepdims=True) + 1e-5)
for d in ("0.5", "1.0", "2.0"):
    W = f"retry3/dose_{d}"
    pairs = [p for p in json.load(open(W + "/pairs_syn.json")) if fold(p["patient"]) == FOLD]
    out = {}
    for arm in ("J", "X"):
        R = np.load(W + f"/{RUNS}/{arm}_fold{FOLD}/predicted_tokens.npz"); preds = dict(zip(R["keys"], R["tokens"]))
        ep, ec, op, oc = [], [], [], []
        for p in pairs:
            k = f"{p['patient']}|{p['visits'][0]}|{p['visits'][1]}"
            c = np.load(f"{W}/cache/syn__{p['patient']}__{p['visits'][0]}.npz")["s3"].astype(np.float32)
            n = np.load(f"{W}/cache/syn__{p['patient']}__{p['visits'][1]}.npz")["s3"].astype(np.float32)
            pl = np.load(f"{W}/cache/syn__{p['patient']}__{p['visits'][1]}-planted.npz")["planted_blocks"].reshape(-1) >= 0.1
            if not pl.any():
                continue
            C, N, P = ln(c.reshape(256, -1).T), ln(n.reshape(256, -1).T), preds[k].astype(np.float32)
            ep.append(np.linalg.norm(P[pl] - N[pl], axis=1).mean()); ec.append(np.linalg.norm(C[pl] - N[pl], axis=1).mean())
            op.append(np.linalg.norm(P[~pl] - N[~pl], axis=1).mean()); oc.append(np.linalg.norm(C[~pl] - N[~pl], axis=1).mean())
        out[arm] = (round(np.mean(ep), 3), round(np.mean(ec), 3), round(100 * (1 - np.mean(ep) / np.mean(ec)), 1), round(np.mean(op), 3), round(np.mean(oc), 3))
    print(d, "planted |pred-next|, |current-next|, % closer; other blocks |pred-next|, |current-next|:", out)
