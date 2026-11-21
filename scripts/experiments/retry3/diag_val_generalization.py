import json, hashlib, sys
from pathlib import Path
sys.path.insert(0, "repo/scripts/experiments/retry3")
import score_retry3 as s
def fold(p): return int(hashlib.sha256(f"retry1:{p}".encode()).hexdigest(), 16) % 5
def is_val(p): return int(hashlib.sha256(f"retry3-val:{p}".encode()).hexdigest(), 16) % 10 == 0
for W in ("retry3/v2_action_2.0", "retry3/v2_action_1.0", "retry3/v2_noaction_2.0"):
    pairs = json.load(open(W + "/pairs_syn.json"))
    val = [p for p in pairs if fold(p["patient"]) != 4 and is_val(p["patient"])]
    tc = s.token_check(Path(W), val, Path(W) / "runs" / "J2_fold4")
    print(W.split("/")[-1], "validation (tuning folds, unseen patients):", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in tc.items()})
