"""Build main_pool2: link amendment-17 caches (MU + LUMIERE) and merge pairs with the stage-2 cohort pairs."""
import json, sys
from pathlib import Path
R = Path(sys.argv[1]); cohorts = sys.argv[2:]
src, dst = R / "main_pool", R / "main_pool2"
(dst / "cache").mkdir(parents=True, exist_ok=True)
pairs = json.loads((src / "pairs.json").read_text())
for p in pairs:
    for v in p["visits"]:
        n = f"{p['cohort']}__{p['patient']}__{v}.npz"; t = dst / "cache" / n
        if not t.exists():
            s = src / "cache" / n
            t.symlink_to(s.resolve() if s.is_symlink() else s)
for c in cohorts:
    pairs += json.loads((dst / f"pairs_{c}.json").read_text())
(dst / "pairs.json").write_text(json.dumps(pairs, indent=1))
from collections import Counter
print(json.dumps(Counter(p["cohort"] for p in pairs)))
