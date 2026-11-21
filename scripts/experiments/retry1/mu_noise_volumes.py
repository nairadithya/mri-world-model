"""Per-visit MU vs HD-GLIO-AUTO volumes and Dice (runs on the GPU host).

MU labels: 1 non-enhancing core, 2 FLAIR hyperintensity, 3 enhancing, 4 cavity.
HD-GLIO labels: 1 non-enhancing T2/FLAIR abnormality, 2 contrast-enhancing.
Harmonized compartments: enhancing (MU 3 vs HD-GLIO 2) and whole abnormality
(MU 1|2|3 vs HD-GLIO 1|2). Writes a private per-visit JSON (patient IDs).
"""
import argparse
import json
import re
from pathlib import Path

import nibabel as nib
import numpy as np


def dice(a, b):
    s = a.sum() + b.sum()
    return None if s == 0 else float(2 * (a & b).sum() / s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--hdglio", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = []
    for f in sorted(a.hdglio.glob("PatientID_*.nii.gz")):
        stem = f.name[:-7]
        pid, tp = re.match(r"(PatientID_\d+)_(Timepoint_\d+)$", stem).groups()
        mpath = a.images / pid / tp / f"{stem}_tumorMask.nii.gz"
        if not mpath.is_file():
            continue
        h, m = nib.load(str(f)), nib.load(str(mpath))
        if h.shape != m.shape or not np.allclose(h.affine, m.affine, atol=1e-4):
            raise ValueError(f"grid mismatch for a visit")
        hv, mv = np.asarray(h.dataobj).astype(np.int16), np.asarray(m.dataobj).astype(np.int16)
        ml = abs(float(np.linalg.det(m.affine[:3, :3]))) / 1000.0
        comp = {"enh": (mv == 3, hv == 2), "whole": (np.isin(mv, (1, 2, 3)), hv > 0)}
        row = {"patient": pid, "visit": tp}
        for k, (x, y) in comp.items():
            row[f"mu_{k}"] = float(x.sum()) * ml
            row[f"hdg_{k}"] = float(y.sum()) * ml
            row[f"dice_{k}"] = dice(x, y)
        row["mu_cavity"] = float((mv == 4).sum()) * ml
        row["hdg_whole_in_mu_cavity_ml"] = float(((hv > 0) & (mv == 4)).sum()) * ml
        rows.append(row)
    a.out.write_text(json.dumps(rows, indent=1))
    print("visits", len(rows))


if __name__ == "__main__":
    main()
