"""Retry 1 inputs: MU development volumes, scan days and delivered treatments.

Reads only development patients (membership fitting/selection/pilot_scoring);
reserved patients are never decoded. Progression and survival columns are never
read. Outputs private per-visit tables (patient IDs) to --out, which must be
outside git.
"""
from __future__ import annotations

import argparse
import json
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import nibabel as nib
import numpy as np

NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
WORKBOOK_SHA256 = "4341badf954511d67fc52b82b3b488ed7323f7e46d249a354ff9b3a62269c79b"
MRI_DAY_COLUMNS = {f"Timepoint_{i + 1}": c for i, c in enumerate(["BQ", "BR", "BS", "BT", "BU", "BV"])}
# Delivered-treatment columns only. Outcome columns (H-L, O, P, AS, AT) are excluded.
TREATMENT_COLUMNS = {
    "first_procedure": "AI",
    "chemo_flag": "AJ", "chemo_name": "AK", "chemo_start": "AL", "chemo_end": "AM",
    "rt_flag": "AN", "rt_start": "AO", "rt_end": "AP", "rt_dose": "AQ",
    "new_treatment_start": "AV",
    "addl_name": "AW", "addl_start": "AY", "addl_end": "AZ",
    "addl2_name": "BB", "addl2_start": "BD", "addl2_end": "BE",
    "immuno_name": "BG", "immuno_start": "BI", "immuno_end": "BJ",
    "brachy_flag": "BL", "brachy_day": "BM",
    "other_name": "BN", "other_start": "BO", "other_end": "BP",
}
# MU released labels: 1 non-enhancing tumor core, 2 surrounding non-enhancing
# FLAIR hyperintensity, 3 enhancing tissue, 4 resection cavity (info/METHODS.md R62).
COMPARTMENTS = {"core": (1, 3), "flair": (2,), "cavity": (4,)}


def missing(v):
    return v is None or str(v).strip().upper() in ("", "N/A", "NA", "NAN", "NONE", "UNKNOWN")


def as_day(v):
    if missing(v):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return int(f) if f.is_integer() else None


def workbook_rows(path: Path, allowed: set[str]) -> dict[str, dict[str, str]]:
    import hashlib
    if hashlib.sha256(path.read_bytes()).hexdigest() != WORKBOOK_SHA256:
        raise ValueError("clinical workbook checksum mismatch")
    wanted = set(MRI_DAY_COLUMNS.values()) | set(TREATMENT_COLUMNS.values())
    with zipfile.ZipFile(path) as z:
        strings = list(ET.fromstring(z.read("xl/sharedStrings.xml")))

        def value(c):
            v = c.find("s:v", NS)
            if c.get("t") == "s":
                return "".join(strings[int(v.text)].itertext())
            return v.text if v is not None else "".join(c.itertext())

        rows = {}
        for _, row in ET.iterparse(z.open("xl/worksheets/sheet2.xml"), events=("end",)):
            if not row.tag.endswith("}row"):
                continue
            if row.attrib["r"] == "1":
                row.clear()
                continue
            cells = {re.sub(r"\d+", "", c.attrib["r"]): c for c in row}
            patient = value(cells["A"]).strip() if "A" in cells else None
            if patient not in allowed:
                row.clear()
                continue
            if patient in rows:
                raise ValueError(f"duplicate workbook row for a development patient")
            rows[patient] = {k: value(cells[k]).strip() for k in wanted if k in cells}
            row.clear()
    return rows


def compartment_volumes(mask_path: Path) -> dict[str, float]:
    img = nib.load(str(mask_path))
    data = np.asanyarray(img.dataobj)
    labels = set(np.unique(data).astype(int).tolist())
    if not labels <= {0, 1, 2, 3, 4}:
        raise ValueError(f"unexpected labels {sorted(labels)}")
    voxel_ml = abs(float(np.linalg.det(img.affine[:3, :3]))) / 1000.0
    return {name: float(np.isin(data, labs).sum()) * voxel_ml for name, labs in COMPARTMENTS.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mu", type=Path, default=Path("data/mu_dev"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--patients", type=int, default=0, help="smoke: limit to first N development patients")
    a = ap.parse_args()
    membership = json.loads((a.mu / "membership.json").read_text())
    dev = sorted(set(membership["fitting"]) | set(membership["selection"]) | set(membership["pilot_scoring"]))
    if set(dev) & set(membership["reserved"]):
        raise ValueError("development and reserved overlap")
    if a.patients:
        dev = dev[: a.patients]
    rows = workbook_rows(a.mu / "timing-sources" / "clinical.xlsx", set(dev))
    visits, treatments = [], {}
    for patient in dev:
        r = rows.get(patient, {})
        treatments[patient] = {k: r.get(col, "") for k, col in TREATMENT_COLUMNS.items()}
        pdir = a.mu / "images" / patient
        if not pdir.is_dir():
            continue
        for tp in sorted(pdir.iterdir(), key=lambda p: int(p.name.split("_")[1])):
            mask = tp / f"{patient}_{tp.name}_tumorMask.nii.gz"
            day = as_day(r.get(MRI_DAY_COLUMNS.get(tp.name, ""), None))
            entry = {"patient": patient, "visit": tp.name, "index": int(tp.name.split("_")[1]),
                     "day": day, "has_mask": mask.is_file()}
            if mask.is_file():
                entry.update(compartment_volumes(mask))
            visits.append(entry)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "visits.json").write_text(json.dumps(visits, indent=1))
    (a.out / "treatments.json").write_text(json.dumps(treatments, indent=1))
    print(f"patients={len(dev)} workbook_rows={len(rows)} visits={len(visits)} "
          f"with_mask={sum(v['has_mask'] for v in visits)} with_day={sum(v['day'] is not None for v in visits)}")


if __name__ == "__main__":
    main()
