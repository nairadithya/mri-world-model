"""Aggregate per_visit.json (private, scratchpad) into patient-free aggregate JSON."""
import json, sys, numpy as np
rows = [r for r in json.load(open(sys.argv[1])) if "rot_deg" in r]
bad = [r for r in json.load(open(sys.argv[1])) if "rot_deg" not in r]
def q(k, f=lambda x: x):
    v = np.array([f(r[k]) for r in rows], float)
    return {"median": float(np.nanmedian(v)), "p90": float(np.nanpercentile(v, 90)), "min": float(np.nanmin(v)), "max": float(np.nanmax(v))}
vec = lambda k: np.array([r[k] for r in rows])
cs, tc = vec("centroid_shift_ras_mm"), vec("trans_at_center_ras_mm")
def sysd(a):
    m = a.mean(0); n = np.linalg.norm(a, axis=1)
    u = a / n[:, None]; resultant = np.linalg.norm(u.mean(0))
    return {"mean_vec_ras_mm": m.round(2).tolist(), "sd_vec_mm": a.std(0, ddof=1).round(2).tolist(),
            "mean_vector_norm_over_mean_norm": float(np.linalg.norm(m) / n.mean()),
            "unit_vector_resultant_length": float(resultant)}
out = {"n_visits": len(rows), "n_failed": len(bad),
       "rotation_deg": q("rot_deg"), "translation_at_brain_center_mm": q("trans_at_center_mm"),
       "mask_centroid_shift_mm": q("centroid_shift_mm"), "mean_surface_displacement_mm": q("mean_surface_disp_mm"),
       "dice_study_vs_corrected": q("dice_study_vs_corrected"),
       "outside_brain_frac_study": q("outside_brain_frac_study"), "outside_brain_frac_corrected": q("outside_brain_frac_corrected"),
       "centroid_shift_direction_RAS": sysd(cs), "center_translation_direction_RAS": sysd(tc),
       "frac_dice_below_0.5": float(np.mean([r["dice_study_vs_corrected"] < .5 for r in rows])),
       "frac_centroid_shift_over_5mm": float(np.mean([r["centroid_shift_mm"] > 5 for r in rows])),
       "min_nib_vs_sitk_identity_dice": min(r["nib_vs_sitk_identity_dice"] for r in rows)}
json.dump(out, open(sys.argv[2], "w"), indent=1); print(json.dumps(out, indent=1))
