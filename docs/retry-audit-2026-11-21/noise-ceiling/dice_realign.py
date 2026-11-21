"""Dice with per-visit best axis permutation/flip of the DBT array (header geometry proved unreliable); optimistic upper bound."""
import sys, gzip, re, zipfile, itertools, json, numpy as np, nibabel as nib, pandas as pd
zp, out_csv, out_json = sys.argv[1:4]
z = zipfile.ZipFile(zp)
vis = pd.read_csv(sys.argv[4])[["patient", "visit"]].values.tolist()
def rd(t): return np.asarray(nib.Nifti1Image.from_bytes(gzip.decompress(z.read(t))).dataobj).round().astype(np.int8)
rows = []
for p, v in vis:
    b = f"Imaging/{p}/{v}/"
    D = rd(b + "DeepBraTumIA-segmentation/native/segmentation/ct1_seg_mask.nii.gz")
    H = rd(b + "HD-GLIO-AUTO-segmentation/native/segmentation_CT1_origspace.nii.gz")
    hw = H > 0; best = (-1, None, None)
    for perm in itertools.permutations(range(3)):
        Dp = D.transpose(perm)
        if Dp.shape != H.shape: continue
        for fl in itertools.product([0, 1], repeat=3):
            X = Dp
            for ax, f in enumerate(fl):
                if f: X = np.flip(X, ax)
            a = X > 0; t = a.sum() + hw.sum()
            dc = 2 * (a & hw).sum() / t if t else np.nan
            if np.nan_to_num(dc, nan=-0.5) > best[0]: best = (dc, perm, fl)
    dc, perm, fl = best; X = D.transpose(perm)
    for ax, f in enumerate(fl):
        if f: X = np.flip(X, ax)
    ident = perm == (0, 1, 2) and not any(fl)
    r = dict(patient=p, visit=v, dice_whole_best=dc, identity_best=ident, perm=str(perm), flips=str(fl))
    e, he = X == 1, H == 2; t = e.sum() + he.sum()
    r["dice_enh_best"] = 2 * (e & he).sum() / t if t else np.nan
    rows.append(r)
df = pd.DataFrame(rows); df.to_csv(out_csv, index=False)
g = lambda s: dict(median=float(s.median()), mean=float(s.mean()), n=int(s.count()))
json.dump(dict(dice_whole_best=g(df.dice_whole_best), dice_enh_best_all=g(df.dice_enh_best),
               dice_enh_best_both_nonempty=g(df.dice_enh_best[(df.dice_enh_best > -1)]),
               frac_identity_orientation=float(df.identity_best.mean()),
               frac_whole_dice_ge_0p5=float((df.dice_whole_best >= .5).mean())), open(out_json, "w"), indent=1)
print(open(out_json).read())
