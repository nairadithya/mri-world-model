# DeepBraTumIA mask vs pipeline-image alignment (LUMIERE, R35-R60 pipeline)

Question: do the atlas-space DeepBraTumIA masks, mapped by affines only (`src/preprocessing/geometry.py:176-196`,
`align_masks`, nibabel `resample_from_to` order 0 onto the `_tmp/CT1_bet.nii.gz` pre-resize grid), line up with the image the models saw?

Method (`measure_misalignment.py`): 25 visits, 25 distinct patients, seed 0, nonempty masks only. The atlas-space
`ct1_skull_strip` image shipped in `LUMIERE_Imaging.zip` (the image the mask was drawn on, grid 182x218x182) is rigidly
registered (SimpleITK, Mattes MI 32 bins, 3-level pyramid, 20% random sampling, brain-masked, identity start = the
study mapping) to the pipeline `CT1_bet` (193x229x193). The residual transform corrects the union mask (labels >0).
Per-visit tables, overlays and patient IDs stay in the private scratchpad, not here.

Results: `aggregate.json` (`summarize.py` builds it). The registration residual is an estimate; it assumes CT1 is a
valid cross-pipeline anchor and the optimiser reached the right minimum (not verified per visit; 3 overlays beyond the
smoke set were inspected). Brain support = nonzero voxels of `CT1_bet`.
