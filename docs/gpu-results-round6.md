# Round 6 on a real GPU (2026-12-22, RTX 3090, 24 GB, RunPod community pod)

Inputs: **FIG**, the product photo of a figure with a light stand already used in November (not included here); **CAM**, a
retro camera generated from text in the app. The spec's kneeling figure was not available any more, and its toy rifle was
replaced by the camera. All numbers are from one figure and one object: treat them as indications, not statistics.

## Gates (spec-round6.md §8)

| Gate | Result | Decision |
|---|---|---|
| F2 paint-flattened photo | 3 seed pairs: one better, one equal, one broken (blob on the head). No carved eyes in any of the six, with or without. The automatic mask found only the mouth (lashes touch the hair); the eyes were painted out by hand for this test | **Not passed**, `FLATTEN_PAINT_ON` stays `False` |
| H1 head refined alone | Coarser than the head in the whole-figure run; the crop cut through the hat | **Not passed**, no crop-and-refine |
| O-US hard surface | Knurling, viewfinder frame and body creases clearly crisper than the first pass | UltraShape is enough for objects like this |
| D Direct3D-V3 | Not run: its image encoder (`facebook/dinov3-vith16plus-pretrain-lvd1689m`) needs manual approval. Weights are MIT and not gated | Open |
| T1 colour | 36–63 s, 10.3 GB allocated / 13.5 GB reserved. Camera: good on all sides, some grey parts turned blue. Figure: fine from a distance, face smeared | Worth building for objects; say plainly that faces are poor |
| A1 臉部修平 | Runs on a real refined face in 7–10 s, but this face had no carved eyes | **Not verified** on the defect it is made for |

## Refinement can go wrong by itself

Six refinements of the same intact coarse mesh (seeds 45–47, normal and flattened photo): four clean, one strap across the
face, one blob on the head. The same seed did not give the same result in a later run, so a bad seed is not a fixed
property. Share of the refined surface further than 3 % of the longest side from the original (`score.drift`):

| Result | new | lost |
|---|---|---|
| clean (figure ×4, camera) | 0.00 % | 0.00 % |
| strap across the face | 0.46 % | 0.10–0.12 % |
| blob on the head (seed 47) | 2.34 % | 0.29 % |
| blob, coarse mesh without its lamp | 2.83 % | 0.45 % |

The outline score did not notice (71 → 76 for the last one). Limit 0.3 %; a rejected result is redone once with the next seed.

## A separate part vanished in repair

MeshFix returned only the largest component of a two-part mesh although asked not to; the lamp (18 % of the body's area,
watertight) was gone and the outline score fell to 66.8. After repairing part by part the same seed scored 89.4.

## End to end with this version

FIG, seed 45: first pass 208 s, second pass 642 s including repair and report; 798,244 faces, watertight, 2 parts, outline
96.2 → 96.6, drift 0.00 %, peak 15.0 GB allocated.

A second run with the setting that had failed before (seed 47, painted-out photo) came out clean (drift 0.00 %, 627 s), so
**the automatic retry has not fired on a real GPU yet**; it is covered by the fake-mode test only. The shipped guard was run
on the real meshes above and sorted all six correctly (three rejected, three accepted).
