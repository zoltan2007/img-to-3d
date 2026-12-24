# img-to-3d round 8: 「頭單獨重做」 (the head as an object of its own, joined back)

Status 2026-12-24: implemented on branch `dev`; the whole flow ran on an RTX 3090 with two figures (4 heads, about 8 minutes,
watertight). Round 9 added a gradual join for long hair and collars (`melt`); see `docs/gpu-results-round9.md`.

## Why

In a full-figure photo the face is about 5 image patches and 20 voxels wide. The coarse mesh has no face, so refinement can
only sharpen a wrong shape (round 7). Cropped out, the same head fills the model's whole input.

## Steps (`pod/headswap.py` = geometry, `pod/app.py` = flow)

1. `crop`: face box from the user's tap → head with hair/hat and a short neck. Only the piece connected to the face is
   kept; the lower edge stops where the outline suddenly widens (shoulders). Heads under 96 px are refused.
2. `_head_generate`: 2/4/6 heads, Hunyuan3D-2.1 and TripoSG in turn, on the enlarged crop; repaired; scored against the crop.
3. `camera`: photo ↔ mesh for body and head (`score.view_search`; orthographic, so one 3×3 matrix and a shift).
4. `place`: x, y and size follow from the crop's position. Depth: first like the old face, then neck section on neck section.
5. `join`: the body is cut only inside a box above the neck and only the piece holding the old face goes; tips of old hair
   below the cut go too; union with the new head. Checks: closed, new head on the same piece as the body.
6. `band`: slope over the ledge at the back of the neck; skipped when the neck is hidden.
7. `_head_make`: new gallery entry (`meta.head`, `head-compare.jpg`, `head-cands.jpg`). Best score that joins wins; the user
   can take another one (`hpick`, CPU only).
8. Optional 「頭髮精修」: the chosen head through UltraShape, `align` (the refiner scales and shifts by a few percent), then
   `blend`: hair and hat refined, face **not** refined, because the refiner misplaced eyes and mouth in every head looked at.

Every failure is a `SwapError` with a message for the user; nothing half-joined is stored.

## Known limits

- One head per photo; the face must be visible enough to be tapped. What the photo hides is guessed.
- Hair longer than the shoulders, scarves, hands in front of the face: visible seam at the neck.
- Paint on the hat can still be wrong after 「頭髮精修」 (a cross became a star on the test figure).
- No drawn eyes: the prototypes in `tools/r8/` traced them by hand from one photo.
- Loose pieces of the body stay loose; the entry says how many there are.

## To check on a GPU

1. Tap → 4 heads → joined entry, from the page; real seconds into `autoopt.GUESS["head_*"]` (all three are guesses).
2. Does the enlarged crop (`prep_single(..., upscale)`) keep the transparent background and the framing?
3. Default pick against the user's pick on a few photos.
4. 「頭髮精修」: memory peak, seconds, and that `blend` works on a fresh UltraShape output.
5. A second photo that is not the test figure, with long hair, and one real person's or animal's head.
