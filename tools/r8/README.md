# Round 8 prototypes: a part of the photo generated on its own, then put back

**Prototypes, not part of the page.** Coordinates and colour thresholds are for one test figure (its photo is not in the
repository). Why: in a full-figure photo the face is so small that the *coarse* mesh has no face, and refinement can only
sharpen a wrong shape. More refinement seeds (round 7) cannot fix that.

| Step | Script |
|---|---|
| cut-out head → coarse mesh, several models and seeds | `headgen.py` (GPU) |
| place it on the body: position and size follow from where the crop was in the photo | `headfit.py` |
| depth is not visible in the photo: slide the head until its neck sits on the body's neck | `neckz.py` |
| remove the old head (one connected piece, cut at the neck) and join the new one, watertight | `headjoin.py` |
| face and hair of one head + hat of another | `mixhat.py`, `simil.py` (back to the generator's frame for refinement) |
| paint in the photo (iris, lashes, emblem) → shallow relief on the front surface | `masks.py`, `relief.py` |
| simplify a refined mesh | `simp.py` |
