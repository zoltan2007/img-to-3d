# Round 8 prototypes: a part of the photo generated on its own, then put back

**Prototypes.** The generic part (crop, place, cut, join, neck band, refined hair + unrefined face) is now in the page:
`pod/headswap.py`, see `docs/spec-round8.md`. Eyes, hat patches, lamp and trouser leg stay here: they were traced by hand. Coordinates and colour thresholds are for one test figure (its photo is not in the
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
| flat back of the head → round (before the hat goes on) | `skull.py` |
| dent in the hat → filled towards its convex hull, outline in the photo unchanged | `hatfill.py` |
| the refiner scales and shifts its output by a few percent: register it back | `icp.py` |
| hair from the refined head, face, hat and the two torn hat corners from the unrefined one; the shift that lays one surface on the other is smoothed over the neighbours (else torn faces), face region deep enough (else a see-through sliver beside the eye) | `patchwork.py` |
| ledge between the new neck and the body's collar | `collar.py` (leaves voxel steps); better: `neckband.py`, one even curve from the collar up into the hair |
| back and side views drawn by an image model (a guess, not the real object) | `backview.py` (GPU) |
| photo + drawn views → multi-view generator | `mvgen.py` (GPU) |
| front half of one head + back half of another: distance-field blend, then exact meshes outside the transition | `fuse.py`, `fuse2.py` |
| mouth and emblem relief; first version of drawn eyes (pushes the old surface, leaves its folds visible) | `eyes2.py` |
| **eyes**: cut the area out, thin-plate surface through the clean skin around it, eye drawn as a height field, joined as a solid; hair stays in front; styles `line`, `photo`, `smooth`, `deep` | `eyepatch.py` (use this one) |
| place any other part (lamp, trouser leg) from where its crop was in the photo | `partfit.py` |
| swap a prop: old one off, new one on the boom, regular pattern (honeycomb) cut as geometry | `lampjoin.py` |
| torn cloth patches on the hat: lumps cut off, hat surface continued smoothly, hole / laces / frayed rim drawn from curves read off the photo, worked on in a turned frame so the side faces the viewer | `hatpatch.py` |
| cloth: keep the body's shape, take the folds from the separate part, threads / hem / seam / weave from the photo | `legrelief.py` |

Seen on the one test figure: refinement makes hair crisp but puts small features (mouth, emblem, one eye) in the wrong
place in all three refined heads looked at. Hence `patchwork.py`: the face never comes from the refiner.

Two more things seen there: the old lamp was never connected to its boom (a separate piece that only looked attached), so
count the connected pieces before calling a model printable; and the trouser leg generated on its own merged both legs into
one lump, so it was used only as a source of front folds, not as a replacement.
