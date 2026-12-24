# Round 7 on a GPU (2026-12-22, RTX 3090 24 GB)

Short record of what the code relies on; the full logs were not kept. No pictures: the test figure is not public.

| What | Measured | Used for |
|---|---|---|
| One refinement seed, sampling only | about 345 s | `autoopt.GUESS["us_sample"]` |
| Full decode | about 60 s | `autoopt.GUESS["us_decode"]` |
| Head alone against the source, good face | 0 % of the surface far away | `FACE_HEAD_LIMIT = 0.01` |
| Same, a strap grown in front of the eyes | 6.8 % (only 0.3 % when the whole piece is measured) | why the head is measured on its own |
| Same, a lump grown on the head | 23.5 % | same |
| Whole piece at a coarse grid, good candidate | 0.64 % "lost", 0 % once decoded in full | only "new" surface counts in the preview |

About one seed in three is broken; trying again avoids that. **It does not give a face to a coarse mesh that has none**:
all candidates of a full-figure photo were judged poor by the user. That led to round 8 (`docs/spec-round8.md`).
