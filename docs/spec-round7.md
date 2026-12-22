# img-to-3d: implementation spec for round 7 — 「先讓臉更穩定」 (a face that comes out good reliably, not by luck)

> **Implementation notes (2026-12-22, round 7 implemented, nothing run on a GPU).** Built in the order of §5 on branch `dev`. CPU parts ran for real in `tests/test_fake.py` (140 tests, 15 new, the ones listed in §6); the page ran in `--fake` mode at iPhone 13 size with Playwright (tick → tap background → tap face → 3 tries → leave the page → come back → choose another face → the same from the gallery). The detector, `locate` and the tiles were also run once by hand on a real figure photo and its real meshes (not in the repository): box on the face, close-up centred, 7–13 s. **Whether any of this gives better faces is not known**: that is §9. Commands that run as written: `tools/r7/README.md`. `gallery_store.APP_VERSION = "2026-12-23.1"`.
>
> **Gated constants, all off:** `FACE_DETECT_ON` (GD), `FACE_PREVIEW_GUARD` (G1), `FACE_AUTO_PICK` (G2), `FACE_STEPS`, `FACE_GUIDANCE` (G4), `HEAD_FINE_ON` (G5) in `pod/app.py`; `autoopt.GUESS["us_*"]` are guesses until E0.
>
> **Where the code differs from the text, and why:**
>
> 1. **`render_view(frame=)`** (§2.3): the camera radius is `half·(1 − 2·0.06)`, not `half/(1 − 2·0.06)`. `_camera` divides by the radius and then leaves the margin, so the formula in the text shows a square 29 % too large. `test_render_frame` (a sphere touching all four edges) fails with the text's formula.
> 2. **`decode` keeps the data type the latents were saved with**, instead of converting to `PIPE.dtype`: that is what `run` passes to the decoder, and a conversion could make "sample then decode" differ from `run`.
> 3. **The fake `decode` shrinks its output the way the real extractor does**, so `fix_frame` / `to_model` are exercised by every app test. More contract entries than listed were added to `upstream_contract.py`.
> 4. **Deploy did not copy sub-folders of `pod/`.** `start.ps1` now creates `data/` and copies `pod/data/*`; `.gitattributes` pins the cascade's bytes (its sha256 is checked before use). A missing or changed file only means "no automatic box".
> 5. **Refactoring behind §2.6:** `refine_ultra` = `_refine_check` + `_refine_begin` + `_refine_finish`; a face run and 「改用這個臉」 use the same three, so guard, repair, scoring and the gallery entry are the same code. `_run_refiner` is a thin wrapper over `_call_refiner` (one command, with the reduced-memory ladder). `refine_retry` and the drift guard are unchanged for a normal run, which still sends exactly one `run` with the same parameters (`test_no_face_path_untouched`).
> 6. **`ok` / the red line** use the drift of the finished piece when there is one, else the preview's. They are shown whatever `FACE_PREVIEW_GUARD` says; the constant only decides whether a drifted candidate is skipped before it is made.
> 7. **Fallback** takes the next candidate that was sampled; there is none left → the first result stays, with its verdict. When the fallback itself fails, the first result is kept too.
> 8. **When nothing passes the guard the page stays on the original entry, and the strip and 「改用這個臉」 are shown there** as well: otherwise the other candidates could only be reached through the gallery.
> 9. **A candidate that is already a full entry** can still be chosen (「已經做過」): it opens that entry at once. The radio preselects the first candidate that was not measured as drifted.
> 10. **「換個種子再精修一次」 on a face result skips the seeds of that run.** Seeds are repeatable now, so seed + 1 would only rebuild a face that was just shown. Other entries: seed + 1 as before.
> 11. **Titles are Markdown above the picture** for the photo and the strip. A Gradio image label lies on top of the picture; at 390 px it covered the head on the photo and the top third of every candidate. Two more outputs than the text (`face_hint`, the strip's title); the new outputs are appended to `entry_extras`, whose length went from 15 to 27 (`test_facefix_app_and_jobs` asserts the length and was changed for that reason only).
> 12. **`compare.jpg` of a face run shows the face on both sides**: the source's detail picture is zoomed on the head in general, so the left half is rendered again at the face.
> 13. **Gallery after a job**: the page opens the entry the job returned, not the first entry it created (with a retry or a fallback the first one is the rejected piece). This also corrects round 6's retry in the gallery.
> 14. **`ultra_typical` ignores face runs** (their total is not the time of one refinement); `face_typical` does the opposite.
> 15. **`r7.py post`** cuts the finished mesh to the head box before comparing depths. Without that, body parts behind the head box count as difference: 0.084 instead of 0.027 on an identical synthetic shape (the rest is holes that the fake decode cuts on purpose), against a gate of 0.020.
> 16. **`r7.py tiles --quiet`** (candidates can be judged before the numbers are seen, which G2 asks for), `locate --view`, and `r7_setup.py` (makes the §9 inputs) and `headcrop --half` are additions; with the 2.0 radii of §7 the head fills only about a third of the crop (tried on real files), which weakens E4, so the README says to use the smallest cube that keeps the hat. The FIG2 / FIG3 prompts in §9 were changed to clearly adult, fully clothed characters, because the pictures may become public examples.
>
> **Paths in the text below**: `scratchpad/…` is the researcher's sandbox (not in the repository).

Destination in the repository: `docs/spec-round7.md` (the implementer adds an "implementation notes" block on top, as in
the earlier specs). Researched 2026-12-22 against the working tree in `/home/user/img-to-3d` (`APP_VERSION 2026-12-22.1`,
round 6 Phase A + the post-bake-off guard). Nothing in the repository was modified, nothing was committed, no GPU, no
RunPod / Telegram / Hugging Face call. Upstream code was **read only** (`ext/UltraShape-1.0` at the pinned commit
`5e8dcef`); where I needed numbers from upstream logic I re-implemented the few lines in numpy and ran my own copy.

**Evidence labels**

- **[SRC path:line]** read in source. `pod/…` is this project, `ext/…` the upstream clones.
- **[GPU-RUN]** measured on a real card earlier (`docs/gpu-results-round6.md`, `docs/gpu-results-2026-11-30.md`). Not measured by me.
- **[PROTO name]** measured here on CPU with a prototype in `scratchpad/research/r7/` on the real files in `rp/out/` unless it says "synthetic".
- **[GUESS]** my inference. Everything that rests on a guess is behind a constant that is off, or is only an experiment.
- **[UNVERIFIED]** could not be checked here; tied to a gate in §9.

---

## 0. Summary

| # | Item | Decision | Why (one line) |
|---|---|---|---|
| 1 | **Same seed ⇒ same result** (worker seeds the surface sampling) | **In, always on** | The cause of "same seed, different result" is in the code: the point cloud that decides the voxel tokens is drawn from three un-seeded generators [SRC]; two draws differ in ~3 % of the voxels and then the seeded shuffle pairs **99.9 % of the noise with different voxels** [PROTO p1]. A seed was never a seed |
| 2 | **Worker split: `sample` → latent file, `decode` latent file → mesh (whole, or only a box)** | **In** | The pipeline already returns latents and the decoder already takes a box [SRC]. It is what makes extra tries cheap: only the chosen one pays the full decode + 4½ min of CPU post-processing; a head-only decode at full cell size is a 256-cell grid instead of 1024 |
| 3 | **臉多試幾次**: N = 3 seeds sampled, each one's head decoded and rendered, shown **side by side**; one is made into the full result by default, the others are kept 14 days and can be made into a full result **without sampling again** (「改用這個臉」) | **In, opt-in per run** (checkbox) | 2 of 6 real refinements were broken and the 4 clean ones still had 4 different faces [GPU-RUN, `face2.jpg`, `face3.jpg`]. The face is ≈ 5 image patches and ≈ 20 voxels across (§1.2): the model has to invent it, so the spread is inherent and more draws + a choice is the only lever we control today |
| 4 | **Who chooses** | **The user, from the pictures.** Automatic choice is built (`FACE_AUTO_PICK`) but **off** | The only metric that ranked the real pictures the way the eye does (consensus: the candidate closest to the others) put the two broken ones last, but with a thin margin for one of them, and cannot rank the clean ones; the "carved groove" number does not work on a real head at all (§1.5). Not good enough to choose alone |
| 5 | **Finding the head**: anime-face cascade on the cut-out photo (one 247 KB MIT data file, OpenCV we already ship) → mapped onto the mesh through the scoring view; otherwise the user taps the face on the photo | **In; auto-detection off (`FACE_DETECT_ON`) until gate GD** | Found the face on the real figure photo and its crop, nothing on the camera [PROTO p2c]; mapping lands on the face [PROTO p3]. One figure is not enough to pre-tick a box that doubles the time |
| 6 | Objects without a face | **Nothing changes**: same worker command (`run`), same time. Only item 1 applies (and makes their results repeatable) | |
| 7 | Settings (50 steps, lower guidance), finer voxel tokens on the head, a properly aligned head-only pass | **Experiments only** (§9: E2, E3, E4), each behind an off constant or with no app code at all | All three are guesses about the model; each costs 12–20 GPU minutes to find out |
| — | New dependencies | **None.** One data file: `pod/data/lbpcascade_animeface.xml` (MIT, nagadomi) | |

What this round cannot do, and the page says so: it does not make the model draw a better face; it makes results repeatable,
gives three draws for about twice the time, and lets the user keep the best one. If E3 or E4 pass, round 8 can attack the
cause (more tokens / more pixels on the head).

---

## 1. Findings

### 1.1 Why the same seed gave a different result — read in code, reproduced on CPU

What the refiner gets from the coarse mesh is **only** a list of occupied cells of a 128³ grid (one latent token per
cell, position fed through rotary embedding) [SRC ext/UltraShape-1.0/ultrashape/pipelines.py:748-763,
models/denoisers/dit_mask.py:617-620]. That list is built as follows:

1. `SharpEdgeSurfaceLoader` samples 409 600 uniform + 409 600 sharp-edge points and keeps a random half of each
   [SRC surface_loaders.py:147-180]. Three generators, none seeded:
   `mesh.sample(num)` (trimesh's shared OS-entropy generator), `np.random.rand(...)` (line 135-136), and
   `rng = np.random.default_rng()` (line 177).
2. `voxelize_from_point` takes the unique cells (sorted), shuffles them with `torch.rand_like` (global torch generator)
   and takes the first 32 768, wrapping around when there are fewer [SRC utils/voxelize.py:14-62].
3. Noise is drawn per **token index** from `torch.Generator("cuda").manual_seed(seed)` [SRC pipelines.py:755, 476-482].

`pod/worker_refine.py` calls `torch.manual_seed(seed)` **after** step 1 [SRC pod/worker_refine.py:139-142], so step 1 is
different on every run. Re-implementing steps 1–2 in numpy on the real coarse figure [PROTO p1_voxels.py]:

| mesh | cells, run A / run B | only in A / only in B | token slots holding the same cell under the same shuffle seed |
|---|---|---|---|
| `figraw.glb` (coarse figure) | 26 188 / 26 149 | 832 / 793 | **0.02 %** |
| `v.glb` (refined figure) | 26 586 / 26 558 | 791 / 763 | 0.05 % |
| `cam-coarse.glb` (camera) | 41 100 / 41 091 | 1 384 / 1 375 | 0.27 % |

The list length changes by a few cells, so the shuffled order is a completely different permutation, so every cell gets
different noise. **"Seed 47" in two runs is two unrelated samples.** This is avoidable (§2.1): with the sampling seeded the
prototype gives identical cell lists [PROTO p1: "same seed identical True"].

Not ruled out as additional causes [UNVERIFIED → gate G0]: GPU floating-point non-determinism (bf16 autocast, attention
kernels) amplified over 30 guided steps; a different card model between sessions; and in round 6 the "later run" may also
have used a different coarse entry.

Side findings from the same code:

- **Figure: 6 580 of the 32 768 tokens are duplicates** of random cells (26 188 cells < 32 768) [PROTO p1; GPU-RUN R1 logged
  24 327]. **Camera: 8 332 occupied cells (20 %) get no token at all** (41 100 > 32 768) [PROTO p1]. Not a face matter; noted for a later round.
- The surface extractor scales the output by `actual/(octree+1)` about the corner (−1, −1, −1): the finest grid has
  1008 cells (`round(64/4)*4-1 = 63`, doubled four times) but vertices are divided by 1025
  [SRC volume_decoders.py:289-298, surface_extractors.py:224-226]. Predicted for the camera: x ∈ [−0.990, 0.957],
  y ∈ [−0.629, 0.596]; the real refined camera has x ∈ [−0.992, 0.951], y ∈ [−0.629, 0.591] [PROTO, bounds of
  `cam-us-rep.glb`]. This is the "position and size differ a little" that `score.drift` absorbs with its ICP. It matters
  here because a box decode is scaled about **its own** corner (§2.3 gives the correction).

### 1.2 Where the face variation comes from — which parts we control

Measured on the real figure [PROTO p3_map.py: photo `fig-cut.png` 1500×2000, subject 1989 px; face box from the detector 156 px]:

| What the refiner has for the face | Value |
|---|---|
| Photo pixels after its own resize to 870 px | face 68 px across = **4.9 DINO patches** (≈ 24 of 5 329 image tokens) |
| Voxel cells: head sphere (radius = face box side) | 650–677 of ≈ 26 600 cells (**2.5 %**), head diameter **20 cells**; front half that faces the camera 86–163 cells |

So nose, mouth, eye sockets and fringe are finer than one cell and smaller than one patch: they are **drawn from the
model's prior**, steered by a handful of image tokens. [GUESS, consistent with the pictures: all six refinements differ
exactly there and agree on hat, collar, shoulders.]

| Source | Evidence | Do we control it? |
|---|---|---|
| Sampling noise (seed) | noise is the only start; nothing but cell positions comes from the coarse mesh [SRC] | Yes: seed. Draw several |
| Cell set + token order | §1.1: random per run today | Yes: seed it (§2.1) |
| Conditioning resolution of the face | 4.9 patches; fixed 1022 px / 14 px, subject scaled to 85 % of the frame [SRC preprocessors.py:67-90, configs/infer_dit_refine.yaml:59] | Only by showing it less of the object (head-only pass → E4) |
| Tokens on the head | 20 cells across; the grid is 128³ by config; the pinned commit ("support multi-res voxel_cond inference") interpolates the rotary embedding for other grid sizes [SRC dit_mask.py:680-712] | Maybe: finer cells on the head inside the spare token budget (→ E3) [GUESS] |
| Coarse mesh | only its 128³ occupancy is used; 3 % of cells flip with the sampling | Fixed by seeding |
| Guidance 5.0 / 30 steps | pipeline default 5.0 [SRC pipelines.py:702]; upstream script default is 50 steps [SRC scripts/infer_dit_refine.py:132], we run 30 | Yes, unmeasured (→ E2) |
| Decoder, marching cubes | deterministic functions of the latents [SRC]; not a source of variation | — |
| Simplify 3.8 M → 0.8 M, repair | deterministic CPU; cannot create a strap or a different nose | — |

### 1.3 Are several tries + a choice better than something cheaper?

| Alternative | Verdict | Reason |
|---|---|---|
| Better settings | unknown → **E2** | no measurement exists; paired comparison becomes possible only after §2.1 |
| Paint-out of eyes | no | 3 pairs: one better, one equal, one broken [GPU-RUN F2] |
| Conditioning crop / head-only pass | not built; **E4** tests a version that fixes what was crude in H1 | H1 cut through the hat, used the *coarse* head (20 cells across, upscaled) and the photo crop still showed the lamp while the mesh crop did not, so image and voxel frame were normalised differently [SRC tools/r6 commands in `rp/step2.sh`, `head.png`]. And putting a head back needs a graft (round 8 if E4 passes) |
| More tokens on the head | **E3** | uses the 6 580 wasted duplicate tokens; zero extra time if it works [GUESS] |
| Partial re-noising / re-sampling only the head tokens | later | costs a full sampling pass per attempt (the transformer runs all tokens anyway) and does not make the draw better, it only keeps the body |
| Blending the head of one result into another | later | possible in latent space once token order is reproducible; seams untested |
| **Several samples, decode only what is needed, choose** | **chosen** | uses only facts: 4/6 clean, faces differ, latents are returned, the decoder takes a box |

Cost model (S = sampling, D = full decode, P = the two preview decodes, POST = simplify + repair + report + score):

- today, one refinement: load + S + D + POST ≈ 10.5 min [GPU-RUN: 627–642 s; 349 s "refine" incl. load, 68 s simplify, 63 s repair+report on 2026-11-30]
- 臉多試幾次, N tries: load + N·(S + P) + D + POST. **The split of S and D has never been measured** [UNVERIFIED → E0].
  Starting guess S ≈ 250 s, D ≈ 90 s, P ≈ 20 s, POST ≈ 280 s, load ≈ 50 s → N = 3: ≈ 20 min, ≈ US$0.07 at US$0.22/h (one try: ≈ US$0.04).
- 「改用這個臉」 afterwards: load + D + POST ≈ 7 min, no sampling.
- With several draws, P(all broken) falls from ≈ 1/3 (N = 1) to ≈ 1/9 (N = 2) and ≈ 1/27 (N = 3) **if** draws are independent and the 2/6 rate holds — six samples of one figure [GUESS].

Image encoding is not worth sharing (one DINO forward per try, ≈ 1 s) and batching seeds in one forward is not done
(15 GB peak for one; a second copy of 2 × 32 768 tokens is not known to fit) [GUESS].

### 1.4 Locating the head

[PROTO p2_face.py, p2b_face.py, p2c_face.py; OpenCV 4.11 from the pins]

| Detector | `fig-cut.png` | `head.png` (crop) | `fig-cut-flat.png` (eyes painted out) | `cam-cut.png`, `cam.png`, `example-camera.jpg`, `ui-history.jpg` | `obj.png` (toy rifle) |
|---|---|---|---|---|---|
| OpenCV Haar frontal / profile | wrong boxes on the body | nothing | — | false positives at some settings | false positives |
| `lbpcascade_animeface.xml`, upright, long side 768 / 1024 / 1536, scaleFactor 1.05, minNeighbors 5 | **3 of 3 sizes**, box (708, 449, 156) — the hand-made paint-out box of round 6 was (735, 478, 107), same centre | 3 of 3 | 1 of 3 | **0 of 3** | 1 of 3 |

With the rule "at least 2 of the 3 sizes agree (IoU ≥ 0.4)": figure yes, crop yes, painted-out no, four object pictures no,
rifle no. 0.3–0.8 s per picture. It is sensitive: the same cascade found nothing with scaleFactor 1.1 [PROTO p2_face.py].
It is made for drawn faces; a realistic face will usually not be found → the user taps. YuNet (OpenCV's own DNN
detector) needs a model file that could not be fetched here and is trained on photographs of people; not tested, not chosen.

Photo → mesh [PROTO p3_map.py]: `score.view_search` on the real meshes gives az 0 / el 10, outline IoU 0.965–0.967;
pushing the box centre through the photo's normalising transform and the view's transform and taking the front-most vertex
lands on the face on both the coarse and the refined mesh (centres agree to 0.02 of 2.0; close-up `r7/p3-v.png` shows the
face in the middle). Radius = box side → 7.8 % of the longest side. 10–17 s CPU including the decimation to 60 k faces.

### 1.5 What measures a good face without a person — prototypes, and what does not work

Only JPEG close-ups of the six refinements survive (`face2.jpg`, `face3.jpg`); the meshes are gone. By eye: **s45 = strap
across the face (bad), s47+paint-out = blob (bad)**, s45+paint-out, s46, s46+paint-out, s47 = clean, with different noses,
mouths and fringes; I cannot rank the four clean ones with confidence and neither could round 6.

| Candidate metric | Tested on | Result |
|---|---|---|
| **Consensus** — distance of each candidate's head picture to the others, score = median distance (the outlier is the one far from everybody) | the six real tiles, brought to one frame by template matching (scale 1.125, ncc 0.37 — rough) [PROTO p4_tiles.py, p4b_tiles.py] | Both broken ones ranked **last in 16 of 18** settings (window 0.2/0.3/0.4 × blur 2/4/8 × grey/edges; all 9 grey ones). Blob: clear (0.213 vs ≤ 0.157). Strap: thin (0.157 vs 0.143 for the worst clean one). Order among the clean ones changes with the settings |
| Same on depth maps (how the app would do it: fixed camera, no alignment needed) | synthetic heads: 4 clean, strap, blob, carved "mask" [PROTO facepick_proto.py] | blob last (0.174 vs ≤ 0.063); strap last but only 0.067 vs 0.063; with 3 candidates of which 2 are broken the clean one wins 0.119 vs 0.123; **the carved mask is not separated** (0.056, inside the clean range) |
| **Carve number** — how much 臉部修平 would fill (`facefix.relax`, fill) relative to the head radius | synthetic + real [PROTO p6_carve.py] | synthetic: mask 0.0032 vs clean 0.0006 (5×). **Real clean face `v.glb`: 0.0092; real coarse head: 0.0136** — the gaps between hair strands count as grooves and swamp everything. **Does not work** as a number; not shown, not used |
| Whole-shape `score.drift` | six real meshes [GPU-RUN] | separates strap/blob from clean; it is the existing guard and stays the only automatic **rejection** |
| Outline score | [GPU-RUN] | blind to all of this (71 → 76 for a blob) |
| Agreement of face edges with the photo | not prototyped | the photo's edges on a face are paint, which is exactly what must *not* become geometry (round 6 §2) |

**Conclusion.** No metric here can be shown to agree with the eye on which clean face is best, and the one that flags
broken ones does so with a thin margin on one of two cases. So: **no automatic choice of the face**. Candidates are shown
side by side and the user picks; the drift guard keeps rejecting broken results; the consensus number is computed and
stored for every candidate (cheap) so that gate G2 can be evaluated on real meshes, and `FACE_AUTO_PICK` stays `False`
until then.

---

## 2. Design

### 2.1 `pod/worker_refine.py` — repeatable sampling (always on)

```python
SURFACE_SEED = 0      # 表面取樣固定用這個：同一個網格 → 同一組體素（跟種子無關）。種子只決定體素的順序和雜訊

@contextlib.contextmanager
def _seeded_numpy(seed):
    """上游的 surface_loaders 用沒給種子的 np.random.rand 和 np.random.default_rng()：這裡面全部固定，出去還原。"""
    import numpy as np
    orig, state, count = np.random.default_rng, np.random.get_state(), [0]
    def rng(s=None):
        if s is None:
            count[0] += 1
            s = [int(seed), count[0]]
        return orig(s)
    np.random.default_rng = rng
    np.random.seed(int(seed) % 2**32)
    try:
        yield
    finally:
        np.random.default_rng = orig
        np.random.set_state(state)
```

- trimesh's un-seeded sampling is **not** reached by that patch (it uses a module-level generator; [PROTO p7_seed.py]:
  `mesh.sample()` not repeatable, `sample_surface(seed=)` / `np.random.rand` / `default_rng()` repeatable). Therefore in
  `load_real`, once: replace `ultrashape.surface_loaders.sample_pointcloud` by our copy (same four lines, but
  `trimesh.sample.sample_surface(mesh, num, seed=<int>)`; the int comes from a counter that `_surface()` resets, so the
  two calls inside one load get seeds `[SURFACE_SEED, 1]`, `[SURFACE_SEED, 2]` → pass `SURFACE_SEED * 1000 + k`).
- New helper `_surface_voxels(mesh_path, s)`: `with _seeded_numpy(SURFACE_SEED): surface = loader(...)`, then
  `torch.manual_seed(s["seed"]); _, voxel_idx = voxelize_from_point(...)` exactly as today. Returns `voxel_idx` and
  `{"voxels": <number of unique cells>, "voxels_sha": sha1 of the sorted unique cell array (first 12 hex)}`; both go
  into the result dict (and from there into `meta.ultra`). Used by `run` and `sample`.
- `upstream_contract.py`: add `("ultrashape", "ultrashape/surface_loaders.py", None, "sample_pointcloud", ["mesh", "num"], 1)`
  and FACTS: `surface_loaders.py` contains `rng = np.random.default_rng()` and `np.random.rand(num)` (if upstream
  changes how it draws, the contract fails instead of silently losing repeatability).
- Fake mode: unchanged for `run` (already deterministic).

The surface is seeded with a constant and the shuffle with the run's seed on purpose: the same mesh always has the same
cell set (comparable runs), while a new seed still changes which cells are dropped/duplicated when the count is not 32 768
(so 「換個種子再精修一次」 keeps its full effect on objects like the camera).

### 2.2 `pod/worker_refine.py` — `sample` and `decode`

`run` stays byte-for-byte what it is apart from §2.1 (objects and N = 1 keep using it).

**`sample`** — request: `image, mesh, seed, steps, num_latents, scale, latents` (output path) and optional `guidance`,
`head` (only used with `head_fine`, §9 E3). Does what `run_real` does up to the pipeline call, but calls
`PIPE(..., output_type="latent")`, which returns the denoised latents instead of meshes
[SRC pipelines.py:666-674 `_export`: `if not output_type == "latent"` … `else: outputs = latents`]. Saves
`torch.save({"v": 1, "latents": lat.to("cpu"), "voxel_idx": voxel_idx[0].to("cpu", torch.int16), "seed": seed, "settings": s}, path)`
(32 768 × 64 half floats = 4.2 MB). Returns `{"secs", "vram_peak_gb", "settings", "voxels", "voxels_sha", "tokens"}`.
If `guidance` is given it is passed as `guidance_scale=` (default stays the pipeline's 5.0).

**`decode`** — request: `latents` (file), `out` (.ply), `octree`, `chunk`, optional `bounds` (six floats, in the refiner's
frame) → `torch.load(path, map_location="cuda", weights_only=True)`, check `v == 1` and shape `(1, n, 64)`, then inside
`torch.no_grad()` + `torch.autocast("cuda", dtype=torch.bfloat16)`:

```python
box = [float(x) for x in req["bounds"]] if req.get("bounds") else 1.0
meshes = PIPE._export(lat.to(PIPE.dtype), "trimesh", box, 0.0, int(s["chunk"]), int(s["octree"]), None, enable_pbar=False)
```

(`_export(latents, output_type, box_v, mc_level, num_chunks, octree_resolution, mc_algo, enable_pbar)`
[SRC pipelines.py:653-682]; `bounds` may be a 6-list in the volume decoder and in the extractor
[SRC volume_decoders.py:303-306, surface_extractors.py:62-65].) Exports the mesh **uncorrected** (the caller corrects the
frame, §2.3) and returns `{"n_faces_raw", "watertight_raw", "secs", "vram_peak_gb", "octree", "actual": <finest grid>}`.
An empty mesh is an error for a whole decode, and `{"empty": true}` (no file) for a box decode.

Contract additions: `("ultrashape", "ultrashape/pipelines.py", "DiTPipeline", "_export", ["latents", "output_type", "box_v", "mc_level", "num_chunks", "octree_resolution", "mc_algo"])`;
FACTS: `pipelines.py` has `if not output_type == "latent":`; `volume_decoders.py` has
`resolutions[0] = round(resolutions[0] / mini_grid_num) * mini_grid_num - 1`.

**Fake mode** (`--fake`): `sample` writes a small JSON file as the "latents" (`{"v": 1, "fake": true, "mesh": <path>, "seed": n, "settings": …}`),
honours `IMG3D_FAKE_REFINE_OOM` / `_CRASH` like `run`; `decode` rebuilds the mesh with the code of `run_fake`, with two
additions: the bump phase depends on the seed (`np.sin(k * v + 0.7 * seed)`) so candidates differ, and with `bounds` only
faces whose three vertices are inside the box are kept. `IMG3D_FAKE_REFINE_BLOB_SEEDS` works as today. Both return the
same keys as the real ones (`voxels`: 0, `voxels_sha`: "fake").

### 2.3 `pod/facepick.py` (new, CPU, numpy + OpenCV + this project's `render.py` / `score.py`)

```python
CASCADE = os.path.join(os.path.dirname(__file__), "data", "lbpcascade_animeface.xml")
CASCADE_SHA256 = "9376d30ac38db6bda2a68b88b3b76bbd7e6aa33af47f7f5c76bc88ca75f1ce30"
DETECT_SIZES = (768, 1024, 1536); DETECT_SCALE = 1.05; DETECT_NEIGHBOURS = 5; DETECT_AGREE = 2; DETECT_IOU = 0.4
HEAD_BOX = 1.6          # 只解頭的那個方塊：半邊長 = 1.6 × 臉的半徑（瀏海、帽子在裡面）
TILE = 384; TILE_WIN = 1.25; DEPTH_TILE = 160; DEPTH_CLIP = 0.35
US_SCALE = 0.99         # worker_refine.DEFAULTS["scale"]
```

| Function | Does |
|---|---|
| `detect(rgba)` → `(x, y, w, h)` or `None` | File missing or hash mismatch → `None` (logged once). Composite on white, grey, for each size: resize the **whole picture** (not the alpha box), `equalizeHist`, `detectMultiScale(g, 1.05, 5, minSize=(24, 24))`, scale boxes back. Group boxes with IoU ≥ 0.4; keep groups seen at ≥ 2 sizes; none → `None`; several → the one with the largest mean area whose centre has alpha > 127. Returns the group's mean box. Reference: `r7/p2c_face.py` |
| `box_from_tap(rgba, x, y, pct)` | square of side `pct` % of the subject's long side around the tap (same convention as `flatten_tap`); `None` when the tap is on a transparent pixel |
| `locate(mesh, rgba, view, box)` → `{"centre": [3], "radius": r, "centre_n": [3], "radius_n": r/longest, "az", "el"}` or `None` | `fr = score.photo_frame(rgba)`; `v, f = score._light(…, score.LIGHT_FACES)`; `vs = score.view_search(fr["P"], v, f, prior=view["az"])`; frame pixel of the box centre = `(x·k·s + tx, y·k·s + ty)` with `k = 1024/max(size)` if the photo is larger than 1024 else 1 and `(s, tx, ty) = fr["tf"]`; project the **full** mesh's vertices with `render._camera(V, az, el, n, margin=0.04)` and the view's `tf`; front-most vertex within 1, 2, 4, 8 px (largest camera z); radius = box side in model units = `w · k · s · rad / (n · 0.46 · s_view)` (`rad` = `_camera`'s radius, `s_view` = the view tf's scale). `None` if `vs["tf"]` is `None`, IoU < 0.5 or no vertex within 8 px. Reference: `r7/p3_map.py` (10–17 s on 400–800 k faces) |
| `us_frame(mesh)` → `(bbox_centre, k)` | the refiner's frame: `x_us = (x − bbox_centre)·k`, `k = 2·US_SCALE/longest side` [SRC surface_loaders.py:20-41, worker scale 0.99] |
| `head_bounds(mesh, face)` → `(bounds[6], octree)` | `c = (centre − bc)·k`, `h = min(0.5, HEAD_BOX·radius·k)`, cube `[c − h, c + h]` shifted (not clipped) to lie inside `[−1, 1]`; `octree = min(512, max(192, 64·ceil(1024·h/64)))` — the same cell size as the full 1024 decode |
| `actual_res(octree)` | the decoder's finest grid: `r = [octree]`; `while r[-1]//2 >= 63: r.append(r[-1]//2)`; `r0 = round(r[-1]/4)*4 − 1`; return `r0·2^(len(r)−1)`. (1024 → 1008, 512 → 504, 256 → 252.) Must equal the worker's `"actual"`; test it against these three values |
| `fix_frame(vertices, bounds, octree)` | undo the extractor's scaling: `bmin + (v − bmin)·(octree + 1)/actual_res(octree)`; `bounds` float `b` → `bmin = −b` |
| `to_model(vertices_us, mesh)` | back to the source mesh's coordinates: `v/k + bc` |
| `tiles(mesh, face)` → `(PIL shaded 384², depth float 160²)` | `render.render_view(mesh, az, el, TILE, ss=1, frame=(centre, TILE_WIN·radius), extra=e)`; depth = `e["depth"]` resampled to 160², in head radii, NaN where nothing was hit. Same camera for every candidate, so pictures are pixel-aligned by construction |
| `dist(a, b)`, `consensus(depths)` | RMS over pixels hit by either map of `min(|za − zb|, 0.35)`, pixels hit by only one count 0.35; `consensus` = for each candidate the median distance to the others (one candidate → `[0.0]`). Reference: `r7/facepick_proto.py` |
| `strip(tile_paths, chosen, out, bad=())` | tiles left to right with 4 px gaps; digit `1…N` in the top-left corner of each (Pillow's built-in font has digits; no other text in the picture); a 6 px blue frame around `chosen`; a red diagonal line across the ones in `bad`. JPEG quality 88 |

`render.render_view` gets one optional argument `frame=(centre, half)`: when given, `_camera`'s centre is `centre` and its
radius is `half/(1 − 2·0.06)`, so the picture shows exactly the square of half-size `half` around `centre`; everything
else unchanged. Triangles outside are already culled by `_raster` (round 6 note 11).

### 2.4 `pod/app.py` — constants

```python
FACE_TRIES = (2, 3, 4)          # 「臉多試幾次」可以選幾次
FACE_TRIES_DEFAULT = 3
FACE_FALLBACKS = 1              # 預設那個做完才發現跑掉 → 最多再換幾個候選做完整的（只解碼，不重算）
FACE_KEEP_DAYS = 14             # 沒做成完整一件的候選留幾天
FACE_DIR = "_face"              # outputs/_face/<run>/
FACE_DETECT_ON = False          # 自動在照片上找臉：實驗 GD 過了才打開（spec-round7 §9）
FACE_PREVIEW_GUARD = False      # 用「先解出來的粗的整體」量有沒有跑掉、先排除：實驗 G1 過了才打開
FACE_AUTO_PICK = False          # 預設用「跟其他幾個最像的」那個臉：實驗 G2 過了才打開
FACE_STEPS = None               # 臉多試幾次時的步數（None = 跟平常一樣 30）：實驗 G4 過了才改
FACE_GUIDANCE = None            # 同上（None = 5.0）
HEAD_FINE_ON = False            # 頭的部分用比較細的體素：實驗 G5 過了才打開
PREVIEW_OCTREE = 256            # 粗的整體（量跑掉用）
# autoopt.GUESS 加：{"us_sample": 250, "us_decode": 90, "us_prev": 20, "us_post": 280}（都是估的，實驗 E0 之後改成量到的）
```

`ZIP_SKIP` gains nothing (candidates live outside entry folders). `gallery_store.APP_VERSION = "2026-12-23.1"`.

### 2.5 `pod/app.py` — the face of an entry

`meta.face` on the **source** entry (the one the 二次精修 button is on), written when it is first needed:

```json
{"v": 1, "by": "auto" | "tap" | "none", "box": [x, y, w, h], "pct": 8}
```

- `face_of(meta, d)`: if `meta.face` exists → it. Else if `FACE_DETECT_ON` and `can_ultra(meta)[0]` and `REFINE_OK`:
  run `facepick.detect(cutout.png)` (≤ 1 s, once), store `by: "auto"` + box or `by: "none"`, return it. With the flag off:
  return `None` without touching anything. Called from `entry_extras` (so the plan can say so before anything is started).
- The 3D position is **not** stored on the source entry; it is computed inside the job (10–17 s CPU, while the worker
  loads) and stored on the run (`run.json`) and on the result entry as `meta.face = {"centre_n", "radius_n", "by", "run"}`.
  `detail_centre()` additionally returns `denormalise_centre(mesh, meta.face.centre_n)` when an entry (or the one it was
  refined from) has it and no `facefix.centre_n` was found first — so the detail sheet and the 精修前後 picture zoom on the face.

### 2.6 `pod/app.py` — `refine_faces` (the job)

Refactor first, behaviour unchanged: split `refine_ultra` into `_refine_begin(gid, …)` (checks, new entry, params — today's
lines up to `t0 = time.time()`) and `_refine_finish(d, meta, nd, nmeta, p, mesh, r, used, lowered, stages, note, po, t0, prog, auto, image, engine, seed, src_seed)`
(from "simplify" to the return). `refine_ultra` = begin + `_run_refiner` + finish. All existing tests must pass untouched.

`_run_refiner` gets a sibling `_call_refiner(cmd, prog, settings, **kw)` that does the arbiter/OOM ladder for an arbitrary
worker command (`sample`, `decode`); `_run_refiner` becomes `_call_refiner("run", …)`.

```python
def refine_faces(gid, longest_mm=None, progress=None, tries=None, box=None, seed=None, image=None):
    """臉多試幾次。回傳跟 refine_ultra 一樣的 (預覽, 檔案, 說明, 新 id, verdict)。"""
```

1. Checks as `refine_ultra`. `n = tries if tries in FACE_TRIES else FACE_TRIES_DEFAULT`. `box` = argument, else
   `meta.face.box`; none → `gr.Error("先在照片上點一下臉的中間")`.
2. `face = facepick.locate(source mesh, cutout, meta.score.view, box)`. `None` →
   log, then **fall back to `refine_retry(gid, …)`** and append to its info:
   「找不到臉在模型上的位置，這次照一般的二次精修做（一次）。」
3. Run folder `outputs/_face/<YYYYMMDD-HHMMSS-xxx>/` with `run.json`:
   `{"v": 1, "id", "from": gid, "created", "face": {...}, "settings": {...}, "image": "cutout" | "flattened", "cands": [], "results": {}}`.
   Seeds: `s0 = seed if given else the source seed`, candidates `s0, s0+1, …` (mod 2³¹).
4. For each candidate `k` (progress 「第 k／N 個臉：計算中」): `_call_refiner("sample", …, latents=<run>/cand-<seed>.lat)`
   with `steps = FACE_STEPS or settings.steps`, `guidance = FACE_GUIDANCE`, and `head`/`head_fine` when `HEAD_FINE_ON`.
   Then two decodes of that file:
   - head: `bounds, octree = facepick.head_bounds(source mesh, face)` → `<run>/cand-<seed>-head.ply` → `fix_frame` →
     `to_model` → `facepick.tiles` → `cand-<seed>.jpg` (kept) and the depth map (kept in memory, also saved as
     `cand-<seed>-depth.npy`); the `.ply` is deleted.
   - whole, `octree = PREVIEW_OCTREE`, no bounds → `fix_frame(…, 1.0, 256)` → `to_model` →
     `score.drift(source mesh, preview)` → `cand.drift`; the `.ply` is deleted.
   `run.json` is rewritten after every candidate:
   `{"seed", "lat", "tile", "drift": {...} | None, "secs_sample", "secs_prev", "voxels", "voxels_sha", "error": None}`.
   Failure of a candidate: OOM on the **first** → the existing ladder (worker restart, `REFINE_REDUCED` for this and all
   following candidates); any other error, or any error on a later candidate → record `error`, continue. No candidate
   with latents at the end → raise the first error exactly as `refine_ultra` does. A failed head or preview decode only
   leaves `tile` / `drift` empty.
5. `cons = facepick.consensus(depths of the candidates that have one)` → stored per candidate as `consensus` (not shown).
6. Choice of the default (`pick_default(cands)`):
   - eligible = candidates with latents; if `FACE_PREVIEW_GUARD`: minus those whose preview drift exceeds
     `score_cfg()["guard_drift"]` (if that leaves none: the one with the smallest `max(new, lost)`);
   - if `FACE_AUTO_PICK` and ≥ 3 eligible have a depth map: the smallest `consensus`; otherwise the **first** eligible
     (lowest seed) — today's behaviour.
7. Full result for the pick: `_refine_begin` (new entry, `params.seed` = that seed, `params.seed_from` when it differs)
   → `_call_refiner("decode", …, latents=…, out=refine-raw.ply, octree, chunk)` → `_refine_finish(...)`.
   If the guard then says it drifted (`_drifted(new meta)`) and fallbacks remain: keep that entry as a candidate (as the
   retry does today), take the next eligible candidate, decode + finish again; info gains
   「第 1 個臉做成完整的之後量到跑掉了，自動改用第 2 個；第 1 個在作品庫當候選。」
8. `facepick.strip(...)` → copied into the result entry as `face-cands.jpg`; `files.face_cands`. Result entry:
   `meta.ultra.face = {"run": id, "n": N, "picked": seed, "index": i, "by": "default" | "auto" | "fallback",
   "cands": [{"seed", "drift", "consensus", "ok": bool, "error"}]}` and `meta.face` (§2.5). `run.results[seed] = entry id`.
   Timing into `meta.ultra`: `secs_sample` (sum), `secs_prev` (sum), `secs_decode`, `secs_post`, `secs_total`.
   `ultra_md_line` gains 「臉試了 N 次，用的是第 i 個（種子 s）」.
9. Source entry: `ultra_last` as today plus `face_run: <run id>`.

`face_pick(gid, index, longest_mm, progress)` — 「改用這個臉」; `gid` is a result entry with `ultra.face`:
run missing / latents file missing → `gr.Error("這個候選的資料已經清掉了（只留 14 天）。可以用「換個種子再精修一次」重算。")`;
`run.results` already has that seed and the entry still exists → return that entry with
「這個臉已經做成完整的一件了（`<id>`），直接顯示它。」 (no GPU); otherwise step 7 for that candidate, with
`ultra.face.by = "user"`, and no automatic fallback (the user asked for this one; the guard verdict is shown as usual).

`face_cleanup(OUT_DIR, days)` at start-up next to `autoopt.cleanup`: runs whose `run.json` is older than
`FACE_KEEP_DAYS` lose their `*.lat` and `*.npy` (tiles and `run.json` stay, a few hundred KB).

Jobs (`JOB_KINDS`): `"uface": ("uface_current", "single")`, `"guface": ("gallery_uface", "gallery")`,
`"upick": ("upick_current", "single")`, `"gupick": ("gallery_upick", "gallery")`, written like `ultra_current` /
`gallery_ultra` (busy(), `note_fail`, Telegram through `_ultra_note`, which sends `face-cands.jpg` as a second photo when present).
Titles: 「二次精修（臉試 3 次）・<model> 種子 <s>」, 「改用第 2 個臉・<model> 種子 <s>」.

Not touched this round: 自動優化 (`autoopt`, `refine_retry` there), the Direct3D-V3 engine table, 臉部修平, the reroll button
(it now really is "another draw" and, thanks to §2.1, the old one can be reproduced).

### 2.7 What the user sees (phone, Traditional Chinese)

In `round6_block` (both the single tab and the gallery), directly under the 二次精修 plan line; all hidden when
`REFINE_OK` is false or `can_ultra` fails:

| Component | Text / behaviour |
|---|---|
| Checkbox `face_cb` | label 「臉多試幾次（公仔、人像用；時間大約兩倍）」. Pre-ticked only when `face_of()` says `by: "auto"` |
| Column `face_col` (visible while ticked) | |
| ├ Image `face_img` | label 「照片：紅框是臉。不對的話點一下臉的中間」; the cut-out on a grey background with the box drawn; tapping calls `facepick.box_from_tap` and redraws. Tap on the background → hint 「沒有點到主體，再點一次。」 |
| ├ Slider `face_pct` | label 「框的大小（%，照片裡主體的長邊）」, 4–20, step 1, default 8 (auto-detection sets it to the detected size) |
| ├ Radio `face_n` | label 「試幾次」, choices 「2 次」「3 次」「4 次」, default 「3 次」 |
| └ Markdown `face_md` | the plan (below), recomputed when `face_n` changes |
| State `face_box` | the current box or `None` |

Hint when no box yet: with detection on and nothing found → 「這張照片沒有自動找到臉。請在照片上點一下臉的中間。」;
with detection off → 「請在照片上點一下臉的中間。」. Pressing 二次精修 with the box ticked and no box →
`gr.Error("先在照片上點一下臉的中間")`.

Plan line (`face_plan_md(meta, n)`), times from `face_typical()` = medians of `secs_sample/n`, `secs_prev/n`,
`secs_decode`, `secs_post` over the last five face runs in the gallery, else `autoopt.GUESS`:

> **臉多試幾次**：臉在照片裡很小，精修模型每次「想」出來的鼻子、嘴巴、瀏海都不一樣，偶爾還會壞掉。這裡同一個形狀算 3 次，先只把頭解出來並排給你看；先用第 1 個沒壞的做成完整的一件，另外幾個留 14 天，不滿意按「改用這個臉」就好（約 7 分鐘，不用重算）。約 20 分鐘、約 US$0.07（NT$2）；只做一次約 10 分鐘。（第一次是估的）還沒辦法自動判斷哪張臉最好看，所以由你挑。

(「第一次是估的」 disappears once two face runs exist; the price part only when `price_usd_hr > 0`, as in `ultra_plan_md`;
with `FACE_AUTO_PICK` on, the two sentences about the default and about "cannot judge" become
「先用跟其他幾個最像的那一個（最不會是壞掉的）做成完整的一件，…」.)

`submit_ultra` / `submit_gultra` get `face, face_box, face_n`: ticked → job `uface` / `guface` with
`{"gid", "longest_mm", "tries", "box"}`; and the source entry's `meta.face` is written with `by: "tap"` if the user moved
the box. Unticked → exactly today's job.

On a result entry that has `ultra.face` (added to `entry_extras`, after the round-6 outputs):

| Component | Text |
|---|---|
| Image `face_strip` | label 「臉的候選（左到右 1、2、3；藍框是這一件，紅線是量到跑掉的）」 |
| Radio `pick_n` | label 「改用哪一個」; one choice per candidate that still has latents and is not this entry's: 「第 2 個（種子 46）」, 「第 3 個（種子 47，量到跑掉）」 |
| Button `pick_btn` | 「改用這個臉，做成完整的一件」 |
| Markdown `pick_md` | 「約 7 分鐘、約 US$0.03，不用重算，只是把那一次的結果完整解出來、整理成可以列印的。這一件會留著。候選留到 <date>。」; when nothing is left: 「候選已經清掉了（只留 14 天）。」 and radio + button hidden |

Result text of a face run (appended to `info`): 「臉試了 3 次，這一件用的是第 1 個。下面是三個臉並排；想換就選一個按「改用這個臉」。」
Telegram: the usual message plus the strip.

`docs/manual.md`: a short section 「臉多試幾次」 with the same three sentences, the cost line, and
「同一個種子現在會得到同一個結果（以前不會：取樣沒有固定）」.

### 2.8 Objects without a face

Unticked checkbox ⇒ `ultra` / `gultra` job ⇒ `refine_retry` ⇒ worker `run`: same code path, same time. The only differences
from today: results are repeatable (§2.1), and with `FACE_DETECT_ON` (after gate GD) one cascade pass of ≤ 1 s the first time
the entry's details are shown. A false detection only pre-ticks a box the user can untick; the plan line states the time.

### 2.9 Files

| File | Change |
|---|---|
| `pod/worker_refine.py` | §2.1, §2.2 (+ the `head_fine` branch of §9 E3, ~25 lines, only reachable when the request says so) |
| `pod/facepick.py` | new, §2.3 |
| `pod/data/lbpcascade_animeface.xml` | new, 246 945 bytes, from `https://raw.githubusercontent.com/nagadomi/lbpcascade_animeface/master/lbpcascade_animeface.xml`, sha256 in §2.3; the MIT notice is inside the file. `start.ps1`/deploy must copy `pod/data/` |
| `pod/render.py` | `render_view(frame=)` |
| `pod/app.py` | §2.4–2.7 |
| `pod/autoopt.py` | four `GUESS` entries |
| `pod/upstream_contract.py` | §2.1, §2.2 entries |
| `THIRD_PARTY.md` | 影像模型 table: 「lbpcascade_animeface ｜ [nagadomi/lbpcascade_animeface](https://github.com/nagadomi/lbpcascade_animeface) ｜ 在照片上找公仔的臉（臉多試幾次） ｜ MIT ｜ 這個檔案**有**放在儲存庫裡（`pod/data/`，授權寫在檔案開頭）」 and the same in the English paragraph ("apart from … and one MIT cascade file") |
| `tools/r7/r7.py`, `tools/r7/README.md` | §9 driver |
| `tests/test_fake.py` | §8 |
| `docs/manual.md`, `docs/spec-round7.md`, `README.md` (one line) | |

No figure photo and none of its renders go into the repository; tests use synthetic heads only.

---

## 3. Failure behaviour (summary)

| Situation | Behaviour |
|---|---|
| Cascade file missing / wrong hash / OpenCV error | detection returns nothing; user can still tap; one log line |
| Tap on background | hint, nothing submitted |
| Head cannot be placed on the mesh | one normal refinement, sentence in the result (§2.6 step 2) |
| OOM on the first sample | existing ladder; all candidates use the reduced setting; line in `ultra_md_line` as today |
| A later sample fails / worker crash mid-run | finished candidates are used; the failed one is listed with 「第 3 個沒算出來」; if the worker cannot be restarted the job fails as today and `run.json` keeps what was done |
| Head decode empty | no tile for that candidate (grey tile with its number), still selectable |
| All candidates drift | least-drifted one is made; guard marks it 候選; the source stays the shown result (today's rule) |
| Page closed | job continues (background jobs); idle guard does not stop while it runs |
| Latents expired | 「改用這個臉」 explains and offers the reroll |
| Job re-run from the history | a new run (no resume); the old run's files expire after 14 days |

---

## 4. Rejected, and why

- **Choosing the face automatically now** — §1.5: not shown to agree with the eye.
- **Carve number as a score or even as a displayed hint** — hair dominates it on a real head.
- **Waiting for the user's choice before making any full result** — a background job that blocks on a phone tap; instead a default is made and switching costs 7 min.
- **Haar cascades, YuNet, landmark or "face quality" networks, CLIP/aesthetic scoring of renders** — Haar: wrong boxes here; the others are a new model family trained on photographs, with nothing showing they rank untextured grey renders.
- **Painting out the eyes** — gate F2 failed.
- **Refining the refined mesh** — only 128³ occupancy survives, so it is another seed (round 6 A3).
- **Crop-and-refine the head now** — H1 failed and the graft is real work; E4 decides with a corrected construction.
- **Re-sampling only the head tokens / splicing head latents** — same sampling cost per attempt, untested seams; later.
- **Fewer steps or fewer tokens for the candidates** — changes the very thing being compared.
- **Seeds batched in one forward pass** — memory unknown, saves nothing certain.
- **A token order that does not depend on the seed** — would freeze which cells are dropped on objects with more than 32 768 cells.
- **Un-doing the extractor's 1.7 % shrink for the final mesh** — everything downstream re-normalises by bounding box; correcting only where two frames are compared keeps old entries comparable.
- **Direct3D-V3** — its image encoder is gated; no way round is proposed.

---

## 5. Implementation order

1. Worker: §2.1 (seeded sampling, contract entries) + test 1. Nothing else depends on taste.
2. Worker: `sample` / `decode`, fake versions + tests 2–3.
3. `render_view(frame=)` + `facepick.py` + the cascade file + tests 4–8.
4. `app.py`: refactor `refine_ultra` into begin/finish, `_call_refiner`; run the whole existing suite (must be unchanged).
5. `app.py`: `refine_faces`, `face_pick`, `face_cleanup`, jobs + tests 9–13.
6. UI (§2.7), `entry_extras` outputs (extend `round6_outputs` at the end; keep the existing order) + tests 14–15; `--fake` on a phone viewport.
7. E3 branch in the worker (`head_fine`), `tools/r7/`, docs, `THIRD_PARTY.md`, `APP_VERSION`.
8. Full suite three times (`manifold3d==3.5.4`, `libopengl0`, as in the round-6 notes).

---

## 6. Tests for `tests/test_fake.py` (no GPU, no network)

Synthetic head for these tests: `_r7_head(seed, strap=False, blob=False)` = icosphere(5) with a nose bump and twelve
seed-dependent low bumps, optional capsule across the front / sphere on top (code in `r7/facepick_proto.py`).

1. `test_refine_seeded_sampling` — `worker_refine._seeded_numpy`: inside it `np.random.rand`, `np.random.default_rng()` and
   our seeded `sample_pointcloud` give identical arrays on two entries; a different seed differs; afterwards
   `np.random.default_rng` is the original object and the global state is restored. With a stand-in module shaped like
   `ultrashape.surface_loaders` (three un-seeded draws) the patched loader returns identical point clouds twice.
2. `test_refine_worker_sample_decode` — fake worker: `sample` writes the file and returns `secs`, `voxels_sha`, `tokens`;
   `decode` of it gives a mesh normalised to ±0.99 like `run`; two seeds give different meshes, the same seed the same
   vertices; `decode` with `bounds` returns only geometry inside the box; a missing / corrupt latent file is a clean
   error (`ok: false`, not a crash); `IMG3D_FAKE_REFINE_OOM=1` on `sample` sets `oom`.
3. `test_refine_run_unchanged` — `run` returns exactly the keys and settings it returned before plus `voxels`, `voxels_sha`.
4. `test_facepick_detect` — cascade file present with the recorded hash; a 600 × 800 synthetic picture of an object
   (rectangles and a circle) → `None`; a corrupted copy of the file → `None` without an exception; `box_from_tap` on a
   transparent pixel → `None`, on the subject → a square of the requested size. (No positive detection test: no face
   picture may be stored; the positive case is gate GD.)
5. `test_facepick_locate` — head on a body (`_r6_head()`-style, head offset to one side), photo rendered from
   az 0 / el 10 with alpha; a box around the head in that picture → centre within 5 % of the longest side of the true
   head centre, radius within 30 %; a box on empty background → `None`.
6. `test_facepick_frames` — `actual_res` = 1008 / 504 / 252 for 1024 / 512 / 256; `fix_frame` then `to_model` of a mesh
   shrunk exactly the way the extractor does it (about the box corner, factor actual/(octree+1)) gives back the original
   to 1e-6, for the whole box and for a sub-box; `head_bounds` stays inside [−1, 1], is a cube, octree a multiple of 64 in [192, 512].
7. `test_render_frame` — `render_view(frame=(c, h))` of a sphere of radius h at c touches all four picture edges within
   2 px; without `frame` the output is byte-identical to before.
8. `test_facepick_consensus` — tiles of 4 clean heads + blob: blob has the largest consensus value; `dist` is 0 for
   identical maps and symmetric; one candidate → `[0.0]`; `strip` writes a JPEG of the right size (N × 384 + gaps).
9. `test_refine_faces_basic` — fake app, source with a tapped box, `tries=3`: exactly **one** new gallery entry, three
   `.lat` + three tiles in `_face/<run>/`, `ultra.face.cands` has 3 entries with drift and consensus, `face-cands.jpg`
   exists, `meta.face.centre_n` set, timing fields present, source `face_run` set; the worker received 3 `sample`,
   6 small `decode`, 1 full `decode` and **no** `run` (count through a wrapper around `w.call`).
10. `test_refine_faces_guard_and_fallback` — `IMG3D_FAKE_REFINE_BLOB_SEEDS=<first seed>`: with `FACE_PREVIEW_GUARD` off the
    first is made, found drifted, kept as candidate, the second is made (`by: "fallback"`, sentence in info), two new
    entries; with the flag on the first is never made (one new entry, `cands[0].ok` false, red line requested for tile 1).
    All seeds blobbed → one entry, verdict `worse`, source remains the shown result.
11. `test_refine_faces_auto_pick_flag` — monkey-patched `facepick.consensus` returning `[0.3, 0.1, 0.2]`: flag off → first
    candidate; flag on → second (`by: "auto"`).
12. `test_face_pick_job` — after 9: `face_pick(result, 2)` → a second entry from the stored latents with **no** `sample`
    call, `by: "user"`; calling it again returns the same entry and makes nothing; after deleting the `.lat` the error
    sentence of §2.6; `face_cleanup` with `days=0` removes `.lat`/`.npy` and keeps `run.json` and tiles.
13. `test_refine_faces_failures` — `locate` patched to `None` → behaves like `refine_retry` (one `run` call) with the
    sentence; second sample raising → result made from the first, 「沒算出來」 for the failed one; first sample OOM with
    `IMG3D_FAKE_REFINE_OOM=1` → all candidates at `REFINE_REDUCED`.
14. `test_face_ui_plan_and_submit` — `face_plan_md` contains minutes and (with a price set) US$ for 2/3/4 tries and grows
    with n; with the box unticked `submit_ultra` queues kind `ultra` with exactly today's arguments; ticked without a box →
    the error; ticked with a box → kind `uface` with `tries` and `box`. `FACE_DETECT_ON` off → `face_of` returns `None`
    and never opens the cascade (patched `facepick.detect` must not be called).
15. `test_no_face_path_untouched` — an object entry refined with the box unticked: worker saw one `run`, no `sample`/`decode`;
    no `_face` folder; meta has no `face` key; `entry_extras` returns the new outputs hidden. Together with the unchanged
    existing refine tests this is the "nothing changes for objects" check.

---

## 7. `tools/r7/r7.py` (driver for §9; CPU parts with the main venv, worker lines piped into `worker_refine.py`)

| Command | Output |
|---|---|
| `r7.py detect <cutout.png>…` | one line per picture: box or `none`, seconds |
| `r7.py locate --cut C --mesh M --box x,y,w,h --out F.json` | `facepick.locate` result + head bounds + octree |
| `r7.py lines --face F.json --image C --mesh M --seeds 45,46 --dir D [--steps N] [--guidance G] [--head-fine] [--full] [--tag T]` | JSON lines for the worker: `load`, then per seed `sample` → `D/T<seed>.lat`, `decode` head box → `D/T<seed>-head.ply`, `decode` 256 → `D/T<seed>-prev.ply`, and with `--full` `decode` 1024 → `D/T<seed>-full.ply`; `shutdown` |
| `r7.py tiles --face F.json --mesh M --dir D --tags … --out strip.jpg` | fixes frames, writes tiles + strip, prints per candidate: preview drift, consensus; writes `D/metrics.json` |
| `r7.py post D/T<seed>-full.ply --src M --cut C --face F.json` | writes `…-full-rep.glb`: simplify to 800 k + `printprep.repair` + `score.drift` + outline score + depth-tile distance to the head-box preview (the app's own functions) |
| `r7.py same A.lat B.lat` (venv B) | max and mean absolute latent difference, relative to the latent std |
| `r7.py headcrop --face F.json --mesh M --cut C --out-mesh H.glb --out-image H.png` | E4: faces of M inside the head cube (half-side 2.0 × radius); the photo cropped to the cube's projected square, its alpha multiplied by the silhouette of the cropped mesh from the same view (dilated 6 px), resized to 1024 with Lanczos |

---

## 8. Gated constants (one line each)

`FACE_DETECT_ON` (GD) · `FACE_PREVIEW_GUARD` (G1) · `FACE_AUTO_PICK` (G2) · `FACE_STEPS`, `FACE_GUIDANCE` (G4) ·
`HEAD_FINE_ON` (G5) · `autoopt.GUESS["us_*"]` (replace with E0's numbers) — all in `pod/app.py` / `pod/autoopt.py`.

---

## 9. GPU experiment plan (one session, RTX 3090/4090 24 GB, ≈ US$0.22/h)

Inputs: **FIG** = the user's figure photo (not in the repository), coarse entry made as in round 6 (`hunyuan21`, fine,
400 k faces, seed 45). **FIG2** = an original figure from the app's own text-to-image:
`t2i_generate("一個原創的動漫風格成年女性旅行者公仔，短髮、戴貝雷帽、穿長大衣、長褲和靴子、站姿、全身、圓形素色底座，產品照", "公仔／玩具", 1, 42, …)`, same coarse settings.
**FIG3** (detection only) = `"一個原創的 Q 版兩頭身成年男性廚師公仔，留小鬍子、戴廚師帽、穿廚師外套和長褲、站姿，產品照"`, seed 42. **OBJ2** (detection only) =
`"一個復古的桌上型收音機，單一物體，產品照"`, seed 42. **CAM** = round 6's camera picture, regenerated the same way.

```bash
export APP=/workspace/img-to-3d R7=/workspace/r7 PYA=/workspace/img3d-venv/bin/python PYB=/workspace/img3d-venv2/bin/python
export WEIGHTS_DIR=/workspace/weights ULTRASHAPE_DIR=/workspace/UltraShape-1.0; mkdir -p $R7
cp $APP/../tools/r7/r7.py $R7/ 2>/dev/null || true; export T=$R7/r7.py      # or upload tools/r7/ to $R7 as round 6 did
W() { (cd $APP && $PYB worker_refine.py 2>> $R7/us.log | tee -a $R7/us.jsonl); }      # reads worker lines on stdin
```

**Setup (≈ 15 min GPU):** the page must be idle for the whole session (its refine worker starts on demand; nothing else may use the card). Make the three t2i
pictures + CAM, coarse meshes of FIG and FIG2 through the app's code as `rp/bake1.py` did (≈ 4 min each); copy each
`cutout.png` and coarse `.glb` to `$R7/{fig,fig2}-{cut.png,coarse.glb}`.

**GD — detection (CPU, during setup):**

```bash
$PYA $T detect $R7/fig-cut.png $R7/fig2-cut.png $R7/fig3-cut.png $R7/cam-cut.png $R7/obj2-cut.png
$PYA $T locate --cut $R7/fig-cut.png  --mesh $R7/fig-coarse.glb  --box <detected> --out $R7/fig-face.json
$PYA $T locate --cut $R7/fig2-cut.png --mesh $R7/fig2-coarse.glb --box <detected> --out $R7/fig2-face.json
```

Gate **GD**: a box on all three figures whose centre is on the face (look at the box drawn on the photo), none on CAM and
OBJ2, and both `locate` close-ups show the face in the middle → `FACE_DETECT_ON = True`. Any miss or false box → stays
`False` (tap only); for a missed figure give `--box` by hand and continue.

**E0 — repeatability and timing (≈ 11 min):**

```bash
$PYA $T lines --face $R7/fig-face.json --image $R7/fig-cut.png --mesh $R7/fig-coarse.glb --seeds 45 --dir $R7 --tag a --full | W
$PYA $T lines --face $R7/fig-face.json --image $R7/fig-cut.png --mesh $R7/fig-coarse.glb --seeds 45 --dir $R7 --tag b | W     # fresh process
$PYB $T same $R7/a45.lat $R7/b45.lat
$PYA $T tiles --face $R7/fig-face.json --mesh $R7/fig-coarse.glb --dir $R7 --tags a45,b45 --out $R7/e0.jpg
```

Record from `us.jsonl`: S (`sample` secs), D (full `decode`), P (head + 256 decodes), peak memory of each.
Gate **G0**: `voxels_sha` equal, and depth-tile distance a45↔b45 ≤ 0.010 (between different seeds the synthetic
prototype gives ≥ 0.04). Pass → the manual says "same seed, same card → same result". Fail with equal `voxels_sha` →
the remainder is GPU arithmetic: record the distance, say "nearly the same" nowhere, and treat E2/E3 as unpaired (need a
clear difference on all three seeds). Fail with different `voxels_sha` → a bug in §2.1; fix before anything else.
**Budget rule:** if S > 330 s, drop E3 and the guidance half of E2.

**E1 — the candidates themselves (≈ 45 min):** FIG seeds 46–49 and FIG2 seeds 45–48, all with `--full`:

```bash
$PYA $T lines --face $R7/fig-face.json  --image $R7/fig-cut.png  --mesh $R7/fig-coarse.glb  --seeds 46,47,48,49 --dir $R7 --tag a --full | W
$PYA $T lines --face $R7/fig2-face.json --image $R7/fig2-cut.png --mesh $R7/fig2-coarse.glb --seeds 45,46,47,48 --dir $R7 --tag c --full | W
for s in 45 46 47 48 49; do $PYA $T post $R7/a$s-full.ply --src $R7/fig-coarse.glb  --cut $R7/fig-cut.png  --face $R7/fig-face.json  > $R7/post-a$s.txt & done   # CPU, while the GPU continues
for s in 45 46 47 48;    do $PYA $T post $R7/c$s-full.ply --src $R7/fig2-coarse.glb --cut $R7/fig2-cut.png --face $R7/fig2-face.json > $R7/post-c$s.txt & done
$PYA $T tiles --face $R7/fig-face.json  --mesh $R7/fig-coarse.glb  --dir $R7 --tags a45,a46,a47,a48,a49 --out $R7/fig-faces.jpg
$PYA $T tiles --face $R7/fig2-face.json --mesh $R7/fig2-coarse.glb --dir $R7 --tags c45,c46,c47,c48     --out $R7/fig2-faces.jpg
```

**Before reading `metrics.json`**: look at the two strips and write `$R7/labels.txt` — each of the nine candidates
`bad` (broken: strap, blob, hole, mask-like carving), `ok`, or `good`. Send the strips to the user and add their labels if
they answer during the session.

- Gate **G1** (preview is faithful): for all nine, (a) preview drift and final-mesh drift fall on the same side of 0.3 %,
  and (b) depth-tile distance between the head-box decode and the final repaired mesh ≤ 0.020. Pass → `FACE_PREVIEW_GUARD = True`.
- Gate **G2** (automatic choice): on **both** figures the candidate with the smallest consensus value among those that
  pass the drift guard is not `bad`, **and** every `bad` candidate has a larger consensus value than every `good` one.
  Pass → `FACE_AUTO_PICK = True`. If no candidate is `bad` on either figure the gate is **not** passed (nothing was tested).
- Record: how many of nine are `bad`; whether the clean ones differ visibly (if all nine faces look the same, more tries
  buy nothing and the default becomes 2 tries).

**E2 — settings, paired on FIG seeds 45–47, previews only (≈ 21 + 13 min):**

```bash
$PYA $T lines --face $R7/fig-face.json --image $R7/fig-cut.png --mesh $R7/fig-coarse.glb --seeds 45,46,47 --dir $R7 --tag s50 --steps 50 | W
$PYA $T lines --face $R7/fig-face.json --image $R7/fig-cut.png --mesh $R7/fig-coarse.glb --seeds 45,46,47 --dir $R7 --tag g3 --guidance 3 | W
$PYA $T tiles --face $R7/fig-face.json --mesh $R7/fig-coarse.glb --dir $R7 --tags a45,s5045,g345,a46,s5046,g346,a47,s5047,g347 --out $R7/e2.jpg
```

Gate **G4**, per setting: by eye better than the 30-step / guidance-5 tile of the same seed in at least 2 of 3, worse in
none, preview drift ≤ 0.3 % in all three → set `FACE_STEPS = 50` / `FACE_GUIDANCE = 3.0` (and add 67 % to the sampling
estimate for 50 steps). Otherwise leave `None`.

**E3 — finer cells on the head, FIG seeds 45–47, previews only (≈ 13 min).** Worker branch `head_fine` (request carries
`head: {"c": [x, y, z], "r": r}` in the refiner's frame): cells outside the sphere stay 128-grid cells with index × 2;
inside the sphere the surface points are binned on a 256 grid; no wrap-around duplicates (token count = number of cells,
capped at `num_latents`); `PIPE.model.voxel_query_res` is set to 256 for the call and restored in `finally`
[SRC dit_mask.py:619-620, 680-712: positions are divided by `current_res/128`].

```bash
$PYA $T lines --face $R7/fig-face.json --image $R7/fig-cut.png --mesh $R7/fig-coarse.glb --seeds 45,46,47 --dir $R7 --tag z --head-fine | W
$PYA $T tiles --face $R7/fig-face.json --mesh $R7/fig-coarse.glb --dir $R7 --tags a45,z45,a46,z46,a47,z47 --out $R7/e3.jpg
```

Gate **G5**: face by eye better in ≥ 2 of 3, none broken, preview drift ≤ 0.3 % in all, and the rest of the figure in the
256 preview not visibly different → `HEAD_FINE_ON = True`. Anything else → `False`, and the branch stays for a later look.

**E4 — aligned head-only pass, one seed per figure (≈ 12 min; no app code depends on it):**

```bash
# `post` in E1 wrote the repaired meshes $R7/a45-full-rep.glb and $R7/c45-full-rep.glb
$PYA $T headcrop --face $R7/fig-face.json  --mesh $R7/a45-full-rep.glb --cut $R7/fig-cut.png  --out-mesh $R7/h1.glb --out-image $R7/h1.png
$PYA $T headcrop --face $R7/fig2-face.json --mesh $R7/c45-full-rep.glb --cut $R7/fig2-cut.png --out-mesh $R7/h2.glb --out-image $R7/h2.png
printf '%s\n' '{"id":9,"cmd":"load"}' \
 '{"id":1,"cmd":"run","image":"'$R7'/h1.png","mesh":"'$R7'/h1.glb","out":"'$R7'/h1-us.ply","seed":45}' \
 '{"id":2,"cmd":"run","image":"'$R7'/h2.png","mesh":"'$R7'/h2.glb","out":"'$R7'/h2-us.ply","seed":45}' '{"id":3,"cmd":"shutdown"}' | W
```

Differences from round 6's H1: input is the **refined** head, the cube contains the whole hat, photo crop and mesh crop
show the same content so both are normalised the same way. Gate **G6**: the face in both head-only results is clearly
better than every whole-figure candidate of that figure (operator and user agree) → round 8 builds the graft; otherwise
head-only refinement is closed for this model.

**E5 — through the page, on FIG2 (≈ 27 min):** restart the page (`bash $APP/start.sh`), on the phone: FIG2's coarse entry →
tick 臉多試幾次 (move the box if needed) → 3 次 → 二次精修; leave the page; when Telegram reports, open the entry, choose
another face → 「改用這個臉」. Gate **G7**: total time within ± 25 % of the plan line shown before starting (after putting
E0's numbers into `GUESS`), peak ≤ 20 GB, exactly one result entry + one after the switch, the strip shows three faces
with the same framing, the switch did no sampling (log), both results watertight with the usual guard verdict.

**Fetch `$R7` completely, then stop the pod and remind the user to terminate it.**

| Part | Minutes (guess S 250 s, D 90 s, P 20 s) |
|---|---|
| Setup, GD | 15 |
| E0 | 11 |
| E1 (8 samples, 8 previews, 8 full decodes) | 48 |
| E2 (3 × 50 steps, 3 × guidance 3) | 23 + 14 |
| E3 | 14 |
| E4 | 12 |
| E5 | 27 |
| **Total** | **≈ 164 min ≈ 2.7 h ≈ US$0.60** |

If time runs short, cut in this order: E3 → E2 guidance → E4 → E2 steps. E0, E1 and E5 must happen. Results go to
`docs/gpu-results-round7.md` in the format of round 6 (gate table first).

---

## 10. What is not verified

- S / D / P split and therefore every time and price on the page (E0).
- That a head-box decode looks like the same region of the final repaired mesh (G1) — follows from the code (same latents,
  same cell size) but simplification to 800 k faces sits in between.
- That `PIPE._export` with a 6-number box runs at the pinned commit (read, never executed); that
  `output_type="latent"` returns what `_export` expects back.
- That seeding removes all run-to-run difference (G0).
- The detector on any figure but one, on realistic faces, on photos with several faces.
- Whether three tries are enough: the 2-in-6 failure rate is one figure, one session.
- Everything in E2–E4.
- Memory of `sample` alone (expected below today's 15 GB peak, which may come from the decode) and of two decodes in a row.

## 11. Prototype index (`scratchpad/research/r7/`)

`p1_voxels.py` (voxel sets, token pairing) · `p2_face.py`, `p2b_face.py`, `p2c_face.py` (detectors) · `p3_map.py`
(photo → mesh, head share; `p3-v.png`) · `p4_tiles.py`, `p4b_tiles.py` (consensus on the real close-ups; `p4-aligned.jpg`,
`p4-win.jpg`) · `facepick_proto.py` (depth consensus, synthetic) · `p6_carve.py` (carve number) · `p7_seed.py` (seeding recipe) ·
`dl_anime/lbpcascade_animeface.xml` (the data file, sha256 above).
