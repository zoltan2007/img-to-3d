# img-to-3d: implementation spec for round 6 — "closer to Tripo": a face that is not a mask, crisper hard surfaces, colour for viewing

> **Implementation notes (2026-12-22, round 6 Phase A implemented).** Built in the order of §10, steps 1–7, on branch `dev`. **Phase B (Direct3D-V3) and Phase C (上色) are not built**: `docs/gpu-results-round6.md` does not exist yet, so per §6 only Phase A was done; `setup.sh`, `upstream_contract.py`, doctor and self-test are unchanged. Nothing ran on a GPU. CPU parts ran for real in `tests/test_fake.py` (122 tests, 6 new: `test_facefix_pick_and_relax`, `test_closeup_and_detail_centre`, `test_facefix_app_and_jobs`, `test_reroll_ultra`, `test_refine_subject_px_line`, `test_flatten_paint`), the page in `--fake` mode on an iPhone 13 viewport (Playwright). The bake-off scripts are in `tools/r6/` (`r6_tools.py` reuses `pod/facefix.py`, `pod/preprocess.py flatten_paint` and `render.closeup`; `r6_d3d.py`, `r6_paint.py` are the researcher's drivers, unchanged apart from their header, **never run**), with the §8 commands in `tools/r6/README.md`. `gallery_store.APP_VERSION = "2026-12-22.1"`.
>
> **After the bake-off (2026-12-22, `docs/gpu-results-round6.md`)**: F2 and H1 did not pass and stay out; D was not run
> (gated image encoder); T1 passes for objects, not for faces. Added because of what the runs showed: repair keeps separate
> parts, `score.drift` in the refinement guard, one automatic retry with the next seed (`app.refine_retry`).
>
> **Gated constants** (one line each, after the bake-off): `FLATTEN_PAINT_ON` (`pod/app.py`, `False`, gate F2); `facefix.ROUNDS`, `facefix.SIGMA_FRAC`, `facefix.RADIUS_PCT` (gate A1, §8.4).
>
> **Where the code differs from the text, and why:**
>
> 1. **臉部修平 displaces along the normal of the low-passed surface**, not along each vertex's own normal (§6.1 "displacement along the current vertex normal"). At the bottom of a narrow, deep pit (the synthetic "mouth hole", 0.45 mm wide, 0.8 mm deep) the vertex's own normal is nearly sideways; with a large `k` (radius 10 mm on the 10 mm synthetic head, `k` = 22) the first step pushed the vertex sideways, its normal flipped and the mouth stayed at −0.32 mm forever. The low-passed surface's normal is stable and is the direction "back to the surface". With it, every radius / `k` / rounds combination tried fills the mouth to −0.005 … +0.006 mm and leaves the nose at 1.497 mm. Normals are angle-weighted (trimesh's), computed from the active sub-mesh each round (area-weighted normals also left the mouth half-filled).
> 2. **Normal orientation is checked**: if the region's summed normal points away from the viewer, the mesh's faces are inside-out and all normals are flipped (otherwise "fill" would carve). `stats.flipped` records it.
> 3. **`pick_point(..., ref=None)`**: the camera can be taken from another vertex set. The front picture is rendered from `preview.glb`; the job picks on the main mesh **with the preview's camera** (`ref = preview vertices`), so the tap lands on exactly the same pixel instead of "within simplification error" of it.
> 4. **The ring shows two circles**: the outer one is the region (nothing outside moves), a thin inner one at (1 − `FALLOFF`) × radius is where it works at full strength; the hint says eyes and mouth should be inside the inner circle. Reason: on the synthetic head with the centre on the nose tip and a 7 mm radius the eye rings (which reach 6.2 mm from the centre) are partly in the fall-off zone and only go −0.40 → −0.14 mm; with them inside the inner circle (radius 10 mm) −0.40 → −0.09 mm. The §5.1 numbers were measured with the centre at the sphere's pole. Tests use radius 10 mm (unit) / 15 % (app, on a head + body of 70 mm).
> 5. **Before/after image is `files.facefix_compare` (`facefix-compare.jpg`)**, not `files.compare`: `compare` is the 二次精修 before/after, `ultra_compare()` and its label ("左：原本，右：超細") read it. 臉部修平 has its own image component (「臉部修平前後（左：修平前，右：修平後；放大點的地方）」), shown under the accordion, and the source entry gets `facefix_last` like `ultra_last`. The close-up zoom is chosen so the region fills about 70 % of the picture (`facefix.closeup_zoom`, 2–8×) instead of a fixed 5×.
> 6. **`meta.facefix.centre_n`**: the centre is also stored normalised (bbox centre 0, longest side 1). `detail_centre()` (used by `write_outputs` for `detail_sheet(centre=…)`) walks `fixed_from` / `refined_from` and converts `centre_n` into the current mesh's frame — a refined mesh comes back in a different frame, so raw coordinates could not be inherited.
> 7. **Result line**: 「…最多填了 0.6 mm（以最長邊 80 mm 計）」 uses the entry's print size, not a fixed 150 mm. The line is in the result text / gallery detail of the new entry; the extra Markdown under the accordion only appears on the **source** entry (「上次修平存成 `…`」), to avoid printing it twice. Strength and mode are listed after it.
> 8. **"Nothing to fill" and "tap on the background" are `gr.Error`s** raised before any entry folder exists, so the job ends as failed with exactly those sentences and no entry is created. The tap handler (`facefix_tap`) shows 「沒有點到模型，再點一次。」 without an error dialog.
> 9. **Front picture rendered lazily**: `entry_extras` only shows the accordion (closed); `facefix_open` renders `facefix-front.jpg` (cached, invalidated by the mesh's mtime) when it is opened, so changing entries in the gallery does not cost a 768-px render each time. `facefix-front.jpg` is in `ZIP_SKIP`.
> 10. **No repair after a fix of a closed mesh**: if the source mesh was watertight and the fixed one is still manifold (`pp.is_manifold`), `write_outputs` runs with `repair=False` (`meta.facefix.repaired = false`); otherwise the normal repair path. Same as §6.1, recorded in meta.
> 11. **`render._raster` skips triangles entirely outside the canvas.** In zoomed renders the off-screen triangles were clamped to the border and still rasterised over their full on-screen span: a 6× close-up of an 82 k-face mesh took 13 s, now 2 s. Output is identical (such triangles cannot contain a pixel centre); `detail_sheet` benefits too.
> 12. **`preprocess.flatten_paint` returns `(rgba, frac, why)`** — the third value is the reason when it refuses (`frac == 0`, `frac > 0.5`, empty middle, box too small), and the input comes back unchanged. Lab distances are on the CIE scale (OpenCV's 8-bit Lab is converted: L × 100/255, a/b − 128), so `de = 18` is 18 CIE units; the prototype used raw 8-bit units, where L was stretched 2.55×. Marks are limited to opaque pixels; transparency is never changed.
> 13. **A5 plumbing**: `submit_ultra` / `submit_gultra` take `flat, flat_tap, flat_pct`; when `FLATTEN_PAINT_ON` and the box is ticked, the flattened image is written once at submit time and handed to the job as an input file (so a re-run from the history uses the same picture). The box is a square of half-width `flat_pct` % (5–30, default 12) of the cut-out subject's long side around the tap on `cutout.png`. With the flag off the checkbox is hidden and a ticked value is ignored. `refine_ultra(image=…)` stores it as `cutout-refine.png`, `params.image = "flattened"`, `meta.ultra.image`, `files.refine_input`; scoring keeps using `cutout.png` (tested).
> 14. **A2**: two submit functions, `submit_reroll(gid, longest_mm, b_state)` (single tab, job `ultra`) and `submit_greroll(gid, mm)` (gallery, job `gultra`). `refine_ultra(seed=…, engine=…)`: `params.seed_from` records the source seed; `meta.ultra` gains `engine`, `seed`, `reroll`, `image`; `ultra_md_line` says 「換了種子（N）」. `REFINE_ENGINES = ("ultrashape",)`; any other engine → 「這台沒有「…」這個精修引擎」. A re-roll of an entry that was refined from a flattened photo re-uses that photo. `can_reroll` hides the button when the source entry was deleted.
> 15. **A4**: the sentence is also appended to the re-roll line (same photo, same limit). `subject_px` reads the alpha bbox (threshold 128) of `cutout.png`.
> 16. **`can_facefix`** treats an entry without `params.preset` (older entries) as 精細; multi-view entries are allowed (the front picture uses the entry's score view).
> 17. **Timing claim**: the page says 「通常不到一分鐘」 instead of 「幾秒鐘」. The relaxation itself is < 1 s (0.2–0.6 s for 7–14 k active vertices), but the new entry goes through `write_outputs` (STL, report, wall thickness, thumbnail, score, detail sheet): 11 s on an 82 k-face synthetic figure here; **not measured on a real 800 k-face mesh**.
> 18. **Not built from §6.1–6.4**: nothing. Left as specified: no face detection, no automatic 臉部修平, `can_ultra` unchanged (no refine-of-refined), the UltraShape worker unchanged.
>
> **Paths in the text below**: `scratchpad/…` is the researcher's sandbox (not in the repository). The three r6 scripts are now `tools/r6/`; `groove_proto.py` and the prototype images were not copied (the synthetic head lives on as `_r6_head()` in `tests/test_fake.py`).
>
> **Environment notes for whoever runs the tests next**: the test venv must match `pins-a.txt` (one test compares), use `manifold3d==3.5.4` (4.0 raises `ManifoldError` instead of returning an invalid manifold, which breaks `test_split_rejects_open_mesh`; the pod installs 3.5.4), and on Linux pymeshlab needs `libOpenGL.so.0` (`apt-get install libopengl0`). `download.pytorch.org` was not reachable from the build sandbox; torch came from PyPI.


Destination in the repository: `img-to-3d/docs/spec-round6.md` (the implementer adds an "implementation notes" block on top, as in the earlier specs).

Researched 2026-12-22 against the repository at HEAD `4e3cf14` (116 tests). Nothing in the repository was modified. No downloaded third-party model code was imported or executed; upstream code was cloned and **read** only. The sandbox has no GPU.

**Reachable from here:** `github.com` (git clone), `raw.githubusercontent.com`, `pypi.org`, and a web-search tool. **Not reachable:** `arxiv.org`, `huggingface.co`, `tripo3d.ai` (blog, docs, developer docs), `voxelmatters.com`, `80.lv`, `openaccess.thecvf.com`. Every claim about a paper, a model card or a Tripo page therefore rests on search-result summaries and is labelled `[WEB-S]`; none of those pages was opened. Tripo's web app, API and client were not touched in any way.

**Evidence labels**

- **[SRC path:line]** read in source. Paths starting with `pod/` are this project; paths starting with `ext/` are upstream clones under `scratchpad/ext/` at the commits in §14.
- **[WEB-S url]** search-result summary of that page on 2026-12-22 (page itself not opened). Vendor press releases are marked "vendor claim".
- **[PYPI]** registry JSON fetched directly.
- **[GPU-RUN]** measured on the real pod on 2026-11-30, from `docs/gpu-results-2026-11-30.md`. I did not measure these.
- **[PROTO]** measured here on CPU with a throw-away prototype on synthetic shapes (`scratchpad/research/proto/groove_proto.py`, `scratchpad/research/r6/r6_tools.py`; they import only this project's `pod/render.py`).
- **[INFER]** my inference from the evidence next to it.
- **[UNVERIFIED]** could not be checked here; each one that matters is tied to a bake-off run in §8.

---

## 0. Summary of decisions

**Theme.** Round 5 proved that the second pass is the lever. Round 6 (a) repairs what that second pass gets wrong on painted faces, (b) tries the one new open refiner that works the way Tripo's public research says Tripo works — high-resolution sparse voxels instead of a small latent set — and adopts it only if a short bake-off shows crisper edges on a real card, and (c) adds colour as a viewing aid that never touches the STL. Nothing is retrained and the page keeps saying so.

| # | Item | Decision | One-line reason |
|---|---|---|---|
| A1 | **臉部修平**: tap the face on a front render → fill carved grooves inside that region only (convex features untouched) → new gallery entry, new STL | **In. Sure thing, CPU only, no GPU needed to build or test** | On a synthetic head: carved eye ring −0.40 → −0.09 mm, mouth pit −0.77 → −0.01 mm, nose height unchanged 1.50 mm, forehead unchanged, 0.8 s for 41 k vertices [PROTO]. Plain smoothing of the same region flattens the nose to 0.3–0.7 mm [PROTO] |
| A2 | **換個種子再精修**: re-run the refiner on the same source with another seed | **In**, tiny | The refiner starts from pure noise and only takes voxel positions from the coarse mesh [SRC ext/UltraShape-1.0/ultrashape/pipelines.py:748-763], so a new seed is a genuinely different face; the outline score cannot rank faces (95.7 → 95.9 [GPU-RUN]), so the user picks |
| A3 | Refining twice in a row (UltraShape on its own output) | **Skip** | Same reason: nothing but 128³ voxel occupancy is carried over [SRC ext/UltraShape-1.0/ultrashape/utils/voxelize.py:3-30], so pass 2 ≈ another seed of pass 1 |
| A4 | A line in the 二次精修 plan: how many pixels of the photo the refiner will actually use (subject long side vs. 870 px) | **In**, tiny | UltraShape shrinks the subject to 1024 × 0.85 = 870 px [SRC ext/UltraShape-1.0/ultrashape/preprocessors.py:67, 90; configs/infer_dit_refine.yaml:59]; subject size was the strongest lever measured [GPU-RUN E3]; Tripo H3.5 exposes an input-upscaling option [WEB-S] |
| A5 | **先把臉上的彩繪抹平再精修** (inpaint eyes/brows/mouth to skin colour in the refiner's copy of the photo) | **Built, switched off; switched on only if bake-off run F2 passes** | Attacks the cause instead of the symptom, costs 30 lines, but nobody has shown it works [UNVERIFIED] |
| B | **Direct3D-V3 1.1** (DreamTech, released 2026-11-19, MIT code) as a second refiner engine 「超細・銳利」 | **In as Phase B, gated by bake-off runs D1/D2** | The only new open model that takes *our coarse mesh + image* and denoises raw SDF voxels at 1024³/1536³ with no VAE [SRC ext/Direct3D-V3/README.md:49, direct3d/pipeline.py:192-266]; community reports put the 1024 stage at 7.5–10 GB [WEB-S]. Needs real flash-attn, two small CUDA builds and gated DINOv3; nothing about it has run on our stack |
| C | **上色（只給看的）**: Hunyuan3D-2.0 Paint → colours transferred to the full-detail mesh as vertex colours → `…-color.glb`; STL unchanged | **In as Phase C, last, gated by bake-off run T1** | The repository it lives in is already installed at the pinned commit [SRC pod/setup.sh:30-31]; no Blender module needed (2.1's painter needs `bpy`, which has no Python 3.12 wheel [PYPI]); official total for shape + texture is 16 GB [SRC ext/Hunyuan3D-2/README.md:126] so it should fit every card the user owns [INFER] |
| D | Hunyuan3D-2.1 PBR paint, TRELLIS.2 texturing, UltraTex, MV-Adapter | **Later** (ranked in §5.5) | 2.1 paint: 21 GB and `bpy` [SRC ext/Hunyuan3D-2.1/README.md:81, hy3dpaint/DifferentiableRenderer/mesh_utils.py:17]. TRELLIS.2 texturing: the whole TRELLIS.2 path has never run here and needs real nvdiffrast (non-commercial). UltraTex: four weeks old, licence unknown |
| E | **局部精修** (crop the head, refine it alone at full token budget, graft it back) | **Later — but re-judged: no longer "a trap". One 6-minute bake-off run (H1) decides whether next round builds it** | With a voxel-anchored refiner the crop comes back in known coordinates, so the registration problem of round 5 §4.6 is gone [INFER from SRC]; the graft is still real work (§5.6) |
| F | Post-process edge sharpening of the finished mesh | **Skip** | pymeshlab's feature-preserving "two-step" filter wrecked the smooth head of the synthetic test while "sharpening" [PROTO]. Crisp edges have to come from the generator's resolution, not from a filter |
| G | Clay / normal-map version of the photo as the refiner's conditioning image (what Direct3D-V3's README recommends) | **Later** (session 2 of the bake-off if B passes) | Needs an image-editing model (the upstream default is under a research-only licence; an Apache-2.0 alternative exists [WEB-S]) — a sixth model family. It is also the principled answer to "paint vs. relief", so it is first on the list after this round |
| H | Hi3D v1.0, TRELLIS.2 as generator, TripoSF, DetailGen3D, Hunyuan3D 2.5/3.x, Tripo's own models | **Skip / not available** (table in §4) | Unchanged since round 5, or closed |
| — | New Python dependencies | Phase A: none. Phase B (venv B): none new if flash-attn is already real; two CUDA extensions built from the Direct3D-V3 clone. Phase C (main venv): `xatlas`, `pygltflib`, `pybind11`, two extensions built from the Hunyuan3D-2 clone | |

**What the user gets, in the order they will notice it**

1. A 「臉部修平」 tool that turns the "mask" face into a clean face in a few seconds, with no GPU time (A1).
2. If the bake-off agrees: a refiner choice whose rifle edges and panel lines are crisper (B), and a colour version to look at next to the grey one (C).
3. An honest line that says when the photo itself is the bottleneck (A4), and a one-tap "try another seed" (A2).

**What this round cannot do, and the page keeps saying so:** it does not make any model smarter; the back is still a guess; colour is generated, not measured, and is for looking only; a Tripo-class result on every input is not promised — Tripo's production models are closed and trained on data nobody outside has.

---

## 1. How Tripo does it (public evidence)

Tripo is the product of VAST. **Its production stack is not public**: no paper describes "Tripo 3.0", "H3.1" or "H3.5" as systems, the weights are closed, and training data and model size are known only from interviews that contradict each other. What *is* public is a line of research papers and open releases from the same team, plus release notes. The table separates the two.

### 1.1 What is documented

| Technique | Public source | What it says | Used in the product? |
|---|---|---|---|
| **TripoSG** — vecset VAE + large rectified-flow transformer | Repository README [SRC ext/TripoSG/README.md:21-36]; paper arXiv 2502.06608 [WEB-S] | VAE supervised with SDF loss + surface-normal guidance + eikonal loss "for sharp geometric features"; trained on **2 million curated image–SDF pairs**; open release is 1.5 B parameters, 2 048 latent tokens, MIT | The open model is a research release (last commit 2025-04-18). The product's lineage from it is [INFER] |
| **SparseFlex / TripoSF** — sparse-voxel isosurface at 1024³ | README [SRC ext/TripoSF/README.md:19-43]; ICCV 2025 oral, arXiv 2503.21732 [WEB-S] | Flexicubes-style surface on a *sparse* voxel grid near the surface; up to 1024³; trained from rendering losses (so it does not need watertight training meshes); open surfaces and interiors; VAE + rectified-flow transformer in the paper | **Yes, by VAST's own statements**: Tripo 3.0 "is built on an enhanced iteration of TripoSF, which leverages SparseFlex" (press release 2025-08-20, vendor claim [WEB-S businesswire.com/news/home/20250820723593]); the founder calls SparseFlex "a brand-new representation developed by our team" [WEB-S voxelmatters.com]. Open part: **VAE only**, no generator [SRC ext/TripoSF/README.md:35-36], last commit 2025-04-07 |
| **DetailGen3D** — a separate geometry-enhancement stage | README [SRC ext/DetailGen3D/README.md:45-59]; arXiv 2411.16820 [WEB-S] | A rectified flow *in latent space* from a coarse shape to a fine one ("data-dependent flow"), token matching to keep the two aligned, trained on coarse/fine pairs made to look like generator output; meant for TripoSR/InstantMesh-grade input | **Not stated anywhere.** That VAST researched a refinement stage at all is evidence that coarse-then-detail is in their toolbox; whether the product runs one is [INFER]/unknown |
| **Tripo 3.0** (beta 2025-08, launch 2025-09) | Changelog and blog [WEB-S docs.tripo3d.ai/get-started/changelog.html, tripo3d.ai/blog/introducing-tripo-new-algorithm3] | "completely redesigned geometry and texture pipeline", "crisper edges, cleaner surfaces", Ultra mode up to 2 M polygons | Vendor claims, no benchmark |
| **H3.1 / Smart Mesh P1.0** (2026-03) | Press releases [WEB-S newsfilecorp.com/release/289194, techbullion.com] | H3.1: high-fidelity line, 1.5–2 M polygons. Smart Mesh: "native 3D diffusion" that emits low-poly quad meshes directly in ~2 s; 80.lv ties it to VAST's SIGGRAPH research "Nexus" [WEB-S 80.lv] | Vendor claims |
| **H3.5** (preview 2026-11-25, launch 2026-12-08) | Press release, trade press, developer docs [WEB-S prnewswire.com/…302958826, all3dp.com, 3dprintingindustry.com, developers.tripo3d.ai/en/models/v3-5] | Positioned for **3D printing**: watertight manifold output, printability check + auto-fix, "lettering as actual geometry in the right place", better faces, up to 2 M faces (5 M with detailed geometry), **an input-upscaling option**, local regeneration on high-poly meshes, upgraded texturing | Vendor claims; All3DP notes no test method was published |
| **Texturing** | Developer docs [WEB-S developers.tripo3d.com/en/models/texture]; MV-Adapter arXiv 2412.03632 [WEB-S] | Product: "Texture v3.5" with de-lighting, HD and 8K tiers; a newer model outputs base colour + metallic-roughness + normal maps. Research: MV-Adapter (multi-view-consistent image generation, back-projection and blending onto a UV map) powers the texture step of the public TripoSG demo | Product pipeline is **closed**; a third-party paper notes Tripo's PBR models are closed-source [WEB-S arXiv 2511.19437]. MV-Adapter being the product's texturer is [INFER] at best |
| **Model scale** | Interviews | "over 200 billion parameters" in one article, "20-billion-parameter model" in a later founder Q&A [WEB-S itiger.com/news/1138581647, founderoo.co] | Contradictory; treat as unknown |
| **Training data** | — | Nothing published for the product. The only number is TripoSG's 2 M curated pairs | Unknown |

### 1.2 What that adds up to (my reading, labelled)

1. **Resolution of the representation is the main thing.** Vecset models (TripoSG, Hunyuan3D-2.x, our first pass) describe a whole object with 2–4 thousand latent tokens; edges come out rounded because the decoder is a smooth field. SparseFlex-class models spend their capacity only near the surface on a 1024³ grid and extract the mesh with an isosurface method that can place vertices on creases. Tripo moved its product onto that family in 3.0 by its own account. [documented lineage + INFER on effect]
2. **Print-readiness and faces are now product goals** (H3.5), not side effects.
3. **Texture does a lot of the visual work.** A textured render hides soft geometry and *is* the eyes on a figure. Our grey mesh is compared against that.
4. **Data.** A commercial team curating millions of assets, including many characters and figures, will beat any open checkpoint on anime figures regardless of architecture. [INFER; no number published]
5. Nothing public says how Tripo keeps painted eyes from becoming relief. The two public ideas that address it are *normal maps as the bridge between image and geometry* (Hi3DGen, arXiv 2503.22236 [WEB-S]) and *conditioning the refiner on a clay/normal rendition of the photo* (Direct3D-V3's README [SRC ext/Direct3D-V3/README.md:51-55]).

### 1.3 Technique → our weakness → can we run it?

Weaknesses: **W1** no colour, **W2** mask-like face, **W3** soft hard-surface edges, **W4** missing panel lines, **W5** surface not as clean.

| Technique (Tripo or its public research) | Addresses | Open implementation that fits 24 GB? |
|---|---|---|
| Sparse-voxel / native-voxel geometry at 1024³+ (SparseFlex) | W3, W4, W5 | TripoSF: VAE only — **no**. Same family, open, with weights: **Direct3D-V3** (mesh + image → 1024³/1536³ SDF; fits by community reports [WEB-S]) → §4, Phase B. TRELLIS.2 (image → O-Voxel 512–1536; "≥ 24 GB" official; scripted here, never run). Hi3D v1.0 (validated on 96 GB only [SRC ext/Hi3Dv1.0/docs/installation.md:20]) |
| A second, detail-only stage (DetailGen3D) | W2, W4 | DetailGen3D itself targets much coarser input than ours → no. We already have the equivalent (UltraShape); Direct3D-V3 is a cascade of such stages |
| SDF + normal + eikonal VAE supervision (TripoSG) | W3 | Already in the open TripoSG we ship; our measurements prefer Hunyuan3D-2.1 for whole-shape fidelity (89.5 vs 50.6 [GPU-RUN E0]) |
| Input upscaling before generation (H3.5 option) | W2, W4 | Yes — Real-ESRGAN is installed; today it only fires below 400 px [SRC pod/preprocess.py:30]. A4 tells the user when it matters; automatic upscaling for the refiner is §9 "Later" |
| Multi-view texture diffusion + UV baking (MV-Adapter; product "Texture v3.5") | W1 (and hides W2) | Hunyuan3D-2.0 Paint (same idea, already-installed repo, ≈ 16 GB with shape) → Phase C. MV-Adapter itself: SDXL + nvdiffrast stack, not chosen |
| De-lighting the photo before texturing (product docs) | W1 | Hunyuan3D-2.0 Paint ships a de-light model and applies it by itself [SRC ext/Hunyuan3D-2/hy3dgen/texgen/pipelines.py: `Light_Shadow_Remover`] |
| Printability check + auto-fix (H3.5) | — | We already have repair, wall-thickness analysis and the guard |
| Smart Mesh (direct low-poly quad generation) | — | Irrelevant for printing |
| Curated data at scale | W2, W5 | Cannot be bought with engineering |

---

## 2. Why our result looks the way it does (diagnosis, per weakness)

**W2, the mask face.** What the refiner receives is (i) the photo, resized so the subject is 870 px, encoded by DINOv2-large at 1022 px into 73 × 73 patch tokens, and (ii) 32 768 voxel positions on a 128³ grid taken from points sampled on the coarse mesh; it then denoises from pure noise with classifier-free guidance 5.0 [SRC ext/UltraShape-1.0/configs/infer_dit_refine.yaml:8, 29, 59; ultrashape/pipelines.py:694-763; pod/worker_refine.py:139-152]. Three consequences:

- The refiner has **no geometric prior for the face except "there is surface in these voxels"**. A voxel is 1/128 of the box: 1.2 mm on a 150 mm figure. Everything finer than that comes from the image.
- The image tells it "strong dark outlines here". Models trained on renders of textured assets have learned that strong local contrast usually coincides with a crease or an edge. A painted eye is a closed dark outline on a smooth surface: the most plausible geometric explanation the model has is a groove. Same for a mouth line → slit or hole. [INFER; the mechanism is the one Hi3DGen's "normal bridging" paper and Direct3D-V3's "use a normal map or clay render as the reference" advice are built around]
- On a kneeling figure holding a rifle the head is small: at 870 px for the longest side a head is roughly 100–150 px, i.e. 7–10 DINO patches across, eyes one or two patches. The model sees "dark blobs", not eyes. More pixels on the head would help it model a face rather than engrave one [INFER; consistent with GPU-RUN E3 "subject size is the strongest lever"].

The first pass does not show the problem only because it is too coarse to carve anything (435 px input, 4 096 tokens [SRC pod/preprocess.py:599]).

**W3 soft edges, W4 missing panel lines.** UltraShape is still a vecset model: 32 768 tokens decoded by a smooth implicit field and meshed with marching cubes at 1024. It rounds creases by construction. Our own post-processing is not the culprit: QEM simplification 3.77 M → 800 k faces with normal/topology preservation [SRC pod/app.py:767-786] keeps creases well, and MeshFix does not smooth. Panel lines are 0.1–0.3 mm features — below what a 1.2 mm anchor grid plus a smooth decoder resolves unless the image evidence is very strong. The 2026-11-30 run also logged "Voxel count (24327) < Target (32768). Sampling with replacement" [GPU-RUN R1]: a quarter of the tokens were duplicates because the shape only occupied 24 k voxels.

**W5 surface cleanliness.** Partly the same resolution story, partly diffusion noise at 30 steps with fp16, partly repair (155 bad faces, 158 floaters removed [GPU-RUN]). No cheap fix identified; Direct3D-V3's results will show whether a voxel-domain model is cleaner.

**W1 colour.** We never generate any.

---

## 3. Research answers in brief

| Question | Answer | Where |
|---|---|---|
| How does Tripo get its detail? | Sparse-voxel geometry at 1024³ (documented lineage), a research track on detail refinement (documented as research), heavy texturing (documented as product features), data (undocumented) | §1 |
| Is there something new and open since 2026-11-30? | **Yes: Direct3D-V3** (2026-11-19, v1.1 retrained since) and UltraTex (texture, 2026-11). No successor to TripoSG / TripoSF / DetailGen3D / UltraShape / Hunyuan3D-2.1 / TRELLIS.2 / Hi3D v1.0. Hunyuan3D 2.5 and 3.x remain hosted-only. Tripo H3.5 launched 2026-12-08 (closed) | §4 |
| Why the mask face, and what fixes it? | §2. Fix now: fill the grooves in the face region (A1, proven on synthetic data). Fix at the source, to be tested: flatten the paint in the refiner's image (A5/F2), more pixels on the head (H1), a refiner conditioned on a clay/normal image (G) | §5.1–5.3 |
| Hard-surface crispness? | Only a higher-resolution voxel-domain generator helps (B). Post-process sharpening is harmful (F) | §5.4 |
| Colour? | Hunyuan3D-2.0 Paint, vertex colours on the detailed mesh, GLB only (C) | §5.5 |
| Refine twice / several seeds / crop-and-refine? | Twice: no. Several seeds: as a manual button. Crop-and-refine: one experiment now, build next round if it wins | §5.6 |

---

## 4. Open models as of 2026-12-22

Upstream activity was checked by cloning: last commits are UltraShape `5e8dcef` 2026-01-06, TripoSG `fc5c409` 2025-04-18, TripoSF `b97b749` 2025-04-07, DetailGen3D `acdf05e` 2025-04-18, Hunyuan3D-2.1 `82920d6` 2025-10-17, Hunyuan3D-2 `f8db630` 2025-10-28, TRELLIS.2 `75fbf01` 2026-06-05, Hi3D v1.0 `13657ad` 2026-10-24 — **none moved since the round-5 survey**. New: Direct3D-V3 `9429fd8` 2026-12-11.

| Model | Licence (flags) | Weights out? | Input | VRAM / time | Install risk on torch 2.6 / py 3.12 | Fits 24 / 20 / 16 GB | Verdict |
|---|---|---|---|---|---|---|---|
| **Direct3D-V3 1.1** (DreamTech; SIGGRAPH Asia 2026) | Code MIT [SRC ext/Direct3D-V3/LICENSE]. Weights `wushuang98/Direct3D-V3-1.1` reported MIT by third parties [WEB-S; **UNVERIFIED**, card not opened]. Image encoder is **DINOv3 (Meta licence, gated on HF)** [WEB-S]; the code reads four block outputs up to block 32 [SRC direct3d/models/image_encoder.py:6], i.e. a 32-block DINOv3 (ViT-H+ class), **not** the ViT-L that TRELLIS.2 uses [INFER]. The upstream *default* workflow also calls Qwen-Image-2.1-Turbo (research-only licence) — we do not use that path | Yes: 512, 1024, 1536 stages, safetensors [SRC README.md "Model weights"]. Sizes [UNVERIFIED] | **Coarse mesh + image** (`--coarse-mesh`); image must be RGBA when we do the cut-out ourselves [SRC direct3d/utils/image.py `prepare_image`] | Official: none; "lower `--max-tokens` (default 180 000) if you run out" [SRC README.md:151]. Community: 1024 stage ≈ 7.5–7.7 GB with an INT8 build on a 16 GB laptop card (9 min); ≈ 10.3 GB reserved at 120 k tokens; a low-VRAM workflow ran 512→1024→1536 in 190 s under 5.3 GB on an RTX 5080 [WEB-S github.com/pixelartistry/PixelArtistry-Direct3D-V3-1.1, freakyjolly.com] — all unofficial | **Medium.** `import flash_attn` is unconditional and uses the var-len kernels [SRC direct3d/models/sparse_atten.py:3, 22, 73] → the real package is required (R1's pod had none; setup.sh already knows how to fetch the prebuilt wheel [SRC pod/setup.sh:485-503]). Two small CUDA extensions in `third_party/` (plain `CUDAExtension`, no extra deps) [SRC third_party/voxelization/setup.py]. Upstream demo uses torch 2.14 / CUDA 13 [SRC README.md:59] but `requirements.txt` says `torch>=2.5`, and the 1 800 lines of code use nothing newer than `torch.device("meta")` and `load_state_dict(assign=True)` [SRC direct3d/models/checkpoint.py]. `transformers>=4.57` for `DINOv3ViTModel` — venv B has it [SRC pod/setup.sh:590]. `diffusers>=0.41` is only for the Qwen step (lazy import [SRC infer.py:14-16]) | Probably all three [UNVERIFIED on our stack] | **Bake-off D1/D2 → Phase B** |
| UltraShape 1.0 (in use) | Tencent Hunyuan 3D 2.1 Community (**not EU/UK/KR**, commercial conditions) | Yes | Mesh + image | 17.1 GB / 8 min 56 s in-app on a 3090 [GPU-RUN] | Done | 24 yes; 20 untested; 16 needs the untested reduced setting | Keep as default until D1/D2 say otherwise |
| Hi3D v1.0 (ex-Sparc3D) | Hi3D Open License 1.0 (MAU / revenue thresholds, attribution) | Yes | Mesh + image, 512/1024/1536 | Official: validated only on 96 GB [SRC ext/Hi3Dv1.0/docs/installation.md:20]. Community fork claims 12 GiB at 2048³ with streamed decoding on a 4090 [WEB-S, one data point] | **High**: `requires-python >=3.10,<3.11` [SRC pyproject.toml:24], spconv, mandatory flash-attn | Unknown | **Later**, unchanged. Direct3D-V3 is the same idea with a 10× smaller install |
| TRELLIS.2-4B | MIT (+ gated DINOv3-L; nvdiffrast non-commercial for anything textured) | Yes | Image → shape (+ PBR); also **mesh + image → PBR texture** [SRC ext/TRELLIS.2/example_texturing.py] | "≥ 24 GB" official [SRC README.md:60]; a C++ port measured 10–15 GB [WEB-S] | Scripted in `setup.sh`, **never run** | 24 by the book | Unchanged: optional generator. Its texturing pipeline is the best "Later" for colour (§5.5) |
| TripoSF | MIT | **VAE only** | — | — | — | — | Skip (no generator) |
| DetailGen3D | MIT | Yes (2025-04) | Coarse mesh + image, for TripoSR-grade input [SRC ext/DetailGen3D/README.md:45-48] | — | Low | — | Skip, unchanged |
| TripoSG | MIT | 1.5 B | Image | 6 GB | In use | all | No successor published [WEB-S]; VAST's 2026 open release is TripoSplat (Gaussians — useless for printing) |
| Hunyuan3D 2.5 / 3.0 / 3.x | — | **No** — report + hosted API only [WEB-S, two independent third-party pages] | — | — | — | — | Not available |
| Hunyuan3D-Omni / -Part | Tencent | Yes | control / part split | 10 GB | — | — | Unchanged: not detail tools |
| Stable3DGen (Hi3DGen) | MIT (TRELLIS v1 based) | Yes | Image → normal map → shape | — | spconv stack | — | Skip as a generator. Its *idea* (normals as the bridge) is why item G exists |
| UltraTex (texture, arXiv 2611.24941) | [UNVERIFIED] | `Jingzhi03/UltraTex` exists [WEB-S] | Mesh + image → PBR | [UNVERIFIED] | Unknown | Unknown | Later; already paired with Direct3D-V3 in community ComfyUI packs [WEB-S] |
| Step1X-3D, Pixal3D, Direct3D-S2 | — | — | Image | — | — | — | No news found; Direct3D-S2 is superseded by V3 from the same team |
| Research without released weights: NOFACE3D (training-free regional refinement, arXiv 2610.13050), TopoRefine (arXiv 2612.05606), SuperCarver, CraftsMan3D's refiner | — | Not confirmed [WEB-S] | — | — | — | — | Watch; NOFACE3D is independent support for item E |

**Sharp-edge / hard-surface methods specifically.** Nothing that can be bolted on: the published gains come from the representation (SparseFlex, O-Voxel, raw SDF voxels) or from training data with many sharp edges (Hi3DGen's DetailVerse [WEB-S]). There is no released "edge sharpener" model.

**Geometry-from-normal approaches that separate paint from relief.** Hi3DGen (image → estimated normal map → geometry) and Direct3D-V3's recommended workflow (image → *edited* normal map or clay render → refiner) are the two public ones. Neither ships a light, permissively licensed image-to-normal step: Hi3DGen's is tied to its own stack; Direct3D-V3's default is Qwen-Image-2.1-Turbo under a research licence, with a hosted commercial model as the "best" option and Lotus-2 named as an alternative [SRC ext/Direct3D-V3/README.md:51-55, docs/reference-images.md]. Note the direction of the upstream prompt: it asks the editor to turn **linework into raised relief** [SRC ext/Direct3D-V3/assets/prompt_normal.txt] — good for armour engraving, exactly wrong for painted eyes. An editor would need our own prompt ("eyes, eyebrows and mouth are paint on a smooth surface"). That is item G.

---

## 5. Research answers, item by item

### 5.1 The face: fix the symptom now (A1)

Region-limited relaxation that **only moves vertices outward**:

1. The user taps the face on a front render of the mesh. The tapped pixel gives a 3D point on the surface (front-most vertex under the pixel) and a radius gives a ball around it.
2. Inside the ball, repeat: low-pass the surface (uniform Laplacian, k iterations, k chosen so the filter scale is 9 % of the radius), take for every vertex the displacement along its normal from the current to the low-passed surface, **keep only positive values**, apply them with a smooth falloff towards the rim.

A groove is a place where the low-passed surface lies *outside* the real one → it gets filled. A nose, lips, an eyelid ridge lie outside their low-passed version → zero displacement, untouched. [PROTO] on a 10 mm-radius head with a 1.5 mm nose, 0.4 mm ring grooves (eye outlines), 0.3 mm pits and a 0.8 mm "mouth hole", mean edge 0.19 mm:

| Variant | ring | pit | mouth | nose | forehead | max move |
|---|---|---|---|---|---|---|
| input | −0.40 | −0.30 | −0.77 | 1.50 | 0.000 | — |
| fill-only, k 12 × 20 rounds | −0.09 | −0.08 | −0.01 | **1.50** | 0.000 | 0.63 mm |
| fill-only, k 12 × 40 rounds | −0.07 | −0.08 | −0.01 | 1.50 | 0.000 | 0.63 mm |
| plain smoothing, k 12 × 6 | −0.23 | −0.23 | −0.11 | **0.74** | −0.022 | 0.76 mm |
| plain smoothing, k 20 × 8 | −0.31 | −0.33 | −0.12 | **0.31** | −0.049 | 1.18 mm |

0.8 s for 20 rounds on 41 k vertices. A render of the same test (`scratchpad/research/r6/strip.jpg`) shows the grooves reduced to a faint trace with the nose intact, and plain smoothing erasing the whole face. Hence: fill-only is the default; plain smoothing stays as a second choice labelled 「整個磨平」.

Why this is the right first fix for *this* user: a single-colour print of a figure wants the eyes as a smooth surface (that is how painted figures are sculpted). It is deterministic, previewable, costs no GPU time, and works on any entry, including ones refined before this round. What it does not do: it does not add a sculpted eye; raised artefacts (a ridge where an eyelash was painted) are left alone in fill mode.

Rejected alternatives for the cure: *blending the coarse face back in* — the first-pass face is a featureless lump [README example], so this throws away the nose and chin the refiner got right. *A face-specific model pass* — no open model for stylised 3D faces conditioned on a figure photo. *Automatic face detection* — an anime-face cascade exists, but a tap is one gesture, always right, and needs no extra file; revisit if the user asks.

### 5.2 The face: fix the cause, to be tested (A5 → bake-off F2)

Give the refiner a copy of the photo in which the face carries no relief cue: inside a box around the face, classify skin (close in Lab colour to the median of the brighter pixels in the middle of the box), take everything skin *encloses* (holes of the skin mask: eyes, brows, mouth, blush marks — but not the fringe, which touches the box border), dilate by 2 px and inpaint (OpenCV Telea). Works on a synthetic face [PROTO `r6_tools.py flatten`; trivially, the test image is flat-coloured]. Whether UltraShape then produces a clean face or simply a featureless one, and whether real skin shading confuses the classifier, is unknown → run F2. The code is 30 lines and ships switched off (`FLATTEN_PAINT_ON = False`).

Two more cause-side levers, experiment-only this round:

- **Lower guidance** (5.0 → 3.0) so the image pushes less. One optional run (F3) if time allows; expectation low — it weakens *all* detail.
- **More pixels on the head** → §5.6 (H1).

### 5.3 The face: the principled version (G, Later)

A clay or normal-map rendition of the photo made by an instruction-following image editor, with a prompt that says what is paint, fed to the refiner instead of the photo. Direct3D-V3 documents the gain on engraved detail and ships prompts [SRC ext/Direct3D-V3/docs/reference-images.md]. Candidates for the editor: FLUX.2 klein 4B (Apache-2.0, ≈ 8–13 GB [WEB-S]), Z-Image-Edit (same family as the Z-Image-Turbo we already run; licence not confirmed [WEB-S]). Not this round: a sixth model family, prompt work, and an editor can also *invent* geometry. It becomes the top item of round 7 if Phase B lands.

### 5.4 Hard-surface crispness

- **What works:** generating at higher geometric resolution in a representation that does not blur — §1.2 point 1. The only candidate that takes our existing coarse mesh is Direct3D-V3 (Phase B). Its v1.1 note claims "more clearly defined surface patterns, such as engravings on armor" [SRC ext/Direct3D-V3/README.md "Version 1.1"]; its paper reports a small win over UltraShape on a shape-image alignment metric and a user study [WEB-S] — authors' numbers.
- **What does not:** post-process sharpening. pymeshlab `apply_coord_two_steps_smoothing` (normal filtering with a crease threshold, then vertex fitting) at its usual settings destroyed the smooth head of the test figure [PROTO `r6_tools.py crisp`, 4th panel of `strip.jpg`]. A filter cannot know which soft edge was meant to be sharp. Skip.
- **Our own pipeline is not rounding edges** (§2), so there is nothing to recover by retuning simplification or repair. One thing worth a line in the notes: the refined mesh is simplified from ≈ 3.8 M to 800 k faces; at 150 mm that is ≈ 0.35 mm average edge length — below what an FDM or resin service resolves in practice.
- **Octree 1536 for UltraShape:** does not fit 24 GB by upstream's own report (round 5 §4.5). Not revisited.

### 5.5 Colour

| Option | Licence | VRAM | Install on our stack | Quality expectation | Verdict |
|---|---|---|---|---|---|
| **Hunyuan3D-2.0 Paint** (`hy3dgen.texgen`, turbo weights + de-light model) | Tencent Hunyuan 3D 2.0 Community (**not EU/UK/KR** [SRC ext/Hunyuan3D-2/LICENSE:3]) — same family the user already accepted | "6 GB shape, 16 GB shape + texture in total" [SRC ext/Hunyuan3D-2/README.md:126] → painter alone ≈ 10–12 GB [INFER]; has `enable_model_cpu_offload` [SRC hy3dgen/texgen/pipelines.py] | Repository already cloned at the pinned commit; two builds (`custom_rasterizer` CUDA extension, `differentiable_renderer` pybind11 module), `xatlas`, `pygltflib`; **no `bpy`** | Six views (front, right, back, left, top, bottom) generated at 512 px and enlarged to 2048 before baking [SRC hy3dgen/texgen/pipelines.py:40-45, 224-227] → colours and large patterns right, small print soft. Enough to "see the figure in colour"; not Tripo's HD texture | **In (Phase C)** |
| Hunyuan3D-2.1 Paint (PBR) | Tencent 2.1 Community | 21 GB official [SRC ext/Hunyuan3D-2.1/README.md:81]; a community reduced path ≈ 13 GB [WEB-S] | `import bpy` at module level [SRC hy3dpaint/DifferentiableRenderer/mesh_utils.py:17]; `bpy` wheels exist only for cp310/cp311/cp313, **never cp312** [PYPI]; plus `basicsr`/`realesrgan`, `pytorch-lightning`, upstream tested on Python 3.10 | Better (PBR, more views) | **Later.** Would need a stub for `bpy` and our own OBJ → GLB step; too much for the gain this round |
| TRELLIS.2 texturing (`Trellis2TexturingPipeline`) | MIT + DINOv3 (gated) + nvdiffrast (non-commercial) | Loads one sub-model at a time by default [SRC ext/TRELLIS.2/trellis2/pipelines/trellis2_texturing.py:48, 98-104]; 1.3 B texture flow → probably < 16 GB [INFER] | Needs the whole TRELLIS.2 install (never run here), a **real** nvdiffrast (we ship a stub [SRC pod/setup.sh:516]) and the user's HF token | 3D-native colour at 1024³: no seams, the back is consistent; PBR; GPU UV unwrap handles big meshes | **Later — first choice for a better painter** once TRELLIS.2 has run at all |
| UltraTex | unknown | unknown | unknown | PBR, 2026-11 | Later, watch |
| MV-Adapter (what VAST's public demo uses) | Apache-2.0 [UNVERIFIED] | SDXL-class | New stack (SDXL, nvdiffrast) | Similar to Hunyuan paint | Skip |
| Projecting the photo onto the front | — | 0 | none | Front = the photo, back = smear; the 2-px registration error of the outline matcher puts eyes 1–2 mm off | Skip |

**How it fits a print-first tool.**

- The STL is never touched. Colour is one extra button on a finished entry and writes extra files into that entry.
- The painter needs a UV atlas, and `xatlas` on an 800 k-face mesh takes far too long; upstream's own demo reduces to 40 000 faces before painting [SRC ext/Hunyuan3D-2/hy3dgen/shapegen/postprocessors.py:123, gradio_app.py:282]. So: paint a 40 k-face copy, then **transfer the colours to the full-detail mesh as per-vertex colours** (sample the textured low-poly surface densely, nearest-neighbour lookup for each high-poly vertex; the painter returns the mesh in the same coordinates it was given [SRC hy3dgen/texgen/differentiable_renderer/mesh_render.py:228-231, `save_mesh(self.mesh_copy, …)`]). 400 k vertices ≈ a 630 × 630 texture's worth of colour samples on the surface — in line with what the 512 px views contain. Result: one GLB that has the fine geometry *and* the colour, which is what a Tripo render shows.
- Honest label on the page: 「顏色是模型畫的（背面是猜的），只給看；列印用的 STL 不變」.

### 5.6 Multi-pass and ensembles

| Idea | Verdict | Reason |
|---|---|---|
| Refine twice | Skip (A3) | Nothing carries over except occupancy at 128³ |
| Refine N seeds, pick by score | **Manual version In (A2)**; automatic Skip | The score is outline-only; refined candidates differ in the face, which it cannot see; each costs 9 minutes |
| Coarse by Hunyuan → UltraShape → Direct3D-V3 | Experiment (D3, optional) | Third parties report Direct3D-V3's authors name Hunyuan3D-2.1 or UltraShape output as the intended starting mesh [WEB-S comfyui-wiki.com]; costs both refiners' time |
| **Crop-and-refine the head** | **Later, decided by H1** | See below |

**Crop-and-refine, re-judged.** Round 5 called part-wise work a trap for four reasons: part detection, unknown scale/pose of a separately generated part, registration, seam-free fusion. With a refiner that is anchored to voxels of the input mesh, three of the four disappear: the "part" is just the coarse mesh cut by a cylinder around a tapped point, the image is the matching crop, and **the output comes back in the crop's own normalised box, whose transform we chose** — no ICP. What a head crop buys: the head fills the 128³ anchor grid (voxel ≈ 0.2 mm instead of 1.2 mm on a 150 mm figure), all 32 768 tokens are distinct instead of 25 % duplicates, and the face gets ≈ 5× the pixels. [INFER from SRC ext/UltraShape-1.0/ultrashape/utils/voxelize.py:3-30, preprocessors.py:67] It may equally make the engraving *worse* (the model now sees the painted eyes very clearly). That is exactly what one run shows.

What remains hard is the graft: both meshes must be closed, the head is swapped in with a boolean (`manifold3d`, already a dependency) inside a ball, and a seam ring of up to a voxel's width at the neck has to be relaxed. Two to three days of work with its own failure modes — not this round. H1 only produces the refined head and a close-up; if it is clearly better than the face of the whole-figure refinement, round 7 builds the graft.

---

## 6. Design

Three phases. **Phase A needs no GPU to build or test and is built regardless of the bake-off.** Phases B and C are built only if their gate passed; the orchestrator records the gates in `docs/gpu-results-round6.md` (format in §8.5). If that file does not exist when the implementer starts, build Phase A only and stop.

Conventions carried over: every heavy action is a job on the existing `JobManager` (`pod/jobs.py`); new models go through the GPU arbiter; third-party code runs at a pinned commit and every call site has a contract entry; fake mode covers every path; UI text is Traditional Chinese (Taiwan), phone first; `.py` files UTF-8.

### 6.1 Phase A1 — 臉部修平 — new file `pod/facefix.py` (NumPy, SciPy, trimesh, `render`; no torch)

Reference implementation, tested on synthetic data: `scratchpad/research/r6/r6_tools.py` (`pick_point`, `relax`). Port those two functions; the differences from the script are listed here.

```python
SIGMA_FRAC = 0.09        # low-pass scale = 9 % of the region radius
FALLOFF = 0.4            # weight goes 1 → 0 over the outer 40 % of the radius
ROUNDS = {"light": 8, "normal": 20, "strong": 40}
K_MAX = 60               # Laplacian iterations per round, upper bound
BACK_DOT = -0.2          # vertices whose normal points away from the viewer more than this are never moved
RADIUS_PCT = (3, 15, 7)  # slider min, max, default: region radius as % of the mesh's longest side

def pick_point(mesh, az, el, size, x, y) -> (xyz, view_dir) | None
```
Front-most vertex whose projection (same camera as `render.render_view(mesh, az, el, size)`: `render._camera`) lies within 3 px of (x, y); widen to 6, 12, 24 px; `None` if still nothing (the tap was on the background). "Front-most" = largest projected z [SRC pod/render.py:32 "z 越大越靠近相機"]. `view_dir` = third row of the camera rotation.

```python
def region(mesh, centre, radius, view_dir) -> (act_idx, weights)       # weights on act_idx, 0..1
def relax(mesh, centre, radius, view_dir, mode="fill", rounds=20) -> (new_vertices, stats)
def ring_overlay(front_img, mesh, az, el, centre, radius) -> PIL.Image  # the front render with the region drawn as a circle
```
`relax`: exactly the loop in `r6_tools.relax` — sub-matrix of the uniform Laplacian over the vertices within 1.15 × radius; vertices beyond the radius are pinned; `k = clip(ceil((SIGMA_FRAC·radius / mean_edge)²), 2, K_MAX)`; per round: low-pass k times, displacement along the current vertex normal, `mode="fill"` keeps only positive values, apply × weight. `stats = {"moved", "max_mm" (filled in by the caller, who knows the scale), "k", "rounds", "roi_verts", "secs"}`. Differences from the script: (1) restrict the region to the connected patch that contains the tapped vertex (flood fill over the active sub-mesh) so a hand held in front of the face is not touched; (2) recompute vertex normals from the active sub-mesh only (the script builds a `Trimesh` each round — fine up to ≈ 100 k active vertices; if `roi_verts > 150 000` refuse with 「範圍太大，縮小一點」); (3) if `moved == 0` return the input unchanged and let the caller say 「這個範圍裡沒有要填的凹痕」.

**`pod/app.py`**

```python
FACEFIX_OK_PRESETS = ("fine", "finer", "ultra")     # drafts are too coarse to be worth it

def can_facefix(meta, d=None) -> (bool, why)
```
Any entry with a main GLB, mode single / text / multi, not a draft.

```python
def facefix_front(gid) -> path | None
```
The picture the user taps: `render.render_view(preview_or_main, az, el, 768)` with the entry's `score.view` (fallback az 0, el 10), cached as `facefix-front.jpg` in the entry folder (rendered from `preview.glb` when it exists — the tap only needs the outline; `pick_point` is then run on the **main** mesh with the same camera, which is valid because the preview and the main mesh share a bounding box to within simplification error — if `pick_point` returns `None` on the main mesh, widen the window as specified).

```python
def facefix_preview(gid, tap_xy, radius_pct) -> PIL.Image        # ring_overlay; no job, < 1 s on the preview mesh
def face_fix(gid, tap_xy, radius_pct, strength, mode, longest_mm=None, progress=None)
    -> (view, files, info_md, new_gid)
```
`face_fix`: load the main GLB → `pick_point` → `relax` → if `pp.is_manifold(new)` and the source was watertight, call `write_outputs(..., po with repair=False)`; otherwise the normal path with repair → new entry in the source's group with `fixed_from = gid`, `params` copied plus `{"facefix": {...}}`, preset unchanged, `meta.facefix = {"from", "tap", "centre", "radius", "radius_pct", "strength", "mode", "stats"}`, `files.compare` = `render.compare_strip` of two close-ups (below). The source entry is not modified apart from `facefix_last = {"gid"}`. `tap_xy` is in pixels of the 768-px front image as delivered by `gr.SelectData.index`.

```python
def render.closeup(mesh, view, centre, zoom=5.0, size=640) -> PIL.Image
```
`render_view(..., zoom=(sx/size, sy/size, zoom))` with (sx, sy) = projection of `centre` (as `r6_tools.cmd_closeup`). `detail_sheet` gains an optional `centre`: when the entry has `meta.facefix.centre` (or inherits one through `fixed_from` / `refined_from`), the right half of the sheet zooms there instead of "top 45 %".

Job kinds: `"facefix": ("facefix_current", "single")`, `"gfacefix": ("gallery_facefix", "gallery")`, thin wrappers like `ultra_current` / `gallery_ultra` (inside `busy()`, `note_done` with the compare image). CPU only: the job does **not** take the arbiter.

### 6.2 Phase A2 — 換個種子再精修

- `refine_ultra(gid, longest_mm=None, progress=None, auto=None, seed=None, engine=None, image=None)`: `seed=None` keeps today's behaviour (the entry's seed); the new arguments are stored in `params`.
- On an entry with `preset == "ultra"`: a button 「換個種子再精修一次」. Handler `submit_reroll(gid, mm)` resolves `src = meta["refined_from"]`, checks `can_ultra(src_meta)`, and queues `ultra` / `gultra` with `{"gid": src, "seed": (params.seed + 1) % 2**31, "engine": params.refiner}`. `can_ultra` itself is unchanged (an ultra entry is still not refined again — A3).
- The plan line says: 「同一個形狀、同一張照片，換一組亂數重新長細節。臉可能變好也可能變差；兩件都會留著，你挑。」

### 6.3 Phase A4 — "how much of the photo the refiner uses"

`ultra_plan_md(meta)` appends one sentence computed from the cut-out's alpha bounding box (long side `s` px; `REFINE_SUBJECT_PX = 870`):

- `s >= 870`: nothing.
- `600 <= s < 870`: 「照片裡主體只有 {s} px，精修模型最多用到 870 px：照片再大一點細節會更多。」
- `s < 600`: same, plus 「這張偏小，臉這種小地方容易做成凹痕。」

For Direct3D-V3 the threshold is `D3D_SUBJECT_PX = 1536`: upstream crops to the alpha bounding box, pads to a square and resizes to 1536 px with no border [SRC ext/Direct3D-V3/direct3d/utils/image.py:52-66] (each stage then resizes again to its own `image_size` from the stage config — record those values in the bake-off notes).

### 6.4 Phase A5 — 先把臉上的彩繪抹平 (built, off: `FLATTEN_PAINT_ON = False` in `pod/app.py`; set `True` only if gate **F2 = PASS**)

- `preprocess.flatten_paint(rgba, box, de=18.0, grow=2) -> (rgba, frac)` — port of `r6_tools.flatten_paint` (needs OpenCV, already a dependency). `frac` = inpainted share of the box; if `frac > 0.5` or `frac == 0` return the input unchanged with a reason (the skin guess failed).
- Where the box comes from: the same tap as 臉部修平 but on the **photo** (`cutout.png` shown as a tappable image inside the 二次精修 box), radius slider in % of the cut-out's long side; box = square around the tap.
- `refine_ultra(..., image=path)`: when given, the refiner receives that file instead of `cutout.png`; it is stored in the new entry as `cutout-refine.png` and `meta.ultra.image = "flattened"`. Scoring still uses the original `cutout.png`.
- UI (only when `FLATTEN_PAINT_ON`): checkbox 「先把臉上的彩繪抹平再精修（避免眼睛、嘴巴被刻成凹痕）」 → reveals the photo to tap and a small before/after of the box.

### 6.5 Phase B — Direct3D-V3 as a second refiner engine (gate **D = PASS**)

**New file `pod/worker_d3d.py`** (venv B; same JSON-lines protocol as `worker_refine.py`: `workerlib.serve({"load", "run"}, "d3d")`; `--fake` mode identical to the UltraShape fake but with a different ripple frequency and its own env switches `IMG3D_FAKE_D3D_OOM` / `_CRASH`).

```python
D3D_DIR  = env DIRECT3D_DIR  or  WS/Direct3D-V3
MODEL    = WEIGHTS_DIR/Direct3D-V3-1.1            # local directory; never a hub id at run time
DEFAULTS = {"resolution": 1024, "max_tokens": 180000, "steps": 0, "cfg": 0.0, "seed": 2026}   # 0 = upstream's per-stage default (15 steps, CFG 4.0 [SRC README.md:150])

def load_real(req, progress):
    sys.path.insert(0, D3D_DIR)
    from direct3d import Direct3DV3Pipeline                                   # contract
    PIPE = Direct3DV3Pipeline(MODEL, image_encoder=ENCODER_OR_NONE, torch_dtype=None, revision=None,
                              local_files_only=True, stages=(512, 1024))      # contract (the constructor, not from_pretrained)
    PIPE.to("cuda")

def run_real(req, progress):
    image = PIL RGBA (workerlib.check_alpha as today)
    mesh  = trimesh.load(req["mesh"], force="mesh", process=False); apply ALIGN (below)
    out = PIPE(image, mesh, resolution=…, seed=…, max_tokens=…,
               num_inference_steps=steps or None, guidance_scale=cfg or None,
               target_faces=None, background_removed=True,
               on_sampling_step=lambda stage, done, total: progress(…))       # contract
    undo ALIGN on out.vertices; export PLY to req["out"]
    return {"n_faces_raw", "watertight_raw", "secs", "vram_peak_gb", "settings"}
```
Notes that matter:

- `background_removed=True` with an RGBA image skips upstream's own BiRefNet download and load [SRC direct3d/pipeline.py:224, utils/image.py:44-50]. Upstream then composites onto **grey 127 and swaps the channel order** before encoding [SRC utils/image.py:57-59] — leave that alone, it is what the checkpoints were trained with.
- `target_faces=None` keeps `pyfqmr` out (it is imported only when simplifying [SRC direct3d/utils/mesh.py:22-33]); our own `simplify` does the reduction afterwards, as for UltraShape.
- The DINOv3 encoder is moved to the GPU and back for each stage by upstream itself [SRC direct3d/pipeline.py:253-258]; the three denoisers all sit on the GPU after `.to("cuda")` [SRC :159-168]. `from_pretrained` always loads all three stages; the **constructor** takes `stages` [SRC direct3d/pipeline.py:35-37, 66-68], so the worker calls the constructor with `stages=(512, 1024)` and the 1536 weights are neither downloaded nor loaded in the first version. (A cascade must start at 512: each stage refines the previous stage's mesh [SRC :229-246].)
- **`ALIGN`**: Direct3D-V3 wants "an aligned" coarse mesh, without defining the frame in the README. Third parties say upstream names Hunyuan3D-2.1 / UltraShape output as the intended input [WEB-S], which suggests our meshes are already in the right frame, but it is [UNVERIFIED]. `ALIGN` is a 3 × 3 rotation constant in the worker, identity by default, set from bake-off D1 (which tries identity first and ±90° about Y if the face comes out on the wrong side).
- OOM: same ladder as today, in the app — first `D3D_DEFAULT`, after an OOM the arbiter restarts the worker and the app retries once with `D3D_REDUCED = {"max_tokens": 100000}`. Cards under `D3D_MIN_GB` (default 12, from the community numbers; replace with the measured peak × 1.15) start reduced.

**`pod/app.py`**

- `REFINE_ENGINES = {"ultrashape": {...}, "d3d": {...}}` — per engine: arbiter name (`"refine"`, `"refine_d3d"`), default / reduced settings, min GB, label (`"UltraShape"`, `"Direct3D-V3"`), time guess key, installed flag. `REFINE_OK` stays "any refiner installed"; add `REFINE_HAS = {"ultrashape": bool, "d3d": bool}` from the completion markers.
- `REFINE_ENGINE_DEFAULT = "ultrashape"`; set to `"d3d"` only if gate **D-DEFAULT = d3d**. Overridable by prefs `refine.engine`.
- `_run_refiner(mesh_path, cut, out, engine, settings, seed, prog, note=None)`: the arbiter name and the reduced settings come from the engine record; otherwise unchanged.
- `refine_ultra(..., engine=None)`: `engine = engine or prefs or default`, falls back to whichever is installed. `params.refiner` = engine key (already `"ultrashape"` today), `meta.ultra.engine`, preset stays `"ultra"` (label 「超細」); `ultra_md_line` names the engine and prints `max_tokens`/`resolution` instead of latents/octree for d3d. `ultra_typical(engine)` medians per engine.
- `gpu_arbiter.EXCLUSIVE = ("refine", "refine_d3d")`; `RAM_LOAD["refine_d3d"]` from the bake-off (start with 24).
- `autoopt`: the last rung calls `api.refine` with the default engine; `GUESS["ultra_d3d"]` from the bake-off.
- UI: when both engines are installed, a radio above the 二次精修 button — 「精修引擎：UltraShape（原本的）／ Direct3D-V3（邊角比較銳利）」 — default per above. With one engine installed, no radio.
- Guard, compare strip, candidate handling: unchanged, engine-agnostic.

**`pod/setup.sh`** — `step_d3d`, `optional "二次精修第二個引擎（Direct3D-V3；選裝）" step_d3d`, after `step_ultrashape`:

1. Requires `$VENV2/.installed-v1` and a **real** `flash_attn` (`"$PY2" -c "import flash_attn; flash_attn.flash_attn_varlen_qkvpacked_func"`). If missing, call the existing flash-attn installer function first; if that ends on xformers, skip the step with 「Direct3D-V3 需要 flash-attn，這台沒有現成的版本，略過」.
2. `clone_pin https://github.com/DreamTechAI/Direct3D-V3.git "$WS/Direct3D-V3" 9429fd8d11ceaea421c8d80f233a675115764431`.
3. Build `third_party/voxelization` and `third_party/fill_holes` with `"$PIP2" install -q --no-deps --no-build-isolation` (and `TORCH_CUDA_ARCH_LIST` as for cubvh); arch marker `$VENV2/.build-arch-d3d`; marker `$VENV2/.installed-d3d`. Import check: `import cudavoxelize, fillhole_cpp`.
4. Pure-Python requirements are already in venv B (`timm`, `kornia`, `einops`, `scikit-image`, `transformers 4.57`); verify by import, install nothing unpinned. Re-run the round-5 "protected packages did not move" check.
5. Weights → `$WEIGHTS/Direct3D-V3-1.1`: `snapshot_download("wushuang98/Direct3D-V3-1.1", allow_patterns=["config.json", "model_index.json", "shape_transformers_512/*", "shape_transformers_1024/*", "image_encoder/*"])`. Then read `model_index.json`: if `image_encoder` is a path inside the repository it is now local; if it is a hub id of a gated DINOv3 model, download it with the user's token into `$WEIGHTS/Direct3D-V3-1.1/image_encoder` and rewrite nothing — pass `image_encoder=<that folder>` to the constructor instead [SRC direct3d/pipeline.py:61-65]. No token and gated → skip with the existing `dinov3_help` text, adapted to the model id. Disk gate and byte counts from the bake-off notes ([UNVERIFIED] until then; use `need_gb 30`). Marker `$WEIGHTS/.done-d3d`.

**Contract** (`pod/upstream_contract.py`): repo `"d3d": ("Direct3D-V3", "D3D_COMMIT")`; `Direct3DV3Pipeline.__init__` [`repo`, `image_encoder`, `torch_dtype`, `revision`, `local_files_only`, `stages`] (first positional); `Direct3DV3Pipeline.__call__` [`image`, `coarse_mesh`, `resolution`, `num_inference_steps`, `guidance_scale`, `seed`, `max_tokens`, `target_faces`, `background_removed`, `on_sampling_step`] (first two positional); FACTs: `import flash_attn`, `if image.mode != "RGBA":`, `on_sampling_step(stage, 0, sampling["steps"])`.

**Doctor / self-test**: I17 (d3d packages and the two extensions import in venv B), I18 (voxelization on the GPU: a cube → non-empty coordinates), L12 (worker loads), G11 (refine the G02 result with d3d at resolution 512 — the cheap stage — to prove the path). VRAM table entry from the bake-off.

**Licences** (`THIRD_PARTY.md`, README): Direct3D-V3 code MIT; weights as stated on their model card (copy the exact wording after reading it on the pod); DINOv3 under Meta's licence with gating; we do **not** use the Qwen step.

### 6.6 Phase C — 上色（只給看的） (gate **T = PASS**)

**Loader** (main venv, in-process, through the arbiter like `hy2mv`): `ARB.register_inproc("paint", load_paint)`.

```python
def load_paint():
    sys.path: HUNYUAN_DIR (already there for hy2mv)
    os.environ["HY3DGEN_MODELS"] = WEIGHTS_DIR/hy3dgen            # same convention as the shape weights [SRC pod/setup.sh:284]
    from hy3dgen.texgen import Hunyuan3DPaintPipeline             # contract
    return Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2", subfolder="hunyuan3d-paint-v2-0-turbo")   # contract
```
`from_pretrained` resolves `HY3DGEN_MODELS/tencent/Hunyuan3D-2/{hunyuan3d-delight-v2-0, hunyuan3d-paint-v2-0-turbo}` and only falls back to the hub when a folder is missing [SRC ext/Hunyuan3D-2/hy3dgen/texgen/pipelines.py:42-74] — setup must put both there so no download happens at run time. The pipeline object holds two diffusers pipelines placed on `cuda` in its constructor [SRC utils/multiview_utils.py:48, utils/dehighlight_utils.py:36]; parking it means moving `pipe.models["delight_model"].pipeline` and `pipe.models["multiview_model"].pipeline` — give the arbiter a small adapter with `.to()`, or register it as not parkable (drop and reload). `RAM_LOAD["paint"]`, `RAM_PARK["paint"]` from the bake-off (start 16 / not parkable).

**New file `pod/colorize.py`** (NumPy, SciPy, trimesh; the paint call is passed in so fake mode can replace it)

```python
PAINT_FACES = 40_000          # upstream FaceReducer default [SRC ext/Hunyuan3D-2/hy3dgen/shapegen/postprocessors.py:123]
SAMPLES = 1_500_000

def paint_lowpoly(pipe, mesh_low, rgba) -> trimesh.Trimesh          # pipe(mesh_low, image=rgba): UV + 2048 texture [SRC texgen/pipelines.py:190-237]
def sample_colors(tex_mesh, n=SAMPLES, seed=0) -> (points (n,3), rgb (n,3) uint8)
    # area-weighted surface samples, barycentric UV, bilinear texture lookup (V flipped as trimesh stores it)
def transfer(points, rgb, target_vertices, k=3) -> (N,4) uint8      # cKDTree, inverse-distance mean of k nearest, alpha 255
def colorize(pipe, mesh_full, mesh_preview, rgba, progress) -> {"low": Trimesh(textured), "full": Trimesh(vertex colours), "preview": Trimesh(vertex colours)}
def fake_paint(mesh_low, rgba) -> Trimesh       # fake mode: colour = photo projected from the front, mirrored to the back; no model
```
`transfer` is valid because the painter hands back the mesh in the coordinates it was given (§5.5). Guard: if the textured mesh's bounding box differs from the input's by more than 1 % on any axis, raise (the assumption broke) instead of writing wrong colours.

**`pod/app.py`**

```python
def can_color(meta, d=None) -> (bool, why)       # any non-draft entry with a main GLB and cutout.png; single / text / multi(front view)
def color_entry(gid, progress=None) -> (view, files, info_md, gid)
```
`color_entry` writes **into the same entry** (colour does not change the shape, so no new gallery row): `<gid>-color.glb` (preview-sized, vertex colours — what the phone viewer shows), `<gid>-color-full.glb` (full mesh, vertex colours), `<gid>-color-textured.glb` (the 40 k-face UV-textured mesh, for people who want a texture file); `meta.files.color = {...}`, `meta.color = {"engine": "hunyuan2-paint-turbo", "secs", "vram_peak_gb", "faces_low"}`; the thumbnail is left alone. Job kinds `"color": ("color_current", "single")`, `"gcolor": ("gallery_color", "gallery")`.

`entry_view` / `entry_files`: when `files.color` exists, a toggle 「彩色 ／ 灰色（看形狀）」 switches the `gr.Model3D` value between `…-color.glb` and the existing preview; default **grey** on entries opened for printing work, **colour** right after a colour job finishes. The download list gains the colour GLBs, labelled 「彩色 GLB（只給看的；列印用 STL）」. `gallery_zip` includes them. Entries derived later from this one (臉部修平, 換尺寸) do **not** inherit colour; the page says 「形狀改過了，顏色要重新上」.

[UNVERIFIED] that Gradio 5.50's `Model3D` shows glTF `COLOR_0` vertex colours — check in fake mode with Playwright on the first day; if it does not, bake the vertex colours of the *preview* into a small texture instead (xatlas on ≤ 100 k faces is acceptable) and keep vertex colours for the full download.

**`pod/setup.sh`** — `step_paint`, `optional "上色（Hunyuan3D-2 Paint；選裝）" step_paint`:

1. `pip_a xatlas pygltflib pybind11` — i.e. with `-c constraints.txt -c pins-a.txt` as every other main-venv install [SRC pod/setup.sh:120]; add the versions the bake-off ends up with to `pins-a.txt`. `pygltflib` is imported by `custom_rasterizer/io_glb.py` and pulls `dataclasses-json`; neither may move numpy (check the freeze diff).
2. In `$HUNYUAN/hy3dgen/texgen/custom_rasterizer` and `…/differentiable_renderer`: `pip install --no-deps --no-build-isolation .` (upstream says `python3 setup.py install` [SRC ext/Hunyuan3D-2/README.md:181-185]; the pip form is what the bake-off must try first). Arch marker like diso. Import check: `import custom_rasterizer; from hy3dgen.texgen.differentiable_renderer.mesh_processor import meshVerticeInpaint`. (A pure-Python `mesh_processor.py` ships as a fallback for the second one [SRC differentiable_renderer/mesh_processor.py]; a failed pybind11 build is therefore a warning, not a failure.)
3. Weights: `snapshot_download("tencent/Hunyuan3D-2", allow_patterns=["hunyuan3d-delight-v2-0/*", "hunyuan3d-paint-v2-0-turbo/*"], local_dir="$WEIGHTS/hy3dgen/tencent/Hunyuan3D-2")`; sizes and disk gate from the bake-off (`need_gb 15` until then).
4. Markers `$VENV/.installed-paint`, `$WEIGHTS/.done-paint`.

Contract: `Hunyuan3DPaintPipeline.from_pretrained` [`model_path`, `subfolder`], `__call__` [`mesh`, `image`]; FACTs: `self.models['delight_model']`, `self.models['multiview_model']`, `return save_mesh(self.mesh_copy, texture_data)`. Doctor I19, self-test L13 / G12 (colour the G02 result).

### 6.7 What does not change

Scoring, the auto-optimise loop's candidate stage, the repair pipeline, the STL path, the job system, idle stop. `can_ultra` (still no refine-of-refined). The UltraShape worker.

---

## 7. UI text (Traditional Chinese, phone first)

All new controls live where 二次精修 lives today: under a finished single-image result and in the gallery detail [SRC pod/app.py:4415-4417, 4581-4583], refreshed by `entry_extras` (extend its output list rather than widening older handlers — the round-5 note about tuple lengths still applies).

**臉部修平** (accordion, closed by default; shown when `can_facefix`)

```
臉部修平（把刻進去的眼睛、嘴巴填平）
二次精修有時會把「畫」在臉上的眼睛、嘴巴刻成凹痕，看起來像面具。這個工具只在你點的範圍裡，
把凹下去的地方填平；鼻子、嘴唇這些凸出來的不會動。不用顯卡，幾秒鐘。原本那件會留著。
[正面圖：點一下臉的中間]
範圍  ●────  7 %         （圖上的圓圈就是會處理的範圍）
力度  ○輕 ●中 ○強
方式  ●只填凹痕（建議）  ○整個磨平（鼻子也會變平）
[ 修平，存成新的一件 ]
```
After the job: before/after close-up (`compare.jpg`), result line 「臉部修平：動了 12,480 個點，最多填了 0.6 mm（以 150 mm 高計）。」 or 「這個範圍裡沒有要填的凹痕，沒有存新的。」 Tap on the background → 「沒有點到模型，再點一次。」

**二次精修 box, additions**

- A4 sentence (§6.3).
- On an ultra entry: `[ 換個種子再精修一次 ]` + the sentence in §6.2.
- (Phase B) 「精修引擎」 radio; plan line for Direct3D-V3: 「Direct3D-V3：另一個補細節的模型，直接在 1024³ 的格子上算表面，邊角通常比較銳利。約 N 分鐘、顯示記憶體約 N GB。一樣不是模型學會了什麼。」 with N from measurements, 「（第一次是估的）」 until two runs exist.
- (A5, when enabled) the checkbox in §6.4.

**上色** (Phase C; button next to 二次精修; shown when `can_color` and installed)

```
[ 上色（只給看的） ]
用同一張照片幫這個模型畫上顏色，存成另一個可以轉著看的彩色檔。顏色是模型畫的，背面是猜的；
細的圖案會糊。列印用的 STL 完全不變。約 N 分鐘。
```
Not installed → 「上色這台沒有裝：在電腦重跑 start.ps1。」 (same pattern as `ULTRA_MISSING`).

**Manual / README**: a section 「跟 Tripo 比」 that says in plain words what §1 found (they generate on a much finer grid and paint the model; we now fix the face, offer a sharper engine if installed, and paint for viewing), and repeats that none of this teaches the model anything. Update the limitations list: remove 「只有形狀，沒有顏色貼圖」 only if Phase C shipped, and reword 「二次精修有時會把畫在表面上的圖案刻成凹凸」 to point at 臉部修平.

---

## 8. Bake-off plan (orchestrator, real GPU; first session ≤ 60 GPU-minutes)

Scripts (written with this spec, in `scratchpad/research/r6/`; copy to the pod's `/workspace/r6/` and later into `tools/r6/`):

- `r6_tools.py` — CPU helpers: `front`, `crop`, `flatten`, `relax`, `closeup`, `crisp`, `stats`. **Ran here on synthetic data** [PROTO]; uses only `pod/render.py`, NumPy, SciPy, trimesh, OpenCV (main venv has all of them).
- `r6_d3d.py` — Direct3D-V3 driver (venv B). **Never run** — it calls upstream code; compiled only.
- `r6_paint.py` — Hunyuan3D-2.0 Paint driver + colour transfer (main venv). **Never run**; compiled only.
- `tools/r5/r5_score.py --cutout cutout.png a.glb b.glb …` (existing) for the outline score.

### 8.1 Inputs

| | Input | Where from |
|---|---|---|
| **FIG** | The kneeling figure with the rifle — **the same photo and the same entries the user just tested** | On the pod's gallery: the 精細 entry (`FIG_COARSE` = its main GLB, `FIG_CUT` = its `cutout.png`) and its 二次精修 entry (`FIG_ULTRA` = main GLB; this is the baseline, do **not** regenerate it). If the pod was recreated, upload the photo and redo both in the page first (≈ 11 extra minutes) |
| **OBJ** | A hard-surface object | In the page, before stopping it: 文字轉 3D, prompt 「一把玩具科幻步槍，單一物體，產品照」, seed 42, first picture → Hunyuan3D-2.1 精細. (`OBJ_COARSE`, `OBJ_CUT`.) A real product photo of the user's is equally fine. ≈ 3 minutes |
| **HEAD** | The figure's head as its own input | Derived below (CPU) |

### 8.2 Order (RTX 3090 estimates in brackets; total ≈ 46 min + slack)

**S0 — setup, CPU work and downloads in the background [≈ 5 min before the first GPU run]**

```bash
APP=/workspace/img-to-3d; R6=/workspace/r6; PYA=/workspace/img3d-venv/bin/python; PYB=/workspace/img3d-venv2/bin/python
export IMG3D_POD_DIR=$APP
# 0. generate OBJ in the page (8.1), note the two entry folders, THEN stop the page so the card is free:
pkill -f "$APP/app.py"; pkill -f "$APP/worker_"      # NOTE: with the page stopped the idle auto-stop is off — stop the pod by hand at the end
nvidia-smi --query-gpu=timestamp,memory.used --format=csv -l 1 > $R6/vram.csv &
# 1. background: Direct3D-V3 code, extensions, weights
( cd /workspace && git clone https://github.com/DreamTechAI/Direct3D-V3.git && cd Direct3D-V3 \
  && git checkout 9429fd8d11ceaea421c8d80f233a675115764431 \
  && $PYB -m pip freeze > $R6/freeze-b-before.txt \
  && $PYB -c "import flash_attn; print('flash_attn', flash_attn.__version__)" \
  && FORCE_CUDA=1 $PYB -m pip install --no-deps --no-build-isolation ./third_party/voxelization ./third_party/fill_holes \
  && $PYB -c "import cudavoxelize, fillhole_cpp; print('ext ok')" \
  && $PYB -m pip freeze > $R6/freeze-b-after.txt ) > $R6/d3d-install.log 2>&1 &
( $PYB - <<'PY' > $R6/d3d-weights.log 2>&1
from huggingface_hub import snapshot_download
p = snapshot_download("wushuang98/Direct3D-V3-1.1", local_dir="/workspace/weights/Direct3D-V3-1.1",
    allow_patterns=["*.json", "*.md", "LICENSE*", "shape_transformers_512/*", "shape_transformers_1024/*", "image_encoder/*"])
print(p)
PY
  du -sh /workspace/weights/Direct3D-V3-1.1/*; cat /workspace/weights/Direct3D-V3-1.1/model_index.json ) &
# 2. background: paint weights + builds (main venv)
( $PYA -m pip freeze > $R6/freeze-a-before.txt; $PYA -m pip install -c $APP/constraints.txt -c $APP/pins-a.txt xatlas pygltflib pybind11 \
  && cd /workspace/Hunyuan3D-2/hy3dgen/texgen/custom_rasterizer && $PYA -m pip install --no-deps --no-build-isolation . \
  && cd ../differentiable_renderer && $PYA -m pip install --no-deps --no-build-isolation . ; \
  $PYA -m pip freeze > $R6/freeze-a-after.txt
  $PYA - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("tencent/Hunyuan3D-2", local_dir="/workspace/weights/hy3dgen/tencent/Hunyuan3D-2",
    allow_patterns=["hunyuan3d-delight-v2-0/*", "hunyuan3d-paint-v2-0-turbo/*"])
PY
  du -sh /workspace/weights/hy3dgen/tencent/Hunyuan3D-2/* ) > $R6/paint-install.log 2>&1 &
```
If `flash_attn` is missing in venv B: install the prebuilt wheel exactly as `setup.sh` lines 485–493 build its URL (for torch 2.6 / cp312), nothing else. If `diff freeze-*-before freeze-*-after` shows anything besides the new packages → stop that branch and record it (gate FAIL on install).

While those run (CPU):

```bash
$PYA $R6/r6_tools.py front $FIG_ULTRA $R6/fig-front.png --el 10          # look at it; read the pixel of the face centre → TAP="x,y"
$PYA $R6/r6_tools.py relax $FIG_ULTRA --tap $TAP --radius 0.07 --out $R6/fig-relax.glb      # A1 on the real face
$PYA $R6/r6_tools.py crop  $FIG_COARSE --tap $TAP --radius 0.11 --out $R6/head.glb \
      --image $FIG_CUT --box X0,Y0,X1,Y1 --out-image $R6/head.png     # box: the same square in the photo (side ≈ 0.22 × subject's long side in px)
$PYA $R6/r6_tools.py flatten $FIG_CUT --box FX0,FY0,FX1,FY1 --out $R6/fig-cut-flat.png      # box: the face only (chin to fringe); look at the result
identify $FIG_CUT 2>/dev/null || $PYA -c "from PIL import Image; im=Image.open('$FIG_CUT'); print(im.size, im.getchannel('A').getbbox())"   # subject px for A4
```
Use view angles from the entry's `meta.json` → `score.view` if they are not az 0 / el 10 (`--az --el` on every `r6_tools` call).

**U — three UltraShape runs through our own worker, one process, model loaded once [≈ 1 + 3 × 6 = 19 min]**

```bash
cd $APP && printf '%s\n' \
 '{"id":1,"cmd":"run","image":"'$R6'/fig-cut-flat.png","mesh":"'$FIG_COARSE'","out":"'$R6'/fig-us-flat.ply","seed":SEED}' \
 '{"id":2,"cmd":"run","image":"'$R6'/head.png","mesh":"'$R6'/head.glb","out":"'$R6'/head-us.ply","seed":SEED}' \
 '{"id":3,"cmd":"run","image":"'$OBJ_CUT'","mesh":"'$OBJ_COARSE'","out":"'$R6'/obj-us.ply","seed":42}' \
 '{"id":4,"cmd":"shutdown"}' | $PYB worker_refine.py 2> $R6/us.log | tee $R6/us.jsonl
```
`SEED` = the seed of the user's baseline refinement (`meta.params.seed` of `FIG_ULTRA`), so F2 differs from the baseline only by the image. `head.png` must keep some fully transparent pixels (make the box a little wider than the head): the worker rejects an image whose alpha is opaque everywhere [SRC pod/workerlib.py:42-50]. Each result line carries `secs` and `vram_peak_gb`; the log has the "Voxel count" line — **record it for the head** (expected: no "sampling with replacement").

| Run | What | Decides |
|---|---|---|
| **F2** | figure, paint-flattened photo | gate F2 → `FLATTEN_PAINT_ON` |
| **H1** | head only | whether round 7 builds 局部精修 |
| **O-US** | object, UltraShape | the reference for D2 |

**D — Direct3D-V3 [≈ 2 × (1 min load + 3–9 min) ≈ 12 min]**

```bash
cd /workspace/Direct3D-V3
$PYB $R6/r6_d3d.py --model /workspace/weights/Direct3D-V3-1.1 --image $FIG_CUT --mesh $FIG_COARSE --out $R6/fig-d3d.ply --seed 42   # D1
$PYB $R6/r6_d3d.py --model /workspace/weights/Direct3D-V3-1.1 --image $OBJ_CUT --mesh $OBJ_COARSE --out $R6/obj-d3d.ply --seed 42   # D2
```
- Gated DINOv3: if `model_index.json` names a hub id and loading fails with a 401/403, download that encoder with the user's token (the page they must accept is the one named in the error) and pass `--encoder <folder>`. Record the model id.
- OOM at 180 000 tokens → `--max-tokens 120000`, then `80000`. Record the highest that fits and its peak.
- If the D1 face is on the side or the back of the result, or the result looks like a different object: rerun D1 at `--resolution 512` (fast) with `--rot-y 90`, `-90`, `180`; the right frame is the one whose result matches the photo. Record it → `ALIGN`.
- Optional **D3** only if ≥ 10 minutes are left: `--mesh $FIG_ULTRA` (UltraShape output as the coarse mesh).

**T1 — colour [≈ 1 min load + 2–4 min]**

```bash
cd /workspace/Hunyuan3D-2 && HY3DGEN_MODELS=/workspace/weights/hy3dgen $PYA $R6/r6_paint.py --mesh $FIG_ULTRA --image $FIG_CUT --out $R6/fig-color
```

**M — measure and render (CPU) [≈ 5 min]**

```bash
for f in fig-us-flat head-us obj-us fig-d3d obj-d3d; do $PYA $R6/r6_tools.py stats $R6/$f.ply; done
$PYA /workspace/r5/r5_score.py --cutout $FIG_CUT $FIG_COARSE $FIG_ULTRA $R6/fig-us-flat.ply $R6/fig-d3d.ply $R6/fig-relax.glb   # tools/r5/r5_score.py, copied to the pod in round 5
$PYA /workspace/r5/r5_score.py --cutout $OBJ_CUT $OBJ_COARSE $R6/obj-us.ply $R6/obj-d3d.ply
# face: coarse | baseline refine | relax (A1) | flattened photo (F2) | Direct3D-V3
$PYA $R6/r6_tools.py closeup --tap $TAP --zoom 6 --out $R6/face.jpg $FIG_COARSE $FIG_ULTRA $R6/fig-relax.glb $R6/fig-us-flat.ply $R6/fig-d3d.ply
# rifle on the figure and two places on the object (read taps from front renders): UltraShape | Direct3D-V3
$PYA $R6/r6_tools.py closeup --tap $TAP_RIFLE --zoom 6 --out $R6/rifle.jpg $FIG_ULTRA $R6/fig-d3d.ply
$PYA $R6/r6_tools.py closeup --tap $TAP_SUIT  --zoom 6 --out $R6/suit.jpg  $FIG_ULTRA $R6/fig-d3d.ply          # panel lines
$PYA $R6/r6_tools.py front $R6/obj-us.ply $R6/obj-front.png
$PYA $R6/r6_tools.py closeup --tap $TAP_OBJ --zoom 5 --out $R6/obj-edge.jpg $OBJ_COARSE $R6/obj-us.ply $R6/obj-d3d.ply
# the head on its own (its own front render; compare by eye with the face strip)
$PYA $R6/r6_tools.py front $R6/head-us.ply $R6/head-us-front.png --size 1024
```
Thin-wall numbers for the two full-figure candidates: push `fig-d3d.ply` through the product path once the page is back (upload is not possible for a mesh; instead run `$PYA -c` with `printprep.repair` + `printprep.thickness` as `tools/r5/r5_probe.py` does) — or skip and note it; the guard will measure it in the product anyway.

Then **fetch `/workspace/r6` completely, restart the page (`bash $APP/start.sh`), and stop the pod.**

**Budget check (RTX 3090):** OBJ in the page 3 + S0 5 + U 19 + D 12 + T1 5 + M 5 = **49 minutes**, leaving ≈ 10 for a retry (alignment, OOM, a gated download). On an RTX 4090 the diffusion parts are roughly a third shorter.

### 8.3 If time runs out — cut in this order

D3 (never started unless there is slack) → T1 (colour moves to a second session) → H1 → O-US/D2 (keep the figure pair). F2 and D1 are the two runs that must happen.

### 8.4 Which result changes which decision

| Observation | Decision |
|---|---|
| `fig-relax.glb` close-up: grooves gone, nose intact | A1 confirmed as designed. If grooves remain: raise `ROUNDS["normal"]` to 40 or the default radius; if the nose is touched: lower `SIGMA_FRAC` |
| **F2**: face in `fig-us-flat` has no carved eyes/mouth, face shape not worse than baseline, rest of the figure not worse, outline within 1 point | **F2 = PASS** → `FLATTEN_PAINT_ON = True`. Grooves still there or the face collapsed → FAIL (code stays, switched off) |
| **H1**: the lone head shows a clearly better face (features modelled, not engraved) than every panel of `face.jpg` | Round 7 builds 局部精修 (graft). Worse or equal → drop the idea for good and say so in the notes |
| **D1/D2 install**: nothing protected moved, extensions built, weights and encoder obtained | precondition of gate D. Record: weight sizes, encoder id and whether gated, licence text on the model card |
| **D1/D2 run**: completes on 24 GB at ≥ 120 000 tokens in ≤ 12 min per mesh; rifle/object edges or panel lines visibly crisper than UltraShape on at least one input; face not worse than baseline; outline not more than 3 points below baseline; output repairable without the voxel rebuild | **D = PASS** → build Phase B. Record peak VRAM (reserved), time per stage, the token count used, `ALIGN` |
| D1 and D2 both better than UltraShape, face included | **D-DEFAULT = d3d**; otherwise UltraShape stays the default and Direct3D-V3 is the labelled alternative |
| D peak ≤ 17 GB / ≤ 13 GB | note "fits 20 GB" / "fits 16 GB at this token count" (untested on those cards) |
| **T1**: builds OK; peak ≤ 16 GB; ≤ 5 min; `bbox_in == bbox_out`; front colours recognisably the photo's; `fig-color-vc.glb` opens with colours | **T = PASS** → build Phase C. Builds fail or colours wrong → colour moves to "Later" with TRELLIS.2 texturing as the next candidate |
| Subject long side of `FIG_CUT` < 870 px | mention in the report to the user: a larger photo is the cheapest improvement |

### 8.5 `docs/gpu-results-round6.md` — what the orchestrator writes

A section per run with the JSON line(s), the strip images, and at the top:

```
GATES
F2 = PASS | FAIL            (one sentence why)
H1 = WIN | NO
D  = PASS | FAIL            D-DEFAULT = ultrashape | d3d     ALIGN = identity | rotY+90 | rotY-90 | rotY180
   d3d: tokens=…, vram_peak_reserved_gb=…, secs_512=…, secs_1024=…, weights_gb=…, encoder=<id>, gated=yes|no, licence="<card text>"
T  = PASS | FAIL
   paint: vram_peak_reserved_gb=…, load_s=…, paint_s=…, weights_gb=…, xatlas=<ver>, pygltflib=<ver>
A1 = ok | adjust(<what>)
```

### 8.6 Later sessions (not in the 60 minutes)

1. Direct3D-V3 at 1536 (needs the third stage's weights) on OBJ — only if D passed and VRAM allows.
2. Clay / normal conditioning (item G): install one image editor, prepare `fig-clay.png` with our own prompt, rerun D1 with it.
3. Reduced settings on a 20 GB card when the user's server is in use: UltraShape `REFINE_REDUCED` (still untested since round 5), Direct3D-V3 at 100 000 tokens, paint with CPU offload.

---

## 9. Cards the user owns or will own

| Step | 24 GB (now) | 2 × RTX 3080 20 GB (later) | RTX 5060 Ti 16 GB (later) |
|---|---|---|---|
| 臉部修平, A2, A4 | CPU | CPU | CPU |
| UltraShape default | 17.1 GB [GPU-RUN] | should fit, **untested** (`REFINE_MIN_GB` 19) | needs `REFINE_REDUCED`, **untested** |
| Direct3D-V3 1024 | to be measured | probably [WEB-S numbers, unofficial] | probably with fewer tokens [WEB-S] |
| Direct3D-V3 1536 | to be measured | unknown | unknown |
| Hunyuan3D-2.0 Paint | to be measured (≈ 10–12 GB [INFER]) | should fit | should fit, offload if not |
| Hunyuan3D-2.1 Paint (Later) | 21 GB official — tight | **does not fit** without the community reduced path | does not fit |
| TRELLIS.2 (generator or texturing, Later) | "≥ 24 GB" official | **officially does not fit** | does not fit |
| Two cards at once | — | the refiner and the painter cannot be split across cards by any of this code; two cards only help by running two jobs side by side (round 4 §9, not built) | — |

**RTX 5060 Ti:** a 50-series card. The pinned PyTorch 2.6 has no kernels for it and `setup.sh` refuses it today (README "不支援的顯卡"). Nothing in this round changes that; Direct3D-V3's upstream being on torch 2.14 / CUDA 13 means it is the first component that would move happily when the project's torch pin is raised.

---

## 10. Implementation order and tests

Each step leaves the tests green (`tests/test_fake.py`, 116 today) and the page usable in `--fake` on an iPhone-13 viewport.

**Phase A (always)**

1. `pod/facefix.py` + tests: (a) `pick_point` on a sphere: tap at the centre → the front pole (± one edge length); tap outside → `None`. (b) `relax` fill mode on the synthetic head of `groove_proto.py` (generated in the test): ring groove depth reduced by ≥ 70 %, nose height changed by < 2 %, vertices outside the radius bit-identical, result still watertight. (c) smooth mode lowers the nose (proves the two modes differ). (d) region restricted to the tapped component (second sphere overlapping the ball is untouched). (e) `roi_verts` limit message.
2. `render.closeup`, `detail_sheet(centre=…)` + test (image size, non-empty, differs from the default sheet).
3. `app.face_fix`, jobs `facefix` / `gfacefix`, `facefix_front`, `facefix_preview`, UI accordion in both places, `entry_extras` extension. Tests: job creates a new entry in the same group with `fixed_from`, source untouched, STL re-exported and different from the source's, "nothing to fill" path creates no entry, tap on the background raises the friendly error, history row re-run works.
4. A2: `seed` / `engine` / `image` arguments of `refine_ultra`, `submit_reroll`, button. Tests (fake worker): re-roll of an ultra entry refines its *source* with seed + 1 and yields a third entry in the group; `can_ultra` on an ultra entry still false.
5. A4: plan sentence. Tests for the three size bands.
6. A5 behind the flag: `preprocess.flatten_paint`, `image=` plumbing, hidden UI. Tests: synthetic face (flat skin, dark eyes, mouth, fringe touching the box border) → eyes and mouth replaced by skin colour within ΔE 6, fringe untouched; all-skin box → unchanged with reason; with the flag on, the fake worker receives `cutout-refine.png` and scoring still uses `cutout.png`.
7. Manual and README wording (§7), `APP_VERSION`.

**Phase B (gate D)** — 8. `worker_d3d.py` with fake mode; 9. engine table, `_run_refiner`, arbiter registration (`make_worker` gets `DIRECT3D_DIR`), UI radio, `ultra_md_line`, per-engine typical time; 10. `setup.sh` `step_d3d`, contract entries, doctor I17 / I18, self-test L12 / G11, bundle files; 11. `THIRD_PARTY.md`. Tests (fake): engine selection and fallback when only one is installed; OOM → reduced tokens once → friendly failure; exclusive-card hooks run for `refine_d3d`; meta records the engine; auto-optimise uses the default engine; contract checker passes against a miniature fake clone as in the existing contract tests.

**Phase C (gate T)** — 12. `pod/colorize.py` + tests on a textured cube (`sample_colors` returns the face colours; `transfer` puts red on the vertices of the red face; bbox guard raises on a scaled mesh); 13. loader, arbiter entry, `color_entry`, jobs, viewer toggle, downloads, zip; fake painter; Playwright check that the colour GLB actually shows colour on the phone viewport; 14. `setup.sh` `step_paint`, contract, doctor I19, self-test L13 / G12; 15. docs.

**After implementation, on the pod:** self-test rows for whatever was built; one 臉部修平 on the user's figure through the page; if B: one 二次精修 with each engine through the page; if C: one 上色 through the page. Numbers into `docs/gpu-results-round6.md`.

---

## 11. Deliberately left out

| Left out | Why | What would bring it back |
|---|---|---|
| 局部精修 (crop, refine, graft) | The graft (closed meshes, boolean, seam relaxation) is days of work with its own failure modes | H1 = WIN |
| Clay / normal-map conditioning with an image editor (G) | Sixth model family; prompt design; an editor can invent geometry | Phase B shipped, session-2 result |
| Automatic face detection for 臉部修平 / A5 | One tap is cheaper and never wrong | The user asking for "automatic" |
| Running 臉部修平 automatically after every refinement | Needs to know where the face is and whether the user wants eyes as relief | Face detection + a preference |
| Edge-sharpening filter | Harmful on organic parts [PROTO] | — |
| Refining a refined mesh, automatic multi-seed refinement | §5.6 | A score that can see faces |
| Automatic input upscaling for the refiner | ESRGAN sharpens paint edges too — could worsen engraving; no evidence either way | F2/H1 showing that more pixels help rather than hurt |
| Direct3D-V3 1536 stage | Unknown VRAM and time; third set of weights | 8.6 item 1 |
| Hunyuan3D-2.1 PBR paint, TRELLIS.2 texturing, UltraTex | §5.5 | T failing, or the user wanting better colour than 2.0 gives |
| Baked normal map / PBR on the colour GLB | Vertex colours already carry the full geometry | A request for game-engine assets |
| Hi3D v1.0, TRELLIS.2 as a generator in the loop, DetailGen3D, TripoSF | §4 | Unchanged from round 5 |
| Guidance-scale control for the refiner | No evidence; weakens all detail | An F3 run showing a cleaner face |
| Colour for multi-view entries using all four photos | The painter accepts several images [SRC ext/Hunyuan3D-2/hy3dgen/texgen/pipelines.py:190-203] but view assignment is untested | Phase C working, user demand |

---

## 12. Risks, ranked

1. **Direct3D-V3 may not run on torch 2.6 at all, or not within 24 GB at a useful token count.** Everything about it here is from reading code and third-party reports. Mitigation: it is gated, optional, last-but-one, isolated in its own worker; the bake-off costs ≈ 12 minutes to find out.
2. **Its frame convention is undocumented** → a wrong `ALIGN` silently produces a worse mesh rather than an error. Mitigation: D1 checks it explicitly; the guard (outline score) catches gross failures in the product.
3. **Gated DINOv3 (and possibly a different DINOv3 than TRELLIS.2's)** needs the user's Hugging Face token and a licence click. Mitigation: reuse the existing help text and skip logic; say clearly on the page why the engine is missing.
4. **臉部修平 on real refiner output** is proven only on a synthetic head. Real grooves may be wider than 9 % of the radius, or the "mask" may be partly a raised rim. Mitigation: three strengths, two modes, adjustable radius, before/after picture, the original is kept; the bake-off runs it on the real mesh before any UI exists.
5. **Colour quality will not match Tripo's**: 512-px views, a guessed back, soft small print; the de-light step can wash colours out. Mitigation: label, grey view stays the default for print work, STL untouched.
6. **`custom_rasterizer` / `differentiable_renderer` builds** against torch 2.6 / Python 3.12 are untested here (upstream targets `setup.py install`). Mitigation: T1 tries them first thing; the second has a pure-Python fallback.
7. **Vertex colours in the phone viewer** unverified. Mitigation in §6.6.
8. **More optional installs → more ways for `setup.sh` to half-fail.** Each new step is `optional`, has its own markers, and must not move a protected package (existing check).
9. **Weights whose licence I could not read** (Direct3D-V3 card, UltraTex). Mitigation: the orchestrator copies the card's licence text into the results file before Phase B is built; `THIRD_PARTY.md` is written from that, not from this spec.
10. **A5 can damage a photo** (skin misclassified, e.g. a mask or dark skin tone against dark hair). Mitigation: off by default, preview, only the refiner's copy is changed, `frac` sanity limits.
11. **Disk**: Direct3D-V3 weights + encoder + paint weights are of unknown size; the 120 GB volume has ≈ 50 GB free after the round-5 install (67 GB used [README]). Mitigation: `need_gb` gates filled from measured sizes.
12. **Users may read 上色 or the new engine as "the model got better".** The fixed sentences in §7 say what each does.

---

## 13. Open [UNVERIFIED] items in one place

- Direct3D-V3: runs on torch 2.6 + flash-attn 2.7.x; VRAM and time at 1024 on 24 GB; weight sizes; weights' licence; which DINOv3 and whether gated; frame convention; whether its output is watertight; quality on a figure and on a hard-surface object (D1, D2).
- Whether flattening the paint in the photo prevents the engraving (F2); whether a head crop gives a better face (H1).
- 臉部修平 on a real refined face (S0 CPU step).
- Hunyuan3D-2.0 Paint: builds on our stack, VRAM, time, weight sizes, parking behaviour, quality on the figure (T1). `Model3D` showing vertex colours.
- Tripo: everything in §1 marked [WEB-S] was read as search summaries, not as pages. Parameter counts, training data and the texture pipeline of the product are not public.
- TripoSG paper details beyond the README (token counts of the internal model), DetailGen3D's use in the product: unknown.
- UltraTex licence and requirements; Z-Image-Edit licence; MV-Adapter licence.
- Still open from round 5: `REFINE_REDUCED`, 20 GB cards, refining TripoSG results, `start.ps1` / `fetch.ps1` on real Windows.

---

## 14. Sources

**Read directly (cloned; nothing executed or imported)** — under `scratchpad/ext/`:

- DreamTechAI/Direct3D-V3 @ `9429fd8d11ceaea421c8d80f233a675115764431` (2026-12-11): `README.md`, `LICENSE`, `requirements.txt`, `infer.py`, `direct3d/pipeline.py`, `direct3d/models/{image_encoder,checkpoint,sparse_atten}.py`, `direct3d/schedulers/x0_prediction_sampler.py`, `direct3d/utils/{image,inputs,mesh,voxelization,fill_holes,sparse_mc}.py`, `docs/reference-images.md`, `assets/prompt_normal.txt`, `third_party/*/setup.py`
- PKU-YuanGroup/UltraShape-1.0 @ `5e8dcef` (2026-01-06): `configs/infer_dit_refine.yaml`, `ultrashape/{pipelines,preprocessors,surface_loaders}.py`, `ultrashape/utils/voxelize.py`
- Tencent-Hunyuan/Hunyuan3D-2 @ `f8db630` (the commit pinned in `setup.sh`): `README.md`, `LICENSE`, `hy3dgen/texgen/pipelines.py`, `hy3dgen/texgen/utils/{uv_warp_utils,multiview_utils,dehighlight_utils}.py`, `hy3dgen/texgen/differentiable_renderer/mesh_render.py`, `hy3dgen/shapegen/postprocessors.py`, `gradio_app.py`
- Tencent-Hunyuan/Hunyuan3D-2.1 @ `82920d6`: `README.md`, `requirements.txt`, `hy3dpaint/textureGenPipeline.py`, `hy3dpaint/DifferentiableRenderer/mesh_utils.py`
- microsoft/TRELLIS.2 @ `75fbf01`: `README.md`, `example_texturing.py`, `trellis2/pipelines/trellis2_texturing.py`
- VAST-AI-Research/TripoSG @ `fc5c409`, TripoSF @ `b97b749`, DetailGen3D @ `acdf05e`: `README.md` each
- hi3d-official/Hi3Dv1.0 @ `13657ad`: `pyproject.toml`, `docs/installation.md`
- Stable-X/Hi3DGen @ `c29f668`: `README.md`, `requirements.txt`
- This project @ `4e3cf14`: `README.md`, `THIRD_PARTY.md`, `docs/gpu-results-2026-11-30.md`, `docs/spec-round5.md`, `pod/{app,worker_refine,workerlib,render,score,preprocess,printprep,gpu_arbiter,upstream_contract}.py`, `pod/setup.sh`, `pod/start.sh`, `tools/r5/r5_score.py`

**Registry:** https://pypi.org/pypi/bpy/json (wheels: cp311 for 4.2–5.0, cp313 for 5.1+; no cp312).

**Web search summaries, 2026-12-22 (pages not opened):**

- Tripo product: https://docs.tripo3d.ai/get-started/changelog.html · https://www.tripo3d.ai/blog/introducing-tripo-new-algorithm3 · https://www.businesswire.com/news/home/20250820723593/en/ · https://www.voxelmatters.com/tripo-ais-fast-track-to-an-ai-native-3d-future/ · https://www.itiger.com/news/1138581647 · https://www.founderoo.co/posts/vast-tripo-ai-simon-song · https://www.newsfilecorp.com/release/289194/ · https://techbullion.com/tripo-ai-introduces-h3-1-advancing-high-fidelity-ai-3d-generation-for-production/ · https://80.lv/articles/how-tripo-is-tackling-clean-topology-for-its-3d-asset-pipeline · https://www.prnewswire.com/news-releases/tripo-ai-introduces-h3-5--a-print-ready-true-fidelity-frontier-3d-native-foundation-model-302958826.html · https://all3dp.com/4/tripos-new-h3-5-aims-for-sharper-lettering-and-faces-with-less-cleanup-before-printing/ · https://3dprintingindustry.com/news/tripo-ais-h3-5-model-turns-single-images-into-slicer-ready-3d-printable-meshes-290243/ · https://developers.tripo3d.ai/en/models/v3-5 · https://developers.tripo3d.com/en/models/texture · https://help.aliyun.com/en/model-studio/tripo-3d-generation-guide
- VAST research: https://arxiv.org/abs/2502.06608 (TripoSG) · https://arxiv.org/abs/2503.21732 (SparseFlex) · https://arxiv.org/abs/2411.16820 (DetailGen3D) · https://arxiv.org/abs/2412.03632 (MV-Adapter) · https://x.com/VastAIResearch (TripoSplat)
- Direct3D-V3: https://arxiv.org/abs/2611.26511 · https://github.com/pixelartistry/PixelArtistry-Direct3D-V3-1.1 · https://github.com/visualbruno/ComfyUI-Direct3D-V3 · https://comfyui-wiki.com/en/news/2026-11-19-direct3d-v3 · https://freakyjolly.com/direct3d-v3-comfyui/ · https://www.aiposthub.com/en/what-is-direct3d-v3-1-1-open-source-3d-mesh-refinement-arrives-in-comfyui-but-the-default-workflow-cannot-be-used-commercially-as-is-en-448f6a/ · https://directedgames.com/tools/direct3d-v3/
- Others: https://arxiv.org/abs/2503.22236 (Hi3DGen) · https://arxiv.org/abs/2611.24941 and https://huggingface.co/Jingzhi03/UltraTex (UltraTex) · https://arxiv.org/abs/2610.13050 (NOFACE3D) · https://arxiv.org/abs/2612.05606 (TopoRefine) · https://triposr.org/blog/hunyuan3d-versions and https://supavoxel.com/models/hunyuan3d (Hunyuan3D 2.5 / 3.x not open) · https://github.com/kijai/ComfyUI-Hunyuan3DWrapper/issues/165 and https://github.com/Elevatormusic/modly-hunyuan3d-2-1-shape-extension (2.1 paint VRAM) · https://cloudgpu.app/guides/how-much-vram-for-trellis-2-and-which-cloud-gpu-to-rent (TRELLIS.2 VRAM) · https://github.com/brookman/flux2 and https://www.marktechpost.com/2026/01/16/ (FLUX.2 klein) · https://arxiv.org/abs/2511.22699 (Z-Image family) · https://github.com/thatname/Hi3Dv1.0 (Hi3D fork VRAM claim)

**Prototypes written for this spec** (CPU, synthetic data): `scratchpad/research/proto/groove_proto.py`; `scratchpad/research/r6/r6_tools.py` with its test outputs `front.png`, `strip.jpg` (input | fill-only | plain smoothing | two-step "crisp"), `flat-cmp.jpg`. Drivers that were **not** run: `scratchpad/research/r6/r6_d3d.py`, `r6_paint.py`.
