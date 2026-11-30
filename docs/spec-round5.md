# img-to-3d: implementation spec for round 5 — "自動優化" (try, score, keep the best, then make the same shape finer)

> **Implementation notes (2026-11-30, round 5 Phase A implemented).** Built in the order of §10 on top of the job system (`docs/spec-jobs.md`, which landed after this spec was written at `27ac318`). Nothing new ran on a GPU: CPU parts ran for real in `tests/test_fake.py` (104 tests, 25 new, several extended), the page in `--fake` mode on an iPhone 13 viewport (Playwright). **E0 is applied** (Hunyuan3D-2.1 best tolerant IoU 0.895 at azimuth 0, elevation 10, clear maximum; TripoSG 50.6 vs Hunyuan 89.5 on the real figure): `VIEW_PRIOR` stays as specified. **E1–E6 and R1 have not been run**; every decision they gate is one named constant (table below). **Phase B (UltraShape, 「超細」) is not built**: `autoopt.REFINER_ON = False`, the rung is dropped from every plan (「沒有裝『超細』」), `api.refine()` returns `None`; no `worker_refine.py`, no `setup.sh` part, no contract entries, no test 22.
>
> **Experiment-gated constants** (change one line after the experiment):
>
> | Constant | File | Default | Decided by |
> |---|---|---|---|
> | `FINE_DECODER` | `pod/hy21.py` | `"dense"` | E1 (`"hier"` if hier512 is within 0.02 mm p95 of dense512 and faster) |
> | `FINER_DECODER`, `FINER_OCTREE` | `pod/hy21.py` | `"hier"`, `768` | E1 |
> | `MODES["standard"]["rungs"]` (and `"thorough"`) | `pod/autoopt.py` | `["fine", "finer"]` | E1 (drop `"finer"` from standard if 768 fails / > 20 GB / > 3 min; keep it only in thorough if 768 ≈ 512) |
> | `GUESS` (load 47, cand 40, fine 60, finer 100, ultra 150 s) | `pod/autoopt.py` | guesses | E1 timings (replaced by the user's own median after two runs anyway) |
> | `DEFAULTS["tie"]`, `DEFAULTS["w_detail"]` | `pod/score.py` (override: prefs `score.tie`, `score.w_detail`) | 1.5, 0.0 | E2 (tie = 2 × scorer noise; w_detail only if the edge term agrees with the eye) |
> | `MODES[...]["per_round"]`, `MODES[...]["ask"]` | `pod/autoopt.py` | 4, `False` | E2 (per_round 2 if seeds barely differ; `ask=True` if the eye's best is not in the score's top 2) |
> | prefs `prep.preframe` | `pod/prefs.py` | `true` | E3 |
> | `THIN_REACH` | `pod/preprocess.py` | 0.25 | E3 (0.35 if the base or body gets cut) |
> | `SAMPLE["steps"]` | `pod/autoopt.py` | 50 | E4 (30 if p95 < 0.3 mm at 150 mm and sil ± 1) |
> | prefs `auto.guidance_alt` | `pod/prefs.py` | `null` | E5 (7.5 if better by more than `tie` or visibly sharper) |
> | `FACE_BUDGET["fine"]`, `PREVIEW_FACES` | `pod/app.py` | 400 000, 100 000 | E6 (300 000 if simplify + repair > 60 s; 60 000 if the phone stutters) |
> | `VIEW_PRIOR` | `pod/score.py` (override: prefs `score.view`) | hunyuan21/hunyuan2mv/triposg 0, trellis2 `None` | E0 (done) |
> | `REFINER_ON` | `pod/autoopt.py` | `False` | R1 (Phase B) |
>
> **Where the code differs from the text, and why:**
>
> 1. **Job system (§6.7).** The loop is three job kinds (`auto`, `auto_promote`, `auto_extend`) on the existing `JobManager`, slot `single`; no second queue. Hooks added to `pod/jobs.py`: `Ctl.set_progress` (progress that never raises on cancel), `Ctl.cancel_requested`, `Ctl.set_extra` (the run id goes into `job.extra.ref`; `resume_of` too), `JobManager(on_interrupted=…)` (called for each job turned `interrupted` at start-up; marks `run.json` `interrupted`). `run_job` does not checkpoint between yields for the auto kinds, so 停止 is "stop after this candidate" and a stopped run ends as job status `cancelled` with `run.json` `stopped`. History rows of auto jobs show 「接著做」 instead of 「重跑」 (`resume_job`; falls back to a re-run when the job died before `run.json` existed). The job body runs inside `busy()` for the whole run (J7). The body creates the run (`autoopt.create`, which does the cut-out) inside the job, not in the click handler, so a click never waits for the GPU gate. No `autoopt_single` direct-Gradio fallback was built: the job system is merged, and tests drive `autoopt.run()` directly with a test `Ctx`.
> 2. **`geom_delta` is point-to-surface**, not point-to-point: each sample point's distance to the other mesh's *surface* (KD-tree on vertices, exact point-triangle distance over the adjacent faces; no rtree). Point-to-point with n / 10 n samples has a sampling floor of 0.2–0.4 mm at 150 mm, which cannot resolve the 0.05 mm `same_mm` rule or E1's 0.02 mm, and test 13 (identical → p95 < 0.01 mm) cannot pass with it. `tools/r5/r5_probe.py` uses the project's `score.geom_delta` when it can import it (falls back to the appendix version, labelled).
> 3. **Wording.** 「95 % 的表面跟精細差 0.11 mm 以上」 states the percentile backwards; the page says 「跟精細比，表面最多差 0.11 mm（95 % 的點在這以內）」. Plan text says 「最多試 16 個種子」 for 徹底 (it stops early on no gain).
> 4. **Fake decode** (§8.1) also leans the upper body by seed (`lean = -1.2 + 0.6·k`). With width alone the ±15° azimuth search rotates a too-wide ellipsoid into a match and the right seed won by < `tie`; a lateral lean cannot be faked by rotation, so "the seed the photo was made from wins" holds with a margin of 6 points. `fake_latent` stores the seed in its first four cells so `fake_decode` works from the latent alone (as the real decode does).
> 5. **`drop_thin`**: (a) a far piece is dropped only if it is thin — less than half of it survives the opening (`THIN_SOLID = 0.5`). Without this a separate thick object (the existing "two objects" test photo) was cut and the `thin` advisory fired on it; that case belongs to 「只留最大塊」. (b) The stub where a dropped stand meets the body is removed by clearing non-core pixels within r + 2 of the dropped piece, instead of "components of mask − core", which in practice joined fingers and chain to the stand through the 1-px rim the opening shaves off and removed them too.
> 6. **Thin-wall estimate on the preview**: `write_outputs` calls `report(thin=False)` and measures thickness on the printable *preview* (`thickness` on a 327 k-face master alone took 10 s). The score reuses that measurement instead of measuring again.
> 7. **Self-test rows are G08 / G09**, not G07 / G08: G07 (print prep at 80 mm) already existed. G08 samples once and decodes at 512 and 768 (seconds, faces, NaN faces, VRAM, p95 at 150 mm), G09 scores G08's 512 mesh. They create no gallery entries.
> 8. **Detail image / 再細一級 buttons** are refreshed by `cur_gid.change` / `g_sel.change` (`entry_extras`) instead of widening the existing output tuples of `generate_single`, `render_single`, `detail_outputs` (tests and the job payload format depend on their lengths). The auto box is rendered by a second handler on the single tab's sig (`render_single_extra`); `render_single` maps an auto payload onto its usual 14 outputs.
> 9. **Smaller items.** `face_budget(draft, 0)` = 100 000 (the slider's 0 means "no simplification", but drafts are always capped); `face_budget(finer, 0)` = 0. Old entries without `params.faces_ui` re-use the current `ui.print_faces` for refine/redecode (their stored 50 000 was the old default). `simplify` is also used for Hunyuan3D-2mv (was `FaceReducer`). `can_redecode` requires preset `fine` (drafts have a latent but no 「再細一級」). `stop_reason()` is not a separate function: cancel and budget are checked inline before each candidate / rung. The 「精細」 rung runs even when the budget is spent (otherwise a budget stop would leave nothing printable). `redecode_entry` stores `redecode.better/why` too. `meta.result.faces_preview` is recorded. Stage names `sample`, `decode`, `score`, `detail` appear in `metrics.stages_s` (`generate` = sample + decode). Bundle: `auto-runs.json` (three newest `run.json`, absolute paths reduced to file names, `advice` dropped). `APP_VERSION = "2026-11-30.6"`.
> 10. **On-pod scripts** are in `img-to-3d/tools/r5/` (`start.ps1` uploads only `pod/`): copy them with `scp -P <port> -i ~/.ssh/runpod_duck img-to-3d/tools/r5/r5_*.py root@<ip>:/workspace/r5/`. They import `render.py`/`printprep.py`/`score.py` from `/workspace/img-to-3d` (or `IMG3D_POD_DIR`).

> **Implementation notes, Phase B (2026-11-30, 「二次精修（超細）」, UltraShape 1.0).** Built after experiment R1 passed on an RTX 3090 (6 min 31 s including ≈ 1 min load, 23.9 GB VRAM peak of 24, output 3.86 M faces, not watertight, a very large visible gain on face and fur; R1 ran upstream's own script by hand with the page stopped). The integrated code has **not** run on a GPU yet: everything below ran in `--fake` mode (`tests/test_fake.py`, 116 tests, 9 new) and on an iPhone 13 viewport (Playwright). Upstream code was read, never imported or executed here.
>
> **What exists now.** `pod/worker_refine.py` (venv B, JSON-lines like `worker_trellis.py`; `--fake` subdivides the input and adds a visible ripple, can fake OOM / drift / crash); `app.refine_ultra()` (worker → simplify to `face_budget("ultra")` → `write_outputs` (repair, report, score, detail sheet) → guard → before/after `compare.jpg`; new gallery entry in the source's group, `refined_from`, preset 「超細」, `meta.ultra`; the source gets `meta.ultra_last`); job kinds `ultra` (single tab) and `gultra` (gallery) on the existing job system (names `refine`/`grefine` were already taken by 精細重做); a 「二次精修（超細）」 button + plan line + before/after image under a finished single-image result and in the gallery detail; the auto-optimise rung; `setup.sh` part `step_ultrashape`; contract entries (repos `ultrashape`, `cubvh`); doctor rows I15 (packages, numpy 1.x), I16 (cubvh on the GPU), I07/I12/I01/E08 extensions, bundle files; self-test rows L11 (load) and G10 (refine the G02 result); `app.py --refine <gallery id>` runs the same function from the command line (page stopped).
>
> **Constants that real runs must confirm** (each is one line):
>
> | Constant | File | Value | Evidence / status |
> |---|---|---|---|
> | `REFINE_DEFAULT` | `pod/app.py` | steps 30, num_latents 32768, octree 1024, chunk 8000 | R1: 6 min 31 s, 23.9 GB on a 3090 **with the page stopped**. In the app the main process keeps a CUDA context (and RMBG-1.4 until `prep.park()` moves it), so the first in-app run may OOM and fall back |
> | `REFINE_REDUCED` | `pod/app.py` | num_latents 16384, octree 768, chunk 2048 | **untested** (upstream README's direction). Used after an OOM (worker restarted once) or from the start on cards < `REFINE_MIN_GB` |
> | `REFINE_MIN_GB` | `pod/app.py` | 23.0 | a 24 GB card reports ≈ 23.6–24.0 GiB |
> | `autoopt.GUESS["ultra"]` | `pod/autoopt.py` | 450 s | R1 391 s + an **estimated** 60 s for simplify 3.86 M → 800 k faces, repair, score, detail sheet. Replaced by the user's own median (`app.ultra_typical`, `autoopt.typical(rungs=…)`) after two runs |
> | `gpu_arbiter.RAM_LOAD["refine"]` | `pod/gpu_arbiter.py` | 24 GB | estimate (7.4 GB checkpoint read whole + models built on the CPU in fp32 before the fp16 cast). R1 was not killed on a 31 GB container, but the page was stopped |
> | `MODES[…]["rungs_refiner"]`, `label_refiner`, `budget_min_refiner` | `pod/autoopt.py` | quick `[fine]`; standard `[fine, ultra]` (≈ 15 min, 25 min cap); thorough `[fine, ultra]` with 4 rounds (≈ 21 min, 40 min cap) | E1 (768 adds nothing visible) + R1 |
> | `score.DEFAULTS["guard_drop"]` | `pod/score.py` (prefs `score.guard_drop`) | 3.0 | unchanged; the outline score before/after on the real figure is still pending (R1 step 6 was not reported) |
> | `ULTRASHAPE_CKPT_BYTES` | `pod/setup.sh` | 7 366 231 254 | R1 |
>
> **Where the code differs from §5.6, and why:**
>
> 1. **No CPU offload.** `enable_model_cpu_offload()` / `--low_vram` fails at `5e8dcef` (R1: "Cannot generate a cpu tensor from a generator of type cuda"). The worker builds the pipeline from `instantiate_from_config` like `scripts/infer_dit_refine.py`, casts each model to fp16 **on the CPU** and then moves it (same final state as upstream's move-then-cast, lower load-time VRAM peak), `torch.load(…, weights_only=True)`.
> 2. **The OOM ladder is in the app, not in the worker**: an OOM poisons the worker, the arbiter restarts it (the TRELLIS.2 mechanism), and `_run_refiner` retries once with `REFINE_REDUCED`; `meta.ultra.lowered` = `"oom"` / `"small_card"` / null. A second OOM → 「二次精修顯示記憶體不足（省記憶體的設定也不夠）。原本那一件還在。」 and no half-written folder.
> 3. **Exclusive card.** `gpu_arbiter.EXCLUSIVE = ("refine",)`: besides parking in-process models and stopping other workers (as for any worker), registered `exclusive_hooks` run — `preprocess.park()` moves the always-resident RMBG-1.4 to the CPU (it comes back on its next use).
> 4. **Stubs.** Only `flash_attn` is needed (`rembg` is imported only by the example script and `ultrashape/rembg.py`, which we never import; a contract FACT checks that `ultrashape/__init__.py` does not import it). The worker writes the stub into `<LOG_DIR>/.refine-stubs/` at run time and **appends** that folder to its own `sys.path` only when `find_spec("flash_attn")` is None. Nothing is shipped as a module file, nothing is on any other process's path (`start.ps1` uploads only top-level `pod/*.py`, so a stub sub-folder would not even reach the pod).
> 5. **Install.** `cubvh` is cloned to `$EXT/cubvh` at `de1badf` (recursive, Eigen from gitlab.com) and installed with `--no-deps --no-build-isolation --force-reinstall`: its declared dependencies (kiui, …) are not used at inference and are the likely way R1's unconstrained install pulled numpy 2.x. All `pip` calls go through `pip_r` = `-c constraints2.txt -c pins-b.txt -c constraints-refine.txt` with **no** unpinned fallback. `constraints-refine.txt` is written right before the install from the current versions of torch, torchvision, transformers, diffusers, accelerate, huggingface-hub, safetensors, tokenizers, xformers, flash-attn, cumesh, flex-gemm, o-voxel; afterwards the step fails (no marker) if any of them moved or numpy is not 1.x. `numpy` and `scipy` are named explicitly so a pod that ran R1 (numpy 2.5.5, scipy 1.18.1) is brought back to `pins-b` (1.26.4 / 1.17.1). `pins-b.txt` now also pins numpy, scipy, scikit-image, pymeshlab, einops, omegaconf (same as pins-a) and timm 1.0.15, pytorch-lightning 1.9.5, torchmetrics 1.9.0, lightning-utilities 0.15.3, imageio, tifffile, networkx, lazy-loader. The disk gate is 12 GB (checkpoint 7.4 GB + DINOv2-large 1.2 GB pre-fetched into the HF cache + build), not 25. Markers: `$VENV2/.installed-refine`, `$VENV2/.build-arch-refine`, `$WEIGHTS/.done-ultrashape`.
> 6. **Which mesh is refined**: the entry's main GLB (after our repair and simplification), not a raw decode — the button works for any finished single-image entry, including TripoSG and TRELLIS.2 (the page says those were not tried on a GPU; TRELLIS.2's view is not aligned to the photo).
> 7. **Guard** (`autoopt.ultra_guard`, shared by the ladder and the button): outline `sil` (not the total) must not drop by more than `guard_drop`; no last-resort rebuild in repair; at most one more shell; no score → not used. A failed guard keeps the new entry as a 候選 and, for the button, leaves the page on the source entry.
> 8. **`api.refine(gid, run, k, progress)` returns a finished gallery id** (the spec had `(trimesh, info)`): the refined entry needs its own params, `meta.ultra`, compare image and guard, so `app.refine_ultra` builds the whole entry; autoopt only records the rung. Runs store `rungs_plan` and `budget_min` at creation, so a resumed run keeps its plan; `typical()` only mixes runs with the same ultra/no-ultra plan.
> 9. **VRAM table**: `doctor.VRAM_MEASURED_GB["ultrashape"] = 24` (measured, shown as 「實測用到」) instead of `VRAM_NEED_GB = 16`.
> 10. **Self-test codes** are L11 / G10 (L10 and G09 were taken). G10 refines the G02 Hunyuan3D-2.1 draft.
>
> **Not done / not verified:** any GPU run of the integrated code; numpy 1.26.4 with UltraShape (R1 ran with 2.5.5); the cubvh probe's corner order (it only checks that faces come out); the reduced settings; the time estimate's post-processing part; the RAM estimate; the outline score before/after on the real figure.

Destination in the repository: `img-to-3d/docs/spec-round5.md` (the implementer adds an "implementation notes" block on top, as in the earlier specs).

Researched 2026-11-30 against the code in the repository at HEAD `27ac318` (67 tests). Nothing in the repository was modified. No downloaded third-party model code was imported or executed here; upstream code was read only. The sandbox has no GPU; `huggingface.co`, `runpod.io`, `comfyui-wiki.com`, `comfy.icu` and `orcarouter.ai` were not reachable.

**Evidence labels**

- **[SRC path:line]** read in source at the pinned commit (paths are relative to the upstream clone under `scratchpad/ext/`, or to `img-to-3d/` when they start with `pod/`).
- **[WEB url]** web / registry lookup on 2026-11-30 (list in §14).
- **[GPU-RUN]** observed on the real pod on 2026-11-30 (RTX 4090 24 GB, `runpod/pytorch:1.6.0-cu1281-torch260-ubuntu2204`); these are the facts handed to me, I did not measure them.
- **[PROTO]** measured here on CPU with a throw-away prototype that only imports this project's own `pod/render.py` (scripts in `scratchpad/research/r5/proto/`; synthetic shapes, not real photos).
- **[UNVERIFIED]** inference that could not be checked here. Every one that matters is tied to an on-pod experiment in §9.

**Sources read for this round** (in addition to earlier specs)

| Source | Commit / date | What for |
|---|---|---|
| Tencent-Hunyuan/Hunyuan3D-2.1 (`ext/Hunyuan3D-2.1`) | `82920d6` (pinned) | `hy3dshape/pipelines.py`, `preprocessors.py`, `postprocessors.py`, `models/conditioner.py`, `models/autoencoders/{model,volume_decoders,surface_extractors,attention_processors}.py`, `gradio_app.py`, `hy3dpaint/DifferentiableRenderer/{camera_utils,MeshRender}.py`, training config |
| VAST-AI-Research/TripoSG (`ext/TripoSG`) | `fc5c409` (pinned) | `scripts/{inference_triposg,image_process}.py`, `triposg/pipelines/pipeline_triposg.py`, `triposg/inference_utils.py` |
| PKU-YuanGroup/UltraShape-1.0 (cloned to `research/r5/src/`) | `5e8dcef` (2026-01-06) | README, LICENSE, `scripts/infer_dit_refine.py`, `configs/infer_dit_refine.yaml`, `ultrashape/` import graph |
| hi3d-official/Hi3Dv1.0 (cloned to `research/r5/src/`) | `13657ad` (2026-10-24) | README, `docs/{pipeline,installation}.md`, `pyproject.toml`, `docker/constraints.txt`, LICENSE (scanned) |
| READMEs fetched from raw.githubusercontent.com | 2026-11-30 | Hunyuan3D-Omni, Hunyuan3D-Part, HY3D-Bench, DetailGen3D, Stable-X/Hi3DGen (now "Stable3DGen"), Direct3D-S2, TripoSF, ashawkey/cubvh |

**A parallel change this spec builds on.** Another engineer is adding a server-side job system (`pod/jobs.py`: one background worker thread, FIFO queue, jobs persisted as JSON under `outputs/_jobs/`, a polling `gr.Timer` that re-attaches after a reload, a 「生成紀錄」 section with re-run/cancel). This spec does **not** define that machinery. The auto-optimise run is designed as **one long job** on top of it; §6.7 lists exactly what the loop needs from the job record and its hooks.

---

## 0. Summary of decisions

**Theme: stop throwing away what the model already produced, then add an honest automatic loop: several seeds → score each against the photo → keep the best → decode the *same* shape at higher resolution → (optionally) run a real refiner. The models are not retrained and the page says so.**

| # | Item | Decision | One-line reason |
|---|---|---|---|
| 1a | Face budgets: separate **print** budget (STL + master GLB) from **phone preview** | **In** | Default 50 000 faces discards 94 % of a raw 889 206-face mesh [GPU-RUN]; slider tops out at 300 000 [SRC pod/app.py:2233]. New defaults 100 k / 400 k / 800 k by quality, slider to 1 000 000, preview always ≤ 100 k |
| 1b | Hunyuan3D-2.1: **sample once, keep the latents, decode as often as needed** | **In. The technical core of the round.** | `output_type="latent"` and `pipe._export(latents, …)` exist at the pinned commit [SRC hy3dshape/pipelines.py:658-691, 778-783]. Latents are 4096 × 64 fp16 ≈ 0.5 MB per shape. Finer = same shape, guaranteed |
| 1c | Octree **768** through the exact hierarchical decoder | **In** (gated by experiment E1) | Dense decoding is (res+1)³ queries [SRC volume_decoders.py:141-182]; `HierarchicalVolumeDecoding` evaluates only near the surface with exact attention [SRC volume_decoders.py:185-277]. Thin parts measured 0.7 mm at 150 mm [GPU-RUN] are ≈ 2.3 grid cells at 512 |
| 1d | Octree 1024, more steps, higher guidance, bigger `num_chunks` | **Later / experiment only** | The decoder's positional encoding tops out near 4 cells at 512 (8 frequencies is the code default [SRC model.py:254]; the released config is [UNVERIFIED]); 1024 is mostly oversampling, ≈ 3.5 M faces. No evidence for steps > 50 or guidance ≠ 5.0 |
| 1e | FlashVDM (top-k) | **Keep for drafts only** | It is an approximation [SRC attention_processors.py:35-70]; the exact hierarchical decoder gives the speed without it |
| 1f | A "detail picture" rendered from the **full** mesh | **In** | The phone viewer shows a simplified preview; without this the user cannot see what a finer level bought |
| 2a | Pre-frame the cut-out for Hunyuan (crop, pad, antialiased resize) | **In**, small | Upstream shrinks a ≤ 2000 px canvas to 512 with `INTER_CUBIC`, no antialias [SRC preprocessors.py:100] |
| 2b | "去掉細長的支架" — automatic thin-prop removal + a check that suggests it | **In**, off by default | Algorithmic, previewed, CPU-only. Hand-masking the stand did **not** improve the figure [GPU-RUN], so it is offered for printability and framing, not sold as a quality gain |
| 2c | More upscaling | **Skip** | Hunyuan uses 435 px of subject; the test photo has far more. Not the bottleneck |
| 3a | **Silhouette score** (boundary-tolerant IoU after a small pose search) + thin-part recall + print sanity | **In** | Computable with `render.py` + OpenCV, ≈ 2–3 s per mesh on CPU, zero noise on identical shapes [PROTO] |
| 3b | Edge-agreement "detail" number | **In as a recorded number, weight 0** | Works on synthetic shapes [PROTO]; on painted figures paint edges ≠ geometry. Weight is switched on only if E2 shows it agrees with a human |
| 3c | DINOv2 / CLIP similarity, symmetry, back plausibility | **Skip** (DINOv2: Later after E2) | Grey render vs. painted photo is a domain gap; CLIP saturates; a posed figure is not symmetric; nothing can judge a guessed back |
| 4 | **The loop** `pod/autoopt.py`, as one job on the new job system | **In. The feature.** | Rounds of 4 seeds, stop on no gain / budget / cancel, ladder 精細 → 更細 → (超細), resumable from `run.json` + stored latents |
| 4b | Score shown on every single-image generation (batch grid, compare table) | **In**, small | Same function; makes "一次 4 個" and "三個模型都跑" mark a suggested best |
| 5 | Refiner: **UltraShape 1.0** as optional last rung 「超細」 | **In as Phase B, gated by experiment R1** | Only refiner with a public report of running at ~1008–1024 on an RTX 4090 in ≈ 40 s and on 16 GB [WEB issue #4]; built on and for Hunyuan3D-2.1; conditions on the image at 1022 px with 32 768 tokens [SRC configs/infer_dit_refine.yaml]. **Licence is the Tencent Hunyuan 3D 2.1 Community License, not Apache-2.0** as round 4 recorded [SRC UltraShape LICENSE:1] |
| 5b | Hi3D v1.0 (formerly Sparc3D, released 2026-10-23) | **Later — first challenger** | Validated only on a 96 GB H20; Python 3.10 only; pinned `spconv-cu120==2.3.6` has no cp312 wheel [WEB pypi]; five weeks old |
| 5c | DetailGen3D, Hi3DGen/Stable3DGen, Direct3D-S2, TripoSF, Pixal3D, TRELLIS.2 1536, Hunyuan3D-Omni/Part | **Skip / Later** (table in §4.5) | Wrong base, wrong input, VAE only, or a full second generator rather than a refiner |
| 6 | Part-wise refinement (head / torso / legs) | **Skip — a trap** | Needs part detection, per-part scale/pose recovery and a seam-free SDF fusion; the refiner in 5 is the principled version of the same idea |
| 7 | Synthesised side/back views → Hunyuan3D-2mv | **Skip** (experiment-only, not in this round's budget) | A synthesised back is still a guess, 2mv is an older, coarser model, and the edit models need a 20 B-parameter stack. Real extra photos already have a tab |
| 8 | Normal-map detail transfer onto the front | **Skip** | Front-only, needs pixel-exact registration, embosses paint and lighting as geometry |
| — | New Python dependencies, Phase A | **None** | NumPy, OpenCV, SciPy, pymeshlab, trimesh are already pinned |
| — | New dependencies, Phase B only (venv B) | `cubvh` (MIT, CUDA build), `pytorch-lightning==1.9.5`, `omegaconf` | Hard imports in UltraShape's import graph |

**What the user gets:** one extra button 「自動優化」. It queues a job that survives the phone leaving the page, shows a table of candidates with scores, keeps the best, makes it finer step by step, stops by itself with a stated reason, and sends a Telegram message with a before/after strip. Expected time roughly 4–15 minutes and US$0.05–0.17 at US$0.69/h (estimates until E1/E4 give real numbers; shown before starting, and taken from the user's own history once there is one).

**What it cannot do, and the page says so:** it cannot make the model better than its best seed, it cannot know what the back looks like, and its score sees outlines, not faces.

---

## 1. Reading of the first real run

Facts [GPU-RUN]: Hunyuan3D-2.1 fine (50 steps, octree 512, dense decode): load 47 s, generate 65 s, simplify 15 s, VRAM peak 8.65 GB, raw 889 206 faces → simplified to 200 000. TripoSG fine: load 12 s, generate 10 s, simplify 15 s, 5.7 GB, raw 773 692 faces, not watertight before repair. Hunyuan clearly better. Remaining complaints: face almost featureless, fur collar blobby, back guessed, thinnest parts 0.7 mm at 150 mm. Hand-masking the light stand: figure about the same, base worse.

What these imply for the design:

1. **The decimation was the largest avoidable loss.** With the UI default the 889 k-face mesh becomes 50 k faces. At 150 mm tall and roughly 400 cm² of surface that is an average edge of ≈ 1.4 mm: every relief finer than a millimetre is gone before the user sees anything. At 400 k faces the average edge is ≈ 0.45 mm, about the nozzle width of an FDM printer. This is fixed by defaults, not by a model.
2. **The grid is the limit for thin parts, the latent set is the limit for the face.** At octree 512 the box [-1.01, 1.01]³ has cells of 0.00395 units; a 150 mm figure spanning ≈ 1.9 units gives ≈ 0.31 mm per cell, so a 0.7 mm wall is ≈ 2.3 cells: marching cubes can barely represent it. A denser decode of the same latents helps there. The face is different: 4096 latent tokens and a 518 px image [SRC conditioner.py:83-85, training config `image_size: 518`] in which a 1/6 figure's face is about 30 px wide. No decode setting adds information that is not in the latents; only a refiner that looks at the image again at higher resolution can (§4.5).
3. **Hand-masking the stand changed little, and that is consistent with the source.** `ImageProcessorV2.recenter` always scales the alpha bounding box to 85 % of the frame [SRC preprocessors.py:36-88]; removing the stand makes the figure ≈ 1.4× larger in the 518 px input, which is still a ~45 px face. So framing is a small lever for Hunyuan3D-2.1 itself. It matters more for the refiner (1022 px input) and for printing (a 0.7 mm stand cannot be printed anyway).
4. **A smooth anime face is partly correct.** On a painted figure the eyes are paint on a nearly smooth surface. A geometry-only model that returns a smooth face with a nose bump is not necessarily failing, and no score computed from geometry can tell "missing detail" from "detail that was paint". The UI text and the scoring section are written with this in mind.

---

## 2. Scope of the round

**Phase A (must, no new model):** budgets (§5.1), latents and re-decode (§5.2), framing and thin-prop removal (§5.3), scoring (§5.4), the loop as a job (§6), UI (§7), tests (§8).

**Phase B (optional last step, only if experiment R1 passes):** UltraShape as a third worker and the 「超細」 rung (§5.6). Phase A is complete and useful without it; when the refiner is not installed the rung is simply absent, like any uninstalled model.

Everything else is in §11 with the reason.

---

## 3. What upstream actually supports at the pinned commits

### 3.1 Hunyuan3D-2.1 (`82920d6`)

| Fact | Evidence |
|---|---|
| `__call__(image, num_inference_steps=50, …, guidance_scale=5.0, generator, box_v=1.01, octree_resolution=384, mc_level=0.0, mc_algo=None, num_chunks=8000, output_type="trimesh", enable_pbar=True, mask=None, **kwargs)`; `callback` and `callback_steps` are read from `kwargs` and called as `callback(step_idx, t, outputs)` after each step | [SRC hy3dshape/pipelines.py:693-776] |
| The call is `@torch.inference_mode()`; `_export(latents, output_type, box_v, mc_level, num_chunks, octree_resolution, mc_algo, enable_pbar)` returns the latents untouched when `output_type == "latent"`, otherwise scales by `1/vae.scale_factor`, runs `vae(latents)` and `vae.latents2mesh(...)` | [SRC pipelines.py:658-691] |
| Default volume decoder is `VanillaVolumeDecoder`: a dense `(res+1)³` grid, `num_chunks` queries per forward pass. 512 → 135 M queries, 768 → 455 M, 1024 → 1 077 M | [SRC model.py:204-205; volume_decoders.py:141-182] |
| `vae.enable_flashvdm_decoder(enabled=True, adaptive_kv_selection=False, mc_algo="mc")` selects `HierarchicalVolumeDecoding`: dense at ≥ 63, then only points near the surface at each doubling; untouched cells are NaN. Attention is exact (the FlashVDM processor resets `topk=False` after each call) | [SRC model.py:218-235; volume_decoders.py:185-277; attention_processors.py:56-70] |
| `adaptive_kv_selection=True` is FlashVDM proper: top-k keys per query block, an approximation; resolutions are rounded (512 → 504) | [SRC volume_decoders.py:280-321; attention_processors.py:40-55] |
| Surface extraction is skimage marching cubes (`lewiner`) on the CPU; vertices `/(res+1)*size+min` | [SRC surface_extractors.py:101-124] |
| Upstream demo: steps default **30**, octree slider max **512**, guidance 5.0 | [SRC gradio_app.py:558-568] |
| `FloaterRemover` drops components below 0.5 % of faces; `FaceReducer` is pymeshlab QEM with `preservetopology`, `preservenormal`, `preserveboundary` | [SRC postprocessors.py:37-58] |
| Image path: alpha bbox → scaled to 85 % of a `max(H,W)` canvas with `INTER_AREA` → composited on white → `cv2.resize(…, (512, 512), INTER_CUBIC)` → conditioner resizes to 518 (bilinear, antialias) → DINOv2-L | [SRC preprocessors.py:36-107; conditioner.py:83-85] |
| Front of the output: the paint pipeline maps the mesh with `(x, y, z) → (-x, z, -y)` and puts the azimuth-0 camera on the new +Y axis, i.e. on **+Z of the Y-up mesh**. This matches `render.py`'s "正面朝 +Z" | [SRC hy3dpaint/DifferentiableRenderer/MeshRender.py:703-704; camera_utils.py:35-50] |
| That the *input photo's* viewpoint is that azimuth-0 view (output is view-aligned, not canonical) | **[UNVERIFIED]** → experiment E0, no GPU time |

Cost estimates for decoding (to be replaced by E1's measurements): the 65 s "generate" [GPU-RUN] is sampling (100 DiT forward passes with CFG) plus 135 M dense queries; the split is unknown. The hierarchical decoder at 768 evaluates a band of a few cells around the surface, a few tens of millions of queries, plus dense helper tensors of 769³ fp16 ≈ 0.9 GB each. **[UNVERIFIED]** peak VRAM ≈ 12–14 GB, fits 24 GB and 20 GB. At 1024 the helper tensors are ≈ 2.15 GB each and skimage needs a 4.3 GB float32 volume in RAM; **[UNVERIFIED]** ≈ 17 GB VRAM, tight on a 20 GB card.

### 3.2 TripoSG (`fc5c409`)

`run_triposg` exposes only seed, steps, guidance and faces [SRC scripts/inference_triposg.py:23-46]; the pipeline itself takes `num_tokens=2048`, `flash_octree_depth=9`, `use_flash_decoder=True` [SRC pipeline_triposg.py:178-196] and the released weights were trained on 2048 tokens [SRC README.md:36]. Image path: bbox of `alpha > 0`, 10 % padding, white background [SRC scripts/image_process.py:111-141], then the DINOv2 feature extractor. No `output_type="latent"`. **Decision: TripoSG stays the fast draft model; it gets the new face budget and a score, nothing else.** It lost clearly on the real photo [GPU-RUN]; pushing its octree depth is not worth a custom call path.

### 3.3 What is not available

No open successor to Hunyuan3D-2.1's shape model: Hunyuan3D-Omni (2025-09-25, 3.3 B, 10 GB) is 2.1 plus point/voxel/bbox/pose control, same 4096-token capacity [WEB Hunyuan3D-Omni README]; HY3D-Bench (2026-02) ships a 0.8 B *baseline* [WEB HY3D-Bench README]; 2.5/3.0 remain hosted. TripoSF is still a VAE only [WEB TripoSF README].

---

## 4. Research answers, item by item

### 4.1 Stop losing detail we already have

| Lever | Recommendation | Evidence and cost |
|---|---|---|
| Print face budget | **In.** Draft 100 000, fine 400 000, finer / ultra 800 000; slider 0–1 000 000 | 50 k default and 300 k cap [SRC pod/app.py:2233]. Binary STL is 50 bytes per face: 400 k = 20 MB, 800 k = 40 MB. Upload limits of print services vary and were not checked **[UNVERIFIED]**; 1 M faces / ~50 MB is a common ceiling, hence the cap. Simplify 889 k → 200 k took 15 s [GPU-RUN]; 889 k → 400 k is a milder collapse (E6 measures it) |
| Phone preview | **In.** `preview.glb` at 100 000 faces whenever the master has more than 150 000 | Today a preview is only made above 200 k, at 50 k [SRC pod/app.py:114, 934-939]. The master GLB stays downloadable |
| Simplification method | **Keep pymeshlab QEM**, one helper with `preservetopology`, `preservenormal`, `preserveboundary` for every model | Same call Hunyuan's `FaceReducer` uses [SRC postprocessors.py:37-50]; today's TripoSG path uses the bare defaults [SRC pod/app.py:690-699]. `pyfqmr` (MIT, cp312 wheels [WEB pypi]) would be faster but is a new dependency for seconds saved: Later |
| Repair on big meshes | **Unchanged threshold** (`HEAVY_FACES = 800 000` [SRC pod/printprep.py:24]); budgets are chosen to stay at or below it | Hunyuan's marching-cubes output is closed by construction, so the heavy stages rarely run for it |
| Octree 768 (exact hierarchical) | **In**, as the 「更細」 level | §3.1. Decision rule in E1 |
| Octree 1024 | **Later** | Oversampling beyond the decoder's finest frequency (`num_freqs = 8` is the code default [SRC model.py:254]; the value in the released `config.yaml` is **[UNVERIFIED]**), ≈ 4× the faces, ≈ 17 GB VRAM **[UNVERIFIED]**, would not fit the 20 GB cards comfortably |
| Exact hierarchical decoder at 512 instead of dense | **In if E1 shows it equals dense** (constant `HY21_FINE_DECODER`, default `"dense"` until then) | Same queries near the surface, far fewer elsewhere |
| Steps 50 → 30 for the loop's sampling | **Decide in E4** (default stays 50) | Upstream demo default is 30 [SRC gradio_app.py:560]; 40 % less sampling time per candidate if the result is the same |
| Guidance 5.0 → 7.5 as a second variant | **Decide in E5** (default: seeds only) | No evidence either way |
| `num_chunks` 8000 → larger | **Skip** | Speeds only the dense decoder, which E1 is expected to retire |
| FlashVDM | Draft decodes only (as today) | §3.1 |
| TRELLIS.2 1536 | **Unchanged** (already selectable, may not fit 24 GB) | Not installed on the pod yet; nothing new to decide |

### 4.2 Subject framing

What each model does to the image is in §3.1 / §3.2. Where our own code wastes pixels:

- `store_input` / `prep.raw` keep the cut-out at up to 2000 px [SRC pod/preprocess.py:335; pod/app.py:618] and hand it to Hunyuan as is. Upstream then shrinks the 2000 px square to 512 with `INTER_CUBIC` and no prefilter: roughly 4× decimation with aliasing on exactly the fine structures (chains, fur, face lines) the user cares about.
- The padding added by `pad_alpha` [SRC pod/app.py:1071-1078] does not matter: both models crop to the alpha box.

Decisions:

1. **`preprocess.frame_square(rgba, inner=435, size=512)` — In.** Crop to the alpha box, resize with premultiplied alpha and `Image.LANCZOS` so the long side is 435 px, centre on a transparent 512 canvas. Upstream's `recenter` then computes a scale of 435/434 and its two resizes are near-identities. Used for Hunyuan3D-2.1 only (TripoSG's processor resamples properly; TRELLIS.2 has its own path). E3 A/Bs it on the real photo; it stays on unless it is visibly worse.
2. **`preprocess.drop_thin(mask, strength)` — In, default off**, plus a new advisory check `thin`. Method (CPU, OpenCV): opening with a disc of radius `r = k·sqrt(area)` (`k` = 0.02 弱 / 0.035 強) → largest component = *core*; every connected piece of `mask − dilate(core, r+1)` is a protrusion; a protrusion is **dropped only if it reaches far from the core**: the maximum of the distance transform over the piece exceeds `max(4·r, 0.25·sqrt(core area)) + r`, i.e. about a quarter of the body's size. Fingers, hair tips and a chain lying against the body are thin but close, so they stay; a light stand, boom and lamp are one far-reaching piece and go, with no stub left behind and no notch cut into the base. On a synthetic mask (body, base, far pole with boom and lamp joined to the base, four fingers, a chain along the body) both strengths removed exactly the stand and kept everything else; a first version with a reach of `4·r` alone also removed the fingers at the weaker strength, which is why the reach is tied to the body size [PROTO]. A long sword held away from the body would be removed too — hence an option with a preview, not a default. The check fires when dropping would shrink the bounding box's long side by ≥ 15 % and says: 「有細長的東西伸得很遠（像支架、桿子），主體在畫面裡變小了：只要主體的話，到『去背不理想？』打開『去掉細長的支架』。」
3. **No change to upscaling.** The 400 px rule is right for a 435 px model input. With the refiner (1022 px input) the stored full-resolution cut-out is passed, not the 512 one.
4. **Not done:** choosing the crop automatically inside the loop. Whether the stand belongs to the model is the user's intent, and a variant scored against its own (smaller) mask is not comparable with the others.

### 4.3 Automatic scoring: what is computable, and how far to trust it

Everything below runs on the CPU with NumPy, OpenCV, SciPy and `render.py`. Numbers are from the prototype [PROTO] on synthetic "figure with a light stand" meshes.

| Signal | How | Reliability | Where it misleads |
|---|---|---|---|
| **Silhouette agreement `sil`** (main term) | Normalise the cut-out mask (centroid and area of its *core*, so thin parts do not steer the alignment). Render the mesh silhouette orthographically from the front prior, search azimuth ±15° and elevation 0–20°, refine a 2-D scale/shift, re-rasterise directly in the photo's frame, compute a **boundary-tolerant IoU** (pixels within 2 px of the other mask are not counted as errors) | Good for gross shape. Identical shape → 1.000 at any tessellation; stand dropped → 0.932 with 6.7 % of the photo mask unexplained; 12 % too wide → 0.906; wrong elevation by 10° → 0.850 (hence the search) [PROTO] | Sees only the outline. Blind to the face, to relief inside the outline, to the back. Azimuth is weakly determined for roundish objects (IoU ≥ 0.988 anywhere within ±40° [PROTO]) — harmless for the score, fatal for anything pixel-exact. Perspective in a close phone photo lowers every candidate equally. A plain bbox-fit IoU was unusable: 0.47 for "stand dropped" and ±0.05 noise from render size [PROTO] |
| **Thin-part recall `thin_keep`** | Thin = photo mask minus its dilated core; fraction of thin pixels within 2 px of the render | Good detector for "dropped the stand / chain / sword" (0.21 vs 1.00 [PROTO]) | Penalises a model for omitting a prop the user did not want. `None` when the photo has under 1 % thin pixels |
| **Print sanity `pen`** | Raw watertight, extra shells, share of wall samples under 1 mm at the chosen size, depth/width ratio (relief-like pancake) | Facts, not taste | A faithful thin prop is "bad" here. Kept small (≤ 25 points) and itemised in the UI |
| **Edge agreement `detail`** | Canny edges of the photo inside the mask vs. depth and normal discontinuities of the aligned render; F1 with 2 px tolerance | Separates "has relief" from "smooth" on synthetic shapes (0.63 vs 0.30) but also rewards noise (0.60 for a lumpy surface) [PROTO] | Paint, shadows and highlights are edges without geometry; needs the pose right to a few pixels. **Weight 0 until E2** |
| DINOv2 patch similarity (photo vs. shaded render) | The encoder is already on the card inside the Hunyuan conditioner | **[UNVERIFIED]**; plumbing cannot be tested in fake mode | Domain gap between a painted photo and a grey render may exceed the seed-to-seed difference. Later |
| CLIP similarity | Would need a 1.7 GB download | Too coarse to rank seeds of one image | Skip |
| Symmetry | Mirror IoU | — | A posed figure is not symmetric. Skip |
| Back plausibility | — | Not computable without a second view | Skip. Said plainly in the UI |

**Consequence for the product:** the score is a *filter and a tie-breaker*, not a judge. It reliably removes candidates with a missing limb, a dropped prop or fused legs. Between two good candidates it is often a tie, and the page says 「差不多」 instead of inventing a winner (§6.4). Every component is stored, the user's own stars and picks are compared with the score, and the gallery header reports how often they agreed.

### 4.4 The loop

Designed in §6. The research conclusions that shape it:

- Candidates must be **cheap and reproducible**: sample at the final step count, decode the draft at low resolution, keep the latents. What was scored is exactly what gets refined; no second lottery.
- "Until it stops improving" has two different meanings and needs two criteria: between rounds of seeds it is the **score** (best-so-far gain below the tie margin); between resolution levels the score cannot move, so it is the **surface change in millimetres at the chosen print size** (§5.4 `geom_delta`).
- A refiner regenerates detail and can drift, so its rung needs a **guard** (silhouette must not drop).

### 4.5 Refiner / detail models, as of 2026-11-30

| Model | Licence | Weights | Takes coarse mesh + image | VRAM / time | Install risk | Verdict |
|---|---|---|---|---|---|---|
| **UltraShape 1.0** (PKU-YuanGroup) | **Tencent Hunyuan 3D 2.1 Community License** [SRC LICENSE:1-3] — same terms as the model already in use (not EU/UK/KR; conditions for commercial use). Round 4's "Apache-2.0" was wrong | `infinith/UltraShape`, `ultrashape_v1.pt` (pickle; load with `weights_only=True`); size **[UNVERIFIED]** | **Yes** — README names Hunyuan3D-2.1 as the coarse stage [SRC README §2]; samples 409 600 surface points, voxelises at 128³, generates 32 768 latents at those voxels, image at **1022 px** [SRC configs/infer_dit_refine.yaml] | After PR #15 (merged 2026-01-05, in `5e8dcef`): octree 1008 in ≈ 40 s on an RTX 4090 24 GB with a prebuilt flash-attn wheel; 1024 on 16 GB; 1536 does not fit [WEB issue #4]. Official low-VRAM knobs: `num_latents 8192`, `chunk_size 2048`, `--low_vram` [SRC README] | Medium. Hard imports: `flash_attn` [SRC dit_mask.py:45], `cubvh` (CUDA build, MIT, bundles Eigen) [SRC surface_extractors.py:27], `pytorch_lightning` [SRC autoencoders/__init__.py → vae_trainer.py]. Pins transformers 4.37 / diffusers 0.30 but uses the same few symbols as hy3dshape | **Integrate (Phase B), after R1** |
| **Hi3D v1.0** (ex-Sparc3D; `hi3d-official/Hi3Dv1.0`, 2026-10-23) | Hi3D Open License Agreement 1.0: commercial use allowed, separate licence above 200 k MAU or US$1 M/month, "Powered by Hi3D 1.0" for commercial integrations, outputs free [SRC README "License"]. Not OSI | Safetensors, two 1.8 B transformers + VAE; DINOv2-L and CLIP-L fetched separately [SRC README] | **Yes**, any triangle mesh; 512 / 1024 / 1536 passes; image at 756 px [SRC docs/pipeline.md] | "Validated only on a 96 GB NVIDIA H20; peak memory and feasibility on smaller cards have not been established" [SRC docs/installation.md]. A third-party claim of 6 GB could not be opened **[UNVERIFIED]** | High here: `requires-python >=3.10,<3.11`; `spconv-cu120==2.3.6` has wheels only up to cp311 [WEB pypi]; flash-attn mandatory with no fallback; torch 2.5.0 validated. Means a third venv on the image's Python 3.10 with its own torch. Output is FlexiCubes + ear clipping, not guaranteed watertight | **Later.** First thing to try if UltraShape disappoints (R2) |
| DetailGen3D (VAST) | MIT [WEB HF card] | Released 2025-04 | Yes, but trained to detail **TripoSR / InstantMesh**-grade meshes [WEB README] | Not stated | Low | Skip: its target is coarser than what Hunyuan3D-2.1 already gives |
| Hi3DGen → "Stable3DGen" (Stable-X) | MIT [WEB README] | `Stable-X/trellis-normal-v0-1` | **No** — image → normal map → TRELLIS-v1-style generator | — | spconv + xformers stack | Skip: a different generator, not a refiner |
| Direct3D-S2 | MIT | Released | **No** (image → 512 → 1024 cascade) | ≈ 10 GB at 512, ≈ 24 GB at 1024 [WEB README] | torchsparse build | Skip: fourth generator at the VRAM limit |
| TripoSF | MIT | **VAE only** [WEB README] | No | ≥ 12 GB | — | Skip |
| CraftsMan3D refine | — | Could not be read (repo path 404) **[UNVERIFIED]** | — | — | — | Skip |
| Pixal3D | Code MIT, weights `pixal3d-license` (conflict noted in round 4, still unresolved [WEB search]) | Released | No (generator on the TRELLIS.2 backbone; `--low_vram` at 1024) | Unverified | venv B + `natten` build | Later, unchanged from round 4 |
| TRELLIS.2 1536 | MIT (+DINOv3 terms) | Needs the user's HF token | No | ≥ 24 GB stated | Already scripted | Unchanged |
| Hunyuan3D-Omni | Tencent community licence | 3.3 B, 10 GB | Voxel / point control, same 4096 tokens | 10 GB | Low | Skip: control, not detail |
| Hunyuan3D-Part (P3-SAM + X-Part light) | Tencent | Released | Mesh → parts | — | — | Different purpose (splitting for print); note for a later round |

**Pick: UltraShape 1.0, one refiner, optional, last in the implementation order.** Reasons in order: (1) the only one with evidence of fitting the current card and the future 20 GB cards; (2) made for Hunyuan3D-2.1 outputs; (3) it attacks the measured weakness directly — 4× the image pixels and 8× the latent tokens; (4) its training data was made watertight with thin structures thickened [SRC README abstract], which points the right way for printing; (5) same licence family the user already accepted. Unknown until R1: weight size, real time on this pod, whether the face actually improves on the test figure.

Licence note for the README: **UltraShape, like Hunyuan3D-2.1, is not for use in the EU, UK or South Korea and has conditions for commercial use.** cubvh is MIT. Nothing recommended here is non-commercial-only; diso (CC BY-NC) and RMBG-1.4 remain the existing non-commercial pieces.

### 4.6 Part-wise refinement — a trap, skip

To generate head, torso and legs separately at full input resolution and fuse them, one needs: (a) a part detector on the photo or the coarse mesh (a new model); (b) each part generated in its own normalised box with unknown scale and depth, and with the cut closed arbitrarily (the model invents a neck stump or a bust base); (c) registration of each part to the whole — ICP against the corresponding region of the coarse mesh works only where the two agree, and hidden sides will not; (d) fusion without a visible seam, which means blending signed distances on a grid of at least 768³ (dense: 455 M cells; a sparse narrow band is real engineering), using winding numbers because the parts are not guaranteed closed. Each step fails in its own way and the failures compound exactly at the neck and waist, where a figure is looked at most. A voxel-anchored refiner (UltraShape, Hi3D) is the principled form of the same idea: it re-synthesises detail everywhere at once, anchored to the coarse shape, with the image seen at 2× resolution. If a later round wants more for faces, the cheap experiment is "refiner on a head crop", judged by eye, before any fusion code exists.

### 4.7 Synthesised extra views → Hunyuan3D-2mv — skip

Candidates [WEB]: Qwen-Image-Edit 2509/2511 (Apache-2.0 base) with the "Multiple Angles" LoRAs (96 camera poses; LoRA licence not confirmed); FLUX.2 klein 4B (Apache-2.0) as an editor. Qwen-Image-Edit is a 20 B transformer plus a 7 B text encoder: on 24 GB it runs only quantised or with heavy offload, a new 30–60 GB stack. More important than the cost: a synthesised back view is still a guess, now made by a model with no 3-D consistency guarantee, and it is then fed to Hunyuan3D-2mv, which is the older and coarser model — the front would get worse to make the back differently wrong. User reports for the LoRA mention low success rates with reference images [WEB]. The case where extra views really help is when they are **real**: the 多張圖片 tab exists, and product pages often show the back. The loop's result text points there (「有背面或側面的照片？用『多張圖片』，背面就不用猜」).

### 4.8 Image-space detail transfer — skip

Normals from the photo (MoGe-2: MIT code [WEB]; StableNormal, Marigold, Lotus: diffusion-based with their own weight terms **[UNVERIFIED]**) integrated into a displacement of the front surface. Problems: it needs registration between photo and mesh to a couple of pixels, while §4.3 shows azimuth is not recoverable from the outline to better than tens of degrees for round shapes; estimators turn paint, decals and specular highlights into relief; only the front gets detail, so front and back no longer match; displaced thin parts self-intersect. For single-colour prints an "emboss the paint" effect might even be wanted (eyes as relief), but that is a stylistic tool with a preview and a strength slider — a different feature from "make the model more accurate". Not now.

---

## 5. Building blocks (Phase A unless marked)

New modules, so `app.py` does not grow further: `pod/hy21.py` (sampling / decoding / latents), `pod/score.py` (scoring, CPU only), `pod/autoopt.py` (the loop). `score.py` and `autoopt.py` must import without torch and without gradio.

### 5.1 Face budgets and the preview

`pod/app.py`:

```python
FACE_BUDGET = {"draft": 100_000, "fine": 400_000, "finer": 800_000, "ultra": 800_000}
FACE_MAX = 1_000_000
PREVIEW_OVER = 150_000         # master has more faces than this → also write preview.glb
PREVIEW_FACES = 100_000        # (was: over 200 000 → 50 000)
PRESET_LABEL = {"draft": "草稿", "fine": "精細", "finer": "更細", "ultra": "超細"}

def face_budget(preset, ui_faces):
    """Faces of the master mesh (GLB + STL). ui_faces = the slider (0 = 不簡化).
    draft: min(ui, 100k) — drafts are for choosing a seed; fine: ui; finer/ultra: min(2*ui, FACE_MAX)."""
```

- `quality_settings()`: slider `0 … 1 000 000`, step 50 000, default 400 000, label 「列印用面數上限（0 = 不簡化；草稿固定最多 10 萬）」. Help line under it: 「手機預覽另外用 10 萬面的簡化版，不影響下載的 STL。」
- Prefs: new key `ui.print_faces` (default 400000). The old `ui.faces` is ignored on load and never written again, so nobody keeps the 50 000 they never chose. `remember_ui`, `ui_values`, `multi_values`, `text_values` use the new key.
- `model_params(..., faces, ...)` stores `p["faces"] = face_budget(preset, faces)` and `p["faces_ui"] = int(faces)`.
- `simplify(mesh, n_faces)` gains `preservetopology=True, preservenormal=True, preserveboundary=True, boundaryweight=3, qualitythr=1.0` (kept: `meshing_merge_close_vertices` first). The Hunyuan branch calls this helper instead of upstream `FaceReducer` (which round-trips through a temporary PLY file). If the filter rejects a keyword (older pymeshlab), retry with the bare call and log once.
- `write_outputs`: preview rule as above. **Thumbnail, score and thin-wall estimate use the preview mesh when one exists**; the detail sheet (§5.5) uses the master.
- `printprep.HEAVY_FACES` unchanged. `repair(faces_cap=…)` already receives `params.faces`.
- `result_md`: the faces line becomes 「面數：400,000（原始 889,206；手機預覽 100,000）」.

### 5.2 Hunyuan3D-2.1: sample once, decode many times — `pod/hy21.py`

```python
LATENT_FILE = "latent.npy"
FINE_DECODER = "dense"          # flip to "hier" when E1 shows they are equal
class Cancelled(Exception): ...

def sample(pipe, image, steps, guidance, seed, on_step=None, should_stop=None):
    """→ np.ndarray float16, shape (tokens, dim). image = RGBA PIL (already framed, §5.3).
    Calls pipe(image=…, num_inference_steps=steps, guidance_scale=guidance,
               generator=torch.manual_seed(seed), output_type="latent",
               callback=cb, callback_steps=1)
    cb(i, t, out): on_step((i+1)/steps); if should_stop and should_stop(): raise Cancelled."""

def set_decoder(pipe, decoder):
    """"dense" → vae.enable_flashvdm_decoder(enabled=False)
       "hier"  → (enabled=True, adaptive_kv_selection=False, topk_mode="mean", mc_algo="mc")
       "flash" → (enabled=True, adaptive_kv_selection=True,  topk_mode="mean", mc_algo="mc")
    Returns the decoder actually set; on an exception falls back to "dense" and logs."""

def decode(pipe, latent, octree, decoder, num_chunks=8000):
    """→ (trimesh.Trimesh, info). Under torch.inference_mode():
         lat = torch.from_numpy(latent[None]).to(pipe.device, pipe.dtype)
         out = pipe._export(lat, output_type="trimesh", box_v=1.01, mc_level=0.0, num_chunks=num_chunks,
                            octree_resolution=int(octree), mc_algo=None, enable_pbar=False)
    out[0] is None → RuntimeError("no surface"). Then:
      - drop faces that touch a non-finite vertex (hierarchical grids contain NaN cells) → info["nan_faces"]
      - FloaterRemover, DegenerateFaceRemover (as today)
    info = {"octree", "decoder", "secs", "faces_raw", "vram_peak_gb", "nan_faces"}.
    octree > 512 with decoder fallen back to "dense" → RuntimeError("finer decode unavailable")."""

def save_latent(d, latent, info): ...     # np.save(d/latent.npy); returns meta dict
def load_latent(d, pipe=None): ...        # None if missing; ValueError if shape != pipe.vae.latent_shape
def fake_latent(seed): ...                # RandomState(seed).randn(4096, 64).astype(float16)
def fake_decode(latent, octree, seed): ...# deterministic fake mesh, see §8.1
```

Why `_export` and not a re-implementation: it is the function the pipeline itself calls [SRC pipelines.py:778-783], so scale factor and VAE call stay upstream's. It is private, so it goes into `upstream_contract.py` (§8.4) and `decode` has a spelled-out fallback (`lat/pipe.vae.scale_factor` → `pipe.vae(lat)` → `pipe.vae.latents2mesh(...)` → `hy3dshape.pipelines.export_to_trimesh`) used only if the attribute is missing.

`app.py::run_model`, Hunyuan branch, becomes: frame (§5.3) → `hy21.sample` → `save_latent` → `hy21.decode` → `simplify` to the budget. `PRESETS`:

```python
"hunyuan21": {"draft": {"steps": 30, "octree": 384, "decoder": "flash"},
              "fine":  {"steps": 50, "octree": 512, "decoder": hy21.FINE_DECODER},
              "finer": {"steps": 50, "octree": 768, "decoder": "hier"}},
```

Old entries carry `flashvdm: true/false`; `p.get("decoder")` wins, otherwise `"flash" if p.get("flashvdm") else FINE_DECODER`. `metrics.stages_s` gains `sample` and `decode`; `generate` stays as their sum (history-based time estimates keep working).

`meta.json` additions for every new Hunyuan3D-2.1 entry:

```json
"files": {"latent": "latent.npy"},
"latent": {"model": "hunyuan21", "shape": [4096, 64], "dtype": "float16", "steps": 50, "guidance": 5.0,
           "seed": 42, "frame": "square435"}
```

**「再細一級」** — `app.redecode_entry(gid, level="finer", longest_mm=None, progress=None) -> (view, files, info, new_gid)`: needs `files.latent` and Hunyuan3D-2.1 installed; creates a new entry in the same group (`refined_from`, copies `input.png`, `cutout.png`, `latent.npy`), `params.preset = "finer"`, decodes at 768, budget `face_budget("finer", faces_ui)`, then the normal `write_outputs`. It records `meta["redecode"] = {"from": gid, "octree": 768, "delta": score.geom_delta(old, new, longest)}` and the info text states the verdict of §6.5. No sampling happens, so it costs the decode and the export only. Out-of-memory at 768 → friendly error 「更細這一級顯示記憶體不足，精細那一件還在」, nothing deleted.

Hunyuan3D-2mv keeps its current single call (the same split would work there; not needed this round).

### 5.3 Framing — `pod/preprocess.py`

```python
def frame_square(rgba, inner=435, size=512):
    """Crop to alpha>0 bbox, resize (premultiplied alpha, LANCZOS) so the long side is `inner`, centre on a
    transparent size×size canvas. Returns (rgba, {"mode": "square435", "bbox_px": [w, h], "scale": s}).
    (The reference in Appendix B returns only the image.)"""

def drop_thin(mask, strength):
    """strength 0 = off, 1 = 弱 (k=0.02), 2 = 強 (k=0.035). Returns (mask, info).
    r = max(2, round(k*sqrt(area))); core = largest component of open(mask, disc(r));
    pieces = connected components of mask & ~dilate(core, disc(r+1));
    drop a piece iff max over the piece of distanceTransform(~core) > max(4*r, 0.25*sqrt(core.sum())) + r;
    afterwards keep only what is still connected to the core (a rim that belonged to the dropped piece goes too).
    Reference implementation, tested on a synthetic mask: Appendix B.
    info = {"strength", "r_px", "dropped": n, "area_frac": dropped/area, "bbox_gain": 1 - new_long/old_long}."""

def thin_reach(mask):
    """What drop_thin(mask, 2) would gain, without applying it: info["bbox_gain"]. Used by checks()."""
```

- `rescue(mask, keep_largest=False, grow=0, thin=0)` applies `drop_thin` after "只留最大塊" and before grow/shrink. `apply(r, keep_largest, grow, thin=0)` passes it through; `info["drop_thin"]` is stored in `meta.prep`.
- `checks()` adds code `thin` when `thin_reach(mask) ≥ thr["thin"]` (default 0.15, in `DEFAULT_CHECKS` and prefs `checks`) and `thin == 0`; `measures["thin_reach"]` always recorded. `CHECK_ZH["thin"] = "細長的東西"`.
- `app.prep_single(image_path, keep_largest, grow, upscale, thin=0)`; every caller passes the new control (text tab passes 0).
- UI, in 「去背不理想？」: `gr.Radio([("不要", 0), ("弱", 1), ("強（支架、桿子）", 2)], value=0, label="去掉細長的支架（伸得很遠的細東西；手指、頭髮不會被去掉）")`. The cut-out preview updates on change like the other rescue controls.
- `frame_square` is applied **only to what is passed to `hy21.sample`**, when prefs `prep.preframe` is true (default true). `cutout.png` stays the full-resolution cut-out (the scorer and the refiner need it). `meta.prep.frame` records the framing.

### 5.4 Scoring — `pod/score.py` (NumPy, OpenCV, SciPy, `render`, `printprep`; no torch)

```python
N = 256                       # working frame for masks
VIEW_PRIOR = {"hunyuan21": 0.0, "hunyuan2mv": 0.0, "triposg": 0.0, "trellis2": None}   # azimuth of the photo's view;
                                                                # None → wide search; E0 fills/corrects
DEFAULTS = {"w_sil": 0.85, "w_thin": 0.15, "w_detail": 0.0, "tie": 1.5, "min_gain": 1.5,
            "guard_drop": 3.0, "same_mm": 0.05, "view": {}}                # prefs["score"] overrides

def photo_frame(rgba):                      # → {"P": bool N×N, "M": 2×3, "thin": bool N×N | None, "gray": float32 N×N}
def silhouette(v, f, az, el, tf=None, size=N, maps=False):   # tf=(s, tx, ty) applied to projected vertices
def tol_iou(P, R, t=2):                     # → (iou, missing, extra)
def view_search(P, v, f, prior, wide=False):# → {"az","el","tf","iou","missing","extra","searched"}
def edge_agreement(frame, depth, normals, R):   # → {"precision","recall","f1"} | None
def mesh_facts(mesh, longest_mm):           # → {"watertight","shells","thin_p5_mm","thin_below","depth_ratio"}
def penalties(facts):                       # → (points 0..25, ["shells:2", "thin:0.18", ...])
def total(parts, cfg):                      # → float, one decimal
def score_mesh(mesh, rgba, model, longest_mm=80.0, cfg=None):   # → dict (below) | {"error": "..."}
def rescore(score, cfg):                    # recompute total from stored parts (weights changed, no rendering)
def better(a, b, cfg):                      # → +1 / 0 (tie) / -1 on totals with cfg["tie"]
def geom_delta(a, b, longest_mm, n=20000, seed=0):   # → {"p50_mm","p95_mm","max_mm"}
```

Algorithm of `score_mesh` (numbers in brackets are the prototype's):

1. `light`: a copy decimated to ≤ 60 000 faces (pymeshlab if present, else as is).
2. `photo_frame`: `P` = alpha > 127 warped to N×N so that the centroid of the mask's **core** is at the centre and the core's area is 20 % of the frame (`core` = opening with radius `0.035·sqrt(area)`, largest component). `thin` = `P & ~dilate(core)`, or `None` when it is under 1 % of `P`.
3. `view_search`: with a prior, azimuth ∈ prior ± {0, 15}°, elevation ∈ {0, 10, 20}° (9 poses). Per pose: render the raw silhouette once, normalise by its own core moments, then try scale ∈ {0.95, 1, 1.05} × shift ∈ {−3, 0, 3}² **by warping the mask** (cheap), keep the best `tol_iou`. Best pose → one more refinement step (scale ±0.02, shift ±1) and a final rasterisation **directly in the photo's frame** (no resampling of the render; this removed the ±0.05 noise of the first prototype). If the best IoU is below 0.55, or the prior is `None`: wide search, azimuth 0…345 step 15 × elevation {0, 10, 20} on a 20 000-face copy at 128 px, then the local procedure around the winner; `searched = True`. There is no mirror search: an orthographic outline seen from behind is exactly the mirrored outline from the front (0.993 vs 0.996 in the prototype [PROTO]), so the outline cannot tell front from back, and for the outline score it does not need to. It does matter for anything that looks inside the outline — one more reason the edge term starts at weight 0.
4. `sil = 100·iou`; `thin_keep` = share of `thin` pixels within 2 px of the render.
5. `edge_agreement` on a 384 px render of depth and face normals in the aligned frame: photo edges = Canny(30, 80) on the blurred luminance inside the mask eroded by 3 px; geometry edges = Sobel of depth > 0.08 or of the normal map > 1.2 inside the eroded render mask; F1 with 2 px tolerance; `None` under 20 edge pixels on either side. `detail = 100·f1`.
6. `mesh_facts`: `printprep.thickness` on the mesh scaled to `longest_mm`; shells = components with ≥ 0.05 % of the largest one's area; `depth_ratio` = extent along the view axis / larger of the other two.
7. `penalties`: not watertight +3; each extra shell +2 (max 6); `thin_below` above 0.10 → `min(6, 20·(thin_below − 0.10))`; `depth_ratio < 0.12` → +10.
8. `total = w_sil·sil + w_thin·100·thin_keep + w_detail·detail − pen`; a missing component's weight is added to `w_sil`.

Stored as `meta["score"]` (and per candidate in `run.json`):

```json
{"v": 1, "total": 83.4, "sil": 91.2, "missing": 0.031, "extra": 0.012, "thin_keep": 0.74, "detail": 41.0,
 "pen": 2.0, "pen_why": ["shells:2"], "view": {"az": 0, "el": 10, "searched": false},
 "facts": {"watertight": true, "shells": 2, "thin_p5_mm": 0.7, "thin_below": 0.06, "depth_ratio": 0.41},
 "weights": {"w_sil": 0.85, "w_thin": 0.15, "w_detail": 0.0}, "secs": 2.1}
```

`geom_delta`: sample `n` points on `a` and `10·n` on `b` (`trimesh.sample.sample_surface`, fixed seed), both meshes scaled by `longest_mm / max extent of a` after aligning bounding-box centres; `scipy.spatial.cKDTree` nearest distances both ways; percentiles of the symmetric set. No `rtree` needed.

Where scores appear outside the loop (item 4b):

- `write_outputs` computes it for `mode ∈ {single, text}` when a `cutout.png` exists and `po.get("score", True)`; `multi` scores against `cutout-front.png`. Failure is logged and leaves no `score`.
- 「一次 4 個」: caption 「種子 43・82 分」, the highest gets 「★」; under the table 「自動評分最高：種子 44（比第二名高 3.2 分）」 or 「前兩名差不多（差 0.8 分），自己看一眼比較準」. The table gains a 評分 column. Nothing is kept automatically.
- 「三個模型都跑」: 評分 column.
- `result_md`: 「- 自動評分：83（輪廓 91、細的地方保留 74 %、扣分 2：分成 2 塊）」 with one fixed explanatory line 「（分數只比輪廓，看不出臉細不細、背面對不對）」.
- `gallery_store.score_agreement(entries) -> (agree, total)`: groups with ≥ 2 scored entries in which the user kept (`picked`) or top-rated exactly one; agree when that entry's total is within `tie` of the group's maximum. Gallery header, when `total ≥ 3`: 「自動評分跟你挑的一樣：7／9 組」.

### 5.5 Seeing the difference — `pod/render.py`

```python
def render_view(..., zoom=None):            # zoom=(cx, cy, factor) in normalised screen coords; default None = today
def detail_sheet(mesh, path, view=None, size=768):
    """JPEG 2*size × size: left = front view (az/el from the score's view, else 0/10), right = 2.2× zoom on the
    upper 45 % of the bounding box (heads are at the top). Returns the file name."""
def compare_strip(paths, out, size=512):    # the right halves of several detail sheets side by side; no text in the image
```

- `write_outputs` writes `detail.jpg` from the **master** mesh for every preset except draft (`po["detail"]`, default `preset != "draft"`), `meta["files"]["detail"]`.
- No text is drawn into images (Pillow's default font has no CJK glyphs); labels go into the Markdown under the image, e.g. 「左到右：精細｜更細｜超細」.
- Shown as `gr.Image(label="細節圖（用完整的網格算的，不是手機預覽）")` under the 3-D viewer in the single tab and in the gallery detail panel.

### 5.6 Phase B — UltraShape as a worker (only after R1 passes)

`pod/worker_refine.py`, run with venv B's Python like `worker_trellis.py` (same JSON-lines protocol and `workerlib.py`).

| Command | Request | Reply |
|---|---|---|
| `load` | — | `{"ok": true, "vram_gb": …}` |
| `run` | `image` (path to full-res `cutout.png`), `mesh` (path to GLB), `out` (PLY path), `seed`, `steps` (default 30), `num_latents` (32768), `octree` (1024), `chunk` (8000), `scale` (0.99) | `{"ok": true, "n_faces_raw", "vram_peak_gb", "secs", "lowered": null \| {"num_latents": 16384, "octree": 768}}` |

- Load: `OmegaConf.load(<repo>/configs/infer_dit_refine.yaml)`, `instantiate_from_config` for VAE, DiT, conditioner, scheduler, image processor; `torch.load(ckpt, map_location="cpu", weights_only=True)`; `load_state_dict(strict=True)` ×3; `vae.enable_flashvdm_decoder()`; `UltraShapePipeline(...)`; `enable_model_cpu_offload()` (the repo's `--low_vram` path) [SRC scripts/infer_dit_refine.py:18-74].
- Run: `SharpEdgeSurfaceLoader(num_sharp_points=204800, num_uniform_points=204800)(mesh, normalize_scale=scale)` → `voxelize_from_point(pc, num_latents, resolution=128)` → `pipeline(image=…, voxel_cond=…, generator=…, box_v=1.0, mc_level=0.0, octree_resolution=…, num_inference_steps=…, num_chunks=…)` under `torch.autocast("cuda", dtype=torch.bfloat16)` [SRC same file:76-111].
- Out-of-memory ladder inside the worker: retry once with `num_latents=16384, octree=768, chunk=2048`, report `lowered`. A second failure → `oom` error; the arbiter marks the worker poisoned (existing mechanism).
- Imports that must resolve: `flash_attn` (if venv B has only the xformers fallback, register a stub module whose `flash_attn_varlen_func` raises — it is reached only with an image mask [SRC dit_mask.py:205-222], which we never pass); `cubvh` (real, compiled); `pytorch_lightning` (real, `==1.9.5`, pulled in by an `__init__` import); `omegaconf`, `einops`, `timm`, `scikit-image`, `trimesh`. `rembg`, `deepspeed`, `torch_cluster`, `pytorch3d`, `sageattention` are not on the inference import path.
- `setup.sh`, new optional part `ultrashape` after `hunyuan21` (own subshell, `need_gb 25`, stamp `$VENV2/.installed-refine` and `$WEIGHTS/.done-ultrashape`): clone `PKU-YuanGroup/UltraShape-1.0` at `5e8dcef05df101ab00ab6cd5fdd0ed0c74fbca66` to `$WS/UltraShape-1.0`; `pip install --no-build-isolation git+https://github.com/ashawkey/cubvh@de1badf89b54975d407c42a02a47d41fa149e486` (HEAD on 2026-11-30; `FORCE_CUDA=1`, `TORCH_CUDA_ARCH_LIST` as for the other extensions; functional probe `doctor.py probe cubvh` = a 3-voxel `sparse_marching_cubes` call); `pip` the pure-Python packages with pins written to `pins-b.txt`; `snapshot_download("infinith/UltraShape", allow_patterns=["ultrashape_v1.pt"])`; pre-fetch `facebook/dinov2-large` into the HF cache (the conditioner calls `AutoModel.from_pretrained('facebook/dinov2-large')` [SRC conditioner_mask.py:77]). Needs no token **[UNVERIFIED]**.
- `app.py`: `REFINE_OK` from the two stamps (+ arch gate as for TRELLIS.2); `ARB.register_worker("refine", make_worker("refine", "worker_refine.py"))`; `app.refine_ultra(gid, longest_mm, progress) -> (view, files, info, new_gid)`: new entry in the group, `params = {"preset": "ultra", "refiner": "ultrashape", "steps": 30, "num_latents": …, "octree": …, "seed": …}`, `refined_from`, mesh loaded from the worker's PLY, `simplify` to `face_budget("ultra", …)`, normal `write_outputs`.
- The refiner's output is normalised by its own loader, so scale and position differ from the input mesh; nothing downstream depends on them (STL is rescaled, `geom_delta` aligns bounding boxes).
- VRAM table for the doctor: `VRAM_NEED_GB["ultrashape"] = 16`. On the future 20 GB cards this should fit **[UNVERIFIED beyond the 16 GB report]**; Hi3D would need its own assessment.

---

## 6. The loop — `pod/autoopt.py`

### 6.1 What one run does

```
prep (cut-out, checks, framing)                       once
round 1: 4 candidates  = sample (final step count) → draft decode → score → keep latents
round 2…: 4 more seeds, as long as the best score still improves and budget allows
pick the best (or declare a tie; the user can overrule)
ladder on the picked candidate's latents:
   精細  decode 512  → full gallery entry (STL, report, detail sheet)
   更細  decode 768  → entry; kept only if the surface actually changed and nothing got worse
   超細  refiner     → entry; kept only if the outline did not drift       (Phase B, if installed)
finish: best entry marked, others stay as 候選, Telegram with a comparison strip
```

Engine: **Hunyuan3D-2.1 only** in this round (it is the model with reusable latents and the one that won on the real photo). Without it the button is hidden and the plan line says why.

### 6.2 Modes (the only user choice besides the size)

```python
MODES = {
 "quick":    {"label": "快（約 4 分鐘）",   "per_round": 4, "max_rounds": 1, "rungs": ["fine"],                   "budget_min": 8},
 "standard": {"label": "標準（約 8 分鐘）",  "per_round": 4, "max_rounds": 2, "rungs": ["fine", "finer"],          "budget_min": 15},
 "thorough": {"label": "徹底（約 15 分鐘）", "per_round": 4, "max_rounds": 4, "rungs": ["fine", "finer", "ultra"], "budget_min": 30},
}
SAMPLE = {"steps": 50, "guidance": 5.0}          # E4 may lower steps to 30
DRAFT = {"octree": 256, "decoder": "flash", "faces": 100_000}
```

The minutes in the labels come from `autoopt.plan`: until there is history it adds up fixed guesses — model load 47 s if not loaded [GPU-RUN], 40 s per candidate (≈ 28 s sampling + draft decode + scoring, **[UNVERIFIED]**, E1), 60 s for 精細, 100 s for 更細, 150 s for 超細 — which gives about 4.5, 9 and 16.5 minutes; once two runs of a mode have finished, the median of the last five replaces the guess (`autoopt.typical`). If E4 allows 30 steps, candidates drop to roughly 25 s and the three modes to about 3.5, 6.5 and 12 minutes. `"ultra"` is dropped silently from the plan when the refiner is not installed, and the plan line says 「（沒有裝『超細』）」. Seeds: `seed0 + (round−1)·per_round + slot` — deterministic, so a run can be reproduced and resumed. Variation is by seed only; prefs `auto.guidance_alt` (default `null`) can make odd slots of rounds ≥ 2 use another guidance value if E5 shows it helps.

### 6.3 State on disk — `outputs/_auto/<run_id>/`

`run_id` has the same form as a gallery id (`gallery_store.new_id(OUT_DIR/_auto)`). `_auto` does not match `ID_RE`, so the gallery never lists it; `fetch.ps1` copies it with the rest.

```
run.json                     the record below, rewritten atomically after every step
input.png  cutout.png        original and full-resolution cut-out (after the rescue settings)
cutout-preview.jpg           512 px on white, for the page
c00/ latent.npy  draft.glb  thumb.jpg     one folder per candidate (≈ 3 MB)
strip.jpg                    comparison strip of the rungs
```

```json
{"v": 1, "id": "20261201-101500-a3f", "state": "new|sampling|ladder|done|stopped|failed|interrupted",
 "mode": "standard", "model": "hunyuan21", "seed0": 42, "created": "…", "updated": "…",
 "sample": {"steps": 50, "guidance": 5.0}, "draft": {"octree": 256, "decoder": "flash"},
 "print": {"longest": 80, "repair": true, "flat": 0, "faces_ui": 400000},
 "prep": {"…": "as meta.prep"}, "group": "<gallery id of the first promoted entry or null>",
 "cands": [{"k": 0, "round": 1, "seed": 42, "guidance": 5.0, "status": "done|running|failed",
            "score": {"…": "§5.4"}, "faces": 98211, "secs": {"sample": 28.1, "decode": 3.9, "score": 2.2},
            "error": null}],
 "rounds": [{"r": 1, "best_k": 2, "best": 83.4, "gain": null}, {"r": 2, "best_k": 2, "best": 83.4, "gain": 0.0}],
 "pick": {"k": 2, "by": "score|user", "tie": false, "runner_up": 0, "margin": 3.2},
 "rungs": [{"rung": "fine", "status": "done", "gid": "…", "score": 83.9, "verdict": "base", "secs": 71},
           {"rung": "finer", "status": "done", "gid": "…", "score": 83.7, "delta": {"p95_mm": 0.11},
            "verdict": "better|same|worse|failed", "why": "…", "secs": 96}],
 "best_gid": "…", "stop": "no_gain|max_rounds|budget|cancel|all_failed|null", "stop_text": "…",
 "secs_total": 372, "cost_usd": 0.071, "job": "<job id>"}
```

### 6.4 Functions

```python
class Ctx:                       # what the caller (job adapter, test, Gradio fallback) provides
    def progress(self, frac, text): ...
    def cancelled(self) -> bool: ...
    def add_entry(self, gid): ...

def plan(mode, out_dir, price_usd_hr=0.0, usd_twd=32.0, refiner=False) -> dict      # {"secs", "known", "usd", "twd", "text"}
def create(image_path, mode, ui) -> dict        # prep (prep_single), writes run.json state "new"; ui = dict of the tab's controls
def run(run_id, ctx):                           # GENERATOR of payload dicts (§6.6); resumable; the job body
def step_candidate(run, k, ctx) -> None         # sample → draft decode → save → score → thumb; updates run
def choose(run, cfg) -> dict                    # fills run["pick"]
def stop_reason(run, cfg, now) -> str | None
def climb(run, ctx):                            # generator: the ladder, yields payloads
def promote(run_id, k, ctx):                    # generator: user picked another candidate → ladder for it
def extend(run_id, ctx):                        # generator: one more round, re-choose, ladder only if the pick changed
def payload(run) -> dict ; def cleanup(out_dir, days=14, log=print) -> int
```

**No import of `app`.** `autoopt` must stay importable without torch and gradio and must not create an import cycle, so `app.py` hands it what it needs once at start-up: `autoopt.bind(api)` with a `types.SimpleNamespace` holding `out_dir`, `fake`, `log`, `cfg()` (→ `prefs["score"]`, `prefs["auto"]`, hourly price), `prep(image_path, ui)` (→ RGBA, checks, info; wraps `prep_single`), `gpu(key)` (→ `ARB.use(key)`), `sample(pipe, rgba, steps, guidance, seed, on_step, should_stop)` and `decode(pipe, latent, octree, decoder)` (the `hy21` functions, or their fake versions), `simplify`, `thumb`, `write_entry(run, k, mesh, level, extra)` (→ gallery id; wraps `new_entry` + `store_input` + `write_outputs` and sets `group`/`auto`), `refine(gid)` (Phase B or `None`), `empty_cache()`, `note_done`, `note_fail`, `friendly_error`. Tests bind a stub namespace or the fake app.

`run()` in order:

1. `state "new"` or resume: load `run.json`; candidates with `status == "done"` and an existing `latent.npy` are kept; a `running` one is redone (its folder is cleared first).
2. **Sampling rounds.** Before each candidate: `ctx.cancelled()` → stop `cancel`; elapsed ≥ `budget_min` → stop `budget`. Candidate = `with ARB.use("hunyuan21")`: `hy21.sample` (progress per step) → `hy21.decode` at the draft setting → lock released → `simplify` to 100 k → `draft.glb`, `thumb.jpg` (`render.model_thumb`, 256 px) → `score_mesh` (CPU, outside the lock, so an upload preview can use the card meanwhile). A failed candidate is recorded and skipped; out-of-memory calls `ARB._empty_cache()`; two consecutive failures of any kind → stop `all_failed`. **Yield a payload after every candidate.**
3. After each round: `rounds[]` entry. Round ≥ 2 and `gain < cfg["min_gain"]` → stop `no_gain`; `r == max_rounds` → stop `max_rounds`.
4. `choose`: highest total; `tie` when the runner-up is within `cfg["tie"]`. Among tied candidates prefer fewer penalty points, then higher `thin_keep`, then the lower seed. `by = "score"`.
5. Stop was `cancel` → `state "stopped"`, no ladder, final payload (the candidates remain; 「改用這個候選」 and 「接著做」 work on a stopped run). Otherwise `climb`.
6. `state "done"`, `best_gid`, `secs_total`, `cost_usd = secs_total/3600·price`, `strip.jpg`, Telegram via `note_done` (photo = the strip), final payload.

`climb()` — each rung is skipped if its record is already `done` (resume), and checks cancel/budget before starting:

| Rung | Work | Kept as best when | Text when not |
|---|---|---|---|
| `fine` | `hy21.decode(latent, 512, FINE_DECODER)` → new gallery entry through `write_outputs` (group = `run["group"]`, `meta["auto"]`, `latent.npy` copied in) | always (`verdict "base"`) | — (if it fails, the draft GLB is written as a draft entry so the user is not left with nothing, and the run ends `failed` with the friendly error) |
| `finer` | `hy21.decode(latent, 768, "hier")` → entry | `delta.p95_mm ≥ cfg["same_mm"]` **and** total ≥ fine's − `tie` **and** shells not higher **and** `thin_p5_mm` not more than 10 % lower | 「更細跟精細幾乎一樣（95 % 的表面相差不到 0.05 mm）→ 留精細，檔案比較小」 or the specific regression |
| `ultra` (Phase B) | `refine_ultra(best_gid)` | `sil` not more than `cfg["guard_drop"]` below the previous best **and** repair did not need the last-resort rebuild **and** shells ≤ previous + 1 | 「超細這一級的輪廓跟照片差比較多（−4.1 分）→ 留更細」 |

The entry that is not the best gets `candidate = True` (so 「刪除未選的候選」 clears it); the best gets `auto.best = True`. `picked` is **not** set by the loop — it stays the user's own signal for the 自動 model choice and for `score_agreement`.

`meta["auto"]` on promoted entries: `{"run": "<run_id>", "rung": "fine|finer|ultra", "cand": 2, "seed": 44, "best": true, "tried": 8, "stop": "no_gain"}`.

Stop texts (stored in `stop_text`, shown verbatim):

- `no_gain`: 「停止：第 2 輪最好的還是 83.4 分，沒有比第 1 輪進步（要多 1.5 分才算）。」
- `max_rounds`: 「停止：已經試了 8 個（這個模式的上限）。」
- `budget`: 「停止：時間到了（15 分鐘上限），已經做好的都留著。」
- `cancel`: 「你按了停止。做好的 5 個候選都留著，可以挑一個繼續。」
- `all_failed`: 「連續失敗，先停下來：」 + the friendly error of the last failure.

### 6.5 Honesty rules built into the loop

- A tie is reported as a tie (`pick.tie`), with both thumbnails side by side at the top of the candidate grid.
- The 更細 rung is judged by millimetres of surface change at the chosen print size, because the outline score cannot move between decodes of the same latents.
- A rung that is not better is said to be not better, and is not marked best.
- The time and money actually spent are shown at the end next to the estimate.

### 6.6 Payload (what the page renders; JSON-serialisable, paths are absolute files under `OUT_DIR`)

```json
{"kind": "auto", "run": "<run_id>", "state": "sampling", "phase": "第 1 輪・第 3／4 個",
 "frac": 0.31, "eta_s": 210, "spent_s": 96, "spent_usd": 0.018,
 "md": "…status and table as Markdown…",
 "cands": [{"k": 0, "seed": 42, "total": 81.2, "thumb": "/…/c00/thumb.jpg", "star": false, "status": "done"}],
 "pick": {"k": 2, "tie": false}, "rungs": [{"rung": "fine", "gid": "…", "verdict": "base"}],
 "best": {"gid": "…", "view": "/…/preview.glb", "files": ["…"], "detail": "/…/detail.jpg"},
 "strip": "/…/strip.jpg", "stop_text": null, "cut": "/…/cutout-preview.jpg", "advice": "…"}
```

`app.auto_view(payload) -> tuple` maps it to the components of §7. It must tolerate any subset of keys (a queued job has only `kind`, `run`, `state`).

### 6.7 What the loop needs from the job system (`pod/jobs.py`)

Requirements only; the machinery is the other engineer's.

| # | Need | Used for |
|---|---|---|
| J1 | A job **kind** can be registered with a body that is a **Python generator yielding JSON-serialisable dicts**; the worker stores the latest one in the job record (`payload`) and exposes it to the poll. (If jobs only drive Gradio-tuple generators, an adapter `auto_job(*inputs)` yields `auto_view(p)` and additionally hands `p` to J3.) | `autoopt.run`, `promote`, `extend` |
| J2 | Cooperative cancel: `job.cancel_requested()` readable from the body at any time. Closing the generator at a `yield` is also handled (the body catches `GeneratorExit`, writes `state "stopped"`, re-raises) | "stop after this candidate" |
| J3 | `job.set_progress(frac, text)` callable from deep inside (it is passed down as the `progress` callable the existing `stage()` helper expects) and `job.set_payload(dict)` | per-step progress between yields |
| J4 | `job.add_entries([gid, …])` — the produced gallery entry ids | history row, zip download |
| J5 | Job record fields: `kind`, `params` (JSON), `ref` (free string; here the `run_id`), `resume_of`; statuses as planned (`queued/running/done/failed/cancelled/interrupted`) | linking a job to its `run.json` |
| J6 | On app start a `running` job becomes `interrupted` **and** a per-kind hook `on_interrupted(job)` is called (here: set `run.json` state to `interrupted`). Kinds may declare `resumable=True`; the history row then shows 「接著做」, which enqueues a new job of the same kind with `params={"resume": ref}` and `resume_of=<old id>` | resume after a restart |
| J7 | A queued or running job counts as busy for the idle guard, for the whole job, not per handler call | a 30-minute run must not be auto-stopped; the countdown restarts when it ends |
| J8 | The job system does not send its own completion Telegram for kind `auto` (the loop calls `note_done` / `note_fail` once, with the strip) | no duplicate messages |
| J9 | The poll can return "the most recent unfinished-or-latest job of kind X" so the single tab re-attaches after a reload | phone left the page |
| J10 | Queue position text for a queued job (generic) | 「排在第 2 個」 |
| J11 | The body runs on the worker thread without a Gradio request context: `gr.Info`/`gr.Progress` must not be required. `autoopt` raises plain exceptions; the adapter converts to the friendly text with `friendly_error` | — |

Without the job system (tests, or if it is not merged yet) the same generators run directly: `app.autoopt_single(...)` iterates `autoopt.run()` with a `Ctx` backed by `gr.Progress` and a module-level cancel flag. This is also what the fake-mode tests drive.

### 6.8 GPU arbiter

No change to the arbiter. One `ARB.use("hunyuan21")` per candidate and per decode; scoring, simplification, repair and export run outside the lock. The refiner rung is `ARB.use("refine")`: the arbiter parks Hunyuan on the CPU and starts the worker, as it does for TRELLIS.2. Because the job system has a single worker thread, two generations never compete; the lock still protects against upload previews (`prep.set_gate`).

Later, on the two-card server: candidates are independent given their seed, so a second process on the second card can take odd slots. `run.json` already allows it (per-candidate status); nothing in this round depends on it.

---

## 7. UI (Traditional Chinese, phone first)

### 7.1 Single-image tab

Left column, **below** the existing big button (its position on the first two phone screens must not change):

```python
auto_mode = gr.Radio([(m["label"], k) for k, m in autoopt.MODES.items()], value=pf["auto"]["mode"],
                     label="自動優化要花多少時間", visible=AUTO_OK)
auto_plan = gr.Markdown(elem_classes="plan", visible=AUTO_OK)
auto_btn  = gr.Button("自動優化（多試幾個 → 挑最好 → 越做越細）", size="lg", elem_id="auto-go", visible=AUTO_OK)
```

`AUTO_OK = "hunyuan21" in AVAILABLE`. When false, one line replaces the three: 「自動優化要 Hunyuan3D-2.1（這台沒裝好）。」

`auto_plan` text (from `autoopt.plan`), e.g.:

> 自動優化（標準）：試 8 個種子 → 最像照片的那個做成精細 → 再做更細。預估 8 分鐘（依你之前 3 次）、約 US$0.09（NT$3）。做的時候可以關掉網頁，做完 Telegram 會通知。

Without a price in 其他設定 the money part is omitted; without history: 「第一次，時間是估的（大約 8–10 分鐘）」. The NT$ figure uses prefs `auto.usd_twd` (default 32.0, edit in `prefs.json`; no new control).

Right column, above the 3-D viewer:

```python
with gr.Column(visible=False, elem_id="auto-box") as auto_box:
    auto_md   = gr.Markdown()                      # status line, table, stop reason, verdicts
    auto_gal  = gr.Gallery(label="候選（★ = 分數最高；點一個看大圖）", columns=2, allow_preview=False,
                           height="auto", object_fit="contain")
    with gr.Row():
        auto_stop = gr.Button("停止（做完這一個就停）", size="sm", variant="stop")
        auto_use  = gr.Button("改用這個候選", size="sm", visible=False)
        auto_more = gr.Button("再多試 4 個", size="sm", visible=False)
    auto_strip = gr.Image(label="越做越細的比較（左到右）", interactive=False, visible=False)
    gr.Markdown(AUTO_ABOUT)
detail_img = gr.Image(label="細節圖（用完整的網格算的，不是手機預覽）", interactive=False, visible=False)
finer_btn  = gr.Button("再細一級（同一個形狀）", size="sm", visible=False)
ultra_btn  = gr.Button("超細（另一個模型重做細節，約 2 分鐘）", size="sm", visible=False)      # Phase B
auto_run = gr.State(None); auto_sel = gr.State(None)
```

```python
AUTO_ABOUT = ("**自動優化做的事**：同一張圖換種子多做幾個 → 每個都跟照片比輪廓、打分數 → 分數最高的那個，"
              "用同一個形狀重新取出更細的網格。**做不到的事**：模型不會因此變聰明；背面還是用猜的；"
              "分數只看輪廓像不像，看不出臉細不細，所以最後請自己看一眼細節圖。"
              "有背面或側面的照片？用「多張圖片」，背面就不用猜。")
```

`auto_md` while running (rebuilt from the payload on every poll):

```
**自動優化（標準）** 第 1 輪・第 3／4 個　已經 1 分 36 秒（約 US$0.02）　大概還要 3 分半

| 種子 | 分數 | 輪廓 | 細的地方 | 備註 |
|---|---|---|---|---|
| 42 | 81.2 | 90 | 61 % | |
| 43 | — | — | — | 失敗：顯示記憶體不足 |
| 44 ★ | 83.4 | 91 | 74 % | 分成 2 塊（−2） |
```

and when finished:

```
**完成**：試了 8 個，挑了種子 44（83.4 分，比第二名高 3.2 分）。
停止：第 2 輪最好的還是 83.4 分，沒有比第 1 輪進步（要多 1.5 分才算）。
- 精細（512）：400,000 面，最薄 0.7 mm
- 更細（768）：800,000 面，最薄 0.9 mm，95 % 的表面跟精細差 0.11 mm 以上 → **用這個**
花了 8 分 05 秒，約 US$0.09（NT$3）；預估是 8 分鐘。
```

Events:

| Control | Action |
|---|---|
| `auto_btn.click` | `auto_start(img, auto_mode, longest, faces, repair, flat, keep, grow, upscale, thin, seed, rnd)`: validates, `remember` prefs `auto.mode`, `autoopt.create(...)`, enqueues the job (J1), returns the first payload through `auto_view`. Returns at once |
| job poll (the job system's timer) | `auto_view(payload)` → `[auto_box, auto_md, auto_gal, auto_stop, auto_use, auto_more, auto_strip, view, files, info, detail_img, finer_btn, ultra_btn, cut, advice, cur_gid, auto_run]` |
| `auto_stop.click` | cancel request on the job (J2); the button text becomes 「正在停…」 until the next payload |
| `auto_gal.select` | previews the candidate's `draft.glb` in the viewer, shows its score lines, sets `auto_sel`; `auto_use` visible when the run is `done`/`stopped` and the candidate is not the current pick |
| `auto_use.click` | enqueues `autoopt.promote(run, k)` (new entries in the same group; `pick.by = "user"`) |
| `auto_more.click` | enqueues `autoopt.extend(run)`; hidden after 6 rounds in total |
| `finer_btn.click` / `ultra_btn.click` | enqueue `redecode_entry` / `refine_ultra` for `cur_gid` (work for ordinary Hunyuan3D-2.1 entries too) |

`finer_btn` is visible when the current entry has `files.latent` and `params.preset == "fine"`; `ultra_btn` when `REFINE_OK` and the entry's preset is `fine` or `finer`.

「去背不理想？」 gains the 去掉細長的支架 radio (§5.3). The existing 生成 and 比較 flows keep working unchanged apart from the score column and the new budget.

### 7.2 Gallery

- `caption()`: prefix 「自動★ · 」 when `auto.best`, 「自動 · 」 for other entries of a run; append 「 · 83分」 when a score exists.
- Detail panel: the 細節圖, a 「再細一級」 and (Phase B) 「超細」 button under 「用精細模式重做這個種子」, and in `detail_md` a block: 「自動優化：試了 8 個，這是第 3 個候選（種子 44）。停止：…」 plus the score line of §5.4.
- Header: the agreement line of §5.4 when available.
- Nothing else changes: candidates of a run are not gallery entries, losing rungs are ordinary 候選.

### 7.3 Telegram

One message per run through `note_done`: 「✅ 自動優化（標準）：試了 8 個，最好 83 分 → 精細 → 更細（用更細）。花了 8 分 05 秒，約 US$0.09。」 with `strip.jpg` as the photo. Failures through `note_fail`. Tests use `IMG3D_TG_FAKE_DIR` as today.

---

## 8. Test plan

### 8.1 Fake mode

Everything in §5–§7 must run with `--fake`, without torch.

- `hy21.fake_latent(seed)`; `hy21.fake_decode(latent, octree, seed)`: an icosphere (subdivisions 3 / 4 / 5 for octree ≤ 256 / ≤ 512 / > 512) scaled `[sx, 1.0, 0.7]·0.8` with `sx = 0.80 + 0.08·((seed·7) mod 5)`, plus a radial ripple whose amplitude grows with octree (0 / 0.004 / 0.010) so that `geom_delta` between levels is non-zero. `time.sleep(FAKE_SECS·k)`. The hole that the existing Hunyuan fake mesh has stays for `preset == "draft"` in the normal generate path only.
- `worker_refine.py --fake`: reads the mesh, adds a finer ripple, writes the PLY.
- New switches: `IMG3D_FAKE_FAIL_SEEDS="43,45"` (those candidates raise), `IMG3D_FAKE_CRASH_AT=<k>` (raise after marking candidate k `running`, for the resume test), `IMG3D_FAKE_FINER_SAME=1` (768 equals 512), `IMG3D_FAKE_REFINE_DRIFT=1` (refiner output 25 % wider), `IMG3D_FAKE_NO_REFINE=1`, `IMG3D_FAKE_NO_HY21=1`.
- Test photos are drawn by the tests (dark ellipse or a "figure with a pole" on white), so the fake cut-out's mask is known exactly and one seed is the right answer by construction.

### 8.2 New tests in `tests/test_fake.py` (67 → about 92)

Budgets and previews
1. `test_face_budget`: table of §5.1; prefs with only the old `ui.faces = 50000` load as 400 000; `remember_ui` writes `print_faces`.
2. `test_preview_and_master`: a 300 k-face mesh through `write_outputs` → master keeps its faces, `preview.glb` ≤ 100 k, thumbnail made, `files.detail` present for fine and absent for draft.
3. `test_simplify_flags`: `simplify` preserves a closed mesh's watertightness and bounding box within 1 %.

Latents
4. `test_latent_roundtrip`: `run_model("hunyuan21")` (fake) writes `latent.npy` and `meta.latent`; `redecode_entry` creates a new entry in the same group with more faces, `refined_from`, `redecode.delta.p95_mm > 0`, copied latent; with `IMG3D_FAKE_FINER_SAME=1` the info text says 幾乎一樣.
5. `test_decode_guards`: a mesh with non-finite vertices loses exactly the affected faces; `load_latent` rejects a wrong shape.

Pre-processing
6. `test_frame_square`: bbox long side is 435 ± 1 on a 512 canvas, alpha edges are antialiased, and re-running upstream's arithmetic (copied formula: `scale = int(512·0.85) / (max − min)`) gives a scale within 0.5 % of 1.
7. `test_drop_thin`: synthetic mask (body + base + far pole with a lamp + short fingers + a chain along the body): strength 2 removes pole and lamp completely, keeps fingers, chain and base; `bbox_gain` ≥ 0.15; strength 0 is the identity; the `thin` check fires only before removal.

Scoring (pure CPU, synthetic meshes rendered to make the "photo")
8. `test_score_identity`: same mesh → `sil ≥ 97`, `thin_keep ≥ 0.9`; the same mesh subdivided scores within 1 point.
9. `test_score_missing_prop`: pole removed → `thin_keep < 0.5` and `missing > 0.04`; total lower by more than `tie`.
10. `test_score_shape_error`: 12 % wider → `sil` at least 5 lower.
11. `test_view_search`: photo rendered at elevation 10°, azimuth 15° → found within one grid step with prior 0; prior `None` on an asymmetric shape (figure with a pole on one side) → wide search lands within 15° of the truth **or of truth + 180°** (the outline cannot tell them apart) with `sil ≥ 90`, `searched = True`; a mesh lying on its side with prior 0 (IoU < 0.55) also triggers the wide search. Note for the implementer: the 0.55 fallback only catches gross misorientation — in the prototype a 90° azimuth error on a roundish figure still scored 0.89 — so the prior from E0 matters.
12. `test_penalties_and_total`: each penalty in isolation; a missing component's weight moves to `sil`; `rescore` with new weights equals a fresh `total`.
13. `test_geom_delta`: identical → p95 < 0.01 mm; a 1 % radial offset at 100 mm → p95 ≈ 0.5 mm (± 30 %).
14. `test_score_in_outputs`: single generation stores `meta.score`; the batch table and captions carry scores, exactly one ★; a deliberate tie prints 差不多.
15. `test_score_agreement`: three groups with picks → `(2, 3)`.

Loop (driving `autoopt.run` directly with a test `Ctx`)
16. `test_auto_picks_best`: quick mode, the seed built to match wins; `run.json` complete; one gallery entry with `auto.best`, `auto.rung == "fine"`; candidates are not gallery entries.
17. `test_auto_stops_no_gain`: standard mode where round 2 cannot beat round 1 → `stop == "no_gain"`, 8 candidates, Chinese stop text present.
18. `test_auto_budget_and_cancel`: budget of 0 minutes after the first candidate → `stop == "budget"`; `ctx.cancelled()` true after candidate 2 → `state == "stopped"`, no ladder, 2 candidates kept; `promote(run, 1)` then creates a fine entry with `pick.by == "user"`.
19. `test_auto_failures`: `IMG3D_FAKE_FAIL_SEEDS` for one seed → skipped, run completes; for two consecutive → `all_failed`, run `failed`, no orphan folders in the gallery.
20. `test_auto_resume`: `IMG3D_FAKE_CRASH_AT=2` → exception; mark `interrupted`; run again with the switch off → candidates 0 and 1 are not recomputed (their `secs` unchanged), run finishes; a second resume of a finished run is a no-op.
21. `test_auto_ladder_verdicts`: standard mode → `finer` verdict `better` and best = finer; with `IMG3D_FAKE_FINER_SAME=1` → verdict `same`, best = fine, the finer entry is a 候選.
22. `test_auto_refiner_guard` (Phase B): thorough mode with the fake refiner → best = ultra; with `IMG3D_FAKE_REFINE_DRIFT=1` → verdict `worse`, best unchanged; with `IMG3D_FAKE_NO_REFINE=1` → the rung is absent from the plan and the text says 沒有裝.
23. `test_auto_payload_json`: every yielded payload passes `json.dumps`; `auto_view` accepts a payload with only `kind/run/state`.
24. `test_auto_cleanup`: runs older than `keep_days` lose their candidate folders, keep `run.json`; gallery entries untouched.
25. `test_auto_job_adapter` (once `jobs.py` is on the branch): enqueue → poll payloads → cancel → history row `cancelled`; restart simulation → `interrupted` → 「接著做」 finishes the run. Skipped with a message if `jobs` cannot be imported.

Extended existing tests: upstream contract (new entries, §8.4), `test_shell_syntax` (the new `setup.sh` part), self-test in fake mode (new G rows), bundle (includes the newest `run.json` without image paths).

### 8.3 Playwright, iPhone 13, `--fake`

1. Upload → the 生成 button is still within the first two screens; `#auto-go` visible below it; plan line shows minutes.
2. 自動優化（快）: box appears, table grows row by row, ★ appears, viewer shows the fine result, 細節圖 visible, no horizontal overflow beyond the known 21 px.
3. Reload the page mid-run → the box re-attaches and continues (needs J9).
4. 停止 mid-run → 「你按了停止」, candidates selectable, 改用這個候選 produces an entry.
5. 標準 with `IMG3D_FAKE_FINER_SAME=1` → text 幾乎一樣, the fine entry is the starred one in the gallery (caption 自動★).
6. 去掉細長的支架 = 強 on the pole photo → the cut-out preview loses the pole, the 細長的東西 advice disappears.
7. Gallery: an ordinary fine Hunyuan entry shows 再細一級; pressing it adds an entry to the same group.
8. Every existing flow of round 4 once more (the generate path, the settings accordion and `write_outputs` are touched).

### 8.4 Contract, doctor, self-test

- `upstream_contract.py`: `Hunyuan3DDiTPipeline._export` with `latents, output_type, box_v, mc_level, num_chunks, octree_resolution, mc_algo, enable_pbar`; the flow-matching `__call__` entry gains `output_type`; `VectsetVAE.enable_flashvdm_decoder` gains `adaptive_kv_selection`; FACTS: `HierarchicalVolumeDecoding` defined in `volume_decoders.py`, the string `output_type == "latent"` present in `pipelines.py`, `kwargs.pop("callback"` present. Phase B: repo `ultrashape`, entries for `UltraShapePipeline.__call__` (`image, voxel_cond, generator, box_v, mc_level, octree_resolution, num_inference_steps, num_chunks`), `SharpEdgeSurfaceLoader.__call__` (`normalize_scale`), `voxelize_from_point` (`pc, num_latents, resolution`).
- Self-test (`selftest.py`): **G07** 「Hunyuan3D-2.1 同一個形狀重取（512 → 768）」 — seconds for sample / each decode, VRAM peak, faces, `geom_delta`, NaN faces; **G08** 「自動評分」 on G07's mesh — `sil`, view, seconds (CPU); Phase B: **L10** refiner load, **G09** 「超細（UltraShape）」 — seconds, VRAM, `lowered`, `sil` before/after. Results land in `selftest.json` like the others.
- Doctor: I-rows for the cubvh probe and the UltraShape clone/weights (Phase B); `VRAM_NEED_GB["ultrashape"] = 16`; the bundle includes `outputs/_auto/*/run.json` of the three newest runs.

---

## 9. On-pod experiments (in order; ≈ 15 GPU-minutes for E0–E6, R1 separate)

The two scripts are in Appendix A/B; they use only code already on the pod. Stop the page first so the card is free (`pkill -f 'img-to-3d/app.py'` typed in an interactive SSH session; restart with `bash /workspace/img-to-3d/start.sh`). `ENTRY` = the gallery folder of the Hunyuan3D-2.1 result from 2026-11-30 (it has `cutout.png`), `TRIPOSG_ENTRY` the TripoSG one. Put both scripts in `/workspace/r5/` and prepare the shell once: `WS=/workspace; source $WS/img-to-3d/envlib.sh; img3d_app_env; PY=$WS/img3d-venv/bin/python; cd $WS/r5`. Each probe run loads the model again (47 s [GPU-RUN]); the minutes below include that.

| # | What to run | Measure | Decision it drives |
|---|---|---|---|
| **E0** (0 GPU-min) | `$PY r5_score.py $ENTRY $TRIPOSG_ENTRY` (Appendix A), and look at the two gallery thumbnails | Table of tolerant IoU for azimuth 0/45/…/315 × elevation 0/10/20, per model. (The mirrored half of the table repeats the other half shifted by 180°: outlines cannot tell front from back.) By eye: does the big thumbnail, which is rendered from 35° to the right of +Z, show the figure's front? | Best at azimuth 0 or 180 with IoU ≥ 0.75 **and** the thumbnail shows the front → `VIEW_PRIOR` as specified. Thumbnail shows the back → prior 180 for that model (and fix `render.model_thumb`'s main view for it). Best at 90/270 → put that azimuth in. No clear maximum (everything < 0.6) → outputs are not view-aligned: prior `None` (wide search always), and `w_detail` stays 0 for good |
| **E1** (≈ 5 min) | `$PY r5_probe.py --entry $ENTRY --seed 42 --steps 50 --decode dense512,hier512,flash256,hier768` then, only if `hier768` peaked under 14 GB, `--decode hier1024` | Seconds for sampling alone and for each decode; VRAM peak; faces; non-finite vertices; watertight; `p5` wall thickness at 150 mm; distance `hier512` vs `dense512`; distance `hier768` vs `hier512` | `hier512` within 0.02 mm p95 of `dense512` and faster → `FINE_DECODER = "hier"`. `hier768` fails, exceeds 20 GB, or takes over 3 min → drop the 更細 rung from `standard` (keep the button, mark 可能記憶體不足), ladder ends at 512. `hier768` vs 512 below 0.05 mm p95 and same thickness → keep the rung only in `thorough`. NaN vertices present → the guard in `decode` is doing real work; if the mesh is unusable, fall back to `dense` for 512 and drop 768. `hier1024` fits and is visibly better → note for a later rung, no code now |
| **E2** (≈ 4 min) | `$PY r5_probe.py --entry $ENTRY --seeds 42-47 --steps 50 --decode flash256 --thumbs` then `$PY r5_score.py --cutout $ENTRY/cutout.png /workspace/r5/s4?/flash256.glb` and once more on seed 42's `hier512.glb` | Score spread across the 6 seeds; scorer noise = difference between seed 42 at 256 and at 512; then rank the 6 thumbnails by eye **before** looking at the scores | Noise ≤ 1 point and spread ≥ 3 → defaults stand (`tie = 1.5`). Spread < 2× noise → seeds barely differ in outline: set `per_round = 2`, `tie = 2×noise`, and expect most runs to end in 差不多. Eye's best is not in the score's top 2 → the score is only a reject filter for this kind of photo: set `standard` to stop after the candidates and ask the user to pick (`pick.by = "user"` required) — a one-line mode flag `ask=True` |
| **E3** (≈ 3 min) | `$PY r5_probe.py --entry $ENTRY --seed 42 --frame square435 --decode hier512 --thumbs --ref /workspace/r5/s42` and the same with `--drop-thin 2` added (look at `model-input.png` in each folder first: is the stand gone and the base whole?) | Detail crops of face and fur next to E1's; `sil`; thickness | Pre-framed not worse → `prep.preframe` default true (as specified), else false. Thin-prop removal: confirms or corrects "figure about the same, base worse" with an algorithmic mask; if the base is intact the option ships as specified, if part of the figure or base is lost raise the reach from 0.25 to 0.35 of the body size |
| **E4** (≈ 1 min) | `r5_probe.py --entry $ENTRY --seed 42 --steps 30 --decode flash256,hier512 --ref /workspace/r5/s42` | Distance to the 50-step mesh of the same seed; `sil` | p95 < 0.3 mm at 150 mm and same `sil` (± 1) → `SAMPLE["steps"] = 30` for the loop (40 % less sampling time); fine preset outside the loop stays 50 |
| **E5** (≈ 1 min) | `r5_probe.py --entry $ENTRY --seed 42 --guidance 7.5 --decode flash256,hier512 --ref /workspace/r5/s42`, then `r5_score.py --cutout …` on both folders | `sil`, thin recall, eye on the face crop | Better by more than `tie` or visibly sharper → `auto.guidance_alt = 7.5` (rounds ≥ 2 alternate). Otherwise leave `null` |
| **E6** (≈ 2 min, CPU) | `r5_probe.py --budget 400000,800000 --mesh /workspace/r5/s42/dense512.glb` (simplify + `printprep.repair` + STL export). After implementation step 1 is on the pod: open one fine result on the phone | Seconds for simplify and repair at each budget, STL size, does the phone viewer rotate smoothly | Simplify + repair over 60 s at 400 k → fine budget 300 k. Phone stutters at 100 k → `PREVIEW_FACES = 60_000` |
| **R1** (optional; ≈ 15 min of pod time for build and download, ≈ 4 GPU-min) | Appendix C: UltraShape in venv B with two stub modules, `infer_dit_refine.py --steps 30 --octree_res 1024 --low_vram` on E1's `hier512.glb` + `cutout.png`; `nvidia-smi` sampled every second | Does it import and run; wall time; VRAM peak; weight file size; faces; watertight; thickness p5; `sil` vs the input mesh (`r5_score.py`); face and fur crops by eye | **Pass** = runs on 24 GB at 32768 / 1024 or at the lowered 16384 / 768, ≤ 4 min including load, `sil` drop ≤ 3, and the face or fur crop is visibly better → Phase B is implemented. **Fail on any** → Phase B is not built this round; the ladder ends at 更細 and the README says why. If it fails on quality only, R2 = the same trial with Hi3D v1.0 in a Python 3.10 venv decides the next round, not this one |

What cannot be decided on the pod in half an hour, and stays open: whether the score agrees with this user over many photos (the agreement line in the gallery collects that), and print-service file limits.

---

## 10. Implementation order and files

1. **Budgets, `simplify`, preview** (§5.1) with tests 1–3. Smallest change with the most visible effect; ship-able alone.
2. **`hy21.py`**: split, latents, `redecode_entry`, 再細一級 buttons, contract entries, fake decode; tests 4–5. Apply E1's result to `FINE_DECODER`.
3. **`preprocess`**: `frame_square`, `drop_thin`, `thin` check, radio; tests 6–7.
4. **`score.py`** and its use in `write_outputs`, batch, compare, gallery; tests 8–15. Apply E0 to `VIEW_PRIOR`.
5. **`render.py`**: zoom, `detail_sheet`, `compare_strip`; shown in the tab and gallery.
6. **`autoopt.py`** driven directly as a generator; tests 16–21, 23–24.
7. **Job adapter and the UI of §7** (needs `jobs.py`; until it lands, the direct generator path is the fallback and stays as the test path); test 25; Playwright 1–8.
8. Self-test rows G07/G08, doctor bundle addition, README, `docs/spec.md` round-5 notes, `CLAUDE.md` row (test count, `outputs/_auto`, 自動優化).
9. **Phase B** only after R1 passes: `setup.sh` part, `worker_refine.py`, arbiter registration, `refine_ultra`, 超細 rung and button, contract entries, L10/G09, test 22, licence lines in the README.

| File | Change |
|---|---|
| `pod/hy21.py` | **new** (§5.2) |
| `pod/score.py` | **new** (§5.4) |
| `pod/autoopt.py` | **new** (§6) |
| `pod/worker_refine.py` | **new**, Phase B (§5.6) |
| `pod/app.py` | budgets, `face_budget`, `simplify` flags, `PRESETS`/`PRESET_LABEL`, Hunyuan branch of `run_model` via `hy21`, `write_outputs` (preview rule, score, detail sheet, thumbnail from preview), `redecode_entry`, `prep_single(thin)`, score in batch/compare/`result_md`/`caption`/`detail_md`, `auto_start`/`auto_view`/adapter, UI of §7, `AUTO_OK`, `REFINE_OK`, `refine_ultra` (B), `autoopt.cleanup` at start-up |
| `pod/preprocess.py` | `frame_square`, `drop_thin`, `thin_reach`, `rescue`/`apply` parameter, `thin` check |
| `pod/render.py` | `zoom`, `detail_sheet`, `compare_strip` |
| `pod/gallery_store.py` | `score_agreement`; `APP_VERSION = "2026-11-30.5"` |
| `pod/prefs.py` | `ui.print_faces`, `checks.thin`, `score`, `auto`, `prep.preframe` defaults |
| `pod/printprep.py` | none expected (`thickness` is reused as is) |
| `pod/gpu_arbiter.py` | none in Phase A; Phase B registers one more worker (no code change in the class) |
| `pod/upstream_contract.py`, `pod/selftest.py`, `pod/doctor.py` | §8.4 |
| `pod/setup.sh` | Phase B part `ultrashape`; `pins-b.txt` additions |
| `pod/jobs.py` | **not ours**; needs J1–J11 (§6.7) |
| `tests/test_fake.py` | 25 new tests (one of them Phase B, one needs `jobs.py`), 4 extended |
| `README.md` | new section 自動優化 (what it does and does not do, modes, cost), 設定 table (面數), 檔案 table, `outputs/_auto`, licence line for UltraShape/cubvh (B), 狀態 entry with the real timings |

Conventions that apply: all new UI strings are Traditional Chinese with Taiwan wording (the strings in §5–§7 are final text); no `.ps1` change is needed (`start.ps1` already uploads every `pod/*.py` and `*.sh`; `fetch.ps1` copies `outputs/` recursively, so `_auto/` comes along); the `setup.sh` addition is LF and must pass `bash -n`; no secret is involved (the UltraShape weights need no token **[UNVERIFIED]**); the idle guard still only ever Stops; tests never send Telegram or call RunPod (the loop's notification goes through the existing `NOTE` with `IMG3D_TG_FAKE_DIR`).

Disk use to mention in the README: a standard run leaves about 110 MB (8 candidates ≈ 25 MB, a 400 k-face entry ≈ 30 MB, an 800 k-face entry ≈ 55 MB); the losing rung is a 候選 and goes with 「刪除未選的候選」; candidate folders are removed after 14 days.

---

## 11. Deliberately left out

| Left out | Why | What would bring it back |
|---|---|---|
| Hi3D v1.0 | §4.5: unproven below 96 GB, Python 3.10 only, third venv with its own torch | R1 failing on quality, or the user's server (more VRAM headroom per job) |
| Octree 1024, steps > 50 | §4.1 | E1 showing a visible gain at 1024 |
| TripoSG / TRELLIS.2 as loop engines; cross-model candidates | No reusable latents; TRELLIS.2 not installed yet; the compare button now shows scores, which covers "which model" | TRELLIS.2 installed and liked |
| Trying the thin-prop variant automatically inside the loop | Not comparable by score; it is the user's intent | — |
| DINOv2 similarity as a score term | Unproven, untestable in fake mode | E2 showing the outline score disagrees with the eye while candidates differ visibly inside the outline |
| Part-wise refinement, synthesised views, normal-map detail transfer | §4.6–4.8 | A refiner that works, then "refiner on a head crop" as the next experiment |
| Parallel candidates on two cards | Server not in use yet; `run.json` is ready for it | Round-4 §9 phases P2/P4 |
| A learned re-ranker from the user's stars | Needs dozens of rated groups | The agreement line staying low with ≥ 30 groups |
| `pyfqmr`, soft alpha, Hunyuan3D-2mv latent split, automatic "right way up" | No measured need | Timings from E6; an A/B on real photos |
| Changing the default of the big button to the loop | The existing draft × 4 flow is tested and cheaper; the loop is opt-in until a few runs exist | The user preferring it |
| Print-service upload limits per provider | Not researched | The user naming the service |

---

## 12. Risks, ranked

1. **The score may not match the user's eye.** It measures outlines. Mitigations: ties are declared, components are itemised, the user can overrule in one tap, agreement with the user's picks is tracked, weights live in `prefs.json`, E2 tests it before the UI promises anything.
2. **View alignment is assumed** (photo view = +Z front) from the paint pipeline's camera, not observed. E0 costs nothing and corrects the prior; the code falls back to a wide search on a low IoU.
3. **Hierarchical decode at 768 is unrun**: NaN handling in marching cubes, the 3-D convolution used for dilation on a 769³ tensor, RAM for skimage. E1 decides; the ladder degrades to 512 cleanly.
4. **`_export` is a private upstream method.** Contract entry plus an explicit fallback path.
5. **Bigger meshes slow everything after generation** (repair, export, report, rendering in NumPy). Budgets stay under `HEAVY_FACES`; previews carry thumbnails and scores; E6 measures.
6. **Dependence on the job system landing with J1–J11.** The loop is a plain generator and runs without it; only cancel, re-attach and resume degrade.
7. **Phase B stacks a fifth model family** with a CUDA build (cubvh) and a pickled checkpoint. It is optional, last, gated by R1, isolated in a worker, loaded with `weights_only=True`.
8. **Disk growth** from 400–800 k-face entries and run folders. Stated in the UI's storage line; cleanup after 14 days; losing rungs are bulk-deletable.
9. **Thin-prop removal can cut a real part** (a long sword). Off by default, previewed, three strengths.
10. **A longer job is more exposed to the idle stop and to pod restarts.** J7 and resume from `run.json`.
11. **Users may read 「分數」 as quality.** The fixed sentence under every score and `AUTO_ABOUT` say what it is.

---

## 13. Open [UNVERIFIED] items in one place

- Hunyuan3D-2.1 output is aligned to the input view (E0). TripoSG likewise.
- Split of the 65 s between sampling and decoding; time and VRAM of hierarchical decodes at 512 / 768 / 1024; marching cubes on NaN-padded grids (E1).
- `num_freqs` in the released `config.yaml` (the "finest detail ≈ 4 cells at 512" argument uses the code default).
- Seed-to-seed spread of the score versus scorer noise on real photos; usefulness of the edge term (E2).
- Effect of antialiased framing and of thin-prop removal on the real photo (E3); 30 vs 50 steps (E4); guidance 7.5 (E5).
- Simplify / repair times at 400 k and 800 k faces; phone viewer at 100 k (E6).
- UltraShape: checkpoint size, need for a token, time and VRAM on this pod, behaviour with newer transformers/diffusers in venv B, whether cubvh builds against the image's toolkit, visible gain on the figure (R1). Fit on 20 GB cards beyond the 16 GB report.
- Hi3D v1.0 below 96 GB; the third-party 6 GB claim.
- Print-service file-size limits; the US$→NT$ rate default.
- TripoSG's DINOv2 input size (irrelevant to the decisions here).

---

## 14. Sources

Read directly (nothing executed or imported):

- Hunyuan3D-2.1 @82920d6: `hy3dshape/hy3dshape/{pipelines,preprocessors,postprocessors}.py`, `models/conditioner.py`, `models/autoencoders/{model,volume_decoders,surface_extractors,attention_processors}.py`, `configs/hunyuandit-finetuning-flowmatching-dinol518-bf16-lr1e5-4096.yaml`, `gradio_app.py`, `hy3dpaint/DifferentiableRenderer/{camera_utils,MeshRender}.py`, `hy3dpaint/textureGenPipeline.py`
- TripoSG @fc5c409: `scripts/{inference_triposg,image_process}.py`, `triposg/pipelines/pipeline_triposg.py`, `triposg/inference_utils.py`, `README.md`
- UltraShape-1.0 @5e8dcef: `README.md`, `LICENSE`, `Notice.txt`, `requirements.txt`, `scripts/{infer_dit_refine,gradio_app}.py`, `scripts/run.sh`, `configs/infer_dit_refine.yaml`, `ultrashape/__init__.py`, `ultrashape/models/{__init__,conditioner_mask}.py`, `ultrashape/models/autoencoders/{__init__,model,surface_extractors,attention_blocks}.py`, `ultrashape/models/denoisers/dit_mask.py`, `ultrashape/utils/{__init__,voxelize,misc}.py`, `ultrashape/pipelines.py`, `ultrashape/surface_loaders.py` — https://github.com/PKU-YuanGroup/UltraShape-1.0
- Hi3Dv1.0 @13657ad: `README.md`, `docs/{pipeline,installation}.md`, `pyproject.toml`, `docker/constraints.txt`, `LICENSE` (keyword scan) — https://github.com/hi3d-official/Hi3Dv1.0
- This project @27ac318: `README.md`, `docs/{spec,spec-tier2,spec-round4}.md`, `pod/{app,preprocess,printprep,render,gpu_arbiter,gallery_store,prefs,selftest,upstream_contract}.py`

Web / registries (2026-11-30):

- UltraShape VRAM and timing reports: https://github.com/PKU-YuanGroup/UltraShape-1.0/issues/4 ; voxel-resolution discussion and PR #15: https://github.com/PKU-YuanGroup/UltraShape-1.0/issues/12 ; third-party wrapper estimates: https://github.com/jtydhr88/ComfyUI-UltraShape1 ; paper: https://arxiv.org/abs/2512.21185
- cubvh: https://github.com/ashawkey/cubvh (README, `setup.py`, LICENSE; HEAD `de1badf` via `git ls-remote`)
- Hi3D release coverage (search results): https://technode.global/prnasia/hi3d-v1-0-goes-open-source-the-first-production-validated-open-source-ai-3d-model/ , https://huggingface.co/hi3d-official/Hi3Dv1.0 (not reachable; mirrors seen in search) ; Sparc3D paper: https://arxiv.org/abs/2505.14521
- PyPI: https://pypi.org/pypi/spconv-cu120/json (2.3.6: cp37–cp311 only), `research/spconv-cu124.json` (2.3.8: up to cp313), https://pypi.org/pypi/pyfqmr/json
- READMEs via raw.githubusercontent.com: Tencent-Hunyuan/Hunyuan3D-Omni, Tencent-Hunyuan/Hunyuan3D-Part, Tencent-Hunyuan/HY3D-Bench, VAST-AI-Research/DetailGen3D, Stable-X/Hi3DGen, DreamTechAI/Direct3D-S2, VAST-AI-Research/TripoSF
- DetailGen3D: https://huggingface.co/VAST-AI/DetailGen3D (search snippet), https://arxiv.org/abs/2411.16820 ; Hi3DGen: https://arxiv.org/abs/2503.22236
- Pixal3D licence conflict (search results): https://github.com/TencentARC/Pixal3D , https://huggingface.co/TencentARC/Pixal3D
- Multi-angle edit LoRAs (search results): https://huggingface.co/fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA , https://huggingface.co/dx8152/qwen-edit-2509-multiple-angles
- Normal estimation (search results): https://github.com/microsoft/moge , https://huggingface.co/facebook/hyden-mogev2-surface-normal

Not reachable from here: `huggingface.co`, `runpod.io`, `comfyui-wiki.com`, `comfy.icu`, `www.orcarouter.ai`. Claims that rest only on search-result summaries of those pages are marked [UNVERIFIED] or [WEB search].


---

## Appendix A — `r5_score.py` (experiments E0, E2, R1; CPU only)

Copy to the pod (for example `/workspace/r5/r5_score.py`) and run with the main venv's Python. It imports only the project's `render.py`. It was run here on a synthetic entry: correct view found at IoU 0.997, the same figure without its stand scored `sil` 93.7 with `thin_keep` 0.32 [PROTO]. It is also the reference for §5.4 steps 2–4. A copy is at `scratchpad/research/r5/r5_score.py`.

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r5_score.py — 第五輪規格的實驗小工具（只用 CPU，不用顯卡）：模型的輪廓跟去背圖比「容許邊界誤差的 IoU」。

  python r5_score.py <作品資料夾> [<作品資料夾> ...]
      讀 meta.json、cutout.png 和 GLB，印出各方位角 × 仰角 ×（有沒有左右鏡射）的 IoU 表（實驗 E0）
  python r5_score.py --cutout cutout.png a.glb b.glb ...
      幾個 GLB 跟同一張去背圖比，每個只印最佳值（實驗 E2、R1）

只用到這個專案自己的 render.py（跟縮圖同一個算圖器）、numpy、opencv、trimesh、Pillow。
規格 §5.4 的 score.py 就是照這裡的做法寫的；這個檔案本身不會進專案。
"""
import json
import os
import sys

import cv2
import numpy as np
import trimesh
from PIL import Image

for _p in (os.environ.get("IMG3D_POD_DIR", ""), "/workspace/img-to-3d", os.path.dirname(os.path.abspath(__file__))):
    if _p and os.path.exists(os.path.join(_p, "render.py")):
        sys.path.insert(0, _p)
        break
import render  # noqa: E402

N = 256
FILL = 0.20


def core(mask, frac=0.035):
    """開運算（半徑跟 sqrt(面積) 成比例）去掉細的東西，只留最大塊。回傳 (核心, 半徑)。"""
    m = mask.astype(np.uint8)
    r = max(1, int(round(frac * np.sqrt(max(1, int(m.sum()))))))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    o = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(o, connectivity=8)
    if n > 2:
        o = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    return o.astype(bool), r


def norm_tf(mask):
    """(s, tx, ty)：核心的重心移到正中間、核心面積變成 FILL·N²。"""
    c, _ = core(mask)
    if not c.any():
        c = mask
    ys, xs = np.nonzero(c)
    s = float(np.sqrt(FILL * N * N / float(len(xs))))
    return s, N / 2.0 - s * xs.mean(), N / 2.0 - s * ys.mean()


def warp(mask, tf):
    s, tx, ty = tf
    M = np.array([[s, 0, tx], [0, s, ty]], dtype=np.float64)
    flag = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    return cv2.warpAffine(mask.astype(np.uint8) * 255, M, (N, N), flags=flag) > 127


def silhouette(v, f, az, el, tf=None, size=N):
    """模型從 (az, el) 看過去的輪廓（正交投影）。tf 直接套在投影後的頂點上再畫，不用重新取樣。"""
    project, _c, _r, _R = render._camera(v, az, el, size, margin=0.04)
    sv = project(v)
    if tf is not None:
        s, tx, ty = tf
        sv = sv.copy()
        sv[:, 0] = sv[:, 0] * s + tx
        sv[:, 1] = sv[:, 1] * s + ty
    return render._raster(sv, f, size) >= 0


def tol_iou(P, R, t=2):
    """離對方 t 個像素以內的不算錯。回傳 (iou, 照片有模型沒有的比例, 模型多出來的比例)。"""
    k = np.ones((2 * t + 1, 2 * t + 1), np.uint8)
    inter = int((P & R).sum())
    p_only = int((P & ~cv2.dilate(R.astype(np.uint8), k).astype(bool)).sum())
    r_only = int((R & ~cv2.dilate(P.astype(np.uint8), k).astype(bool)).sum())
    d = inter + p_only + r_only
    return (inter / float(d) if d else 0.0, p_only / float(max(1, P.sum())), r_only / float(max(1, R.sum())))


def pose_score(P, v, f, az, el, final=True):
    """一個姿勢的分數：先用 warp 找最好的 2D 縮放／位移，再直接在照片的座標裡重畫一次。"""
    raw = silhouette(v, f, az, el)
    if not raw.any():
        return 0.0, 1.0, 0.0, None
    s0, tx0, ty0 = norm_tf(raw)
    best = (-1.0, None)
    for ds in (0.95, 1.0, 1.05):
        for dx in (-3, 0, 3):
            for dy in (-3, 0, 3):
                tf = (s0 * ds, N / 2.0 - ds * (N / 2.0 - tx0) + dx, N / 2.0 - ds * (N / 2.0 - ty0) + dy)
                q = tol_iou(P, warp(raw, tf))[0]
                if q > best[0]:
                    best = (q, tf)
    if not final:
        return best[0], None, None, best[1]
    q = tol_iou(P, silhouette(v, f, az, el, best[1]))
    return q[0], q[1], q[2], best[1]


def thin_keep(P, R):
    c, r = core(P)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    thin = P & ~cv2.dilate(c.astype(np.uint8), k).astype(bool)
    if thin.sum() < 0.01 * P.sum():
        return None
    Rd = cv2.dilate(R.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    return float((thin & Rd).sum()) / float(thin.sum())


def load_mesh(path, max_faces=60000):
    m = trimesh.load(path, force="mesh", process=False)
    if len(m.faces) > max_faces:
        try:
            import pymeshlab
            ms = pymeshlab.MeshSet()
            ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.asarray(m.vertices, dtype=np.float64),
                                       face_matrix=np.asarray(m.faces, dtype=np.int32)))
            ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(max_faces), preservetopology=True)
            c = ms.current_mesh()
            m = trimesh.Trimesh(c.vertex_matrix(), c.face_matrix(), process=False)
        except Exception as e:   # noqa: BLE001
            print("  （沒辦法簡化，照原樣算，會比較慢：%r）" % e)
    return np.asarray(m.vertices, dtype=np.float64), np.asarray(m.faces, dtype=np.int64)


def photo(path, flip=False):
    a = np.asarray(Image.open(path).convert("RGBA"))[..., 3] > 127
    if flip:
        a = a[:, ::-1]
    return warp(a, norm_tf(a))


def local_best(P, v, f, az0=0):
    best = None
    for el in (0, 10, 20):
        for az in (az0 - 15, az0, az0 + 15):
            q = pose_score(P, v, f, az, el)
            if best is None or q[0] > best[0]:
                best = (q[0], q[1], q[2], az, el, q[3])
    R = silhouette(v, f, best[3], best[4], best[5])
    return {"iou": round(best[0], 4), "missing": round(best[1], 4), "extra": round(best[2], 4),
            "az": best[3], "el": best[4], "thin_keep": thin_keep(P, R)}


def table(d):
    meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
    name = meta["files"].get("preview") or meta["files"]["glb"]
    v, f = load_mesh(os.path.join(d, name))
    print("== %s  %s  %s（%d 面，用來算的）" % (meta.get("id"), meta.get("model"), name, len(f)))
    azs = list(range(0, 360, 45))
    top = (-1, None)
    for flip in (False, True):
        P = photo(os.path.join(d, "cutout.png"), flip)
        print("  %s   az: %s" % ("鏡射  " if flip else "不鏡射", "  ".join("%5d" % a for a in azs)))
        for el in (0, 10, 20):
            row = []
            for az in azs:
                q = pose_score(P, v, f, az, el, final=False)[0]
                row.append(q)
                if q > top[0]:
                    top = (q, (az, el, flip))
            print("    el %2d      %s" % (el, "  ".join("%5.3f" % q for q in row)))
    az, el, flip = top[1]
    print("  最好：az=%d el=%d %s  IoU=%.3f" % (az, el, "鏡射" if flip else "不鏡射", top[0]))
    P = photo(os.path.join(d, "cutout.png"), flip)
    print("  在最好的方向附近細找：%s" % json.dumps(local_best(P, v, f, az), ensure_ascii=False))
    if az != 0 or flip:
        print("  照規格的假設（az=0、不鏡射）：%s" % json.dumps(local_best(photo(os.path.join(d, "cutout.png")), v, f, 0),
                                                          ensure_ascii=False))


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    if argv[0] == "--cutout":
        P = photo(argv[1])
        for g in argv[2:]:
            v, f = load_mesh(g)
            r = local_best(P, v, f, 0)
            print("%-60s sil=%.1f missing=%.3f extra=%.3f thin_keep=%s az=%d el=%d" % (
                g[-60:], 100 * r["iou"], r["missing"], r["extra"],
                "-" if r["thin_keep"] is None else "%.2f" % r["thin_keep"], r["az"], r["el"]))
        return 0
    for d in argv:
        table(d.rstrip("/"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
```

## Appendix B — `r5_probe.py` (experiments E1–E6)

The GPU part has **not** been run (no GPU here); it was only byte-compiled. `frame_square` and `drop_thin` were run on synthetic masks [PROTO] and are the reference implementations for §5.3. A copy is at `scratchpad/research/r5/r5_probe.py`. If `_export` or `output_type="latent"` behaves differently on the pod than read in the source, that is itself the result of E1 — send the traceback back.

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r5_probe.py — 第五輪規格的上顯卡實驗（E1–E6）。先停掉網頁（顯卡要空著），用主環境的 python 跑：

  WS=/workspace; source $WS/img-to-3d/envlib.sh; img3d_app_env; source $WS/img3d-venv/bin/activate
  python r5_probe.py --entry <作品資料夾> --seed 42 --decode dense512,hier512,flash256,hier768        # E1
  python r5_probe.py --entry <…> --seeds 42-47 --decode flash256 --thumbs                              # E2
  python r5_probe.py --entry <…> --seed 42 --frame square435 --decode hier512                          # E3a
  python r5_probe.py --entry <…> --seed 42 --frame square435 --drop-thin 2 --decode hier512            # E3b
  python r5_probe.py --entry <…> --seed 42 --steps 30 --decode flash256,hier512 --ref /workspace/r5/s42 # E4
  python r5_probe.py --entry <…> --seed 42 --guidance 7.5 --decode flash256,hier512 --ref /workspace/r5/s42  # E5
  python r5_probe.py --budget 400000,800000 --mesh /workspace/r5/s42/dense512.glb                      # E6（只用 CPU）

每一步印一行 JSON（秒數、顯示記憶體高峰、面數、封閉、150 mm 高時的最薄處…），網格存在 --out（預設 /workspace/r5）。
frame_square()、drop_thin() 就是規格 §5.3 的參考寫法。這個檔案本身不會進專案。
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image

WS = os.environ.get("IMG3D_WS", os.environ.get("WS", "/workspace"))
os.environ.setdefault("HF_HOME", os.path.join(WS, "hf-cache"))
os.environ.setdefault("HY3DGEN_MODELS", os.path.join(WS, "weights", "hy3dgen"))
for _p in (os.environ.get("IMG3D_POD_DIR", ""), os.path.join(WS, "img-to-3d")):
    if _p and os.path.exists(os.path.join(_p, "render.py")):
        sys.path.insert(0, _p)
        break
MM = 150.0     # 量壁厚、量差距時假設的列印高度（最長邊，mm）


def say(**kw):
    print(json.dumps(kw, ensure_ascii=False), flush=True)


# ───────────────────────── §5.3 參考寫法（只用 CPU） ─────────────────────────

def frame_square(rgba, inner=435, size=512):
    """裁到主體外框 → 長邊縮成 inner（預乘透明度＋LANCZOS，有抗鋸齒）→ 放在 size×size 透明畫布正中間。"""
    a = np.asarray(rgba.convert("RGBA")).astype(np.float32) / 255.0
    ys, xs = np.nonzero(a[..., 3] > 0)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    crop = a[y0:y1, x0:x1]
    pre = np.concatenate([crop[..., :3] * crop[..., 3:], crop[..., 3:]], axis=2)
    s = inner / float(max(crop.shape[0], crop.shape[1]))
    w, h = max(1, int(round(crop.shape[1] * s))), max(1, int(round(crop.shape[0] * s)))
    chans = [np.asarray(Image.fromarray(pre[..., c]).resize((w, h), Image.LANCZOS)) for c in range(4)]
    small = np.clip(np.stack(chans, axis=2), 0, 1)
    al = small[..., 3:]
    rgb = np.where(al > 1e-4, small[..., :3] / np.maximum(al, 1e-4), 1.0)
    out = np.zeros((size, size, 4), np.float32)
    out[..., :3] = 1.0
    oy, ox = (size - h) // 2, (size - w) // 2
    out[oy:oy + h, ox:ox + w] = np.concatenate([np.clip(rgb, 0, 1), al], axis=2)
    return Image.fromarray((out * 255 + 0.5).astype(np.uint8), "RGBA")


def drop_thin(mask, strength):
    """去掉「細、而且伸得很遠」的東西（支架、桿子）。mask：uint8 0/255。回傳 (新遮罩, info)。"""
    m = (mask > 127).astype(np.uint8)
    info = {"strength": int(strength), "dropped": 0, "area_frac": 0.0, "bbox_gain": 0.0}
    if not strength or not m.any():
        return m * 255, info
    k = {1: 0.02, 2: 0.035}[int(strength)]
    area = int(m.sum())
    r = max(2, int(round(k * np.sqrt(area))))
    disc = lambda q: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * q + 1, 2 * q + 1))   # noqa: E731
    o = cv2.morphologyEx(m, cv2.MORPH_OPEN, disc(r))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(o, connectivity=8)
    if n < 2:
        return m * 255, info
    core = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    dist = cv2.distanceTransform(1 - core, cv2.DIST_L2, 5)
    rest = m & (1 - cv2.dilate(core, disc(r + 1)))
    n2, lab2 = cv2.connectedComponents(rest, connectivity=8)
    out = m.copy()
    reach = max(4.0 * r, 0.25 * float(np.sqrt(core.sum()))) + r     # 伸出去多遠才算「很遠」：主體大小的四分之一
    for i in range(1, n2):
        piece = lab2 == i
        if float(dist[piece].max()) > reach:
            out[piece] = 0
            info["dropped"] += 1
    if info["dropped"]:
        # 被去掉的東西跟核心之間，還有一圈貼著核心的細邊也屬於它：只留跟核心連在一起的那一塊
        n3, lab3 = cv2.connectedComponents(out, connectivity=8)
        if n3 > 2:
            keep = np.unique(lab3[core.astype(bool)])
            out = np.isin(lab3, keep[keep > 0]).astype(np.uint8)
        def long_side(q):
            ys, xs = np.nonzero(q)
            return max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)
        info["area_frac"] = round(1 - out.sum() / float(area), 4)
        info["bbox_gain"] = round(1 - long_side(out) / float(long_side(m)), 4)
    info["r_px"] = r
    return out * 255, info


# ───────────────────────── 量測（只用 CPU） ─────────────────────────

def facts(mesh):
    import printprep as pp
    f = {"faces": int(len(mesh.faces)), "watertight": bool(mesh.is_watertight),
         "nonfinite_vertices": int((~np.isfinite(mesh.vertices).all(axis=1)).sum())}
    try:
        m = mesh.copy()
        m.apply_scale(MM / float(max(m.extents)))
        t = pp.thickness(m)
        if t:
            f.update(thin_p5_mm=t["p5_mm"], thin_below=t["below_frac"])
    except Exception as e:   # noqa: BLE001
        f["thickness_error"] = repr(e)[:120]
    return f


def delta(a, b, n=20000):
    """兩個網格的表面差多少（mm，假設最長邊 MM）：兩邊各取樣、互找最近點。"""
    import trimesh
    from scipy.spatial import cKDTree
    s = MM / float(max(a.extents))
    ca, cb = a.bounds.mean(axis=0), b.bounds.mean(axis=0)
    pa = (trimesh.sample.sample_surface(a, n, seed=0)[0] - ca) * s
    pb = (trimesh.sample.sample_surface(b, n, seed=1)[0] - cb) * s
    da = (trimesh.sample.sample_surface(a, 10 * n, seed=2)[0] - ca) * s
    db = (trimesh.sample.sample_surface(b, 10 * n, seed=3)[0] - cb) * s
    d = np.concatenate([cKDTree(db).query(pa)[0], cKDTree(da).query(pb)[0]])
    return {"p50_mm": round(float(np.percentile(d, 50)), 3), "p95_mm": round(float(np.percentile(d, 95)), 3),
            "max_mm": round(float(d.max()), 3)}


def budget(mesh_path, sizes):
    import printprep as pp
    import pymeshlab
    import trimesh
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    say(step="budget-input", faces=int(len(mesh.faces)))
    for n in sizes:
        t = time.time()
        ms = pymeshlab.MeshSet()
        ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.asarray(mesh.vertices, dtype=np.float64),
                                   face_matrix=np.asarray(mesh.faces, dtype=np.int32)))
        ms.meshing_merge_close_vertices()
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(n), preservetopology=True, preservenormal=True,
                                                    preserveboundary=True, boundaryweight=3, qualitythr=1.0)
        c = ms.current_mesh()
        small = trimesh.Trimesh(c.vertex_matrix(), c.face_matrix(), process=False)
        t_simp = time.time() - t
        t = time.time()
        fixed, rinfo = pp.repair(small, faces_cap=int(n), log=lambda *a: None)
        t_rep = time.time() - t
        t = time.time()
        pm = pp.to_printable(fixed, MM)
        out = os.path.splitext(mesh_path)[0] + "-%dk.stl" % (n // 1000)
        pm.export(out)
        say(step="budget", target=int(n), faces=int(len(fixed.faces)), simplify_s=round(t_simp, 1),
            repair_s=round(t_rep, 1), repair_steps=[s["stage"] for s in rinfo["steps"]],
            export_s=round(time.time() - t, 1), stl_mb=round(os.path.getsize(out) / 2**20, 1),
            watertight=bool(pm.is_watertight), delta_vs_input=delta(mesh, fixed))


# ───────────────────────── 顯卡 ─────────────────────────

def load_pipe():
    import torch
    sys.path.insert(0, os.path.join(os.environ.get("HUNYUAN21_DIR", os.path.join(WS, "Hunyuan3D-2.1")), "hy3dshape"))
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
    t = time.time()
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        "tencent/Hunyuan3D-2.1", subfolder="hunyuan3d-dit-v2-1", variant="fp16", device="cuda", dtype=torch.float16)
    say(step="load", secs=round(time.time() - t, 1), latent_shape=list(getattr(pipe.vae, "latent_shape", [])),
        scale_factor=float(getattr(pipe.vae, "scale_factor", 0)))
    return pipe


def timed(fn):
    import torch
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    r = fn()
    torch.cuda.synchronize()
    return r, round(time.time() - t, 1), round(torch.cuda.max_memory_allocated() / 2**30, 2)


def set_decoder(pipe, kind):
    if kind == "dense":
        pipe.vae.enable_flashvdm_decoder(enabled=False)
    elif kind == "hier":
        pipe.vae.enable_flashvdm_decoder(enabled=True, adaptive_kv_selection=False, topk_mode="mean", mc_algo="mc")
    elif kind == "flash":
        pipe.vae.enable_flashvdm_decoder(enabled=True, adaptive_kv_selection=True, topk_mode="mean", mc_algo="mc")
    else:
        raise ValueError(kind)


def decode(pipe, lat, kind, res):
    import torch
    set_decoder(pipe, kind)
    with torch.inference_mode():
        out = pipe._export(lat, output_type="trimesh", box_v=1.01, mc_level=0.0, num_chunks=8000,
                           octree_resolution=int(res), mc_algo=None, enable_pbar=False)
    mesh = out[0] if isinstance(out, (list, tuple)) else out
    if mesh is None:
        raise RuntimeError("沒有取出表面")
    return mesh


def clean(mesh):
    """跟規格 hy21.decode 一樣：刪掉碰到 NaN 頂點的面，再跑官方的 FloaterRemover／DegenerateFaceRemover。"""
    ok = np.isfinite(mesh.vertices).all(axis=1)
    bad = int((~ok[mesh.faces].all(axis=1)).sum())
    if bad:
        mesh.update_faces(ok[mesh.faces].all(axis=1))
        mesh.remove_unreferenced_vertices()
    from hy3dshape import DegenerateFaceRemover, FloaterRemover
    mesh = DegenerateFaceRemover()(FloaterRemover()(mesh))
    return mesh, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entry")
    ap.add_argument("--cutout")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", default="")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--decode", default="flash256")
    ap.add_argument("--frame", default="none", choices=["none", "square435"])
    ap.add_argument("--drop-thin", type=int, default=0)
    ap.add_argument("--ref", default="")
    ap.add_argument("--thumbs", action="store_true")
    ap.add_argument("--budget", default="")
    ap.add_argument("--mesh", default="")
    ap.add_argument("--out", default=os.path.join(WS, "r5"))
    a = ap.parse_args()

    if a.budget:
        budget(a.mesh, [int(x) for x in a.budget.split(",")])
        return
    import torch
    import trimesh
    cut = a.cutout or os.path.join(a.entry, "cutout.png")
    rgba = Image.open(cut).convert("RGBA")
    tag = ""
    if a.drop_thin:
        al, info = drop_thin(np.asarray(rgba)[..., 3], a.drop_thin)
        rgba.putalpha(Image.fromarray(al.astype(np.uint8)))
        say(step="drop_thin", **info)
        tag += "-thin%d" % a.drop_thin
    if a.frame == "square435":
        rgba = frame_square(rgba)
        tag = "-sq" + tag
    if a.steps != 50:
        tag += "-st%d" % a.steps
    if a.guidance != 5.0:
        tag += "-g%g" % a.guidance
    if a.seeds:
        lo, hi = a.seeds.split("-")
        seeds = list(range(int(lo), int(hi) + 1))
    else:
        seeds = [a.seed]
    pipe = load_pipe()
    for seed in seeds:
        d = os.path.join(a.out, "s%d%s" % (seed, tag))
        os.makedirs(d, exist_ok=True)
        rgba.save(os.path.join(d, "model-input.png"))
        lat, secs, vram = timed(lambda: pipe(image=rgba, num_inference_steps=a.steps, guidance_scale=a.guidance,
                                             generator=torch.manual_seed(seed), output_type="latent"))
        np.save(os.path.join(d, "latent.npy"), lat.float().cpu().numpy().astype(np.float16)[0])
        say(step="sample", seed=seed, steps=a.steps, guidance=a.guidance, secs=secs, vram_peak_gb=vram,
            shape=list(lat.shape), dtype=str(lat.dtype))
        meshes = {}
        for mode in [m for m in a.decode.split(",") if m]:
            kind, res = mode.rstrip("0123456789"), int(mode[len(mode.rstrip("0123456789")):])
            try:
                mesh, secs, vram = timed(lambda: decode(pipe, lat, kind, res))
            except Exception as e:   # noqa: BLE001 — 一種失敗（例如記憶體不足）不影響下一種
                say(step="decode", seed=seed, mode=mode, error=repr(e)[:300])
                torch.cuda.empty_cache()
                continue
            raw_faces = int(len(mesh.faces))
            mesh, bad = clean(mesh)
            mesh.export(os.path.join(d, mode + ".glb"))
            meshes[mode] = mesh
            say(step="decode", seed=seed, mode=mode, secs=secs, vram_peak_gb=vram, faces_raw=raw_faces,
                nan_faces=bad, **facts(mesh))
            if a.thumbs:
                import render
                render.model_thumb(mesh, os.path.join(d, mode + ".jpg"), Image.open(cut).convert("RGBA"))
        for x, y in (("hier512", "dense512"), ("hier768", "hier512"), ("hier1024", "hier768"), ("hier512", "flash256")):
            if x in meshes and y in meshes:
                say(step="delta", seed=seed, a=x, b=y, **delta(meshes[x], meshes[y]))
        if a.ref:
            for mode, mesh in meshes.items():
                p = os.path.join(a.ref, mode + ".glb")
                if os.path.exists(p):
                    say(step="delta-ref", seed=seed, mode=mode, ref=a.ref,
                        **delta(mesh, trimesh.load(p, force="mesh", process=False)))


if __name__ == "__main__":
    main()
```

## Appendix C — R1, UltraShape trial (optional; decides Phase B)

Run in an interactive SSH session with the page stopped. It adds packages to venv B (the same ones Phase B would install); `pip freeze` before and after is kept so it can be undone. `ENTRY` is the gallery folder used in E1.

```bash
WS=/workspace; source $WS/img-to-3d/envlib.sh; img3d_rp_env; img3d_cuda_path; img3d_app_env
V=$WS/img3d-venv2/bin; mkdir -p $WS/r5/stubs; $V/pip freeze > $WS/r5/freeze-b-before.txt
cd $WS && git clone https://github.com/PKU-YuanGroup/UltraShape-1.0.git && cd UltraShape-1.0 \
  && git checkout 5e8dcef05df101ab00ab6cd5fdd0ed0c74fbca66
# 1. the CUDA extension (several minutes); note the time and any error
time FORCE_CUDA=1 $V/pip install --no-build-isolation \
  "git+https://github.com/ashawkey/cubvh@de1badf89b54975d407c42a02a47d41fa149e486"
# 2. pure-Python packages (do not let pip move numpy / torch / transformers)
$V/pip install omegaconf einops timm scikit-image trimesh pymeshlab
$V/pip install --no-deps "pytorch-lightning==1.9.5" torchmetrics lightning-utilities
# 3. stubs for two imports that inference never executes (flash_attn only if the real one is missing)
$V/python -c "import flash_attn" 2>/dev/null || \
  printf 'def flash_attn_varlen_func(*a, **k):\n    raise RuntimeError("flash_attn stub")\n' > $WS/r5/stubs/flash_attn.py
printf 'remove = None\nnew_session = None\n' > $WS/r5/stubs/rembg.py
# 4. weights (note the file size)
$V/python -c "from huggingface_hub import snapshot_download as d; print(d('infinith/UltraShape', local_dir='$WS/weights/UltraShape', allow_patterns=['*.pt']))"
ls -la $WS/weights/UltraShape; $V/pip freeze > $WS/r5/freeze-b-after.txt
# 5. run, with VRAM sampled once a second
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 1 > $WS/r5/ultra-vram.log & SMI=$!
time PYTHONPATH=$WS/UltraShape-1.0:$WS/r5/stubs $V/python scripts/infer_dit_refine.py \
  --ckpt $WS/weights/UltraShape/ultrashape_v1.pt --config configs/infer_dit_refine.yaml \
  --image $ENTRY/cutout.png --mesh $WS/r5/s42/hier512.glb --output_dir $WS/r5/ultra \
  --steps 30 --octree_res 1024 --low_vram
kill $SMI; sort -n $WS/r5/ultra-vram.log | tail -1
# 6. outline before / after (main venv), then look at the two meshes' faces and fur
$WS/img3d-venv/bin/python $WS/r5/r5_score.py --cutout $ENTRY/cutout.png \
  $WS/r5/s42/hier512.glb $WS/r5/ultra/cutout_refined.glb
```

Notes for whoever runs it:

- If step 5 stops in `torch.load` with a `weights_only` error (torch 2.6 defaults to the safe loader), **do not** force unsafe unpickling of a downloaded file. Report it: Phase B then needs a one-time conversion of the checkpoint to safetensors, and that is a reason to defer it.
- If it runs out of memory: repeat step 5 with `--num_latents 16384 --octree_res 768 --chunk_size 2048`.
- If an import fails on a transformers / diffusers symbol (UltraShape pins much older versions), report the line; do not downgrade venv B.
- Record: build time of cubvh, checkpoint size, wall time, the VRAM peak, faces and watertightness of the output, `sil` before and after, and a verdict by eye on face and fur.
