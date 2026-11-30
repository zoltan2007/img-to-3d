# img-to-3d: implementation spec for roadmap features 1–3 and optimization roadmap

Researched 2026-11-17. Target: the repository (`pod/app.py`, `pod/setup.sh`, `pod/start.sh`, `start.ps1`, `fetch.ps1`, `README.md`).

> **Round 5 (2026-11-30, 「自動優化」 Phase A).** Separate print face budget and phone preview (the old 50 000-face default discarded most of Hunyuan3D-2.1's output), Hunyuan3D-2.1 sampled once with the latent kept and decoded again at 768 (「再細一級」), optional thin-prop removal, an outline score on every single-image result, a detail sheet from the full mesh, and the auto-optimise loop as a background job. Design, the experiment-gated constants and every deviation: `docs/spec-round5.md` (implementation notes at the top). This supersedes the face-budget defaults in §9 here.

> **Implementation notes, round 4 (2026-11-29, no new features: make the first real run succeed and be diagnosable).** Specified and implemented in `docs/spec-round4.md`; its top block lists the deviations. In short: a static audit against upstream at the pinned commits found 17 defects, all fixed. The two that matter most are A1 (`setup.sh` stopped at "找不到 nvcc" in the non-interactive SSH session `start.ps1` opens) and A3 (TRELLIS.2's narrow-band remesh returns an outer **and** an inner shell; a new `cavities` repair stage and the TRELLIS.2 branch drop the inner one). New: `pod/doctor.py`/`doctor.sh` (E/I checks, L/G through `app.py --selftest`, redacted log bundle, page buttons), `pod/install.sh` (detached, logged, re-attachable install with a first-install self-test), `pod/upstream_contract.py` (ast check of every upstream signature we call), `pod/platform_info.py` (RunPod vs. generic Linux, install root from the script location, password always required), pinned CPU-side packages with `pip freeze`, and `start.ps1`/`fetch.ps1` with `-DryRun`, `-Doctor`, `-Bundle`, `-RemoteRoot` and their own known-hosts file (`tools/check-ps.ps1` parses them on Windows). README "第一次上顯卡要確認的事" is now built around the doctor. The §8 open questions that the doctor reports are I07 (weight files and sizes), I13 (config.yaml targets and encoder source), I14 (pipeline.json) and L/G (VRAM, time, orientation through the 自我測試 gallery entries).

> **Implementation notes, round 3 (2026-11-17, Tier 2 O7–O11 + round-2 gaps).** Specified and implemented in `docs/spec-tier2.md`; its top block lists this round's deviations. In short: idle stop moved from the retired REST v1 to `POST /v2/pods/{id}/action`; guided phone flow with an "自動" model and settings stored on the volume (`pod/prefs.py`); Telegram (`pod/notify.py`); start on pod resume via a template start command and `pod/boot.sh`; network volume as the recommended deployment, multi-arch builds (`8.6;8.9`) with a start-time gate; size presets, build-volume warning, one planar cut with dowel holes; on-demand print analysis; winding-number last-resort repair (optional libigl); checks on the multi-view and text tabs. Custom image, spot pods (retired by RunPod) and 2mv turbo weights were cut. 42 tests.

> **Implementation notes, round 2 (2026-11-17, §9 Tier 1 O1–O6 + "Measurement").** Tier 2/3 not started. Nothing below has run on a GPU; all of it was exercised in `--fake` mode (Playwright, iPhone 13) and the CPU parts (repair, flat base, report, renderer, preprocessing checks, idle guard) by `tests/test_fake.py` on real meshes with known defects. New modules: `pod/printprep.py`, `pod/render.py`, `pod/idle_guard.py`, `pod/preprocess.py`. Deviations and decisions:
>
> 1. **O1 how to stop.** Verified in RunPod docs (`runpod/docs` @ee20bfa, `pods/templates/environment-variables.mdx`, `runpodctl/overview.mdx`) and `runpodctl` source (@72afce1): every pod gets `RUNPOD_POD_ID` and a *pod-scoped* `RUNPOD_API_KEY`, and has `runpodctl` preinstalled. Stopper order: `IMG3D_STOP_CMD` (test stub) → `runpodctl pod stop <id>` (current CLI) → `runpodctl stop pod <id>` (legacy alias) → REST v1 `POST https://rest.runpod.io/v1/pods/<id>/stop` → GraphQL `podStop`. Keys tried: env → `/proc/1/environ` (SSH-started processes lack the vars) → optional user key `/workspace/img-to-3d/runpod_key.txt` (`start.ps1 -RunpodKey`, stored in `%USERPROFILE%\.img-to-3d\`, pushed over SSH stdin, chmod 600). Whether the pod-scoped key may stop its own pod is [UNVERIFIED]; that is why the user-key fallback exists. No pod ID / no key / no CLI → banner says "這台不能自動停機", nothing crashes. Only Stop is ever called.
> 2. **O1 what counts as activity.** Any Gradio event *except the countdown timer tick* (all event functions are wrapped after the UI is built; `demo.load` counts). Raw HTTP requests (file downloads, the 3D viewer) are not tracked: a polling timer would otherwise keep the pod alive forever from a forgotten tab. Never-stop-during-a-job = a job counter (every GPU handler) plus "arbiter lock held"; the deadline restarts when a job ends, which also covers "before the user downloads". Once stopping starts, new jobs are refused. Warning state at min(5 min, ⅓ of the timeout) is pinned to the top of the screen (CSS `position: fixed` via `:has()`); sticky did not work inside Gradio's layout. `IMG3D_IDLE_MINUTES` (default 30, 0 = off), `IMG3D_IDLE_EXTEND_MINUTES`, `IMG3D_IDLE_TICK`; `start.ps1 -IdleMinutes`.
> 3. **O2 repair runs in model space before the GLB is written**, so the GLB, the preview and the STL are all the repaired mesh; the untouched mesh is kept as `<id>-raw.glb` only when repair changed something. Stages: clean → floaters (drop if area < 0.05 % of the largest shell, or < 1 % and not touching its bbox) → normals → trimesh hole fill → pymeshfix → manifold3d union of overlapping shells → last-resort voxel remesh. **The voxel stage uses trimesh `voxelized(diag/150).fill().marching_cubes`, not pymeshlab uniform resampling**: in testing, signed-distance resampling of an open mesh stayed open. Stages heavier than 800 k faces are skipped. Every stage is try/except and logged in `meta.json` `repair.steps`. "Fill holes" in the old `to_printable()` still runs as before when repair is off.
> 4. **O2 report.** Watertight, `manifold` (manifold3d accepts it), shells, volume (only if watertight), bbox, faces, surface area, and a thin-wall estimate: own NumPy Möller–Trumbore ray caster, 400 surface samples shot inward on a ≤30 k-face decimated copy, reporting the 5th percentile and the share below 1 mm. No `rtree`/embree dependency. Pins: `pymeshfix==0.18.1` (**AGPL-3**, noted in README; 0.17 needs pyvista), `manifold3d==3.5.4`, installed with `numpy<2`.
> 5. **pymeshlab needs `libOpenGL.so.0`** for its `meshing_*` filters (found in the test container: decimation silently unavailable). `setup.sh` now installs `libopengl0` if missing. This probably also affected the existing TripoSG simplification on images without it [UNVERIFIED on RunPod images]. pymeshlab ≥ 2023.12 renamed `AbsoluteValue` → `PureValue`; code accepts both.
> 6. **O3** default 0 % (off), slider 0–15 % on every tab. The cut happens after rotating to Z-up and *before* scaling, so the longest edge still equals the requested mm. manifold3d `trim_by_plane` first, trimesh `slice_mesh_plane(cap=True)` fallback, otherwise skipped with a note. Auto-orient (stable poses) not done.
> 7. **O4** batch of 1/2/4 seeds (seed, seed+1, …) in the single-image tab only. Tapping a thumbnail previews; an explicit "✓ 保留這個" clears the candidate flag (tap-to-keep would un-flag everything the user merely looked at). One renderer image serves both the batch grid and the gallery: 384 px, front-3/4 view, back-3/4 inset top-right, input photo inset bottom-left (pure NumPy, bucketed vectorised rasteriser, ~0.3–0.6 s for 50 k faces). Old gallery entries keep their photo thumbnails (no backfill). "刪除未選的候選" deletes every candidate that is not a favourite, including batches where nothing was kept; the button shows the count and needs a confirm.
> 8. **O5 BiRefNet** is loaded the way its README documents (`AutoModelForImageSegmentation.from_pretrained(..., trust_remote_code=True)`) but from a local snapshot that `setup.sh` downloads once (revision written to `REVISION.txt`; it could not be pinned in advance because huggingface.co was unreachable). The GitHub repo code was read but not used: it needs the training `config.py`/`dataset.py`. Retry with `low_cpu_mem_usage=False` covers newer-transformers meta-device init; `setup.sh` loads it on CPU once and only then writes `.done-birefnet`. fp16, moved to the GPU per call; any failure including OOM falls back to RMBG-1.4. Extra pins: `kornia==0.8.1`, `kornia-rs==0.1.9`, `timm==1.0.15`.
> 9. **O5 upscale**: only when the subject bbox is < 400 px; crop bbox + 25 %, ×4 below 200 px else ×2, then cut out again on the upscaled crop. Weights from the Real-ESRGAN GitHub releases with SHA-256 checked in `setup.sh`; loaded with `spandrel==0.4.1` (restricted unpickler). Check thresholds (border 2 %, second blob ≥ 15 %, subject < 25 % of frame, image < 512 px, Laplacian variance < 30) are first guesses [UNVERIFIED on real photos]. Checks and rescue controls (keep largest, erode/dilate) are in the single-image tab only; multi-view and text-to-3D get the better cut-out but no checks UI. The preview runs on the image `upload` event, not `change` (Gradio fires `change` while the file is still uploading and shows a warning toast); a photo taken with the in-page webcam widget therefore only gets its cut-out at generate time.
> 10. **O6** presets as in §9: TripoSG 25/50 steps; Hunyuan3D-2.1 draft 30 steps + octree 384 + FlashVDM, fine 50 + octree 512; TRELLIS.2 `512` / `1024_cascade`. FlashVDM is toggled with `pipe.vae.enable_flashvdm_decoder(...)` rather than `pipe.enable_flashvdm()`, so no VAE is ever swapped or downloaded. **Hunyuan3D-2mv turbo/fast weights were not added** (extra download, separate pipeline); the multi-view draft is just 25 steps + octree 256. "用精細模式重做這個種子" exists in the single-image tab and the gallery; it reuses the entry's `cutout*.png`, creates a new entry in the same group with `refined_from`.
> 11. **Measurement**: `meta.json` gets `metrics` (model, preset, seconds per stage: load / generate / simplify / repair / export / report / render, total incl. preprocessing, `vram_peak_gb` = `torch.cuda.max_memory_allocated` for in-process models and reported by the TRELLIS worker, FlashVDM actually used, raw/model/final faces, watertight before/after, repair steps), plus `prep`, `repair`, `result.print`, `stl_reports` per size. Text-to-image time is not recorded. 1–5 star rating in the gallery detail (`.input` event so programmatic updates do not write), averages per model × preset in the gallery header. The fixed ~10-photo regression set needs the user's own photos and was not created.
> 12. **Testing**: 23 tests in `tests/test_fake.py` (11 new for this round). Fake meshes now carry defects (TripoSG: floater + 30 duplicate faces; Hunyuan3D-2.1: open top) so the repair path is visible in the UI. New fake switches: `IMG3D_FAKE_SECS`, `IMG3D_FAKE_NO_BIREFNET`, `IMG3D_FAKE_BIREFNET_FAIL`, `IMG3D_FAKE_NO_ESRGAN`, `IMG3D_FAKE_REAL_STOPPER`.

> **Implementation notes (2026-11-17, features 1–3 implemented).** The spec below is kept as written. Where the code deliberately differs, the reason is listed here. Nothing has run on a GPU yet; §8 is still the first-run checklist (README "第一次上顯卡要確認的事" has the user-facing version).
>
> 1. **Two stamps for venv B**: `$VENV2/.installed-v1` (transformers/diffusers, enough for Z-Image) and `$VENV2/.installed-trellis` (flash-attn/xformers + CuMesh + FlexGEMM + nvdiffrast + o-voxel). A failed CUDA build must not take text-to-3D down with it. The chosen attention backend is written to `$VENV2/attn_backend` and read by the worker.
> 2. **TRELLIS.2 checks DINOv3 access before compiling** (downloads `pipeline.json`, reads `image_cond_model.args.model_name`, probes `config.json`). No token or no access → skipped (exit 10), so nobody waits 30–60 min for a build that cannot be used.
> 3. **Each optional setup part runs in its own `set -e` subshell** (`optional` in `setup.sh`); failures and skips are summarised at the end and in `setup-result.txt`. Each part also checks free disk first (`need_gb`).
> 4. **The background-remover stub replaces whatever class `pipeline.json` names**, not a hard-coded `BiRefNet`.
> 5. **Arbiter lock covers the whole generation** and all GPU events share `concurrency_id="gpu"`. `default_concurrency_limit=1` is per event listener in Gradio 5, so without this two tabs could use the GPU at once (§2.7 assumed the queue serialised everything).
> 6. **RMBG-1.4 is lazy too** (stays on the GPU once loaded), so start-up loads nothing.
> 7. **Compare-all output = one `Model3D` + a radio** to switch between results, instead of `gr.Tabs` with three viewers: one WebGL viewer instead of three. Also: yielding `gr.update()` to a `Model3D` from a generator crashes the Gradio 5.50 front end (`t.path` undefined), so the generator always yields a value.
> 8. **File names carry the id**: `<id>.glb`, `<id>-80mm.stl` (§4.2 asks for meaningful download names; §4.1 said `model.glb`/`print-80mm.stl`). `meta.json` `files` records the real names; nothing assumes fixed names.
> 9. **Migration infers the model** (old single = TripoSG, old multi = Hunyuan3D-2mv; each mode had exactly one model) instead of `"unknown"`. Migrated ids get the suffix `-000`; their `created` is converted from the pod's UTC clock to Taipei time.
> 10. **Gallery selection**: Gradio 5.50 drops `selected_index=None` from updates, and re-tapping the highlighted thumbnail fires no `select`. So the detail panel always shows the highlighted thumbnail (refresh/filter/delete re-resolve it with the front end's clamp rule) instead of being hidden. The text-to-3D candidate gallery uses the same rule.
> 11. **Z-Image download patterns come from `model_index.json`** (its component folders), not a fixed list. TRELLIS.2 sub-models that live in another repo are pre-fetched into the HF cache, exactly where the loader looks.
> 12. **Worker error text shows only the current process's log lines** (log is appended across restarts).
> 13. **Fake mode details**: the fake cut-out produces a real alpha (near-white = background, else an ellipse) so the RGBA checks run; the fake "remesh off" mesh drops the whole top face (one missing triangle is refilled by `trimesh.repair.fill_holes`, which would hide the "封閉：否" branch); extra switches `IMG3D_FAKE_OOM=1` and `IMG3D_FAKE_NO_T2I=1`.
> 14. **Caches on the volume**: `start.sh` links `~/.flex_gemm` to `/workspace/cache/flex_gemm` and sets `TRITON_CACHE_DIR`.

## 0. How to read this spec

**Evidence labels.** Every non-obvious claim carries one of:

- **[SRC]** read directly in source at the pinned commit (file path given). Nothing was executed.
- **[WEB]** from web search / Docker Hub / PyPI on 2026-11-17 (link in section 10).
- **[UNVERIFIED]** my best knowledge or inference; could not be checked here. `huggingface.co` and `runpod.io` are blocked from the research container, so **no Hugging Face model card, file listing or `config.yaml`/`pipeline.json` was read first-hand**. Treat every weight size, gating status and HF-hosted config value as [UNVERIFIED] unless marked otherwise.

**Nothing in this project has run on a real GPU yet** (README "狀態"). Step 0 of the implementation order is therefore a smoke test of the *existing* two models; do not stack three new models on an untested base.

**Pinned sources read**

| Repo | Commit | Date |
|---|---|---|
| microsoft/TRELLIS.2 | `75fbf0183001ed9876c8dbb35de6b68552ee08bd` | 2026-06-05 |
| Tencent-Hunyuan/Hunyuan3D-2.1 | `82920d643c0dc2f7bfd7255f45f62d386edfe60c` | 2025-10-17 |
| Tencent-Hunyuan/Hunyuan3D-2 | `f8db63096c8282cb27354314d896feba5ba6ff8a` | 2025-10-28 (already pinned in `setup.sh`) |
| VAST-AI-Research/TripoSG | `fc5c40990181e2a756c4e0b1c2f4d6b5202faf8c` | already pinned |
| JeffreyXiang/CuMesh | `12289e1062f0603f2f0d0771b02e1395d247f26f` | 2026-05-09 |
| JeffreyXiang/FlexGEMM | `6dd94a859c26ee8246888502eada3dd8ad85532e` | 2026-04-22 |
| huggingface/diffusers | `865e42151a86e911fd141b4e1504f87272c60ea8` (main) and tag `v0.36.0` | 2026-11-17 / 2025-12-08 |

**The ecosystem has moved a lot since these repos were written** [WEB, PyPI]: transformers is at 5.23.0, diffusers 0.43.0, gradio 6.32.0, torch 2.15.0. TRELLIS.2's `setup.sh` installs `transformers` **unpinned**, so following upstream instructions literally now pulls transformers 5.x against code written for 4.56–4.57. Every new package must be pinned (section 2.4).

---

## 1. Key decisions (summary)

| # | Decision | Why |
|---|---|---|
| D1 | **Hunyuan3D-2.1 runs in-process in the existing main venv**, loaded lazily like Hunyuan3D-2mv. | Its inference imports are compatible with the current pins (diffusers 0.33.1, transformers 4.51.3); only `timm` is missing. No CUDA extension to compile. |
| D2 | **TRELLIS.2 runs in a second venv as a persistent worker subprocess** (JSON lines over stdin/stdout). | It needs `transformers>=4.56` (`DINOv3ViTModel`), four compiled CUDA extensions and flash-attn. Putting those in the main venv risks breaking TripoSG, which has never been tested on newer diffusers/transformers. |
| D3 | **Text-to-image = Z-Image-Turbo, in the same second venv, as its own worker process.** | Apache-2.0, 8-step, understands Chinese prompts natively, needs diffusers ≥ 0.36 (conflicts with main venv's 0.33.1). |
| D4 | **Use the RunPod PyTorch 2.6.0 image**; both venvs use `--system-site-packages` and share the image's torch. | torch 2.6.0 is what TRELLIS.2 upstream tests with, is newer than Hunyuan 2.1's tested 2.5.1, and avoids a second 2.5 GB torch download. |
| D5 | **TRELLIS.2 is used shape-only**: load 5 of 8 sub-models, skip texture models and skip its background remover. | Halves weights/RAM, avoids the gated non-commercial RMBG-2.0, and texture is useless for single-colour printing. |
| D6 | **One GPU tenant at a time**: a small arbiter in `app.py` moves in-process pipelines to CPU and keeps at most one worker process alive. | 24 GB card; TRELLIS.2 alone states a 24 GB minimum. |
| D7 | **Gallery = one folder per generation with `meta.json`**; old flat files are migrated lazily. | Simple, survives restarts, `fetch.ps1`'s `scp -r` already copies subfolders. |
| D8 | **TRELLIS.2 is optional at install time.** If the user has no approved HF token for DINOv3, setup skips it and the UI hides it. | DINOv3 is gated and there is no licence-clean ungated substitute. |

---

## 2. Feature 1 — more single-image shape models

### 2.1 Hunyuan3D-2.1 shape (hy3dshape, 3.3 B)

#### API [SRC `hy3dshape/hy3dshape/pipelines.py`]

Package directory is `Hunyuan3D-2.1/hy3dshape/` and the import name is `hy3dshape` (the existing 2mv code uses `hy3dgen`; the two names do not collide, both can be on `sys.path`).

```python
sys.path.insert(0, os.path.join(HUNYUAN21_DIR, "hy3dshape"))   # HUNYUAN21_DIR=/workspace/Hunyuan3D-2.1
from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
from hy3dshape import FloaterRemover, DegenerateFaceRemover, FaceReducer

pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
    "tencent/Hunyuan3D-2.1",
    subfolder="hunyuan3d-dit-v2-1",   # default
    variant="fp16",                   # default
    use_safetensors=False,            # default -> loads model.fp16.ckpt via torch.load(weights_only=True)
    device="cuda", dtype=torch.float16,   # defaults
)
mesh = pipe(
    image=rgba_pil,                  # str path | PIL.Image | list | dict | Tensor
    num_inference_steps=50,          # default 50; upstream Gradio demo uses 30
    guidance_scale=5.0,              # default 5.0
    octree_resolution=384,           # default 384; demo offers 256/384/512
    num_chunks=8000,                 # default 8000
    generator=torch.manual_seed(seed),
    output_type="trimesh",           # default
)[0]                                 # -> trimesh.Trimesh
```

- `from_pretrained` is a classmethod on `Hunyuan3DDiTPipeline`; signature `(model_path, device='cuda', dtype=torch.float16, use_safetensors=False, variant='fp16', subfolder='hunyuan3d-dit-v2-1', **kwargs)`.
- Return type: list of `trimesh.Trimesh` (via `export_to_trimesh`, which also flips face winding). An element can be `None` if surface extraction failed — check for it.
- Weight lookup [SRC `utils/utils.py::smart_load_model`]: looks in `$HY3DGEN_MODELS/<model_path>/<subfolder>/` for `config.yaml` + `model.fp16.ckpt`; if the folder is missing it calls `snapshot_download(allow_patterns=[f"{subfolder}/*"])`. `app.py` already sets `HY3DGEN_MODELS=$WEIGHTS/hy3dgen`, so the same variable serves both Hunyuan versions.
- The checkpoint contains `model`, `vae` and optionally `conditioner` state dicts [SRC `from_single_file`], so the separate `hunyuan3d-vae-v2-1` folder is **not** needed.
- Image handling [SRC `preprocessors.py::ImageProcessorV2`]: a PIL image is converted to RGBA, the alpha bbox is recentred with `border_ratio=0.15`, composited on **white**, resized to the config size. So pass the RGBA from our existing `cutout()`; do not use `hy3dshape.rembg.BackgroundRemover` (needs the `rembg` + `onnxruntime` packages).
- `pipe.to("cpu")` / `pipe.to("cuda")` exist and move vae/model/conditioner [SRC]. `pipe.enable_model_cpu_offload()` also exists (needs `accelerate`).
- Post-processing classes have the same names and behaviour as in `hy3dgen` (`FaceReducer()(mesh, max_facenum=N)`, default 40000) [SRC `postprocessors.py`].
- `pipe.enable_flashvdm(mc_algo='mc')` is available for faster decoding; for 2.1 it does not swap the VAE (the turbo-VAE map only lists 2.0/2mv/2mini) and just calls `vae.enable_flashvdm_decoder` [SRC]. Leave off initially; see section 9.

#### Axis and scale

Same family and same VAE bounds as 2mv (`box_v=1.01`, i.e. roughly [-1.01, 1.01]³) [SRC]. The existing app already treats 2mv output as Y-up and that assumption carries over. **[UNVERIFIED on a real run]** — the first GPU session must confirm "up" is correct in the STL for both Hunyuan models.

#### Dependencies

Imports reached on the inference path [SRC, traced through `hy3dshape/__init__.py`, `models/`, `utils/`]: `torch`, `torchvision`, `diffusers` (only `utils.torch_utils.randn_tensor`, `utils.import_utils`, `models.attention.FeedForward`, scheduler/config mixins), `transformers` (`Dinov2Model`, `CLIPVisionModelWithProjection`, `AutoModel`), `einops`, `numpy`, `cv2`, `PIL`, `yaml`, `omegaconf`, `trimesh`, `pymeshlab`, `skimage`, `tqdm`, **`timm`** (`models/denoisers/moe_layers.py`).

- All but `timm` are already in the main venv. Add `timm` and `accelerate` (pinned, see 2.4).
- **Not** needed for inference: `pytorch_lightning`, `torchdiffeq`, `torch_cluster`, `rembg`, `onnxruntime`, `cupy`, `bpy`, `open3d`, `xatlas`, `pygltflib`, `deepspeed`, the `hy3dpaint` rasteriser. Do **not** `pip install -r requirements.txt` — it pins `transformers==4.46.0`, `diffusers==0.30.0`, `numpy==1.24.4`, `gradio==5.33.0`, `bpy==4.0` and would wreck the main venv.
- Caveat [UNVERIFIED]: the HF `config.yaml` names classes by dotted path (`target:`). If it references `hy3dshape.models.diffusion.flow_matching_sit...` it would pull in `pytorch_lightning`. The training config in the repo does, but `from_single_file` only instantiates `model`, `vae`, `conditioner`, `image_processor`, `scheduler`, which I expect to be `hunyuandit.HunYuanDiTPlain`, `ShapeVAE`, `conditioner.SingleImageEncoder`, `preprocessors.ImageProcessorV2`, `schedulers.FlowMatchEulerDiscreteScheduler`. If the first load fails with `No module named pytorch_lightning`, add `pytorch-lightning==1.9.5` and `torchdiffeq`.
- Upstream tested on Python 3.10 + torch 2.5.1+cu124 [SRC README]. Only stock `F.scaled_dot_product_attention` is used; torch 2.6 should be fine [UNVERIFIED].

#### Weights

| Item | Value | Label |
|---|---|---|
| Repo / subfolder | `tencent/Hunyuan3D-2.1` / `hunyuan3d-dit-v2-1` | [SRC] |
| Files needed | `config.yaml`, `model.fp16.ckpt` | [SRC] |
| Size | about 7–8 GB (3.3 B params × 2 bytes + VAE + image encoder) | [UNVERIFIED] estimate |
| Gated | No (2mv from the same org is ungated; 2.1 downloads without a token in upstream code) | [UNVERIFIED] |
| Image encoder | DINOv2-Large, 518 px [SRC training config]. Either baked into the ckpt or fetched from `facebook/dinov2-large` (ungated, Apache-2.0) on first load | [UNVERIFIED] which |

Download in `setup.sh`:

```python
snapshot_download(repo_id="tencent/Hunyuan3D-2.1", allow_patterns=["hunyuan3d-dit-v2-1/*"],
                  local_dir=f"{WEIGHTS}/hy3dgen/tencent/Hunyuan3D-2.1")
```

Do not download the whole repo — `hunyuan3d-paintpbr-v2-1` is large and unused.

#### VRAM

Upstream README: **10 GB for shape generation** [SRC]. Fits beside nothing else being required; see arbiter in 2.5.

### 2.2 TRELLIS.2 (4 B, MIT)

#### API [SRC `trellis2/pipelines/trellis2_image_to_3d.py`, `base.py`]

```python
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"   # upstream sets this "to save GPU memory"
os.environ.setdefault("ATTN_BACKEND", "flash_attn")                   # or "xformers"; read at import time
from trellis2.pipelines import Trellis2ImageTo3DPipeline

pipe = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")   # or a local dir containing pipeline.json
pipe.cuda()
meshes = pipe.run(
    image,                       # PIL.Image
    num_samples=1, seed=42,
    sparse_structure_sampler_params={}, shape_slat_sampler_params={}, tex_slat_sampler_params={},
    preprocess_image=True, return_latent=False,
    pipeline_type=None,          # '512' | '1024' | '1024_cascade' (default) | '1536_cascade'
    max_num_tokens=49152,
)                                # -> List[MeshWithVoxel]
```

- `MeshWithVoxel`: `.vertices` float32 tensor (N,3), `.faces` int32 tensor (M,3), plus voxel attribute fields for texture [SRC `representations/mesh/base.py`].
- `low_vram` defaults to **True** (from `pipeline.json`, fallback True). In that mode `pipe.cuda()` only records the device; each sub-model is moved to GPU just for its stage and back to CPU afterwards [SRC]. Between calls the pipeline holds essentially no VRAM.
- Sampler overrides are dicts with keys `steps`, `guidance_strength`, `guidance_rescale`, `rescale_t`. Upstream demo defaults [SRC `app.py`]: sparse structure 12 steps / 7.5 / 0.7 / 5.0; shape 12 steps / 7.5 / 0.5 / 3.0. Demo seed default 0, resolution default "1024" (= `1024_cascade`).
- Upstream timings on an H100 [SRC README]: shape stage about 2 s at 512³, 10 s at 1024³, 35 s at 1536³. Expect a multiple of that on a 4090 and more in `low_vram` mode because of model shuffling [UNVERIFIED].

#### Shape-only use (recommended)

`run()` always samples and decodes texture. For printing, call the public stage methods directly. This mirrors `run()` line by line minus the texture calls [SRC]:

```python
class Trellis2ShapeOnly(Trellis2ImageTo3DPipeline):
    # base Pipeline.from_pretrained skips any model whose key is not in this list
    model_names_to_load = [
        "sparse_structure_flow_model", "sparse_structure_decoder",
        "shape_slat_flow_model_512", "shape_slat_flow_model_1024", "shape_slat_decoder",
    ]

@torch.no_grad()
def run_shape(pipe, rgba, seed, pipeline_type="1024_cascade", ss_params=None, shape_params=None,
              max_num_tokens=49152):
    ss_params, shape_params = ss_params or {}, shape_params or {}
    image = pipe.preprocess_image(rgba)          # uses alpha, crops to bbox, premultiplies on black
    torch.manual_seed(seed)
    cond_512 = pipe.get_cond([image], 512)
    cond_1024 = pipe.get_cond([image], 1024) if pipeline_type != "512" else None
    ss_res = {"512": 32, "1024": 64, "1024_cascade": 32, "1536_cascade": 32}[pipeline_type]
    coords = pipe.sample_sparse_structure(cond_512, ss_res, 1, ss_params)
    m = pipe.models
    if pipeline_type == "512":
        slat, res = pipe.sample_shape_slat(cond_512, m["shape_slat_flow_model_512"], coords, shape_params), 512
    elif pipeline_type == "1024":
        slat, res = pipe.sample_shape_slat(cond_1024, m["shape_slat_flow_model_1024"], coords, shape_params), 1024
    else:
        target = 1024 if pipeline_type == "1024_cascade" else 1536
        slat, res = pipe.sample_shape_slat_cascade(
            cond_512, cond_1024, m["shape_slat_flow_model_512"], m["shape_slat_flow_model_1024"],
            512, target, coords, shape_params, max_num_tokens)
    torch.cuda.empty_cache()
    meshes, _subs = pipe.decode_shape_slat(slat, res)   # (List[Mesh], subs)
    mesh = meshes[0]
    mesh.fill_holes()                                   # cumesh, same call run() makes
    return mesh, res
```

Notes:

- `from_pretrained` on the subclass works because the base classmethod checks `cls.model_names_to_load` and the subclass classmethod only reads sampler/normalisation args that are present in `pipeline.json` regardless [SRC].
- In cascade modes the pipeline may silently lower the final resolution to stay under `max_num_tokens` (it prints a message) — report the returned `res` in the UI info text.
- **Background remover bypass.** `from_pretrained` unconditionally constructs `getattr(rembg, args['rembg_model']['name'])(**args)`. The HF `pipeline.json` reportedly names `BiRefNet` with `model_name: briaai/RMBG-2.0` [WEB]; that repo is gated and CC BY-NC [WEB]. We never need it because the main app already supplies an RGBA cut-out and `preprocess_image` uses the alpha channel when it is not all 255 [SRC]. Before calling `from_pretrained`, replace the class:

  ```python
  from trellis2.pipelines import rembg as _rembg
  class _NoRembg:
      def __init__(self, *a, **k): pass
      def to(self, *a, **k): pass
      def cuda(self): pass
      def cpu(self): pass
      def __call__(self, im): raise RuntimeError("worker expects an RGBA image with real alpha")
  _rembg.BiRefNet = _NoRembg
  ```

  This also removes the need for `kornia`/`timm`/`trust_remote_code`. The worker must reject inputs whose alpha is all 255 with a clear error (main app guarantees this via `cutout()`; in `cutout()` the `has_real_alpha` shortcut already returns real alpha).
- `preprocess_image` requires at least one pixel with alpha > 204; otherwise `np.min` on an empty array raises. Catch and return a readable error.

#### Converting to a trimesh, axis and scale [SRC `o-voxel/o_voxel/postprocess.py::to_glb`, `models/sc_vaes/fdg_vae.py`]

- Native frame is **Z-up**, inside the unit cube **[-0.5, 0.5]³** (`aabb=[[-0.5]*3,[0.5]*3]`).
- Upstream's own GLB export converts with `y, z = z, -y`. Do the same so the result matches the rest of the app (Y-up), and let `to_printable()` rotate it back to Z-up as for the other models (the two rotations cancel exactly; both are proper rotations, no winding flip):

  ```python
  v = mesh.vertices.detach().cpu().numpy().astype(np.float32)
  f = mesh.faces.detach().cpu().numpy().astype(np.int64)
  v = np.stack([v[:, 0], v[:, 2], -v[:, 1]], axis=1)      # Z-up -> Y-up, same as o_voxel to_glb
  tm = trimesh.Trimesh(v, f, process=False)
  ```

- Scale differs between models (TRELLIS.2 unit cube, Hunyuan/TripoSG about ±1). Irrelevant: STL is rescaled to `longest_mm`, and the GLB viewer auto-frames.
- Which horizontal direction is "front" is [UNVERIFIED] for every model and does not matter for printing.

#### Print-readiness — important difference from the other models

TRELLIS.2's O-Voxel representation deliberately produces **open surfaces, non-manifold geometry and internal enclosed structures** [SRC README "Arbitrary Topology Handling"]. That is a feature for rendering and a defect for slicing. Raw output can also contain millions of faces at 1024³ (upstream calls `mesh.simplify(16777216)` just to stay under a renderer limit).

Required post-processing in the worker, using CuMesh on GPU exactly as upstream's `to_glb(remesh=True)` branch does [SRC]:

```python
import cumesh
V, F = mesh.vertices.cuda(), mesh.faces.cuda()          # float32, int32
cm = cumesh.CuMesh(); cm.init(V, F); cm.fill_holes(max_hole_perimeter=3e-2); V, F = cm.read()
if remesh:                                               # default True for printing
    bvh = cumesh.cuBVH(V, F)
    center = torch.zeros(3, device="cuda"); scale = 1.0; band = 1
    V, F = cumesh.remeshing.remesh_narrow_band_dc(
        V, F, center=center, scale=(res + 3 * band) / res * scale,
        resolution=res, band=band, project_back=0, bvh=bvh)
    cm.init(V, F)
if target_faces > 0:
    cm.simplify(int(target_faces))                       # argument is target number of FACES
V, F = cm.read()
```

- `remesh_narrow_band_dc` rebuilds the surface by dual contouring a narrow band around the original, which closes thin open sheets into a shell. Signature: `(vertices, faces, center, scale, resolution, band=1, project_back=0, verbose=False, bvh=None)`; requires float32 vertices and int32 faces [SRC `CuMesh/cumesh/remeshing.py`].
- `CuMesh.simplify(target_num_faces, verbose=False, options={})` [SRC `cumesh/cumesh.py`].
- Whether the remeshed result passes `trimesh.is_watertight` is [UNVERIFIED]; keep the existing "封閉：是/否" line and the existing `fill_holes` fallback in `to_printable`.
- Expose a checkbox "TRELLIS.2 重建外殼（列印建議開）" default on, so the user can compare raw vs remeshed.

#### Dependencies [SRC `setup.sh`, import graph]

Required for shape-only inference:

| Package | Why | Notes |
|---|---|---|
| `transformers >= 4.56` | `from transformers import DINOv3ViTModel` in `modules/image_feature_extractor.py`, imported by the pipeline module | Main venv has 4.51.3 → **hard conflict**. The extractor reaches into `model.embeddings`, `model.rope_embeddings`, `model.layer`; pin to the 4.57 line, not 5.x |
| `flash-attn` (or `xformers`) | Sparse attention only supports `xformers`, `flash_attn`, `flash_attn_3` (no SDPA fallback) [SRC `modules/sparse/attention/full_attn.py`] | Upstream pins `flash-attn==2.7.3`. PyPI ships **sdist only** [WEB] → long compile unless a prebuilt wheel is used |
| `flex_gemm` (FlexGEMM) | Default sparse-conv backend (`SPARSE_CONV_BACKEND=flex_gemm`); also `grid_sample_3d` imported by `representations/mesh/base.py` and `o_voxel.postprocess` | CUDA extension, needs `triton>=3.2.0` (torch 2.6.0 ships triton 3.2.0). Triton kernels autotune on first use; cache in `~/.flex_gemm/autotune_cache.json` (lost on pod stop — set `HOME` or symlink to `/workspace` if first-run latency is annoying) |
| `cumesh` (CuMesh) | `representations/mesh/base.py` imports it at module level; `fill_holes`, simplify, remesh | CUDA extension with submodule `third_party/cubvh` → clone `--recursive`. Requires torch ≥ 2.4 and "CUDA Toolkit ≥ 12.4" [SRC README]. **The `cumesh` on PyPI (0.1.0) is a different package — install from git** |
| `o_voxel` (in-repo `o-voxel/`) | `models/sc_vaes/fdg_vae.py` imports `o_voxel.convert.flexible_dual_grid_to_mesh` | CUDA extension; needs the Eigen submodule (`o-voxel/third_party/eigen`, hosted on gitlab.com) → clone TRELLIS.2 `--recursive`. Its `pyproject.toml` lists cumesh and flex_gemm as git dependencies → install with `--no-deps` after those two |
| `nvdiffrast` | **Only because** `o_voxel/__init__.py` imports `postprocess`, which does `import nvdiffrast.torch as dr` at module level | Either install it (upstream: `git clone -b v0.4.0 https://github.com/NVlabs/nvdiffrast` then `pip install --no-build-isolation`), or avoid it with a 10-line stub module named `nvdiffrast` placed on the worker's `sys.path`. Recommend installing the real one first (less cleverness); fall back to the stub if it fails to build. Licence note in 2.6 |
| `easydict`, `plyfile`, `zstandard`, `tqdm`, `trimesh`, `opencv-python-headless`, `safetensors`, `huggingface_hub`, `pillow`, `numpy`, `torchvision` | plain imports | |

Not needed for shape-only: `nvdiffrec` (PBR renderer only), `utils3d` (render utils only — the PyPI `utils3d` is not the pinned git commit, skip it), `kornia`/`timm` (only for BiRefNet remote code), `gradio==6.0.1` (their demo), `imageio`, `tensorboard`, `pandas`, `lpips`, `pillow-simd`, `spconv`, `torchsparse`.

Upstream environment [SRC]: Linux only, Python 3.10, torch 2.6.0 + cu124, CUDA toolkit 12.4 recommended for compiling, "at least 24 GB" GPU, verified only on A100/H100.

#### Weights and gating

| Item | Value | Label |
|---|---|---|
| Main repo | `microsoft/TRELLIS.2-4B`; `pipeline.json` at root lists sub-models as `ckpts/<name>` (each a `.json` + `.safetensors` pair) | [SRC loader] |
| Cross-repo reference | Some entries may point at another repo (for example the sparse-structure decoder from `microsoft/TRELLIS-image-large`); the loader falls back to `models.from_pretrained(v)` which downloads from the Hub into `HF_HOME` | [UNVERIFIED] which entries |
| Sizes | Flow models are named "1_3B" in the training configs; expect roughly 2.5–5 GB each. Shape-only set ≈ 3 flow models + 2 decoders, order of 10–15 GB; full repo larger | [UNVERIFIED] |
| Gated | Main repo: MIT, believed ungated | [UNVERIFIED] |
| Image encoder | `facebook/dinov3-vitl16-pretrain-lvd1689m`, loaded with `DINOv3ViTModel.from_pretrained` | name [SRC configs]; that it is what the released `pipeline.json` uses [WEB] |
| DINOv3 gating | **Gated.** The user must open the model page while logged in to Hugging Face, accept the DINOv3 License and share contact details; approval may not be instant | [WEB]; exact approval latency [UNVERIFIED] |
| Background remover | `briaai/RMBG-2.0` — gated, CC BY-NC 4.0. **Bypassed** by the stub above | [WEB] |

**Recommended download approach:** `snapshot_download("microsoft/TRELLIS.2-4B", local_dir=f"{WEIGHTS}/TRELLIS.2-4B", allow_patterns=[...])` then `from_pretrained(local_dir)`. Because exact file names are unverified, the first implementation should download `pipeline.json` first, read `args.models`, and build `allow_patterns` from the five needed keys (`f"{v}.json"`, `f"{v}.safetensors"` for values that are relative paths). Print the resolved list so the first real run documents it.

**What the user must do for DINOv3** (write this into README in Chinese):

1. Create/log in to a Hugging Face account, open `facebook/dinov3-vitl16-pretrain-lvd1689m`, accept the licence, wait for access.
2. Create a read token (Settings → Access Tokens).
3. Pass it once: `start.ps1 -Ssh "..." -HfToken hf_xxx`. `start.ps1` writes it to `/workspace/img-to-3d/hf_token.txt` (chmod 600) over SSH; `setup.sh`/`start.sh` export `HF_TOKEN` from that file. **The token must never be written into the Nextcloud folder** (same rule as the other keys in `CLAUDE.md`). Suggest keeping it in `%USERPROFILE%\.img-to-3d\hf_token.txt` and having `start.ps1` read it from there by default.

**Ungated fallback:** none that I can recommend. TRELLIS.2 was trained on DINOv3 features, so the encoder cannot be swapped for DINOv2. Community re-uploads of DINOv3 exist, and some TRELLIS.2 repackages bundle it, but the ones that surfaced keep the gate on purpose, and using an ungated copy to skip Meta's acceptance step is a licence question I would not decide for the user [WEB]. Consequence (D8): if no token or access is present, `setup.sh` prints a notice, skips the TRELLIS.2 venv/weights, and `app.py` omits TRELLIS.2 from the model list. Hunyuan3D-2.1 needs no gated asset and is the guaranteed part of feature 1.

#### VRAM / RAM

- Upstream: "at least 24 GB", verified on A100/H100 only [SRC]. One third-party page claims 40 GB for 1024³ without a source [WEB]. No measured figure for shape-only on a 24 GB card was found. **This is the top technical risk.**
- Mitigations already in the design: `low_vram=True`, texture models not loaded, `expandable_segments`, nothing else on the GPU (arbiter), default `1024_cascade`, UI offers `512` as the safe mode. If `1024_cascade` OOMs on 24 GB, lower `max_num_tokens` (the cascade then reduces resolution in 128-voxel steps) before giving up.
- System RAM: in `low_vram` mode all sub-models sit in CPU RAM between stages. Budget 16–24 GB for this worker [UNVERIFIED]. Check the pod's RAM when choosing it (aim for ≥ 48 GB total).

### 2.3 Architecture: main process + workers

```
app.py  (venv A: /workspace/img3d-venv, gradio 5.50.0)
 ├─ in-process: TripoSG, RMBG-1.4, Hunyuan3D-2mv, Hunyuan3D-2.1   (lazy load, moved CPU<->GPU by arbiter)
 ├─ worker "trellis":  /workspace/img3d-venv2/bin/python  pod/worker_trellis.py
 └─ worker "t2i":      /workspace/img3d-venv2/bin/python  pod/worker_t2i.py
```

Why not one venv: the TRELLIS.2 / Z-Image stack needs transformers ≥ 4.56 and diffusers ≥ 0.36, whereas TripoSG is pinned at diffusers 0.33.1 / transformers 4.51.3 because it uses diffusers internals (README). Nobody has verified TripoSG on the newer pair, and there is no GPU here to try. A second venv costs a few GB of disk and removes that coupling. (If a later GPU session shows TripoSG and both Hunyuans work on transformers 4.57.6 + diffusers 0.36.0, collapsing to one venv is a valid simplification — but keep the worker processes, because process isolation is also what makes VRAM release reliable.)

Why not a venv per model: TRELLIS.2 and Z-Image have no known conflict with each other, and they are never loaded at the same time.

#### Worker protocol (JSON lines)

- Parent starts the worker with `subprocess.Popen([py, script], stdin=PIPE, stdout=PIPE, stderr=<append to /workspace/img-to-3d/worker-<name>.log>, text=True, bufsize=1, env=...)`.
- **Protect the protocol channel.** TRELLIS.2 prints to stdout at import (`[SPARSE] Conv backend...`, `[ATTENTION] Using backend...`) and tqdm/Triton may too. First lines of every worker:

  ```python
  import os, sys, json
  _proto = os.fdopen(os.dup(1), "w", buffering=1)   # private copy of the real stdout
  os.dup2(2, 1)                                     # everything else that writes to fd 1 goes to stderr/log
  sys.stdout = sys.stderr
  def send(obj): _proto.write(json.dumps(obj, ensure_ascii=False) + "\n"); _proto.flush()
  ```

- Requests (one JSON object per line), all carry `id`:
  - `{"id":1,"cmd":"load"}` → `{"id":1,"ok":true,"load_secs":..}`
  - `{"id":2,"cmd":"run", ...params, "out": "/workspace/img-to-3d/outputs/<gen>/raw.ply"}` → zero or more `{"id":2,"progress":0.4,"desc":"..."}` then `{"id":2,"ok":true, ...result}` or `{"id":2,"ok":false,"error":"...","oom":true|false}`
  - `{"id":3,"cmd":"ping"}`, `{"id":4,"cmd":"shutdown"}`
- Meshes and images cross the boundary as **files** (worker writes binary PLY/PNG to the path given; parent loads with `trimesh.load(path, process=False)` / PIL). No large payloads on the pipe.
- TRELLIS `run` params: `image` (path to RGBA PNG), `seed`, `pipeline_type`, `ss_steps`, `ss_guidance`, `shape_steps`, `shape_guidance`, `remesh` (bool), `target_faces`, `out`. Result: `res`, `n_faces_raw`, `n_faces`, `secs`.
- t2i `run` params: `prompt` (final prompt string), `seed`, `n` (number of images), `width`, `height`, `steps`, `out_dir`. Result: `files` (list of PNG paths).
- Parent side: a small `Worker` class with `start()`, `call(cmd, on_progress=None, timeout=...)`, `alive()`, `stop()` (send `shutdown`, wait 10 s, then `kill`). A reader thread pushes lines into a `queue.Queue`; non-JSON lines are ignored and logged. If the process dies mid-call, raise `gr.Error` with the last 20 lines of the worker log.
- Catch `torch.cuda.OutOfMemoryError` in workers, call `torch.cuda.empty_cache()`, answer with `oom:true`; parent turns it into a Chinese message suggesting 512 mode.
- Each worker accepts `--fake` (section 6) and must import torch and model code **lazily inside `load`**, so `--fake` runs under plain system Python with only `numpy`, `trimesh`, `Pillow`.

### 2.4 Install plan (`setup.sh` additions)

Keep the existing stamp-file style so re-runs skip finished parts. New stamps: `$VENV/.installed-hy21`, `$VENV2/.installed-v1`, `$WEIGHTS/.done-hy21`, `$WEIGHTS/.done-trellis2`, `$WEIGHTS/.done-t2i`.

**Main venv (A), additions only** — respect the existing `constraints.txt`:

```bash
git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git /workspace/Hunyuan3D-2.1
git -C /workspace/Hunyuan3D-2.1 checkout -q 82920d643c0dc2f7bfd7255f45f62d386edfe60c
pip install -q -c "$APP/constraints.txt" "timm==1.0.15" "accelerate==1.6.0"
```

`timm`/`accelerate` versions are [UNVERIFIED] suggestions contemporary with the other pins (April 2025); any release that installs without pulling a newer torch/transformers is acceptable. Verify with `python -c "import timm, accelerate"`.

**Second venv (B)** at `/workspace/img3d-venv2`:

```bash
python3 -m venv --system-site-packages "$VENV2"; source "$VENV2/bin/activate"
python -m pip install -q --upgrade pip wheel setuptools ninja
python - > "$APP/constraints2.txt" <<'PY'      # lock the image's torch here too
import torch, torchvision
print(f"torch=={torch.__version__}"); print(f"torchvision=={torchvision.__version__}")
PY
pip install -q -c "$APP/constraints2.txt" \
  "numpy<2" "transformers==4.57.6" "diffusers==0.36.0" "accelerate>=1.6,<2" "huggingface_hub>=0.34,<1.0" \
  safetensors sentencepiece protobuf easydict plyfile zstandard tqdm trimesh opencv-python-headless pillow

git clone --recursive https://github.com/microsoft/TRELLIS.2.git /workspace/TRELLIS.2
git -C /workspace/TRELLIS.2 checkout -q 75fbf0183001ed9876c8dbb35de6b68552ee08bd
git -C /workspace/TRELLIS.2 submodule update --init --recursive      # Eigen (gitlab.com)

export TORCH_CUDA_ARCH_LIST="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)"
# flash-attn: prebuilt wheel if one matches, else compile (slow)
#   wheel name pattern on github.com/Dao-AILab/flash-attention/releases (v2.7.4.post1):
#   flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp3XX-cp3XX-linux_x86_64.whl
pip install -q "<wheel url for this python>" \
  || MAX_JOBS=$(nproc) pip install -q --no-build-isolation -c "$APP/constraints2.txt" "flash-attn==2.7.4.post1"

git clone --recursive https://github.com/JeffreyXiang/CuMesh.git   /workspace/ext/CuMesh    && git -C /workspace/ext/CuMesh   checkout -q 12289e1062f0603f2f0d0771b02e1395d247f26f && git -C /workspace/ext/CuMesh submodule update --init --recursive
git clone --recursive https://github.com/JeffreyXiang/FlexGEMM.git /workspace/ext/FlexGEMM  && git -C /workspace/ext/FlexGEMM checkout -q 6dd94a859c26ee8246888502eada3dd8ad85532e
git clone -b v0.4.0 https://github.com/NVlabs/nvdiffrast.git        /workspace/ext/nvdiffrast
pip install -q --no-build-isolation -c "$APP/constraints2.txt" /workspace/ext/CuMesh /workspace/ext/FlexGEMM /workspace/ext/nvdiffrast
pip install -q --no-build-isolation --no-deps /workspace/TRELLIS.2/o-voxel
python -c "import flash_attn, cumesh, flex_gemm, o_voxel, transformers; from transformers import DINOv3ViTModel; print('venv2 OK')"
```

Notes and uncertainties:

- Upstream TRELLIS.2 clones CuMesh/FlexGEMM at HEAD (unpinned). Pin to the commits above so a later upstream change cannot break a reinstall.
- `flash-attn` version: upstream says 2.7.3. A torch-2.6 prebuilt wheel is reported for **2.7.4.post1** (cp39/cp310 confirmed by mirrors; cp311/cp312 not confirmed) [WEB]. The `flash_attn_varlen_*` functions used are unchanged across 2.7.x [UNVERIFIED]. If neither a wheel nor a compile works, fall back to `pip install xformers==0.0.29.post3` (the release paired with torch 2.6.0 — [UNVERIFIED], check its `Requires-Dist`) and start the worker with `ATTN_BACKEND=xformers`.
- `transformers==4.57.6` is the last 4.x release (2026-01-16) [WEB PyPI]; `diffusers==0.36.0` (2025-12-08) is the first release containing `pipelines/z_image/` [SRC git tag] and requires `huggingface-hub>=0.34.0,<2.0`, `transformers>=4.41.2` [SRC its `setup.py`].
- Compiling against the image's CUDA toolkit: RunPod's torch 2.6.0 images carry CUDA 12.8.1 or newer toolkits (2.5 below), while torch 2.6.0 wheels are built for cu124/cu126. Building small CUDA extensions with a newer 12.x `nvcc` against that torch normally works; CuMesh only asks for toolkit ≥ 12.4. [UNVERIFIED] for these specific extensions — if a build fails with CUDA header/ABI errors, the fallback is the older image `runpod/pytorch:0.7.0-cu1241-torch260-ubuntu2204` (still on Docker Hub, 2025-07) entered as a custom image name.
- Keep the `nvcc` check that `setup.sh` already has.

**Weights**

```bash
export HF_HOME=/workspace/hf-cache
[ -s "$APP/hf_token.txt" ] && export HF_TOKEN="$(cat "$APP/hf_token.txt")"
# Hunyuan 2.1 (venv A python): snippet in 2.1
# TRELLIS.2 (venv B python): pipeline.json-driven allow_patterns, see 2.2; then
#   python -c "from transformers import DINOv3ViTModel; DINOv3ViTModel.from_pretrained('facebook/dinov3-vitl16-pretrain-lvd1689m')"
#   -> on 401/403: print the DINOv3 instructions, do NOT touch .done-trellis2, continue (exit 0)
# Z-Image-Turbo (venv B python): snapshot_download("Tongyi-MAI/Z-Image-Turbo", local_dir="$WEIGHTS/Z-Image-Turbo")
```

`app.py` decides which models to offer from the stamp files (`.done-hy21`, `.done-trellis2`, `.done-t2i`), so a partial install degrades gracefully.

**Disk.** Current README says ≥ 40 GB volume. New total estimate [UNVERIFIED]: existing ~11 GB weights + ~8 GB (Hy 2.1) + 10–20 GB (TRELLIS.2) + up to ~33 GB (Z-Image-Turbo full repo; text encoder alone is 8.05 GB [WEB]) + two venvs and sources ~8 GB. **Recommend a 120 GB volume**, and have `setup.sh` print `df -h /workspace` before and after downloads. If the Z-Image repo contains duplicate single-file checkpoints beside the diffusers folders, restrict with `allow_patterns=["model_index.json","scheduler/*","text_encoder/*","tokenizer/*","transformer/*","vae/*"]` once the listing has been seen.

**Install time** [UNVERIFIED estimates]: Hunyuan 2.1 part +3–5 min (download only). TRELLIS.2 part +10–15 min with a flash-attn wheel, +30–60 min if flash-attn compiles. Z-Image +5–10 min download. Update README's "第一次大約 15 分鐘" to "約 30–45 分鐘" until measured, and make `start.ps1` tolerant of a long SSH session (`-o ServerAliveInterval=30`).

### 2.5 RunPod image and GPU

- **Template: RunPod PyTorch 2.6.0**, e.g. `runpod/pytorch:1.6.0-cu1281-torch260-ubuntu2204` [WEB Docker Hub, tag updated 2026-11-04, ~9.6 GB]. Current official tags follow `<rev>-cu<cuda>-torch<ver>-ubuntu<rel>`; for torch 2.6.0 the available CUDA bases are 12.8.1, 12.9.0, 13.0, 13.2 (Ubuntu 22.04 only for 12.8.1/12.9.0) [WEB]. Prefer **cu1281 + ubuntu2204** (closest to the 12.4 toolkit upstream used).
- Whether the new-scheme images are `devel` (include `nvcc`) is [UNVERIFIED] — the ~10 GB size suggests yes, and `setup.sh` already aborts with a clear message if `nvcc` is missing. The README currently tells the user to pick a "*devel*" template; update the wording to name the exact template and say "if setup says 找不到 nvcc, tell Claude".
- Python version inside those images is [UNVERIFIED]; `setup.sh` should print `python3 --version` and choose the flash-attn wheel from it.
- The legacy tag `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04` (torch 2.4.0, Python 3.11) still exists [WEB]. It would work for the main venv and meets CuMesh/FlexGEMM's "torch ≥ 2.4", but TRELLIS.2 is only tested on 2.6.0 and flash-attn wheels differ; not recommended.
- **GPU: RTX 4090 (or A5000 / L4 / 3090, all 24 GB).** Avoid RTX 50-series pods with this stack: torch 2.6.0 has no cu128 build and does not support Blackwell cards [UNVERIFIED but well known]. A 48 GB card (A6000 / L40S) is the escape hatch if TRELLIS.2 at 1024 does not fit in 24 GB.
- **Region: pick a data centre outside the EU, UK and South Korea** — see licences.

### 2.6 Licences

| Component | Licence | Notes for this user (hobbyist in Taiwan, personal prints) |
|---|---|---|
| Hunyuan3D-2.1 code + weights | Tencent Hunyuan 3D 2.1 Community License [SRC `LICENSE`] | Territory = worldwide **except EU, UK, South Korea** → Taiwan is inside. Tencent claims no rights in outputs. Commercial use allowed below 1 M monthly active users; outputs may not be used to train other AI models. Section 5(c) forbids *using* the model outside the Territory — a pod physically in an EU/UK data centre is arguably outside it, hence the region advice. Source file headers still say "NON-COMMERCIAL LICENSE" in boilerplate; the governing text is the repo `LICENSE` |
| TRELLIS.2 code + weights | MIT [SRC] | No restriction |
| DINOv3 ViT-L (TRELLIS.2 encoder) | Meta DINOv3 License, gated [WEB] | Custom licence, must be accepted per account. Read before any commercial use [UNVERIFIED details] |
| RMBG-2.0 (TRELLIS.2 default remover) | CC BY-NC 4.0, gated [WEB] | **Not used** (stubbed out) |
| RMBG-1.4 (existing) | Non-commercial (already in README) | Unchanged; replacing it with BiRefNet (MIT) is in the optimisation roadmap |
| CuMesh, FlexGEMM, o-voxel | MIT [UNVERIFIED — LICENSE files present, same author/Microsoft; confirm text when cloning] | |
| nvdiffrast | NVIDIA Source Code License — research/evaluation, **non-commercial** [UNVERIFIED for v0.4.0; newer releases may have changed] | Present only to satisfy an import; never executed in the shape-only path. If the user ever goes commercial, switch to the stub module |
| flash-attn | BSD-3 | |
| Z-Image-Turbo | Apache-2.0 [WEB] | Commercial use fine |

Add a short "版本與授權" paragraph per new model to README, in the existing style.

### 2.7 GPU arbiter (one tenant at a time)

Rough per-model VRAM while running: TripoSG ≥ 8 GB [SRC README]; Hunyuan3D-2mv ~6 GB [SRC Hunyuan3D-2 README, for 2.0 shape]; Hunyuan3D-2.1 10 GB [SRC]; TRELLIS.2 up to the whole card; Z-Image-Turbo ~14 GB peak at 1024² reported on a 4090, "fits in 16 GB" [WEB].

Today `app.py` loads TripoSG + RMBG to GPU at start and keeps 2mv on GPU once loaded. That cannot continue.

Design (all inside `app.py`; the Gradio queue already serialises jobs with `default_concurrency_limit=1`):

```python
GPU_LOCK = threading.Lock()
INPROC = {}          # key -> object with .to(device); keys: "triposg", "hy2mv", "hy21"
ON_GPU = None        # key of the in-process pipeline currently on cuda, or None
WORKERS = {}         # "trellis" / "t2i" -> Worker

def use_gpu(key):
    """Call at the start of every generation, under GPU_LOCK. key in INPROC or WORKERS."""
    global ON_GPU
    if ON_GPU and ON_GPU != key:
        INPROC[ON_GPU].to("cpu"); ON_GPU = None
    for name, w in WORKERS.items():                 # at most one worker process alive (RAM)
        if name != key and w.alive(): w.stop()
    gc.collect(); torch.cuda.empty_cache()
    if key in INPROC:
        INPROC[key].to("cuda"); ON_GPU = key
    else:
        if not WORKERS[key].alive(): WORKERS[key].start(); WORKERS[key].call("load")
```

- In-process pipelines stay in **CPU RAM** when not active (fp16: TripoSG ~3 GB, 2mv ~2.5 GB, 2.1 ~7.5 GB [UNVERIFIED]); moving back to GPU takes seconds.
- **TripoSG must become lazy too**: change `load_triposg()` so `main()` no longer loads it at start-up on GPU; first use loads it. Start-up then takes seconds, and `start.sh`'s "載入模型中（約 1 分鐘）" message and 180-iteration wait loop can shrink. RMBG-1.4 is tiny (~0.2 GB): keep it permanently on GPU (simplest), since `cutout()` is used by every path.
- `TripoSGPipeline` is a diffusers pipeline (`.to("cpu")` works); the Hunyuan pipelines implement `.to(device)` [SRC].
- Workers hold no VRAM between calls by construction (TRELLIS `low_vram`; Z-Image with `enable_model_cpu_offload()` returns modules to CPU after each call). They are stopped when another tenant is requested only to cap **system RAM** (TRELLIS ~16–24 GB + Z-Image ~20 GB would otherwise coexist). If the pod has ≥ 80 GB RAM this stop can be relaxed later.
- Add an idle reaper thread: stop a worker after 10 min without calls.
- Log `torch.cuda.mem_get_info()` before/after each generation into `app.log`; this is the data needed to replace the [UNVERIFIED] VRAM numbers above.

### 2.8 UI changes (single-image tab)

- Add `gr.Radio` "模型" above the generate button. Choices built from installed stamps:
  - `TripoSG（快，預設）`
  - `Hunyuan3D-2.1（較新、較細）`
  - `TRELLIS.2（最大；薄片、鏤空較好，較慢）`
- Per-model defaults — switch the advanced sliders with a `.change` handler:

  | Model | steps | guidance | extra |
  |---|---|---|---|
  | TripoSG | 50 | 7.0 | — (unchanged) |
  | Hunyuan3D-2.1 | 50 | 5.0 | 網格解析度 256 / **384** / 512 (reuse the 2mv radio) |
  | TRELLIS.2 | 12 (both stages) | 7.5 | 解析度 512 / **1024** / 1536 → `512`, `1024_cascade`, `1536_cascade`; 重建外殼 checkbox |

  For TRELLIS.2 pass `guidance_rescale` 0.7 (structure) / 0.5 (shape) and `rescale_t` 5.0 / 3.0 as fixed upstream defaults; do not expose them.
- `generate_single` becomes: save input → `cutout()` once → dispatch on model → `finish()`. Feed **the same RGBA cut-out** to whichever model is chosen so comparisons differ only by model. For TripoSG this means bypassing `run_triposg`'s internal `prepare_image(..., rmbg_net=...)`; check `TripoSG/scripts/image_process.py::prepare_image` for how it treats an RGBA input and keep TripoSG's own crop/pad behaviour (it is what the model was trained with). If that turns out fiddly, leave TripoSG on its current path and accept a slightly different crop.
- Show the cut-out preview in the single tab as well (small `gr.Image`), since all three models now depend on it.
- Info text: add model name, actual resolution (TRELLIS), and raw vs final face count.

**"三個模型都跑（比較）" button** (recommended, after the three work individually):

- Implemented as a **generator** function that yields after each model so results appear progressively: order TripoSG → Hunyuan3D-2.1 → TRELLIS.2, same cut-out, same seed, each with its own defaults.
- Output area: three `gr.Model3D` in a `gr.Tabs` (one visible at a time — three WebGL viewers on one phone screen is too heavy), a combined `gr.File` list, and one Markdown table (model / seconds / faces / watertight).
- Each result is stored as its own gallery entry sharing a `group` id (section 4), so the user can later delete the losers.
- A failure in one model (OOM, missing token) must not abort the others: catch per model, show "失敗：…" in its row.
- Expected wall time on a 4090: roughly 2–4 min for the trio [UNVERIFIED].

---

## 3. Feature 2 — text-to-3D

### 3.1 Model choice: **Z-Image-Turbo** (`Tongyi-MAI/Z-Image-Turbo`)

| Criterion | Z-Image-Turbo | Label |
|---|---|---|
| Licence | Apache-2.0 | [WEB] |
| Gated | Appears openly downloadable; not confirmed first-hand | [UNVERIFIED] |
| Size / speed | 6 B DiT, distilled to 8 function evaluations, no CFG | [SRC diffusers docs] |
| VRAM | "fits comfortably within 16G VRAM"; ~14 GB peak at 1024² reported on a 4090 | [SRC docs] / [WEB] |
| Chinese | Diffusers' own docstring example prompt is in Chinese; text encoder is a Qwen-family LLM. Marketed as bilingual (the "bilingual" claim is specifically about rendering text inside images) | [SRC] / [WEB] |
| diffusers support | `ZImagePipeline` present from v0.36.0 | [SRC tag] |

Alternatives considered:

- **FLUX.2 [klein] 4B** — `Flux2KleinPipeline` exists in current diffusers main but **not** in v0.36.0 [SRC]; licence/gating of the 4B weights not verified here; English-centric. Reasonable second choice if Z-Image disappoints on isolated objects.
- **FLUX.1-schnell** (Apache-2.0, 12 B) — needs T5-XXL, heavier on 24 GB, weak Chinese, gating status changed over time [UNVERIFIED].
- **Qwen-Image** (20 B) — best Chinese, too large to be pleasant on 24 GB.
- **HunyuanDiT** (what Hunyuan3D's own demo uses for text-to-3D [SRC `gradio_app.py`]) — older, lower quality, Tencent licence.
- SDXL-class — permissive enough, but notably worse prompt following for "single object, plain background".

### 3.2 Code (worker `pod/worker_t2i.py`, venv B)

```python
import torch
from diffusers import ZImagePipeline

pipe = ZImagePipeline.from_pretrained(f"{WEIGHTS}/Z-Image-Turbo", torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()      # text_encoder -> transformer -> vae, one on GPU at a time; idle = 0 VRAM

images = pipe(
    prompt=prompt,
    height=1024, width=1024,
    num_inference_steps=9,           # Turbo: 9 scheduler steps = 8 DiT forwards
    guidance_scale=0.0,              # Turbo is CFG-distilled; negative_prompt is ignored
    num_images_per_prompt=n,         # or loop seeds for per-image seeds (recommended)
    generator=torch.Generator("cpu").manual_seed(seed),
    max_sequence_length=512,
).images                             # list[PIL.Image]
```

- `__call__` signature read from source: `prompt, height, width, num_inference_steps=50, sigmas, guidance_scale=5.0, cfg_normalization, cfg_truncation, negative_prompt, num_images_per_prompt, generator, latents, prompt_embeds, negative_prompt_embeds, output_type="pil", return_dict, joint_attention_kwargs, callback_on_step_end, callback_on_step_end_tensor_inputs, max_sequence_length=512` [SRC main]. The library defaults (50 steps, CFG 5.0) are for the non-distilled model — **always pass steps and `guidance_scale=0.0` explicitly**.
- Steps: the diffusers docstring uses `num_inference_steps=8`; the model card is reported to use 9 ("results in 8 DiT forwards") [WEB]. Use 9; if images look under-denoised or the scheduler complains, try 8.
- `from_pretrained(..., torch_dtype=...)` is the long-standing keyword and works on 0.36.0; the current docs page also shows `dtype=` [SRC]. Use `torch_dtype`.
- `model_cpu_offload_seq = "text_encoder->transformer->vae"` is defined [SRC], so `enable_model_cpu_offload()` is supported; needs `accelerate`.
- Size 1024×1024 square (the 3D models all take a square, centred object). Generate one image per seed in a loop so each candidate has a reproducible seed.
- Time on a 4090 with offload: a few seconds per image plus ~10–20 s of module shuffling on the first call [UNVERIFIED].

### 3.3 Prompt template

Goal: one complete object, centred, whole thing in frame, plain white background, even light, a 3/4 view that reveals depth, and a *chunky, printable* form.

Chinese template (default; the user's text is inserted verbatim):

```
{使用者描述}。單一物體的產品照，整個物體完整入鏡、置中、佔畫面約七成，稍微從斜前方 45 度、略高的角度拍攝。
純白色背景，柔和均勻的攝影棚燈光，沒有陰影，沒有地面，沒有其他物品，沒有文字，沒有浮水印，沒有人手。
造型厚實、輪廓清楚，像一個可以 3D 列印的實體公仔或模型，啞光單色材質。
```

English fallback template (for the "translate" path or if Chinese results are poor):

```
{subject}. A studio product photo of one single object, the entire object fully visible, centered, filling about 70% of
the frame, three-quarter front view from slightly above. Pure white seamless background, soft even studio lighting,
no shadow, no ground, no other objects, no text, no watermark, no hands. Solid, chunky, clearly defined silhouette,
like a physical 3D-printed figurine or model, matte single-colour material.
```

Notes:

- Because Turbo runs without CFG, there is no negative prompt; exclusions must be phrased positively in the prompt, as above.
- Offer a style radio that swaps the last sentence: `公仔／玩具`（default）, `寫實物品`, `Q版卡通`, `低多邊形`.
- "Matte single-colour" matters: glossy, transparent or patterned surfaces confuse image-to-3D shape models.
- Keep the template in one module-level constant so it can be tuned after the first real session; store the *final* prompt in `meta.json`.
- All wording here is a starting point — prompt quality can only be judged on real outputs [UNVERIFIED].

### 3.4 Chinese input

- **Primary path: send Traditional Chinese straight to the model.** The text encoder is a Chinese-capable LLM, so no translation model is needed [SRC example prompt is Chinese; Traditional-specific quality UNVERIFIED].
- **Lightweight safety net (optional, S effort):** a checkbox "轉成簡體再送出" using `opencc-python-reimplemented` (pure Python, `OpenCC('t2s').convert(text)`), default off. Turn it on by default only if testing shows Traditional prompts are followed noticeably worse than Simplified.
- Do **not** add a translation model or an external translation API: more VRAM/RAM or a network dependency for no demonstrated need. If English is ever wanted, the user can type English; the template then switches to the English version when the input contains no CJK characters.

### 3.5 Flow and UI (new tab "文字轉 3D")

Two explicit steps — the user must be able to reject bad images before paying for 3D:

1. Textbox（描述）+ style radio + "張數" (1–4, default 4) + seed → **"產生圖片"** → `gr.Gallery` of candidates (2 columns on phone).
2. Tap one image (`gallery.select`, `evt: gr.SelectData` → index) → it is shown large together with its cut-out preview → choose 3D model (same radio as the single tab) and print settings → **"用這張圖生成 3D"** → same pipeline as the single-image tab from `cutout()` onward (`finish()` etc.).

Implementation notes:

- Step 2 literally calls the single-image code path with the chosen PNG; do not duplicate it.
- Also add a "改用這張圖到『單張圖片』分頁" affordance? Not needed — step 2 covers it.
- White-background images cut out easily with RMBG-1.4; still show the cut-out so the user can catch failures.
- GPU hand-over: step 1 uses the `t2i` worker, step 2 a 3D model; the arbiter (2.7) handles it. Expect ~20–40 s of extra latency on each switch from model (re)loading [UNVERIFIED].
- Record `source: "text"`, `prompt_user`, `prompt_final`, `t2i_model`, `t2i_seed` in the generation's `meta.json`.
- Save candidate images under `outputs/_t2i/<stamp>/` (not gallery entries); only the chosen image is copied into the generation folder. Clean `_t2i` folders older than 7 days at start-up.

---

## 4. Feature 3 — gallery / history（作品庫）

### 4.1 Storage layout

```
/workspace/img-to-3d/outputs/
  20261117-153012-a3f/            # <stamp>-<3 hex> ; one folder per generation
    meta.json
    input.png                     # single/text;  multi: input-front.png, input-left.png, ...
    cutout.png                    # RGBA actually fed to the model (multi: cutout-front.png ...)
    thumb.jpg                     # 384 px, cut-out on white (multi: front view)
    model.glb
    print-80mm.stl                # one or more sizes
```

`meta.json` (UTF-8, `ensure_ascii=False`, written last, atomically via temp file + `os.replace`):

```json
{
  "id": "20261117-153012-a3f",
  "schema": 1,
  "created": "2026-11-17T15:30:12+08:00",
  "mode": "single",                       // single | multi | text
  "model": "hunyuan21",                   // triposg | hunyuan2mv | hunyuan21 | trellis2
  "model_label": "Hunyuan3D-2.1",
  "group": null,                          // shared id for "compare all" runs
  "title": "",                            // optional user-editable name
  "favorite": false,
  "params": {"seed": 42, "steps": 50, "guidance": 5.0, "octree": 384, "faces": 50000},
  "views": ["front"],
  "text": null,                           // {"prompt_user": "...", "prompt_final": "...", "t2i_model": "...", "t2i_seed": 1}
  "result": {"secs": 41.2, "faces": 49998, "watertight": true, "size_mm": [61.3, 80.0, 44.9]},
  "files": {"glb": "model.glb", "stl": ["print-80mm.stl"], "thumb": "thumb.jpg"},
  "app_version": "2026-11-xx"
}
```

Timestamps: the pod clock is UTC; write `created` in Asia/Taipei (`zoneinfo.ZoneInfo("Asia/Taipei")`) because the user reads it.

Code changes:

- `finish()` takes the generation directory instead of a flat `stamp` and writes `meta.json`; `save_input()` writes into that directory.
- **Migration of existing flat files**: at start-up, group top-level files in `outputs/` by their `YYYYMMDD-HHMMSS` prefix, move each group into a folder, and write a minimal `meta.json` (`model: "unknown"`, files discovered by extension). Idempotent. Low stakes — the tool has not been used for real yet.
- `fetch.ps1` already does `scp -r` on the whole `outputs` directory, so subfolders come along; only its file count is wrong (`Get-ChildItem -File` is non-recursive → add `-Recurse`). Keep the `.ps1` UTF-8 **with BOM** (project rule).
- Listing = scan `outputs/*/meta.json`, sort by `created` descending. No database, no index file. Hundreds of entries scan in milliseconds.

### 4.2 UI (new tab "作品庫")

Gradio 5.50 components only:

- `gr.Gallery` of thumbnails, `columns=3` on phone width (`columns=[3]` or a fixed 3), `allow_preview=False`, captions = `MM-DD HH:mm · 模型`. Value = list of `(thumb_path, caption)`.
- A `gr.State` holding the ordered list of ids backing the gallery.
- `gallery.select(fn, [state], [detail components])` with `evt: gr.SelectData` → `evt.index` → id.
- Detail panel under the gallery: `gr.Model3D` (the GLB), `gr.File` (GLB + STLs), `gr.Markdown` (date, model, seed, size, faces, watertight, prompt if any), and buttons:
  - **"重新產生這個尺寸的 STL"** with the 最長邊 slider — re-run `to_printable()` on `model.glb` and add `print-<N>mm.stl`. Cheap, CPU only, and avoids regenerating to change size.
  - **"刪除"** → reveals **"確定刪除"** / "取消" (two-step; there is no undo) → `shutil.rmtree`.
  - **"★ 收藏"** toggle (optional).
- Filters above the gallery: model dropdown (全部/各模型) and "只看收藏". Paging: show the newest 60, "載入更多" button adds 60.
- Refresh triggers: the tab's `.select` event, after delete, and after every successful generation in other tabs (return an updated gallery value, or simply rely on tab select).
- Storage line at the top: "共 N 件，佔用 X GB；雲端硬碟剩 Y GB" (`shutil.disk_usage`).

Safety for delete/download handlers: accept only ids matching `^\d{8}-\d{6}-[0-9a-f]{3}$`, resolve the path, and assert it is a direct child of `OUT_DIR` before touching anything. `allowed_paths=[OUT_DIR]` in `launch()` already covers serving the files.

Phone considerations:

- Thumbnails are small JPEGs; never put GLBs in the grid.
- Only one `gr.Model3D` on the page; a 50 k-face GLB is ~2–3 MB — fine on mobile data. If the stored GLB is unsimplified (faces = 0), build a 50 k-face preview copy (`preview.glb`) and show that instead.
- `gr.File` downloads work in mobile Safari/Chrome; filenames should be meaningful (`<id>-80mm.stl`) because phones show only the name.
- Remind the user in the tab footer that the gallery lives on the pod's volume: **Terminate deletes it; run `fetch.ps1` first.**

---

## 5. Implementation order

Each step ends with the `--fake` + Playwright check at iPhone size that the project already uses; steps marked GPU need a real pod session and should be batched to save rental time.

0. **(GPU) Smoke-test what exists.** Run current TripoSG and Hunyuan3D-2mv on the chosen torch 2.6.0 image. Record: install time, `nvcc` presence, Python version, VRAM per model, STL orientation. Fix what breaks. Do not proceed on an unverified base.
1. **Refactor `app.py` without changing behaviour**: per-generation folders + `meta.json` (4.1), lazy TripoSG, the arbiter (2.7), shared `cutout()` in the single path. Fake-mode test.
2. **Gallery tab** (4.2). Pure Python/Gradio, fully testable in fake mode. Ship this early — it is independent of GPU risk.
3. **Hunyuan3D-2.1** in-process: `setup.sh` clone + deps + weights, model radio, defaults. Fake stub. (GPU) verify.
4. **Worker infrastructure**: `Worker` class, protocol, `--fake` workers, log files, idle reaper. Test entirely in fake mode.
5. **TRELLIS.2**: venv B, extensions, token plumbing in `start.ps1`/`setup.sh`, `worker_trellis.py`, UI options. (GPU) verify, measure VRAM at 512 / 1024_cascade, decide the default resolution from data.
6. **Compare-all button** (2.8).
7. **Text-to-3D**: Z-Image weights, `worker_t2i.py`, new tab (3.5). (GPU) tune the prompt template on ~10 real prompts.
8. **README** (Traditional Chinese, Taiwan wording): new models table, DINOv3 token steps, volume size, install time, licences, region advice, updated "狀態" entries with dates.

Steps 3, 5 and 7 can share one GPU session if 1, 2 and 4 are done first.

---

## 6. `--fake` mode for the new pieces

Principle: fake mode must exercise the **same code paths** as real mode up to the model call — including the subprocess protocol and the arbiter — on a machine with no GPU and no torch.

| Piece | Fake behaviour |
|---|---|
| Hunyuan3D-2.1 | `fake_mesh` variant: icosphere scaled `[1.2, 1.0, 0.7]`, 1 s sleep. Distinct proportions per model so a screenshot shows which stub ran |
| TRELLIS.2 | Real `Worker` class launches `worker_trellis.py --fake` with `sys.executable`. The fake worker emits two progress lines, writes a `trimesh.creation.box` (Y-up, unit cube scale) or, when `remesh` is false, a box with one face removed so the "封閉：否" branch is exercised; returns `res` = requested |
| Z-Image | `worker_t2i.py --fake` draws N 1024² PNGs with Pillow: white background, a coloured ellipse, the seed number and the first 20 characters of the prompt (needs a CJK-capable font; fall back to drawing nothing if none) |
| Arbiter | In fake mode `INPROC` objects are dummies with a `.to()` that records calls; `torch` is never imported. Unit-testable: assert that selecting model B after A moved A to "cpu" and stopped the other worker |
| Worker failure | Fake worker flag `--fake-crash` (env `IMG3D_FAKE_CRASH=1`) exits mid-run so the error path/Chinese message can be tested |
| TRELLIS not installed | Env `IMG3D_FAKE_NO_TRELLIS=1` hides it from the radio, to test the degraded UI |
| Gallery | Works unmodified on fake outputs; add a `--fake-seed-gallery N` option that pre-creates N fake entries for paging/filter tests |
| Compare-all | Runs the three stubs sequentially; Playwright asserts three rows appear progressively |

In fake mode `OUT_DIR`/`IMG3D_WS` already come from environment variables — tests should point them at a temp directory.

---

## 7. Open risks (ranked)

1. **TRELLIS.2 on 24 GB is unproven.** Upstream states 24 GB as the minimum and tested only on A100/H100; no measurement for shape-only on a 4090 was found. Mitigation: 512 mode, `max_num_tokens`, 48 GB pod as fallback; the feature is optional.
2. **DINOv3 gate.** Without the user's accepted licence + token, TRELLIS.2 cannot run at all, and approval timing is outside our control. Hunyuan3D-2.1 is the guaranteed deliverable of feature 1.
3. **Nothing verified on GPU, and Hugging Face was unreachable during research.** HF-side facts (file names, sizes, `pipeline.json` contents, the 2.1 `config.yaml` targets, gating of Z-Image/TRELLIS.2/Hunyuan repos) are second-hand. The setup script must print what it actually finds and fail soft.
4. **Build fragility of four CUDA extensions + flash-attn** on an image whose CUDA toolkit (12.8+) is newer than upstream's (12.4), with possibly no matching flash-attn wheel for the image's Python. Budget one debugging session; fallbacks listed in 2.4.
5. **Dependency drift.** Upstream installs several things unpinned; today's transformers 5.x / diffusers 0.43 are far from what the code was written against. All pins in 2.4 are deliberate — do not "upgrade to latest".
6. **TRELLIS.2 meshes may not be printable as-is** (open/non-manifold/internal geometry by design). The narrow-band remesh is upstream's own answer but its watertightness for slicers is untested here.
7. **System RAM.** Three in-process pipelines parked on CPU plus a worker can exceed a small pod's RAM; some 24 GB-GPU pods have under 32 GB. Check before deploying; the arbiter's one-worker rule and the idle reaper are the controls.
8. **Disk and install time** grow substantially (volume 40 → ~120 GB, first install 15 → 30–60 min), which raises both the standing storage fee and the cost of "Terminate and reinstall".
9. **Licence geography.** Hunyuan licence excludes EU/UK/South Korea; pod region must respect that. nvdiffrast and RMBG-1.4 are non-commercial; fine for a hobbyist, a blocker if this ever becomes a paid service.
10. **Z-Image prompt adherence for "single isolated object"** and for Traditional Chinese is assumed, not measured; the template will need tuning, and the 9-vs-8 step detail needs a real run.
11. **Gradio 5.50 behaviours** assumed from experience (`Gallery.select`, generator outputs into `Model3D`, tab `select`) should be confirmed in the fake-mode Playwright run before building on them.
12. **Protocol robustness.** Any library writing to fd 1 inside a worker would corrupt JSON lines; the `dup2` trick handles it, but C-level buffered output and tqdm on stderr can still make logs noisy.

---

## 8. Things the engineer should confirm first on the pod (10-minute checklist)

```bash
python3 --version; nvcc --version; nvidia-smi; free -g; df -h /workspace
python3 -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.version.cuda)"
# with HF access:
huggingface-cli download microsoft/TRELLIS.2-4B pipeline.json --local-dir /tmp/t2 && cat /tmp/t2/pipeline.json
huggingface-cli download tencent/Hunyuan3D-2.1 hunyuan3d-dit-v2-1/config.yaml --local-dir /tmp/h21 && cat /tmp/h21/hunyuan3d-dit-v2-1/config.yaml
```

Paste the outputs back into this spec's [UNVERIFIED] rows (sizes, targets, sub-model names).

---

## 9. Optimisation roadmap beyond features 1–3

Goal: move a phone-first hobbyist who prints through a service closer to the Tripo experience in **output quality** and **ease of use**, at the lowest rental cost. Effort: S ≈ under half a day, M ≈ 1–2 days, L ≈ a week or more. "Risk" is the chance it does not deliver or breaks something.

Where Tripo is actually ahead, in order of what this user will feel: (a) it always returns something printable-looking without the user thinking about models or settings; (b) it is instantly available with no pod to start; (c) its base models are newer; (d) colour/texture. Items below are ranked by benefit per effort against that list. Texture is deliberately last: single-colour printing does not use it.

### Tier 1 — do right after features 1–3

| # | Item | Benefit | Effort | Risk | How / open-source pieces |
|---|---|---|---|---|---|
| O1 | **Idle auto-shutdown** | Largest cost lever: a forgotten 4090 pod costs more per night than a month of use. Removes the "記得停機" burden | S | Low–medium (must not stop mid-job or before the user downloads) | Background thread in `app.py`: if no job and no HTTP activity for N minutes (default 30, env-configurable), run `runpodctl stop pod $RUNPOD_POD_ID` (the CLI is preinstalled in RunPod images — verify) or the RunPod REST/GraphQL API. Show a countdown banner and a "延長 30 分鐘" button. Stop keeps the volume, so the gallery survives; say so in the banner. Never auto-terminate |
| O2 | **Print-readiness pass** (repair + report) | Biggest quality-of-result gain for printing: fewer rejected uploads at the print service | M | Medium (aggressive repair can damage detail) | Pipeline after generation: keep largest component(s) and drop floaters (`trimesh.Trimesh.split`, pymeshlab filters already installed); merge vertices, remove degenerate/duplicate faces; if not watertight → `pymeshfix` (MeshFix, robust hole/self-intersection repair) or `manifold3d` (guaranteed-manifold output); last resort voxel/SDF remesh (pymeshlab "uniform mesh resampling" or CuMesh narrow-band DC when the TRELLIS venv exists). Then a **report** in the info box: watertight yes/no, number of shells, volume in cm³ (lets the user estimate price), bounding box, thinnest wall estimate, face count. Each repair stage logged in `meta.json` |
| O3 | **Flat base / stand-ready** | Models that stand flat print more reliably and cheaper (less support) — a very visible "it just works" improvement | S–M | Low | Option "底部削平 N %": cut with `trimesh.intersections.slice_mesh_plane(..., cap=True)` (or `manifold3d` trim) at a small height above the lowest point, then re-seat on Z=0. Add an "自動擺正" option later using the minimum-area/stable-pose heuristics in `trimesh.poses.compute_stable_poses` |
| O4 | **Multi-seed batch with pick-best** | Single-image 3D is a lottery; 4 tries and a picker is how users actually get a good result. Tripo charges credits for retries, here they are nearly free | M | Low | "一次產生 4 個" → loop seeds, show a 2×2 grid of **rendered thumbnails**, tap to open one in the viewer/keep it; unpicked ones go to the gallery flagged "候選" with a bulk "刪除未選" button. Thumbnails: a tiny dependency-free NumPy z-buffer renderer with normal shading (two views: front-3/4 and back-3/4), or `pyrender` with EGL if available on the pod. The same renderer gives the gallery real model thumbnails instead of the input photo. Model stays loaded across the batch, so 4 TripoSG seeds cost little more than model time × 4 |
| O5 | **Input preprocessing upgrade** | Garbage in, garbage out: most bad meshes come from bad cut-outs or tiny/cropped subjects | M | Low–medium | (1) Replace RMBG-1.4 with **BiRefNet** (`ZhengPeng7/BiRefNet`, MIT, ungated — also removes the non-commercial restriction); keep RMBG-1.4 as fallback. (2) Input checks with Chinese advice before spending GPU time: subject touches the image border (cropped), subject under ~25 % of the frame, more than one large component in the mask (multiple objects), very low resolution, heavy blur (Laplacian variance). (3) Auto-upscale only when the subject box is under ~400 px, with **Real-ESRGAN** x2/x4 (BSD-3; `spandrel` loader avoids the stale `basicsr` dependency). (4) A manual rescue: let the user tap a "只留最大塊" toggle and an erode/dilate slider on the mask. Skip SAM-style click segmentation for now (L, marginal gain) |
| O6 | **Speed presets ("草稿 / 精細")** | Faster iteration on a phone; shorter rental | S–M | Low | Draft = Hunyuan with **FlashVDM** decoding (`pipe.enable_flashvdm(mc_algo='mc')`, already in both Hunyuan code bases) and fewer steps; `Hunyuan3D-2mv` has step-distilled weights (`hunyuan3d-dit-v2-mv-turbo`, ~5 steps) and a guidance-distilled `-fast` variant [SRC Hunyuan3D-2 README]; TRELLIS.2 `512` mode is its own draft tier (~2 s shape on H100). Fine = current defaults / octree 512 / 1024_cascade. No turbo weights were found for Hunyuan3D-2.1 or TripoSG [UNVERIFIED] — for those, draft simply means fewer steps (try 25–30; upstream 2.1 demo already uses 30). Workflow: draft several seeds (O4) → "用精細模式重做這個種子" |

### Tier 2 — strong, after Tier 1

| # | Item | Benefit | Effort | Risk | How |
|---|---|---|---|---|---|
| O7 | **Guided phone workflow** | Closes the usability gap with Tripo more than any model change | M | Low | Reduce the first screen to: photo → one big button. Model choice defaults to an "自動" preset (start with whichever model wins the user's own comparisons; record choices in `meta.json` to learn the default). Advanced settings stay collapsed. Persist last-used settings in browser state (`gr.BrowserState`). Clear Chinese progress stages with elapsed seconds. On errors, show cause + next action, never a traceback. Add a status strip: GPU model, VRAM free, session running time and estimated cost so far (hourly price typed once into settings) |
| O8 | **Completion notification** | Lets the user pocket the phone during a 2–4 min compare/batch run | S | Low | Telegram message with thumbnail and link when a job finishes (the user already runs Telegram bots for other projects; token lives outside Nextcloud, e.g. `%USERPROFILE%\.img-to-3d\telegram.json`, pushed to the pod by `start.ps1`). Also notify 5 min before auto-shutdown (O1) |
| O9 | **Cheaper and faster cold start** | Each session currently starts with SSH + `start.ps1`; first install is long | M | Medium | (a) Keep the volume and **Stop** rather than Terminate (already possible) and make `start.sh` idempotent enough to run from the pod's own start command, so the app comes up by itself when the pod is resumed from the RunPod phone app — no PC needed. (b) A **network volume** so any free 24 GB GPU in the region can attach (avoids "that host's GPU got rented"). (c) Bake a custom Docker image with both venvs and compiled extensions (weights stay on the volume) to cut reinstall after Terminate to the weight download. (d) **Spot/interruptible pods** are roughly half price but can be killed mid-job; acceptable for this workload once outputs are on a network volume — offer as a documented option, not the default. (e) RunPod **Serverless** is a poor fit now: multi-10-GB cold starts, a stateful Gradio UI and a gallery on disk; revisit only if usage becomes sporadic single jobs |
| O10 | **Size-aware export and splitting** | Needed only for prints larger than the service's build volume, but then it is a blocker | M–L | Medium (cut placement, alignment) | Presets for target size and a warning when any dimension exceeds a configurable build volume (default 256³ mm). "切成兩半" with a draggable plane height → `manifold3d` plane split (guaranteed closed halves) + optional alignment pin/hole booleans. Automatic multi-part segmentation is research-grade; do not attempt |
| O11 | **Hollowing / wall thickness** | Resin (SLA/MJF/SLS) prints priced by volume get much cheaper when hollow; for FDM it is irrelevant because infill does the job | M–L | Medium–high (thin walls, trapped resin without drain holes) | First ship only the **measurement** (volume, estimated thin regions via ray-based thickness sampling in trimesh) so the user can decide. Many print services and slicers hollow for free; document that. If built: voxel/SDF offset (`pymeshlab` offset or `open3d`/`scikit-image` distance transform + marching cubes) to make an inner shell, boolean-subtract with `manifold3d`, add two drain holes at the base |

### Tier 3 — watch list / larger bets

| # | Item | Benefit | Effort | Risk | Notes |
|---|---|---|---|---|---|
| O12 | **Texture / colour** | Closer parity with Tripo's previews; real value only for full-colour printing services | L | High (VRAM, extra compiled renderers) | Cheapest route is TRELLIS.2 itself: load the three texture sub-models and export with `o_voxel.postprocess.to_glb` (this is what nvdiffrast is for; adds the non-commercial nvdiffrast dependency for real, plus VRAM). Hunyuan3D-Paint 2.1 needs 21 GB on its own [SRC] and a custom rasteriser + Blender module. Recommend deferring until the user asks for colour prints |
| O13 | **Model refresh policy** | Tripo's edge is mostly newer models; open releases keep coming | S per check | Low | Every 2–3 months, check for open successors (Hunyuan3D line, TripoSG/TripoSF, TRELLIS line, Direct3D-S2, Step1X-3D and similar) and for turbo/distilled weights for 2.1. The worker architecture from feature 1 makes adding one model = one venv (maybe shared) + one worker file + one radio entry. Use the "compare all" outputs on a fixed set of the user's own photos as the regression set |
| O14 | **Multi-view from a single image** | Could improve back-side plausibility by generating side/back views and feeding Hunyuan3D-2mv | L | High (inconsistent views give worse geometry than single-image models) | Not recommended now; the newer single-image models already hallucinate backs better than a view-synthesis + 2mv chain typically does [UNVERIFIED] |
| O15 | **Light geometry edits** | Small conveniences: mirror-symmetrise, smooth (Taubin), thicken thin parts, emboss a name on the base | M each | Low–medium | pymeshlab filters / manifold3d booleans; add only on request |
| O16 | **Auto-sync outputs off the pod** | Removes the `fetch.ps1` step and the risk of losing work on Terminate | M | Medium (credentials on the pod) | Push finished generations to the user's Nextcloud via WebDAV or to an S3-compatible bucket; needs a scoped app password stored only on the pod volume. Until then, O1's Stop-not-Terminate rule protects the gallery |

### Suggested sequence

1. O1 (auto-shutdown) — immediately; it pays for everything else.
2. O2 + O3 (print-ready) — the quality the user actually receives in hand.
3. O4 + O6 (batch + draft/fine) — these two together are the core "try a few, keep the best" loop.
4. O5 (preprocessing), then O7 + O8 (workflow polish).
5. O9 once usage patterns are known; O10/O11 when a concrete print needs them.

### Measurement (so optimisation is evidence-driven)

- Log per job into `meta.json`: model, seconds per stage, peak VRAM, raw/final faces, watertight before/after repair, repair steps applied.
- Keep a fixed test set of ~10 of the user's own photos (toy, tool-like object, thin/leafy object, cartoon drawing, glossy object…). After any model or pipeline change, re-run compare-all on the set and review side by side in the gallery (the `group` field supports this).
- Add a 1–5 star rating field in the gallery detail panel; after a few dozen ratings the default model and preset can be chosen from data rather than from reviews that disagree.

---

## 10. Sources

Read directly (local clones, nothing executed):

- TRELLIS.2 @75fbf01: `README.md`, `setup.sh`, `app.py`, `example.py`, `trellis2/pipelines/{base,trellis2_image_to_3d}.py`, `trellis2/pipelines/rembg/BiRefNet.py`, `trellis2/pipelines/samplers/*.py`, `trellis2/modules/image_feature_extractor.py`, `trellis2/modules/{attention,sparse}/config.py`, `trellis2/modules/sparse/attention/full_attn.py`, `trellis2/models/__init__.py`, `trellis2/models/sc_vaes/fdg_vae.py`, `trellis2/representations/mesh/base.py`, `o-voxel/{pyproject.toml,setup.py,o_voxel/__init__.py,o_voxel/postprocess.py}`, `configs/gen/*.json` — https://github.com/microsoft/TRELLIS.2
- Hunyuan3D-2.1 @82920d6: `README.md`, `LICENSE`, `requirements.txt`, `demo.py`, `gradio_app.py`, `docker/Dockerfile`, `hy3dshape/hy3dshape/{pipelines,preprocessors,postprocessors,rembg}.py`, `hy3dshape/hy3dshape/utils/utils.py`, `hy3dshape/hy3dshape/models/{conditioner.py,autoencoders/model.py,denoisers/*}`, `hy3dshape/configs/*.yaml` — https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1
- Hunyuan3D-2 @f8db630 `README.md` (turbo/fast variants, VRAM) — https://github.com/Tencent-Hunyuan/Hunyuan3D-2
- TripoSG @fc5c409 `README.md`, `scripts/inference_triposg.py` — https://github.com/VAST-AI-Research/TripoSG
- CuMesh @12289e1 `README.md`, `pyproject.toml`, `setup.py`, `cumesh/{cumesh,remeshing}.py` — https://github.com/JeffreyXiang/CuMesh
- FlexGEMM @6dd94a8 `README.md`, `pyproject.toml`, `setup.py`, `flex_gemm/__init__.py` — https://github.com/JeffreyXiang/FlexGEMM
- diffusers main @865e421 and tag v0.36.0: `src/diffusers/pipelines/z_image/pipeline_z_image.py`, `docs/source/en/api/pipelines/z_image.md`, `flux2.md`, `setup.py` — https://github.com/huggingface/diffusers

Web / registries (2026-11-17):

- PyPI JSON for versions and dates: https://pypi.org/pypi/transformers/json , https://pypi.org/pypi/diffusers/json , https://pypi.org/pypi/gradio/json , https://pypi.org/pypi/torch/json , https://pypi.org/pypi/flash-attn/json , https://pypi.org/pypi/xformers/json , https://pypi.org/pypi/cumesh/json
- Docker Hub tag API for RunPod images: https://hub.docker.com/v2/repositories/runpod/pytorch/tags and https://hub.docker.com/r/runpod/pytorch/tags
- RunPod template rebuild post (search snippet only; site blocked): https://www.runpod.io/blog/rebuilding-pytorch-templates
- TRELLIS.2-4B pipeline configs (search snippets only): https://huggingface.co/microsoft/TRELLIS.2-4B/blob/main/texturing_pipeline.json , https://huggingface.co/microsoft/TRELLIS.2-4B/blob/main/README.md
- TRELLIS.2 VRAM discussion (third-party): https://book.st-hakky.com/en/data-science/trellis2-native-vs-legacy-vram-guide , https://docs.clore.ai/guides/3d-generation/trellis-3d
- DINOv3 gating and bundles: https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m/blob/main/README.md , https://huggingface.co/appautomaton/trellis2-mlx-8bit , https://huggingface.co/xocialize/trellis2-mlx
- Z-Image-Turbo: https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/main/text_encoder , https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/blame/main/README.md , https://codesota.com/news/z-image-turbo-consumer-gpu , https://dev.to/czmilo/z-image-turbo-complete-guide-2025-fast-ai-image-generation-lora-training-1013
- Hunyuan3D-2.1 VRAM / files (search snippets): https://huggingface.co/tencent/Hunyuan3D-2.1/blob/31be8e24a39be0c8551e6d1eb58df6694e3e68f6/hunyuan3d-vae-v2-1/config.yaml , https://comfyui-wiki.com/en/models/hunyuan3d/hunyuan-3d-2-1
- flash-attn prebuilt wheels: https://github.com/mjun0812/flash-attention-prebuild-wheels , https://pydevtools.com/handbook/how-to/how-to-install-flash-attention/ , https://huggingface.co/guirgsilva/flash-attn-wheels

Not reachable from the research environment: `huggingface.co` (and mirrors), `www.runpod.io`, GitHub API for issues. Anything that depends on them is labelled [UNVERIFIED] or [WEB] (search snippet) above.
