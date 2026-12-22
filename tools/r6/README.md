# Round-6 bake-off scripts (run on the pod, not in the page)

What they decide is in `docs/spec-round6.md` §8 (gates F2, H1, D, T, A1). The results go into `docs/gpu-results-round6.md`
in the format of §8.5. Budget: about 50 GPU-minutes on an RTX 3090.

| Script | Where it runs | What it is |
|---|---|---|
| `r6_tools.py` | main venv, CPU | `front`, `crop`, `flatten`, `relax`, `closeup`, `crisp`, `stats`. `relax` **is** the page's 臉部修平 (`pod/facefix.py`), `flatten` **is** the page's paint flattening (`pod/preprocess.py flatten_paint`), `closeup` is `render.closeup`. Tested on synthetic meshes only |
| `r6_d3d.py` | venv B, GPU, from the Direct3D-V3 clone | Direct3D-V3 driver. **Never run anywhere yet** (it imports upstream code); compiled only |
| `r6_paint.py` | main venv, GPU, from the Hunyuan3D-2 clone | Hunyuan3D-2.0 Paint + colour transfer to the full mesh. **Never run anywhere yet**; compiled only |
| `../r5/r5_score.py` | main venv, CPU | outline score (round 5) |

They import `render.py`, `facefix.py`, `preprocess.py` from `IMG3D_POD_DIR` (default `/workspace/img-to-3d`), so the
pod must have this round's `pod/` (run `start.ps1` once, or copy `pod/` by hand).

## Copy to the pod

```bash
scp -P <port> -i ~/.ssh/runpod_duck img-to-3d/tools/r6/r6_*.py root@<ip>:/workspace/r6/
scp -P <port> -i ~/.ssh/runpod_duck img-to-3d/tools/r5/r5_*.py root@<ip>:/workspace/r5/
```

(`ssh … mkdir -p /workspace/r6 /workspace/r5` first if the folders do not exist.)

## Values to fill in on the pod (from the gallery and from the `front` renders)

| Name | What |
|---|---|
| `FIG_COARSE`, `FIG_CUT` | the kneeling figure's 精細 entry: its main GLB and its `cutout.png` (`/workspace/img-to-3d/outputs/<id>/…`) |
| `FIG_ULTRA` | the 二次精修 entry made from it (baseline; do **not** regenerate) |
| `SEED` | `meta.params.seed` of `FIG_ULTRA` |
| `OBJ_COARSE`, `OBJ_CUT` | the hard-surface object (文字轉 3D 「一把玩具科幻步槍，單一物體，產品照」, seed 42, first picture → Hunyuan3D-2.1 精細) |
| `TAP` | pixel of the face centre on `fig-front.png` (1024 px), e.g. `512,180` |
| `TAP_RIFLE`, `TAP_SUIT`, `TAP_OBJ` | pixels of the rifle, a panel line on the suit, an edge of the object (read off `front` renders) |
| `X0,Y0,X1,Y1` | the square in `FIG_CUT` that shows the same region as the head crop (side ≈ 0.22 × the subject's long side) |
| `FX0,FY0,FX1,FY1` | the face only in `FIG_CUT` (chin to fringe) |
| `--az --el` | add to every `r6_tools` call if the entry's `meta.json` → `score.view` is not az 0 / el 10 |

## S0 — setup, CPU work and downloads in the background

```bash
APP=/workspace/img-to-3d; R6=/workspace/r6; PYA=/workspace/img3d-venv/bin/python; PYB=/workspace/img3d-venv2/bin/python
export IMG3D_POD_DIR=$APP
# 0. generate OBJ in the page, note the entry folders, THEN stop the page so the card is free:
pkill -f "$APP/app.py"; pkill -f "$APP/worker_"      # with the page stopped the idle auto-stop is off — stop the pod by hand at the end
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

If `flash_attn` is missing in venv B: install the prebuilt wheel exactly as `pod/setup.sh` builds its URL (torch 2.6 / cp312),
nothing else. If `diff freeze-*-before freeze-*-after` shows anything besides the new packages → stop that branch and
record it (gate FAIL on install).

While those run (CPU):

```bash
$PYA $R6/r6_tools.py front $FIG_ULTRA $R6/fig-front.png --el 10          # look at it; read the pixel of the face centre → TAP="x,y"
$PYA $R6/r6_tools.py relax $FIG_ULTRA --tap $TAP --radius 0.07 --out $R6/fig-relax.glb      # A1 (臉部修平) on the real face
$PYA $R6/r6_tools.py crop  $FIG_COARSE --tap $TAP --radius 0.11 --out $R6/head.glb \
      --image $FIG_CUT --box X0,Y0,X1,Y1 --out-image $R6/head.png
$PYA $R6/r6_tools.py flatten $FIG_CUT --box FX0,FY0,FX1,FY1 --out $R6/fig-cut-flat.png      # look at the result
$PYA -c "from PIL import Image; im=Image.open('$FIG_CUT'); print(im.size, im.getchannel('A').getbbox())"   # subject px (A4)
```

`relax` prints `moved`, `max` and `max_at_150mm`; it also takes `--strength light|normal|strong` and `--mode smooth`
(the page's 力度 and 方式). `flatten` says `NOT flattened: …` when its skin guess refuses the box — record that.

## U — three UltraShape runs through our own worker (one process, model loaded once)

```bash
export WEIGHTS_DIR=/workspace/weights ULTRASHAPE_DIR=/workspace/UltraShape-1.0      # the page sets these for its worker
cd $APP && printf '%s\n' '{"id":9,"cmd":"load"}' \
 '{"id":1,"cmd":"run","image":"'$R6'/fig-cut-flat.png","mesh":"'$FIG_COARSE'","out":"'$R6'/fig-us-flat.ply","seed":'$SEED'}' \
 '{"id":2,"cmd":"run","image":"'$R6'/head.png","mesh":"'$R6'/head.glb","out":"'$R6'/head-us.ply","seed":'$SEED'}' \
 '{"id":3,"cmd":"run","image":"'$OBJ_CUT'","mesh":"'$OBJ_COARSE'","out":"'$R6'/obj-us.ply","seed":42}' \
 '{"id":4,"cmd":"shutdown"}' | $PYB worker_refine.py 2> $R6/us.log | tee $R6/us.jsonl
```

`load` must come first: without it every `run` fails with "No module named 'ultrashape'" (the worker sets its import path there).

`head.png` must keep some fully transparent pixels (make the box a little wider than the head): the worker rejects an
image whose alpha is opaque everywhere. Each result line carries `secs` and `vram_peak_gb`; `us.log` has the
"Voxel count" line — record it for the head.

| Run | What | Decides |
|---|---|---|
| F2 | figure, paint-flattened photo | `FLATTEN_PAINT_ON` in `pod/app.py` |
| H1 | head only | whether round 7 builds 局部精修 |
| O-US | object, UltraShape | the reference for D2 |

## D — Direct3D-V3

```bash
cd /workspace/Direct3D-V3
$PYB $R6/r6_d3d.py --model /workspace/weights/Direct3D-V3-1.1 --image $FIG_CUT --mesh $FIG_COARSE --out $R6/fig-d3d.ply --seed 42   # D1
$PYB $R6/r6_d3d.py --model /workspace/weights/Direct3D-V3-1.1 --image $OBJ_CUT --mesh $OBJ_COARSE --out $R6/obj-d3d.ply --seed 42   # D2
```

- Gated DINOv3: if `model_index.json` names a hub id and loading fails with 401/403, download that encoder with the
  user's token and pass `--encoder <folder>`. Record the model id.
- OOM at 180 000 tokens → `--max-tokens 120000`, then `80000`. Record the highest that fits and its peak.
- Face on the side / back, or a different object: rerun D1 with `--resolution 512 --rot-y 90` (then `-90`, `180`);
  record the frame that matches the photo → `ALIGN`.
- Optional D3 only if ≥ 10 minutes are left: `--mesh $FIG_ULTRA`.

## T1 — colour

```bash
cd /workspace/Hunyuan3D-2 && HY3DGEN_MODELS=/workspace/weights/hy3dgen $PYA $R6/r6_paint.py --mesh $FIG_ULTRA --image $FIG_CUT --out $R6/fig-color
```

## M — measure and render (CPU)

```bash
for f in fig-us-flat head-us obj-us fig-d3d obj-d3d; do $PYA $R6/r6_tools.py stats $R6/$f.ply; done
$PYA /workspace/r5/r5_score.py --cutout $FIG_CUT $FIG_COARSE $FIG_ULTRA $R6/fig-us-flat.ply $R6/fig-d3d.ply $R6/fig-relax.glb
$PYA /workspace/r5/r5_score.py --cutout $OBJ_CUT $OBJ_COARSE $R6/obj-us.ply $R6/obj-d3d.ply
# face: coarse | baseline refine | relax (A1) | flattened photo (F2) | Direct3D-V3
$PYA $R6/r6_tools.py closeup --tap $TAP --zoom 6 --out $R6/face.jpg $FIG_COARSE $FIG_ULTRA $R6/fig-relax.glb $R6/fig-us-flat.ply $R6/fig-d3d.ply
# rifle on the figure and two places on the object: UltraShape | Direct3D-V3
$PYA $R6/r6_tools.py closeup --tap $TAP_RIFLE --zoom 6 --out $R6/rifle.jpg $FIG_ULTRA $R6/fig-d3d.ply
$PYA $R6/r6_tools.py closeup --tap $TAP_SUIT  --zoom 6 --out $R6/suit.jpg  $FIG_ULTRA $R6/fig-d3d.ply
$PYA $R6/r6_tools.py front $R6/obj-us.ply $R6/obj-front.png
$PYA $R6/r6_tools.py closeup --tap $TAP_OBJ --zoom 5 --out $R6/obj-edge.jpg $OBJ_COARSE $R6/obj-us.ply $R6/obj-d3d.ply
# the head on its own
$PYA $R6/r6_tools.py front $R6/head-us.ply $R6/head-us-front.png --size 1024
```

Then **fetch `/workspace/r6` completely, restart the page (`bash $APP/start.sh`), and stop the pod.**

If time runs out, cut in this order: D3 → T1 → H1 → O-US/D2. F2 and D1 are the two runs that must happen.

## After the bake-off, through the page

One 臉部修平 on the user's figure (tap the face on the 超細 entry's front picture, 範圍 7 %, 中, 只填凹痕), and compare
its before/after picture with `face.jpg`. If grooves remain: `facefix.ROUNDS["normal"]` 40 or a larger default radius;
if the nose is touched: lower `facefix.SIGMA_FRAC` (spec §8.4).
