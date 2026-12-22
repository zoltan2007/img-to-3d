# Round-7 experiment scripts (run on the pod, not in the page)

What they decide is in `docs/spec-round7.md` §9 (gates GD, G0, G1, G2, G4–G7). Results go into `docs/gpu-results-round7.md`,
gate table first, as in round 6. Budget: about 2.7 hours on an RTX 3090/4090 (an estimate; no part of this round has run
on a GPU yet).

| Script | Where it runs | What it is |
|---|---|---|
| `r7_setup.py` | main venv, GPU, page idle | the text-to-image pictures, cut-outs and coarse meshes, made with the page's own code |
| `r7.py` | main venv, CPU (`same`: venv B) | `detect`, `locate`, `lines`, `tiles`, `post`, `same`, `headcrop`. Uses the page's own `facepick.py`, `render.py`, `score.py`, `printprep.py` |

Both were run on a CPU with the fake worker and synthetic shapes. `r7.py same` has only been compiled (it needs a real
latent file).

**Never put a figure photo, a render of it or `/workspace/r7` in the repository.**

## 0. Copy and set up (about 15 minutes, GPU)

```bash
ssh -p <port> -i ~/.ssh/runpod_duck root@<ip> mkdir -p /workspace/r7 /workspace/in
scp -P <port> -i ~/.ssh/runpod_duck img-to-3d/tools/r7/r7*.py root@<ip>:/workspace/r7/
scp -P <port> -i ~/.ssh/runpod_duck <your figure photo> root@<ip>:/workspace/in/fig.png      # optional: without it only FIG2
```

The pod needs this round's `pod/`, including `pod/data/` (run `start.ps1` once). Then on the pod, in every shell:

```bash
export IMG3D_WS=/workspace APP=/workspace/img-to-3d IMG3D_POD_DIR=/workspace/img-to-3d R7=/workspace/r7
. $APP/envlib.sh; img3d_rp_env; img3d_cuda_path || true; img3d_app_env
export WEIGHTS_DIR=/workspace/weights ULTRASHAPE_DIR=/workspace/UltraShape-1.0
PYA=/workspace/img3d-venv/bin/python PYB=/workspace/img3d-venv2/bin/python T=$R7/r7.py
W() { (cd $APP && $PYB worker_refine.py 2>> $R7/us.log | tee -a $R7/us.jsonl); }      # reads worker lines on stdin
ls $APP/data/lbpcascade_animeface.xml && $PYA $R7/r7_setup.py 2>&1 | tee $R7/setup.log | grep '^STEP\|^DONE'
```

The page must stay idle for the whole session: nothing else may use the card. `r7_setup.py` goes on when one step fails;
look at `setup.json`. FIG2 and FIG3 are original, clearly adult, fully clothed characters: look at the pictures anyway
before any of them is used as a public example.

## GD: finding the face (CPU)

```bash
$PYA $T detect $R7/fig-cut.png $R7/fig2-cut.png $R7/fig3-cut.png $R7/cam-cut.png $R7/obj2-cut.png     # look at the *-box.jpg
$PYA $T locate --cut $R7/fig-cut.png  --mesh $R7/fig-coarse.glb  --view $R7/fig-view.json  --box X,Y,W,H --out $R7/fig-face.json
$PYA $T locate --cut $R7/fig2-cut.png --mesh $R7/fig2-coarse.glb --view $R7/fig2-view.json --box X,Y,W,H --out $R7/fig2-face.json
```

`--box` is what `detect` printed; for a figure it missed, read a square around the face off the cut-out. `locate` writes a
close-up next to the JSON (`fig-face.jpg`): the face must be in the middle.
GD passes → `FACE_DETECT_ON = True`.

## E0: same seed twice, and timing

```bash
$PYA $T lines --face $R7/fig-face.json --image $R7/fig-cut.png --mesh $R7/fig-coarse.glb --seeds 45 --dir $R7 --tag a --full | W
$PYA $T lines --face $R7/fig-face.json --image $R7/fig-cut.png --mesh $R7/fig-coarse.glb --seeds 45 --dir $R7 --tag b | W
$PYB $T same $R7/a45.lat $R7/b45.lat
$PYA $T tiles --face $R7/fig-face.json --mesh $R7/fig-coarse.glb --dir $R7 --tags a45,b45 --out $R7/e0.jpg      # "dist a45-b45"
grep -v '"progress"' $R7/us.jsonl | grep '"secs"'                                                              # S, P, D, memory, voxels_sha
```

If sampling takes more than 330 s, leave out E3 and the guidance half of E2.

## E1: nine candidates

```bash
$PYA $T lines --face $R7/fig-face.json  --image $R7/fig-cut.png  --mesh $R7/fig-coarse.glb  --seeds 46,47,48,49 --dir $R7 --tag a --full | W
$PYA $T lines --face $R7/fig2-face.json --image $R7/fig2-cut.png --mesh $R7/fig2-coarse.glb --seeds 45,46,47,48 --dir $R7 --tag c --full | W
( printf '%s fig\n' a45 a46 a47 a48 a49; printf '%s fig2\n' c45 c46 c47 c48 ) | xargs -P 3 -L 1 sh -c \
  "$PYA $T post $R7/\$0-full.ply --src $R7/\$1-coarse.glb --cut $R7/\$1-cut.png --face $R7/\$1-face.json > $R7/post-\$0.txt 2>&1"
$PYA $T tiles --quiet --face $R7/fig-face.json  --mesh $R7/fig-coarse.glb  --dir $R7 --tags a45,a46,a47,a48,a49 --out $R7/fig-faces.jpg
$PYA $T tiles --quiet --face $R7/fig2-face.json --mesh $R7/fig2-coarse.glb --dir $R7 --tags c45,c46,c47,c48     --out $R7/fig2-faces.jpg
```

(`post` can run in a second shell while the GPU goes on. Three at a time: a full mesh has millions of faces.)

**Look first, then read numbers.** `--quiet` prints only which picture is which tag and marks nothing. Write
`$R7/labels.txt` (each candidate `bad`, `ok` or `good`), and only then open `$R7/metrics.json` and `post-*.txt`.

- G1: `post`'s `drift` and the preview `drift` in `metrics.json` fall on the same side of 0.3 % for all nine, and
  `tile_dist_preview_final` ≤ 0.020 → `FACE_PREVIEW_GUARD = True`
- G2: smallest `consensus` not `bad` on either figure, and every `bad` one above every `good` one → `FACE_AUTO_PICK = True`.
  No `bad` candidate at all = not tested = stays off

## E2: settings, E3: finer cells on the head (previews only)

```bash
$PYA $T lines --face $R7/fig-face.json --image $R7/fig-cut.png --mesh $R7/fig-coarse.glb --seeds 45,46,47 --dir $R7 --tag s50 --steps 50 | W
$PYA $T lines --face $R7/fig-face.json --image $R7/fig-cut.png --mesh $R7/fig-coarse.glb --seeds 45,46,47 --dir $R7 --tag g3 --guidance 3 | W
$PYA $T tiles --face $R7/fig-face.json --mesh $R7/fig-coarse.glb --dir $R7 --tags a45,s5045,g345,a46,s5046,g346,a47,s5047,g347 --out $R7/e2.jpg
$PYA $T lines --face $R7/fig-face.json --image $R7/fig-cut.png --mesh $R7/fig-coarse.glb --seeds 45,46,47 --dir $R7 --tag z --head-fine | W
$PYA $T tiles --face $R7/fig-face.json --mesh $R7/fig-coarse.glb --dir $R7 --tags a45,z45,a46,z46,a47,z47 --out $R7/e3.jpg
```

G4 → `FACE_STEPS = 50` / `FACE_GUIDANCE = 3.0`; G5 → `HEAD_FINE_ON = True`.

## E4: the head alone, photo and mesh cut the same way

```bash
$PYA $T headcrop --face $R7/fig-face.json  --mesh $R7/a45-full-rep.glb --cut $R7/fig-cut.png  --out-mesh $R7/h1.glb --out-image $R7/h1.png
$PYA $T headcrop --face $R7/fig2-face.json --mesh $R7/c45-full-rep.glb --cut $R7/fig2-cut.png --out-mesh $R7/h2.glb --out-image $R7/h2.png
printf '%s\n' '{"id":9,"cmd":"load"}' \
 '{"id":1,"cmd":"run","image":"'$R7'/h1.png","mesh":"'$R7'/h1.glb","out":"'$R7'/h1-us.ply","seed":45}' \
 '{"id":2,"cmd":"run","image":"'$R7'/h2.png","mesh":"'$R7'/h2.glb","out":"'$R7'/h2-us.ply","seed":45}' '{"id":3,"cmd":"shutdown"}' | W
```

Look at `h1.png` / `h2.png` before spending GPU time: the whole hat must be in the picture, and little else. The spec's
cube (`--half 2.0` face radii) also takes in shoulders and anything standing beside the head; on the one figure tried by
hand the head then filled about a third of the crop, and `--half 1.4` kept the whole hat. Use the smallest that does.

## E5: through the page

Put E0's seconds into `autoopt.GUESS["us_sample" | "us_decode" | "us_prev" | "us_post"]`, restart the page
(`bash $APP/start.sh`), and on a phone: FIG2's coarse entry in the gallery → tick 臉多試幾次 → tap the face → 3 次 → 二次精修;
leave the page; when Telegram reports, open the entry, choose another face, 「改用這個臉」. Gate G7 is in the spec.

**Fetch `$R7` completely, then stop the pod and remind the user to terminate it.** Cut in this order when time runs short:
E3, E2 guidance, E4, E2 steps. E0, E1 and E5 must happen.
